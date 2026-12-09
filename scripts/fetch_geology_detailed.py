#!/usr/bin/env python3
"""Fetch, reproject, clip, and stitch detailed 1:24,000 & 1:62,500 digital geology
for the POWJH Water Map study region (Jackson Hole / Wilson / Fall Creek / Teton Pass).

Priority 1 (1:24,000, full bedrock + surficial) — 7 Official WSGS Love Map Series Quads:
  - LMS-9  Jackson 7.5' (Love & Albee, 2003)
  - LMS-2  Teton Village 7.5' (Love & Reed, 2000)
  - LMS-1  Cache Creek 7.5' (Love & Love, 2000)
  - LMS-4  Gros Ventre Junction 7.5' (Love, 2001)
  - LMS-3  Moose 7.5' (Love, 2001)
  - LMS-6  Blue Miner Lake 7.5' (Love, 2001)
  - LMS-7  Shadow Mountain 7.5' (Love, 2001)

Priority 2 (1:62,500, full bedrock + surficial) — NPS GRI / USGS I-2031 Grand Teton NP:
  - Love, Reed & Christiansen (1992), IRMA #2165235 / DownloadFile/557427
  - Clipped to study BBOX and geometrically differenced against the union of the
    7 WSGS 1:24,000 LMS quad footprints so 1:24k wins cleanly with zero overlap.

Outputs:
  - /srv/work/powjh-water-map/data/geology_detailed.geojson
  - Updates /srv/work/powjh-water-map/data/geology_legend.json (adds "detailed"
    array and updates "coverage_note", preserving all existing keys).

Raw ZIPs are cached in /hd2/cache/powjh-water-map/geology/detailed/.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import requests
import shapefile
from pyproj import CRS, Transformer
from pypdf import PdfReader
from shapely import set_precision
from shapely import transform as shapely_vec_transform
from shapely.geometry import Point, box, mapping, shape
from shapely.ops import unary_union
from shapely.validation import make_valid

ROOT_DIR = Path("/srv/work/powjh-water-map")
DATA_DIR = ROOT_DIR / "data"
CACHE_DIR = Path("/hd2/cache/powjh-water-map/geology/detailed")

# Study BBOX (WGS84): [min_lon, min_lat, max_lon, max_lat]
BBOX = (-111.06, 43.25, -110.50, 43.68)
BBOX_POLY = box(*BBOX)

COORD_DECIMALS = 5
MAX_FILE_BYTES = 5 * 1024 * 1024  # 5 MB ceiling for fast mobile rendering
MIN_SLIVER_AREA_DEG2 = 1e-9       # ~9 m^2 minimum fragment after difference cut

LMS_QUADS: list[dict[str, str]] = [
    {
        "code": "LMS-9",
        "zip_name": "lms-9-jackson.zip",
        "url": "https://www.wsgs.wyo.gov/gis-files/lms/gis-2003-lms-9.zip",
        "shp": "jgeol.shp",
        "sym_col": "FNAME",
        "source": "WSGS LMS-9 Jackson 7.5' (1:24,000; Love & Albee, 2003)",
    },
    {
        "code": "LMS-2",
        "zip_name": "lms-2-teton-village.zip",
        "url": "https://www.wsgs.wyo.gov/gis-files/lms/gis-2000-lms-2.zip",
        "shp": "tvgeol.shp",
        "sym_col": "NAME",
        "source": "WSGS LMS-2 Teton Village 7.5' (1:24,000; Love & Reed, 2000)",
    },
    {
        "code": "LMS-1",
        "zip_name": "lms-1-cache-creek.zip",
        "url": "https://www.wsgs.wyo.gov/gis-files/lms/gis-2000-lms-1.zip",
        "shp": "ccgeol.shp",
        "sym_col": "NAME",
        "source": "WSGS LMS-1 Cache Creek 7.5' (1:24,000; Love & Love, 2000)",
    },
    {
        "code": "LMS-4",
        "zip_name": "lms-4-gros-ventre-jct.zip",
        "url": "https://www.wsgs.wyo.gov/gis-files/lms/gis-2001-lms-4.zip",
        "shp": "gvjgeol.shp",
        "sym_col": "FM",
        "source": "WSGS LMS-4 Gros Ventre Jct 7.5' (1:24,000; Love, 2001)",
    },
    {
        "code": "LMS-3",
        "zip_name": "lms-3-moose.zip",
        "url": "https://www.wsgs.wyo.gov/gis-files/lms/gis-2001-lms-3.zip",
        "shp": "moosegeol.shp",
        "sym_col": "NAME",
        "source": "WSGS LMS-3 Moose 7.5' (1:24,000; Love, 2001)",
    },
    {
        "code": "LMS-6",
        "zip_name": "lms-6-blue-miner-lake.zip",
        "url": "https://www.wsgs.wyo.gov/gis-files/lms/gis-2001-lms-6.zip",
        "shp": "bmlgeol.shp",
        "sym_col": "NAME",
        "source": "WSGS LMS-6 Blue Miner Lake 7.5' (1:24,000; Love, 2001)",
    },
    {
        "code": "LMS-7",
        "zip_name": "lms-7-shadow-mountain.zip",
        "url": "https://www.wsgs.wyo.gov/gis-files/lms/gis-2001-lms-7.zip",
        "shp": "smgeol.shp",
        "sym_col": "NAME",
        "source": "WSGS LMS-7 Shadow Mountain 7.5' (1:24,000; Love, 2001)",
    },
]

GRTE_SPEC = {
    "zip_name": "nps-gri-grte.zip",
    "url": "https://irma.nps.gov/DataStore/DownloadFile/557427",
    "shp": "grteglg.shp",
    "unit_dbf": "grteunit.dbf",
    "pdf": "grte_geology.pdf",
    "source": "NPS GRI / USGS I-2031 Grand Teton (1:62,500; Love, Reed & Christiansen, 1992)",
}

UPDATED_COVERAGE_NOTE = (
    "Multi-scale geologic coverage across the study bbox [-111.06, 43.25, -110.50, 43.68] "
    "(west of -111.00°W is the narrow Idaho sliver across Teton Pass): "
    "(1) USGS NGMDB 1:24,000 scanned geologic quad tiles cover all 22 quads across the valley "
    "including Teton Pass (GQ-793), Munger Mountain (GQ-705), Rendezvous Peak (GQ-980), Jackson (LMS-9), "
    "Teton Village (LMS-2), and Camp Davis (GQ-1160); "
    "(2) Clickable 1:24,000 vector geology covers the 7 official WSGS Love Map Series (LMS) quads "
    "(Jackson LMS-9, Teton Village LMS-2, Cache Creek LMS-1, Gros Ventre Jct LMS-4, Moose LMS-3, "
    "Blue Miner Lake LMS-6, and Shadow Mountain LMS-7), and clickable 1:62,500 vector geology "
    "(NPS GRI / USGS I-2031, Love, Reed & Christiansen, 1992) seamlessly fills Wilson NW, NE Teton Pass, "
    "Rendezvous Peak, and Grand Teton National Park outside the 1:24k footprint with zero overlap; "
    "SW Teton Pass (GQ-793), Munger Mountain (GQ-705), and Camp Davis (GQ-1160) remain analog-only at "
    "1:24k (visible via the NGMDB 1:24k sheet layer, with clickable vectors from 1:100k Surficial + 1:500k Bedrock); "
    "(3) Seamless 1:100,000 WSGS surficial geology (OFR-2021-3 West Jackson Lake, OFR-2022-4 East Jackson Lake, "
    "and OFR-2016-6 Jackson), 1:500,000 WSGS bedrock geology, Groundwater Atlas aquifers, multi-source faults "
    "(WSGS Teton Fault LiDAR + WSGS Hazards + USGS QFaults + 500k/100k faults), and WSGS 1:24k landslides "
    "cover the full Wyoming study region."
)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "powjh-water-map/geology-detailed-pipeline"})


# ---------------------------------------------------------------------------
# Authoritative LMS-Specific Unit Metadata (verified via LMS XML, Jackson.style,
# & spatial cross-match against J.D. Love's USGS I-2031 / GRTE map)
# ---------------------------------------------------------------------------

LMS_UNIT_META: dict[str, dict[str, str]] = {
    # Water & Ice
    "Water": {
        "unit_name": "Water",
        "unit_age": "Holocene",
        "unit_description": "Open water bodies including lakes, ponds, and major active river channels.",
    },
    "Ice": {
        "unit_name": "Glaciers and perennial snowfields",
        "unit_age": "Holocene",
        "unit_description": "Active alpine glaciers, cirque ice, and perennial snowfields in the high Teton Range.",
    },
    # Quaternary surficial units specific to WSGS LMS 1:24,000 maps
    "Qfp": {
        "unit_name": "Flood-plain deposits",
        "unit_age": "Holocene",
        "unit_description": "Sand, silt, clay, and minor lenses of gravel on modern stream flood plains and low terraces; in places inundated during modern floods (WSGS LMS 1:24k).",
    },
    "Qb": {
        "unit_name": "Lithified talus breccia",
        "unit_age": "Quaternary",
        "unit_description": "Cemented angular Paleozoic rock fragments, chiefly Madison Limestone, forming lithified slope breccias.",
    },
    "Qbog": {
        "unit_name": "Outwash gravel (glaciation 3 / Bull Lake)",
        "unit_age": "Pleistocene",
        "unit_description": "Glaciofluvial outwash gravel, cobbles, and sand forming broad terraced outwash plains related to the third major glaciation (correlative with Qo3 in USGS I-2031).",
    },
    "Qbrm": {
        "unit_name": "Burned Ridge moraine debris (glaciation 4)",
        "unit_age": "Pleistocene",
        "unit_description": "Glacial till and morainal debris of the Burned Ridge advance of glaciation 4 (correlative with Qg4b in USGS I-2031).",
    },
    "Qbro": {
        "unit_name": "Outwash gravel graded to Burned Ridge moraine",
        "unit_age": "Pleistocene",
        "unit_description": "Braided meltwater outwash gravel and sand forming terraces graded to the Burned Ridge moraine (correlative with Qo4b in USGS I-2031).",
    },
    "Qjlo": {
        "unit_name": "Outwash gravel graded to Jackson Lake moraine",
        "unit_age": "Pleistocene",
        "unit_description": "Outwash gravel, sand, and minor silt forming braided terraces graded to the Jackson Lake moraine of glaciation 4 (correlative with Qo4j in USGS I-2031).",
    },
    "Qog": {
        "unit_name": "Outwash gravel",
        "unit_age": "Pleistocene",
        "unit_description": "Stratified glacial outwash gravel and sand forming valley-floor and terrace deposits.",
    },
    "Qob": {
        "unit_name": "Older braided outwash and alluvial gravel",
        "unit_age": "Holocene and Pleistocene",
        "unit_description": "Braided channel gravel and sand along the Snake River valley floor slightly older than active modern flood-plain deposits (WSGS LMS-2 Teton Village).",
    },
    "Qgt": {
        "unit_name": "Glacial till and glaciofluvial terrace deposits",
        "unit_age": "Pleistocene",
        "unit_description": "Glacial till and associated glaciofluvial gravel deposits along the lower eastern flank of the Teton Range near Teton Village and Granite Canyon (WSGS LMS-2).",
    },
    "Qta": {
        "unit_name": "Talus deposits",
        "unit_age": "Holocene and Pleistocene",
        "unit_description": "Locally derived coarse angular rock fragments accumulated on steep slopes and at the base of cliffs (WSGS LMS-9 Jackson).",
    },
    "Qtf": {
        "unit_name": "Talus and talus-fan deposits",
        "unit_age": "Holocene and Pleistocene",
        "unit_description": "Coarse angular poorly sorted rock debris in steep talus chutes, talus fans, and avalanche cones along the Teton Range front (WSGS LMS-2 Teton Village).",
    },
    "Qlt": {
        "unit_name": "Landslide and talus deposits",
        "unit_age": "Holocene and Pleistocene",
        "unit_description": "Mixed coarse angular talus and downslope landslide rock debris along steep butte and mountain flanks (WSGS LMS-2 / LMS-9).",
    },
    "Qsb": {
        "unit_name": "Slump block deposits",
        "unit_age": "Quaternary",
        "unit_description": "Coherent blocks of Cretaceous or Tertiary strata emplaced by downslope mass movement (WSGS LMS-9 Jackson / LMS-4 / LMS-6).",
    },
    "Qlsy": {
        "unit_name": "Younger landslide debris (unit 1)",
        "unit_age": "Holocene and Pleistocene",
        "unit_description": "Chaotically mixed boulders and fine rock debris with fresh hummocky topography; still moving locally (correlative with Qls1 in USGS I-2031).",
    },
    "Qlso": {
        "unit_name": "Older landslide debris (unit 2)",
        "unit_age": "Holocene and Pleistocene",
        "unit_description": "Stabilized landslide debris overgrown with vegetation but retaining unmodified hummocky topography (correlative with Qls2 in USGS I-2031).",
    },
    "Qlsoo": {
        "unit_name": "Oldest landslide debris (unit 3)",
        "unit_age": "Holocene and Pleistocene",
        "unit_description": "Older stabilized landslide debris overgrown with vegetation and having subdued, eroded topography (correlative with Qls3 in USGS I-2031).",
    },
    "Qg2+Qc": {
        "unit_name": "Glacial debris (glaciation 2) intermixed with colluvium",
        "unit_age": "Pleistocene and Holocene",
        "unit_description": "Glacial till and erratic-bearing debris of the second major glaciation intermixed with downslope colluvium (WSGS LMS-1 Cache Creek).",
    },
    "Qwl": {
        "unit_name": "White lacustrine deposits",
        "unit_age": "Holocene and Pleistocene",
        "unit_description": "Thinly laminated white marl, volcanic ash, and calcareous clay deposited in local lake basins and kettles (WSGS LMS-1 Cache Creek).",
    },
    "Qlys": {
        "unit_name": "Leidy Formation, sandstone and siltstone facies",
        "unit_age": "Pleistocene",
        "unit_description": "Fluviatile and lacustrine sand, silt, and pebble-gravel beds within the Pleistocene Leidy Formation (WSGS LMS-7 Shadow Mountain).",
    },
    "QTcg": {
        "unit_name": "Unnamed conglomerate",
        "unit_age": "Pleistocene and Pliocene",
        "unit_description": "Coarse pebble-to-boulder conglomerate of Pliocene–Pleistocene age (WSGS LMS-1 Cache Creek).",
    },
    "QTcsb": {
        "unit_name": "Conglomerate, sandstone, and siltstone",
        "unit_age": "Pleistocene and Pliocene",
        "unit_description": "Poorly consolidated Pliocene–Pleistocene basin-fill conglomerate, sandstone, and siltstone overlying older Cenozoic and Mesozoic strata (WSGS LMS-7 Shadow Mountain).",
    },
    "QTg": {
        "unit_name": "Older glacial drift and gravel",
        "unit_age": "Pleistocene and Pliocene",
        "unit_description": "High-level older glacial drift and erratic-bearing gravel predating glaciation 2 (correlative with QTgd in USGS I-2031).",
    },
    # Tertiary units specific to WSGS LMS 1:24,000 maps
    "Tcd": {
        "unit_name": "Camp Davis Formation",
        "unit_age": "Miocene",
        "unit_description": "Thick valley-fill sequence of coarse limestone- and quartzite-bearing conglomerate, tuffaceous sandstone, white marlstone, and claystone along the Hoback fault zone.",
    },
    "Tcdc": {
        "unit_name": "Camp Davis Formation, gray cliff-forming conglomerate",
        "unit_age": "Miocene",
        "unit_description": "Gray cliff-forming conglomerate unit within the Miocene Camp Davis Formation composed of angular to subrounded Paleozoic carbonate and Mesozoic clasts (WSGS LMS-1).",
    },
    "Ths": {
        "unit_name": "Hoback Formation, Skyline Trail Conglomerate Member",
        "unit_age": "Paleocene",
        "unit_description": "Skyline Trail Conglomerate Member of the Paleocene Hoback Formation (Dorr, Spearing, and Steidtmann, 1977; WSGS LMS-1 Cache Creek).",
    },
    "Ttec": {
        "unit_name": "Teewinot Formation, conglomerate member",
        "unit_age": "Upper Miocene",
        "unit_description": "Conglomerate and tuffaceous sandstone beds within the upper Miocene Teewinot Formation (WSGS LMS-4 Gros Ventre Jct).",
    },
    "Tsm": {
        "unit_name": "Detachment mass of Madison Limestone in Teewinot Formation",
        "unit_age": "Upper Miocene",
        "unit_description": "Gravity-emplaced slide mass of Mississippian Madison Limestone enclosed within the upper Miocene Teewinot Formation (correlative with Ttem in USGS I-2031).",
    },
    "Tg": {
        "unit_name": "Gray basalt and basaltic andesite flows",
        "unit_age": "Tertiary (Miocene–Pliocene)",
        "unit_description": "Dense fine-grained slabby homogeneous gray basaltic flows forming cliffs and caps on East Gros Ventre Butte and West Gros Ventre Butte (WSGS LMS-2 / LMS-9; correlative with Tb in I-2031).",
    },
    "Trb": {
        "unit_name": "Red basaltic scoria and basalt flows",
        "unit_age": "Tertiary (Miocene–Pliocene)",
        "unit_description": "Hard brick-red frothy basaltic scoria and oxidized flows overlying or composing the upper part of the Tertiary basalt sequence on the Gros Ventre Buttes (WSGS LMS-4 / LMS-6).",
    },
    "Tgp": {
        "unit_name": "Gray felsite porphyry",
        "unit_age": "Tertiary",
        "unit_description": "Light-gray intrusive felsite porphyry (correlative with Tfp in USGS I-2031; WSGS LMS-2 Teton Village).",
    },
    "Tpp": {
        "unit_name": "Pumice breccia and tuffaceous sandstone",
        "unit_age": "Tertiary",
        "unit_description": "Light-colored volcanic pumice breccia and interbedded tuffaceous sandstone (correlative with Tbxs in USGS I-2031; WSGS LMS-4).",
    },
    "Tyh": {
        "unit_name": "Huckleberry Ridge Tuff (Yellowstone Group)",
        "unit_age": "Pliocene",
        "unit_description": "Rhyolitic welded ash-flow tuff of the Pliocene Huckleberry Ridge Tuff (correlative with Thb in USGS I-2031; WSGS LMS-7 Shadow Mountain).",
    },
    "Tclc": {
        "unit_name": "Colter Formation, lower conglomerate and tuffaceous beds",
        "unit_age": "Miocene",
        "unit_description": "Lower conglomerate and volcaniclastic tuffaceous sandstone unit of the Miocene Colter Formation (WSGS LMS-7 Shadow Mountain).",
    },
    "Tct": {
        "unit_name": "Colter Formation, tuffaceous sandstone and claystone",
        "unit_age": "Miocene",
        "unit_description": "White to gray-green water-laid volcanic tuff, tuffaceous sandstone, and claystone of the Miocene Colter Formation (WSGS LMS-7 Shadow Mountain).",
    },
    "Tcuc": {
        "unit_name": "Colter Formation, upper conglomerate unit",
        "unit_age": "Miocene",
        "unit_description": "Upper volcanic-clast conglomerate unit of the Miocene Colter Formation (WSGS LMS-7 Shadow Mountain).",
    },
    "Tib": {
        "unit_name": "Intrusive basalt (in Colter Formation)",
        "unit_age": "Miocene",
        "unit_description": "Dark-gray basaltic intrusive body cutting the Miocene Colter Formation (correlative with Tbc in USGS I-2031; WSGS LMS-7 Shadow Mountain).",
    },
    # Mesozoic units specific to WSGS LMS 1:24,000 maps
    "Kmr": {
        "unit_name": "Mowry Shale",
        "unit_age": "Lower Cretaceous",
        "unit_description": "Hard silver-gray weathering siliceous marine shale with abundant fish scales and thin bentonite beds (Lower Cretaceous).",
    },
    "Jus": {
        "unit_name": "Upper Sundance Formation",
        "unit_age": "Upper Jurassic",
        "unit_description": "Greenish-gray glauconitic calcareous sandstone, oolitic limestone, and fossiliferous marine shale forming the upper part of the Jurassic Sundance Formation.",
    },
    "Jgs": {
        "unit_name": "Gypsum Spring Formation",
        "unit_age": "Middle Jurassic",
        "unit_description": "Red siltstone and shale, white gypsum or solution-collapse carbonate breccia, and thin dolomitic limestone at the base of the Middle Jurassic marine section.",
    },
    "Kcv": {
        "unit_name": "Cloverly Formation",
        "unit_age": "Lower Cretaceous",
        "unit_description": "Variegated claystone, chert-pebble conglomerate, and rusty-weathering slabby sandstone of the Lower Cretaceous Cloverly Formation (WSGS LMS-9 Jackson).",
    },
    "Kcvr": {
        "unit_name": "Cloverly Formation, upper rusty beds member",
        "unit_age": "Lower Cretaceous",
        "unit_description": "Uppermost unit of the Cloverly Formation (rusty beds member): rusty-brown thin-bedded fine-grained sandstone and dark-gray shale.",
    },
    "Kcvv": {
        "unit_name": "Cloverly Formation, middle variegated member",
        "unit_age": "Lower Cretaceous",
        "unit_description": "Middle variegated claystone, bentonitic mudstone, and lenticular sandstone unit of the Cloverly Formation.",
    },
    "KJm": {
        "unit_name": "Cloverly and Morrison Formations, undivided",
        "unit_age": "Lower Cretaceous and Upper Jurassic",
        "unit_description": "Variegated dully colored claystone, siltstone, lenticular sandstone, and basal conglomerate of the Cloverly and Morrison Formations.",
    },
    "Kmd": {
        "unit_name": "Muddy Sandstone Member (Thermopolis Shale)",
        "unit_age": "Lower Cretaceous",
        "unit_description": "Hard greenish-gray to salt-and-pepper marine sandstone forming a resistant ridge marker within the Lower Cretaceous Thermopolis Shale.",
    },
    "Kt": {
        "unit_name": "Thermopolis Shale",
        "unit_age": "Lower Cretaceous",
        "unit_description": "Soft black fissile marine shale with thin siltstone beds between the Cloverly Formation and Muddy Sandstone.",
    },
    "Trcm": {
        "unit_name": "Chugwater Formation, Crow Mountain Sandstone Member",
        "unit_age": "Triassic",
        "unit_description": "Orange-red fine-grained crossbedded sandstone member of the Triassic Chugwater Formation above the Alcova Limestone.",
    },
    "Trp": {
        "unit_name": "Chugwater Formation, Popo Agie Member",
        "unit_age": "Upper Triassic",
        "unit_description": "Ochre, purple, and red analcime-rich claystone, siltstone, and limestone-pellet conglomerate forming the uppermost member of the Chugwater Formation.",
    },
    "Trrp": {
        "unit_name": "Chugwater Formation, Red Peak Member",
        "unit_age": "Lower Triassic",
        "unit_description": "Brick-red thin-bedded siltstone, shale, and fine-grained silty sandstone forming the lower main body of the Chugwater Formation.",
    },
    "Trr": {
        "unit_name": "Chugwater Formation, Red Peak Member",
        "unit_age": "Lower Triassic",
        "unit_description": "Brick-red thin-bedded siltstone, shale, and fine-grained silty sandstone of the Red Peak Member of the Triassic Chugwater Formation (WSGS LMS-9 Jackson).",
    },
    # Paleozoic units specific to WSGS LMS 1:24,000 maps
    "PIPMw": {
        "unit_name": "Wells Formation and associated rocks, undivided",
        "unit_age": "Permian, Pennsylvanian, and Mississippian",
        "unit_description": "Light-gray to tan quartzitic sandstone, sandy dolomite, and cherty carbonate of the thrust-belt Wells Formation and underlying Amsden equivalent.",
    },
    "PIPw": {
        "unit_name": "Wells Formation, upper unit",
        "unit_age": "Permian and Pennsylvanian",
        "unit_description": "Upper light-gray quartzitic sandstone and cherty carbonate unit of the Wells Formation.",
    },
    "IPMw": {
        "unit_name": "Wells Formation, lower unit",
        "unit_age": "Pennsylvanian and Mississippian",
        "unit_description": "Lower interbedded limestone, dolomite, and quartz sandstone unit of the Wells Formation.",
    },
    "IPMta": {
        "unit_name": "Tensleep Sandstone and Amsden Formation, undivided",
        "unit_age": "Pennsylvanian and Mississippian",
        "unit_description": "Hard light-gray crossbedded Tensleep Sandstone underlain by red shale, cherty dolomite, and Darwin Sandstone of the Amsden Formation.",
    },
    "IPt": {
        "unit_name": "Tensleep Sandstone",
        "unit_age": "Pennsylvanian",
        "unit_description": "Light-gray to buff hard fine-grained crossbedded quartzitic sandstone with thin cherty dolomite beds.",
    },
    "IPMa": {
        "unit_name": "Amsden Formation",
        "unit_age": "Pennsylvanian and Mississippian",
        "unit_description": "Red and green shale, cherty gray limestone, and dolomite overlying the basal Darwin Sandstone Member.",
    },
    "Mad": {
        "unit_name": "Darwin Sandstone Member (Amsden Formation)",
        "unit_age": "Mississippian",
        "unit_description": "Cream to light-reddish crossbedded friable to quartzitic sandstone forming the basal member of the Amsden Formation above karstified Madison Limestone.",
    },
    "Mb": {
        "unit_name": "Madison Limestone, Bull Ridge Member",
        "unit_age": "Mississippian",
        "unit_description": "Uppermost member of the Madison Limestone consisting of red siltstone, solution-collapse breccia, and cherty cliff-forming limestone.",
    },
    "Cgl": {
        "unit_name": "Gallatin Limestone",
        "unit_age": "Upper Cambrian",
        "unit_description": "Blue-gray mottled thin-bedded cliff-forming limestone and flat-pebble conglomerate (equivalent to Cg in USGS I-2031).",
    },
    "Cgp": {
        "unit_name": "Gallatin Limestone and Gros Ventre Formation, Park Shale Member",
        "unit_age": "Upper and Middle Cambrian",
        "unit_description": "Mottled Upper Cambrian Gallatin Limestone and underlying soft green fissile Park Shale Member of the Gros Ventre Formation (correlative with Cgg in USGS I-2031).",
    },
    "Cdc": {
        "unit_name": "Gros Ventre Formation, Park Shale and Death Canyon Limestone Members",
        "unit_age": "Middle Cambrian",
        "unit_description": "Soft green-gray fissile Park Shale underlain by cliff-forming dark mottled blue-gray Death Canyon Limestone Member.",
    },
    "Cp": {
        "unit_name": "Gros Ventre Formation, Park Shale Member",
        "unit_age": "Middle Cambrian",
        "unit_description": "Soft green-gray fissile marine shale with thin limestone lenses forming slopes between the Gallatin and Death Canyon Limestones.",
    },
    "Cw": {
        "unit_name": "Gros Ventre Formation, Wolsey Shale Member",
        "unit_age": "Middle Cambrian",
        "unit_description": "Green-gray micaceous fissile shale and thin glauconitic siltstone overlying the Flathead Sandstone.",
    },
    "Cwf": {
        "unit_name": "Gros Ventre Formation (Wolsey Shale Member) and Flathead Sandstone",
        "unit_age": "Middle Cambrian",
        "unit_description": "Green-gray micaceous Wolsey Shale underlain by hard reddish-brown quartzitic Flathead Sandstone resting nonconformably on Precambrian basement (correlative with Cgf in I-2031).",
    },
    # Precambrian units specific to WSGS LMS 1:24,000 maps
    "pC": {
        "unit_name": "Precambrian crystalline rocks, undivided",
        "unit_age": "Archean and Proterozoic",
        "unit_description": "Undivided Precambrian granite, gneiss, and metamorphic basement rocks of the Gros Ventre / Teton uplifts (WSGS LMS-6 Blue Miner Lake).",
    },
    "pCgm": {
        "unit_name": "Precambrian gneiss and migmatite",
        "unit_age": "Late Archean",
        "unit_description": "Layered biotite gneiss, migmatite, and associated granitic basement rocks (correlative with Wgm/Xg in USGS I-2031; WSGS LMS-4 Gros Ventre Jct).",
    },
}


# ---------------------------------------------------------------------------
# Download & Metadata Loaders
# ---------------------------------------------------------------------------

def download_zip(url: str, zip_name: str, refresh: bool = False) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = CACHE_DIR / zip_name
    if out.exists() and not refresh:
        return out
    print(f"  Downloading {zip_name} from {url} ...")
    resp = SESSION.get(url, timeout=180)
    resp.raise_for_status()
    out.write_bytes(resp.content)
    return out


def normalize_symbol(raw_sym: str) -> str:
    """Normalize FGDCGeoAge ASCII encodings and variant prefixes into clean,
    consistent geological unit symbols across WSGS LMS 1:24k & NPS GRI 1:62.5k."""
    s = (raw_sym or "").strip()
    if not s:
        return ""
    if s.lower() == "water":
        return "Water"
    if s.lower() == "ice":
        return "Ice"
    # FGDC GeoAge / WSGS font ASCII encodings used in jgeol.shp (LMS-9):
    # '!' -> Tr (Triassic), '$' -> IP (Pennsylvanian), '^' -> C (Cambrian)
    s = s.replace("!", "Tr").replace("$", "IP").replace("^", "C")
    # Standardize uppercase TR -> Tr (e.g. JTRn -> JTrn, TRd -> Trd)
    s = s.replace("TR", "Tr")
    # Cache Creek (LMS-1) encodes Cambrian Є as 'E' in Edc, Ef, Eg, Egv, Ew
    if s in ("Edc", "Ef", "Eg", "Egv", "Ew"):
        s = "C" + s[1:]
    # Gros Ventre Jct (LMS-4) omits 'I' on Pennsylvanian PMa/Pt (Amsden/Tensleep)
    if s == "PMa":
        s = "IPMa"
    elif s == "Pt":
        s = "IPt"
    return s


def parse_grte_pdf_descriptions(pdf_bytes: bytes, valid_syms: set[str]) -> dict[str, str]:
    """Extract authoritative USGS I-2031 Map Unit Descriptions from grte_geology.pdf."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    lines: list[str] = []
    for pno in range(14, min(50, len(reader.pages))):
        txt = reader.pages[pno].extract_text() or ""
        for ln in txt.splitlines():
            s = ln.strip()
            if (
                not s
                or s.startswith("GRTE and JODR GRI Map Document")
                or s == "2010 NPS Geologic Resources Inventory Program"
            ):
                continue
            lines.append(s)

    raw_blocks: dict[str, str] = {}
    cur_sym: str | None = None
    buf: list[str] = []
    heading_re = re.compile(r"^([A-Za-z0-9_+]+)\s+-\s+.+")
    stop_headers = {
        "Correlation of Units",
        "Location Map",
        "References",
        "Geologic Map Unit Properties Table",
    }

    for ln in lines:
        m = heading_re.match(ln)
        if m and m.group(1) in valid_syms:
            if cur_sym and buf:
                raw_blocks[cur_sym] = " ".join(buf).strip()
            cur_sym = m.group(1)
            buf = []
        elif cur_sym:
            if ln in stop_headers:
                if buf:
                    raw_blocks[cur_sym] = " ".join(buf).strip()
                cur_sym = None
                buf = []
            else:
                buf.append(ln)
    if cur_sym and buf:
        raw_blocks[cur_sym] = " ".join(buf).strip()

    cleaned: dict[str, str] = {}
    for sym, raw in raw_blocks.items():
        text = re.sub(r"\(I-\s*2031\)", "(I-2031)", raw)
        text = re.sub(r"\(GQ-\s*1459\)", "(GQ-1459)", text)
        text = re.sub(r"\(USGS-\s*UPQ-\s*1\)", "(USGS-UPQ-1)", text)
        text = re.sub(r"\s+", " ", text).strip()
        # Trim trailing GQ-1459 / USGS-UPQ-1 alternate-map paragraphs if I-2031 precedes them
        if "(I-2031)" in text:
            m_alt = re.search(r"\s+[A-Z][A-Za-z0-9_, ]{0,12}\s+[–-]\s+[^()]*\([^)]*\)[^()]*\((?:GQ-1459|USGS-UPQ-1)\)", text)
            if m_alt and m_alt.start() > 20:
                text = text[: m_alt.start()].strip()
        # Strip leading redundant "SYM – Name (Age) [(I-2031)] " prefix if substantial text remains
        stripped = re.sub(
            rf"^{re.escape(sym)}\s+[–-]\s+[^()]*\([^)]*\)\s*(?:\(I-2031\)\s*)?",
            "",
            text,
        ).strip()
        if len(stripped) > 20:
            text = stripped
        # Cap overly long descriptions neatly at sentence boundary (~700 chars) for lean GeoJSON
        if len(text) > 700:
            cut = text.rfind(". ", 0, 700)
            if cut > 250:
                text = text[: cut + 1]
            else:
                text = text[:697].rstrip() + "..."
        cleaned[sym] = text
    return cleaned


def load_grte_unit_catalog(grte_zip: Path) -> dict[str, dict[str, str]]:
    """Build symbol -> {unit_name, unit_age, unit_description} from grteunit.dbf + grte_geology.pdf."""
    with zipfile.ZipFile(grte_zip) as zf:
        ru = shapefile.Reader(dbf=io.BytesIO(zf.read(GRTE_SPEC["unit_dbf"])))
        raw_rows = [rec.as_dict() for rec in ru.records()]
        raw_syms = {str(r["GLG_SYM"]).strip() for r in raw_rows}
        pdf_descs = parse_grte_pdf_descriptions(zf.read(GRTE_SPEC["pdf"]), raw_syms)

    catalog: dict[str, dict[str, str]] = {}
    for r in raw_rows:
        raw_sym = str(r["GLG_SYM"]).strip()
        norm_sym = normalize_symbol(raw_sym)
        name = str(r.get("GLG_NAME") or norm_sym).strip()
        age = str(r.get("AGE_TEXT") or r.get("AGE_PERIOD") or "Undifferentiated").strip()
        # Capitalize leading lowercase eras like "upper Miocene" -> "Upper Miocene"
        if age and age[0].islower():
            age = age[0].upper() + age[1:]
        desc = pdf_descs.get(raw_sym, "").strip()
        if not desc:
            notes = str(r.get("NOTES") or "").strip()
            desc = notes if notes and notes.upper() != "NA" else f"{name} ({age})."
        entry = {
            "unit_name": name,
            "unit_age": age,
            "unit_description": desc,
        }
        catalog[norm_sym] = entry
        if raw_sym != norm_sym:
            catalog[raw_sym] = entry
    return catalog


def load_cc_xml_edoms(lms1_zip: Path) -> dict[str, str]:
    """Read Cache Creek XML enumerated domain descriptions as secondary LMS reference."""
    with zipfile.ZipFile(lms1_zip) as zf:
        nmap = {n.lower(): n for n in zf.namelist()}
        root = ET.fromstring(zf.read(nmap["ccgeol.shp.xml"]))
        edoms: dict[str, str] = {}
        for edom in root.iter("edom"):
            k = (edom.findtext("edomv") or "").strip()
            v = " ".join((edom.findtext("edomvd") or "").split())
            if k and v:
                ns = normalize_symbol(k)
                # Fix known typo in ccgeol.shp.xml where Qf was mislabeled "Loess"
                if ns == "Qf":
                    continue
                edoms[ns] = v
        return edoms


def resolve_unit_metadata(
    sym: str,
    grte_catalog: dict[str, dict[str, str]],
    cc_edoms: dict[str, str],
) -> tuple[str, str, str]:
    """Return (unit_name, unit_age, unit_description) for any normalized symbol."""
    # Prefer GRTE catalog when available (rich USGS I-2031 names + ages + descriptions),
    # except for LMS-specific overrides where LMS has finer subdivision (e.g. Qfp, Qbog, etc.).
    if sym in LMS_UNIT_META:
        m = LMS_UNIT_META[sym]
        return m["unit_name"], m["unit_age"], m["unit_description"]
    if sym in grte_catalog:
        g = grte_catalog[sym]
        return g["unit_name"], g["unit_age"], g["unit_description"]
    if sym in cc_edoms:
        name = cc_edoms[sym]
        age = infer_age_from_symbol(sym)
        return name, age, f"{name} ({age}; WSGS LMS 1:24,000)."
    age = infer_age_from_symbol(sym)
    return sym, age, f"Geologic map unit {sym} ({age})."


def infer_age_from_symbol(sym: str) -> str:
    if sym in ("Water", "Ice"):
        return "Holocene"
    if sym.startswith("QT"):
        return "Pleistocene and Pliocene"
    if sym.startswith("Q"):
        return "Quaternary"
    if sym.startswith("TK"):
        return "Paleocene and Upper Cretaceous"
    if sym.startswith("Tr"):
        return "Triassic"
    if sym.startswith("T"):
        return "Tertiary"
    if sym.startswith("KJ"):
        return "Cretaceous and Jurassic"
    if sym.startswith("K"):
        return "Cretaceous"
    if sym.startswith("JTr"):
        return "Jurassic and Triassic"
    if sym.startswith("J"):
        return "Jurassic"
    if sym.startswith(("PIP", "PPN")):
        return "Permian–Pennsylvanian"
    if sym.startswith(("IP", "PN")):
        return "Pennsylvanian–Mississippian"
    if sym.startswith("P") and not sym.startswith(("PC", "pC")):
        return "Permian"
    if sym.startswith("M"):
        return "Mississippian"
    if sym.startswith("D"):
        return "Devonian"
    if sym.startswith("O"):
        return "Ordovician"
    if sym.startswith("C"):
        return "Cambrian"
    if sym.startswith(("W", "X", "PC", "pC")):
        return "Precambrian (Archean–Proterozoic)"
    return "Undifferentiated"


# ---------------------------------------------------------------------------
# Tufte Earth-Tone Palette (harmonized with geology_legend.json)
# ---------------------------------------------------------------------------

def color_for_detailed(symbol: str, unit_name: str, unit_age: str) -> str:
    s = (symbol or "").strip()
    nl = (unit_name or "").lower()
    al = (unit_age or "").lower()

    # Water & Ice
    if s == "Water" or "open water" in nl or nl == "water":
        return "#B7CEDB"
    if s == "Ice" or "glacier" in nl or "snowfield" in nl:
        return "#D8E4EA"

    # Quaternary
    if s.startswith("QT"):
        if "glacial" in nl or "drift" in nl:
            return "#CED4BE"
        return "#D5C5A3"  # Pliocene-Pleistocene conglomerate / basin fill
    if s.startswith("Q"):
        if s.startswith(("Qls", "Qlg", "Qsb")) or "landslide" in nl or "slump" in nl:
            return "#D6B59C"  # muted rose-ochre / terracotta-sand
        if s in ("Qlt",) or "talus" in nl or "colluvium" in nl or s in ("Qc", "Qt", "Qta", "Qtf", "Qtca", "Qb"):
            return "#CFC4AE"  # warm taupe-stone
        if s.startswith("Qg") or s in ("Qbrm", "Qgt") or "moraine" in nl or "till" in nl:
            return "#D4DAC7"  # soft glacial sage-tan (must precede generic 'outwash' check)
        if s in ("Qa", "Qal", "Qfp", "Qag", "Qob") or "flood-plain" in nl or "flood plain" in nl or "alluvium" in nl:
            return "#E5DFC8"  # pale sand
        if s in ("Qf", "Qtg", "Qog", "Qbog", "Qbro", "Qjlo") or s.startswith("Qo") or "fan" in nl or "outwash" in nl or "terrace" in nl:
            return "#DDD3B4"  # warm buff
        if s in ("Qs", "Qla", "Qwl", "Qtr", "Qly", "Qlys", "Qhs", "Qhi") or "swamp" in nl or "lacustrine" in nl or "travertine" in nl:
            return "#BFD0C8"  # muted marsh sage-blue
        if s in ("Ql", "Qlb") or "loess" in nl:
            return "#E4D9BE"  # pale loess buff
        if "glacial" in nl or "drift" in nl:
            return "#D4DAC7"  # soft glacial sage-tan
        if "rhyolite" in nl or "tuff" in nl or "obsidian" in nl:
            return "#CCA49B"  # dusty rose-ash (Yellowstone volcanics)
        return "#DFD9C3"

    # Tertiary & Paleocene-Cretaceous
    if s.startswith("TK"):
        return "#C4AE84"  # Pinyon Conglomerate
    if s.startswith("Tr"):
        # Triassic (must precede generic 'T' check!)
        if s in ("Trc", "Trrp", "Trr", "Trcm", "Trp", "Tra"):
            return "#BC8774"  # muted iron-red siltstone (Chugwater / Ankareh)
        return "#C5937B"      # Dinwoody / Thaynes / Woodside
    if s.startswith("T"):
        if (
            s in ("Th", "Tha", "Thb", "Thc", "Tyh", "Tcc", "Tr", "Trb", "Tg", "Ta", "Tab", "Tb", "Tbc", "Tib", "To", "Tp", "Tpp", "Ts", "Tfp", "Tgp", "Td", "Tdi", "Tm", "Ttrp", "Tbxp", "Tbxs", "Tbxc")
            or any(k in nl for k in ("tuff", "basalt", "rhyolite", "andesite", "dacite", "obsidian", "perlite", "scoria", "porphyry", "pumice", "volcanic", "dike", "intrusive"))
        ):
            if "basalt" in nl or "andesite" in nl or "scoria" in nl or "mafic" in nl:
                return "#B6918B"  # muted mauve-clay
            return "#CCA49B"      # dusty rose-ash
        if s in ("Tte", "Ttec"):
            return "#DFC99B"      # Teewinot warm ochre
        if s == "Tsm" or s == "Ttem":
            return "#9FB0B8"      # limestone slide block in Teewinot
        if s in ("Tsi",):
            return "#D9C39E"      # Shooting Iron warm ochre
        if s in ("Tcd", "Tcdc"):
            return "#D6BA8A"      # Camp Davis ochre-tan
        if s.startswith("Tc"):
            return "#D3BE95"      # Colter Formation
        return "#CBB286"          # Hoback / undifferentiated Tertiary sedimentary

    # Cretaceous & Jurassic-Cretaceous
    if s.startswith("KJ"):
        return "#AAB89E"
    if s.startswith("K"):
        if s in ("Ka",):
            return "#A8B59B"  # Aspen Shale
        if s in ("Kbr",):
            return "#9AA98E"  # Bear River
        if s in ("Kmr", "Kt", "Kmd"):
            return "#8F9F8A"  # Mowry / Thermopolis
        if s in ("Kf", "Kb", "Ks", "Kso"):
            return "#B8BE98"  # Frontier / Bacon Ridge / Sohare
        if s in ("Kc",):
            return "#9DA695"  # Cody Shale
        return "#B2BFA8"

    # Jurassic & Jurassic-Triassic
    if s.startswith("JTr"):
        return "#D19E82"  # Nugget Sandstone (muted terracotta)
    if s.startswith("J"):
        if s in ("Jt", "Jsp"):
            return "#C8A992"  # Twin Creek / Stump-Preuss
        return "#CEB39A"      # Sundance / Gypsum Spring

    # Paleozoic carbonates & sandstones (cool slate-blue / pale limestone blue-gray)
    if s.startswith(("Pp", "PIP", "PPN")):
        return "#95A8B5" if s == "Pp" else "#8FA6B8"
    if s.startswith(("IP", "PN")):
        return "#9FB3C0"  # Tensleep / Amsden
    if s.startswith(("M", "D")):
        return "#8CA5B5"  # Madison Limestone & Darby Formation
    if s.startswith("O"):
        return "#7D95A8"  # Bighorn Dolomite
    if s.startswith("C"):
        return "#758EA1"  # Cambrian Gallatin / Gros Ventre / Flathead

    # Precambrian / Archean / Proterozoic (muted gray-mauve & granite slate)
    if s.startswith(("W", "X", "pC", "PC")) or "archean" in al or "proterozoic" in al or "precambrian" in al:
        if s in ("Xg", "Xmo"):
            return "#AC9BA0"  # warm dusty granite
        if s in ("Wr", "Wu", "Wa", "PCd"):
            return "#7E7A86"  # darker metagabbro / mafic slate
        return "#9F9398"      # layered gneiss & migmatite (muted gray-mauve)

    return "#C2BEB6"


# ---------------------------------------------------------------------------
# Geometry Hygiene & Serialization
# ---------------------------------------------------------------------------

def round_coords(obj: Any, decimals: int = COORD_DECIMALS) -> Any:
    if isinstance(obj, float):
        return round(obj, decimals)
    if isinstance(obj, list):
        return [round_coords(x, decimals) for x in obj]
    if isinstance(obj, tuple):
        return [round_coords(x, decimals) for x in obj]
    return obj


def _extract_polygonal(g):
    if g is None or g.is_empty:
        return None
    if g.geom_type in ("Polygon", "MultiPolygon"):
        return g
    if g.geom_type == "GeometryCollection":
        parts = [p for p in g.geoms if p.geom_type in ("Polygon", "MultiPolygon") and not p.is_empty]
        if not parts:
            return None
        return unary_union(parts)
    return None


def clean_polygon_geom(g) -> dict[str, Any] | None:
    if g is None or g.is_empty:
        return None
    if not g.is_valid:
        g = make_valid(g)
    g = _extract_polygonal(g)
    if g is None or g.is_empty:
        return None
    g = set_precision(g, 10 ** (-COORD_DECIMALS))
    if not g.is_valid:
        g = make_valid(g)
    g = _extract_polygonal(g)
    if g is None or g.is_empty or g.area < MIN_SLIVER_AREA_DEG2:
        return None
    m = mapping(g)
    rounded = {"type": m["type"], "coordinates": round_coords(m["coordinates"])}
    g2 = shape(rounded)
    if not g2.is_valid:
        g2 = _extract_polygonal(make_valid(g2))
        if g2 is None or g2.is_empty or g2.area < MIN_SLIVER_AREA_DEG2:
            return None
        m2 = mapping(g2)
        rounded = {"type": m2["type"], "coordinates": round_coords(m2["coordinates"])}
    return rounded


def write_geojson_with_size_budget(
    features: list[dict[str, Any]],
    out_path: Path,
    max_bytes: int = MAX_FILE_BYTES,
) -> tuple[int, float | None, int]:
    """Write compact GeoJSON; if uncompressed exceeds max_bytes, apply topology-preserving
    simplification starting at 0.00004 deg."""
    fc = {"type": "FeatureCollection", "features": features}
    raw = json.dumps(fc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(raw) <= max_bytes:
        out_path.write_bytes(raw)
        return len(raw), None, len(features)

    for tol in (0.00004, 0.00006, 0.00008, 0.00012, 0.00018):
        # Simplify 1:24k first, then re-difference simplified 1:62.5k against simplified 1:24k union
        # so zero overlap is introduced along the shared seam by simplification.
        lms_simp: list[dict[str, Any]] = []
        lms_simp_geoms: list[Any] = []
        grte_raw: list[dict[str, Any]] = []
        for feat in features:
            if feat["properties"]["scale"] == "1:24,000":
                g = shape(feat["geometry"])
                sg = g.simplify(tol, preserve_topology=True)
                if sg.is_empty:
                    sg = g
                cleaned = clean_polygon_geom(sg) or feat["geometry"]
                lms_simp.append({
                    "type": "Feature",
                    "properties": feat["properties"],
                    "geometry": cleaned,
                })
                lms_simp_geoms.append(shape(cleaned))
            else:
                grte_raw.append(feat)

        lms_simp_union = unary_union(lms_simp_geoms) if lms_simp_geoms else None
        grte_simp: list[dict[str, Any]] = []
        for feat in grte_raw:
            g = shape(feat["geometry"])
            sg = g.simplify(tol, preserve_topology=True)
            if sg.is_empty:
                sg = g
            if lms_simp_union is not None and sg.intersects(lms_simp_union):
                sg = sg.difference(lms_simp_union)
            cleaned = clean_polygon_geom(sg)
            if not cleaned:
                continue
            grte_simp.append({
                "type": "Feature",
                "properties": feat["properties"],
                "geometry": cleaned,
            })

        simp_features = lms_simp + grte_simp
        fc_s = {"type": "FeatureCollection", "features": simp_features}
        raw_s = json.dumps(fc_s, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if len(raw_s) <= max_bytes or tol == 0.00018:
            out_path.write_bytes(raw_s)
            return len(raw_s), tol, len(simp_features)
    out_path.write_bytes(raw)
    return len(raw), None, len(features)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def load_lms_quads(
    grte_catalog: dict[str, dict[str, str]],
    cc_edoms: dict[str, str],
    refresh: bool = False,
) -> tuple[list[dict[str, Any]], list[Any]]:
    """Load, reproject, and clip all 7 WSGS 1:24,000 LMS quads."""
    features: list[dict[str, Any]] = []
    lms_union_geoms: list[Any] = []

    for spec in LMS_QUADS:
        zpath = download_zip(spec["url"], spec["zip_name"], refresh=refresh)
        stem = spec["shp"][:-4].lower()
        with zipfile.ZipFile(zpath) as zf:
            nmap = {n.lower(): n for n in zf.namelist()}
            prj_text = zf.read(nmap[f"{stem}.prj"]).decode("utf-8", "replace").strip()
            tf = Transformer.from_crs(CRS.from_wkt(prj_text), CRS.from_epsg(4326), always_xy=True)

            sf = shapefile.Reader(
                shp=io.BytesIO(zf.read(nmap[f"{stem}.shp"])),
                shx=io.BytesIO(zf.read(nmap[f"{stem}.shx"])),
                dbf=io.BytesIO(zf.read(nmap[f"{stem}.dbf"])),
            )
            quad_count = 0
            for sr in sf.iterShapeRecords():
                rec = sr.record.as_dict()
                raw_sym = str(rec.get(spec["sym_col"]) or "").strip()
                sym = normalize_symbol(raw_sym)
                if not sym:
                    continue
                g = shape(sr.shape.__geo_interface__)
                if g.is_empty:
                    continue
                g_wgs = shapely_vec_transform(
                    g, lambda c: np.column_stack(tf.transform(c[:, 0], c[:, 1]))
                )
                if not g_wgs.is_valid:
                    g_wgs = make_valid(g_wgs)
                if not g_wgs.intersects(BBOX_POLY):
                    continue
                clipped = _extract_polygonal(g_wgs.intersection(BBOX_POLY))
                if clipped is None or clipped.is_empty:
                    continue
                lms_union_geoms.append(clipped)

                geom_dict = clean_polygon_geom(clipped)
                if not geom_dict:
                    continue

                unit_name, unit_age, unit_desc = resolve_unit_metadata(sym, grte_catalog, cc_edoms)
                color_hex = color_for_detailed(sym, unit_name, unit_age)
                features.append({
                    "type": "Feature",
                    "properties": {
                        "symbol": sym,
                        "unit_name": unit_name,
                        "unit_age": unit_age,
                        "unit_description": unit_desc,
                        "scale": "1:24,000",
                        "source": spec["source"],
                        "color_hex": color_hex,
                    },
                    "geometry": geom_dict,
                })
                quad_count += 1
        print(f"  [{spec['code']}] {quad_count:4d} polygons clipped to study bbox")

    return features, lms_union_geoms


def load_grte_fill(
    grte_zip: Path,
    grte_catalog: dict[str, dict[str, str]],
    cc_edoms: dict[str, str],
    lms_footprint,
) -> list[dict[str, Any]]:
    """Load NPS GRI / USGS I-2031 1:62,500 polygons, clip to study bbox, and subtract
    the 1:24,000 LMS footprint so 1:24k wins cleanly with zero overlap."""
    features: list[dict[str, Any]] = []
    with zipfile.ZipFile(grte_zip) as zf:
        prj_text = zf.read("grteglg.prj").decode("utf-8", "replace").strip()
        src_crs = CRS.from_wkt(prj_text)
        tf = Transformer.from_crs(src_crs, CRS.from_epsg(4326), always_xy=True)
        tf_inv = Transformer.from_crs(CRS.from_epsg(4326), src_crs, always_xy=True)

        xs, ys = tf_inv.transform(
            [BBOX[0], BBOX[2], BBOX[0], BBOX[2]],
            [BBOX[1], BBOX[1], BBOX[3], BBOX[3]],
        )
        sminx, smaxx = min(xs) - 2000.0, max(xs) + 2000.0
        sminy, smaxy = min(ys) - 2000.0, max(ys) + 2000.0

        sf = shapefile.Reader(
            shp=io.BytesIO(zf.read("grteglg.shp")),
            shx=io.BytesIO(zf.read("grteglg.shx")),
            dbf=io.BytesIO(zf.read("grteglg.dbf")),
        )
        for sr in sf.iterShapeRecords():
            b = sr.shape.bbox
            if b[2] < sminx or b[0] > smaxx or b[3] < sminy or b[1] > smaxy:
                continue
            rec = sr.record.as_dict()
            raw_sym = str(rec.get("GLG_SYM") or "").strip()
            sym = normalize_symbol(raw_sym)
            if not sym:
                continue

            g = shape(sr.shape.__geo_interface__)
            if g.is_empty:
                continue
            g_wgs = shapely_vec_transform(
                g, lambda c: np.column_stack(tf.transform(c[:, 0], c[:, 1]))
            )
            if not g_wgs.is_valid:
                g_wgs = make_valid(g_wgs)
            if not g_wgs.intersects(BBOX_POLY):
                continue
            clipped = _extract_polygonal(g_wgs.intersection(BBOX_POLY))
            if clipped is None or clipped.is_empty:
                continue

            # Subtract union of 7 WSGS 1:24k LMS quads cleanly
            if lms_footprint is not None and not lms_footprint.is_empty:
                if clipped.intersects(lms_footprint):
                    diffed = clipped.difference(lms_footprint)
                    clipped = _extract_polygonal(diffed)
                    if clipped is None or clipped.is_empty:
                        continue

            geom_dict = clean_polygon_geom(clipped)
            if not geom_dict:
                continue

            unit_name, unit_age, unit_desc = resolve_unit_metadata(sym, grte_catalog, cc_edoms)
            color_hex = color_for_detailed(sym, unit_name, unit_age)
            features.append({
                "type": "Feature",
                "properties": {
                    "symbol": sym,
                    "unit_name": unit_name,
                    "unit_age": unit_age,
                    "unit_description": unit_desc,
                    "scale": "1:62,500",
                    "source": GRTE_SPEC["source"],
                    "color_hex": color_hex,
                },
                "geometry": geom_dict,
            })

    print(f"  [GRTE 1:62.5k] {len(features):4d} non-overlapping polygons clipped to study bbox")
    return features


def build_detailed_legend(features: list[dict[str, Any]]) -> list[dict[str, Any]]:
    legend_map: dict[str, dict[str, Any]] = {}
    scales_by_sym: dict[str, set[str]] = {}
    for f in features:
        p = f["properties"]
        sym = p["symbol"]
        scales_by_sym.setdefault(sym, set()).add(p["scale"])
        if sym not in legend_map:
            legend_map[sym] = {
                "symbol": sym,
                "unit_name": p["unit_name"],
                "unit_age": p["unit_age"],
                "scale": p["scale"],
                "color_hex": p["color_hex"],
                "count": 0,
            }
        legend_map[sym]["count"] += 1

    for sym, entry in legend_map.items():
        sc = scales_by_sym[sym]
        if len(sc) > 1:
            entry["scale"] = "1:24,000 & 1:62,500"
        else:
            entry["scale"] = next(iter(sc))

    return sorted(legend_map.values(), key=lambda x: (-x["count"], x["symbol"]))


def update_legend_file(detailed_legend: list[dict[str, Any]]) -> None:
    legend_path = DATA_DIR / "geology_legend.json"
    if not legend_path.exists():
        raise FileNotFoundError(f"Expected existing {legend_path}")
    legend = json.loads(legend_path.read_text(encoding="utf-8"))
    legend["coverage_note"] = UPDATED_COVERAGE_NOTE
    legend["detailed"] = detailed_legend
    legend_path.write_text(json.dumps(legend, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Updated {legend_path} (preserved keys: {list(legend.keys())})")


def verify_output(out_path: Path) -> None:
    data = json.loads(out_path.read_text(encoding="utf-8"))
    feats = data["features"]
    geoms = []
    invalid = 0
    outside = 0
    lms_geoms = []
    grte_geoms = []
    for f in feats:
        g = shape(f["geometry"])
        geoms.append((g, f["properties"]))
        if not g.is_valid or g.is_empty or g.geom_type not in ("Polygon", "MultiPolygon"):
            invalid += 1
        minx, miny, maxx, maxy = g.bounds
        if minx < BBOX[0] - 1e-4 or maxx > BBOX[2] + 1e-4 or miny < BBOX[1] - 1e-4 or maxy > BBOX[3] + 1e-4:
            outside += 1
        if f["properties"]["scale"] == "1:24,000":
            lms_geoms.append(g)
        else:
            grte_geoms.append(g)

    # Check overlap between 1:24,000 and 1:62,500 unions
    overlap_area = unary_union(lms_geoms).intersection(unary_union(grte_geoms)).area
    print("\n=== Verification ===")
    print(f"  Total features  : {len(feats)} (1:24,000={len(lms_geoms)}, 1:62,500={len(grte_geoms)})")
    print(f"  Invalid/non-poly: {invalid}")
    print(f"  Outside BBOX    : {outside}")
    print(f"  1:24k vs 1:62.5k overlap area: {overlap_area:.10f} deg^2")

    check_points = [
        ("Wilson", 43.500, -110.875),
        ("Teton Village", 43.585, -110.828),
        ("Fish Creek", 43.525, -110.855),
        ("Jackson", 43.480, -110.762),
        ("Teton Pass NE", 43.495, -110.920),
    ]
    print("  Point-in-polygon checks:")
    for label, lat, lon in check_points:
        pt = Point(lon, lat)
        hits = [p for g, p in geoms if g.contains(pt) or g.touches(pt)]
        if hits:
            h = hits[0]
            print(
                f"    {label:14s} ({lat:.3f}, {lon:.3f}) -> "
                f"{h['symbol']} ({h['unit_name']}) [{h['scale']}] — {h['source']} "
                f"(hits={len(hits)})"
            )
        else:
            print(f"    {label:14s} ({lat:.3f}, {lon:.3f}) -> NO HIT!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build detailed 1:24k + 1:62.5k geology GeoJSON.")
    parser.add_argument("--refresh", action="store_true", help="Re-download cached ZIPs.")
    args = parser.parse_args()

    print("[1/4] Downloading/loading GRTE 1:62,500 unit catalog & LMS-1 XML metadata...")
    grte_zip = download_zip(GRTE_SPEC["url"], GRTE_SPEC["zip_name"], refresh=args.refresh)
    lms1_zip = download_zip(LMS_QUADS[2]["url"], LMS_QUADS[2]["zip_name"], refresh=args.refresh)
    grte_catalog = load_grte_unit_catalog(grte_zip)
    cc_edoms = load_cc_xml_edoms(lms1_zip)
    print(f"  Loaded {len(grte_catalog)} GRTE unit entries and {len(cc_edoms)} LMS-1 XML edoms.")

    print("[2/4] Processing 7 WSGS 1:24,000 Love Map Series quads...")
    lms_features, lms_union_geoms = load_lms_quads(grte_catalog, cc_edoms, refresh=args.refresh)

    # Morphological 5m closing on LMS union eliminates sub-meter digitizing cracks between
    # adjacent 7.5' quads so no 1:62.5k sliver pokes through internal 1:24k seams.
    lms_raw_union = unary_union(lms_union_geoms)
    lms_footprint = lms_raw_union.buffer(0.00005).buffer(-0.00005).intersection(BBOX_POLY)
    if not lms_footprint.is_valid:
        lms_footprint = make_valid(lms_footprint)

    print("[3/4] Processing NPS GRI / USGS I-2031 1:62,500 fill outside 1:24,000 footprint...")
    grte_features = load_grte_fill(grte_zip, grte_catalog, cc_edoms, lms_footprint)

    all_features = lms_features + grte_features
    out_path = DATA_DIR / "geology_detailed.geojson"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    sz, tol, n_out = write_geojson_with_size_budget(all_features, out_path, MAX_FILE_BYTES)
    print(
        f"[4/4] Wrote {out_path} ({n_out} features, {sz / (1024 * 1024):.2f} MB, simplify_tol={tol})"
    )

    detailed_legend = build_detailed_legend(json.loads(out_path.read_text(encoding="utf-8"))["features"])
    update_legend_file(detailed_legend)
    verify_output(out_path)


if __name__ == "__main__":
    main()
