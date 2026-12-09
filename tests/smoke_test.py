#!/usr/bin/env python3
"""Smoke test suite for powjh-water-map data schemas, privacy, and HTTP server."""

from __future__ import annotations

import gzip
import http.client
import json
import math
import sqlite3
import struct
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import server  # noqa: E402

FORBIDDEN_WELL_PII_KEYS = {
    "firstname",
    "lastname",
    "company",
    "facilityname",
    "createdby",
    "first_name",
    "last_name",
    "owner",
    "owner_name",
    "applicant",
}


class DataSchemaAndPrivacyTests(unittest.TestCase):
    def _load_json(self, filename: str):
        path = DATA_DIR / filename
        self.assertTrue(path.is_file(), f"Missing data file: {filename}")
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    def test_expected_files_exist(self) -> None:
        for name in server.EXPECTED_DATA_FILES:
            p = DATA_DIR / name
            self.assertTrue(p.is_file(), f"Expected data file missing: {name}")
            self.assertGreater(p.stat().st_size, 10, f"Data file unexpectedly empty: {name}")

    def test_briefing_schema(self) -> None:
        doc = self._load_json("briefing.json")
        self.assertIsInstance(doc, dict)
        for key in ("organization", "focus_areas", "tcd_studies", "sources"):
            self.assertIn(key, doc, f"briefing.json missing key: {key}")
        org = doc["organization"]
        self.assertIsInstance(org, dict)
        self.assertTrue(org.get("name"))
        self.assertTrue(org.get("summary"))
        self.assertGreaterEqual(len(org.get("pillars", [])), 1)
        self.assertGreaterEqual(len(org.get("event_questions", [])), 1)
        self.assertGreaterEqual(len(doc["focus_areas"]), 1)
        for area in doc["focus_areas"]:
            self.assertIn("id", area)
            self.assertIn("name", area)
            self.assertIn("center", area)
            self.assertEqual(len(area["center"]), 2)
        self.assertGreaterEqual(len(doc["tcd_studies"]), 1)
        self.assertGreaterEqual(len(doc["sources"]), 1)

    def test_docs_synthesis_schema(self) -> None:
        doc = self._load_json("docs_synthesis.json")
        self.assertIsInstance(doc, dict)
        for key in (
            "generated_at",
            "corpus_dir",
            "summary",
            "labels",
            "financials",
            "documents",
            "actions",
            "risks",
        ):
            self.assertIn(key, doc, f"docs_synthesis.json missing key: {key}")

        self.assertEqual(len(doc["documents"]), 36)
        self.assertGreaterEqual(len(doc["actions"]), 80)
        self.assertGreaterEqual(len(doc["risks"]), 68)
        self.assertEqual(len(doc["financials"]), 3)

        summary = doc["summary"]
        self.assertIsInstance(summary, dict)
        for key in (
            "document_count",
            "total_pages",
            "action_count",
            "risk_count",
            "area_risk_matrix",
            "actions_takeaways",
            "risks_takeaways",
        ):
            self.assertIn(key, summary, f"docs_synthesis.json summary missing key: {key}")

        sample_doc = doc["documents"][0]
        for key in ("filename", "title", "date", "pages", "area", "summary"):
            self.assertIn(key, sample_doc)

        sample_action = doc["actions"][0]
        for key in (
            "id",
            "date",
            "title",
            "category",
            "actor",
            "actor_group",
            "area",
            "status",
            "summary",
            "source_doc",
        ):
            self.assertIn(key, sample_action)

        sample_risk = doc["risks"][0]
        for key in (
            "id",
            "title",
            "severity",
            "category",
            "area",
            "summary",
            "evidence",
            "affected_receptors",
            "mitigation_status",
            "source_doc",
        ):
            self.assertIn(key, sample_risk)
        self.assertIsInstance(sample_risk["evidence"], list)

        sample_fin = doc["financials"][0]
        for key in (
            "year",
            "revenue",
            "expenses",
            "program_expenses",
            "management_expenses",
            "fundraising_expenses",
            "net_assets_eoy",
            "employees",
        ):
            self.assertIn(key, sample_fin)

    def test_wq_stations_and_timeseries_schema(self) -> None:
        wq = self._load_json("wq_stations.geojson")
        self.assertEqual(wq.get("type"), "FeatureCollection")
        feats = wq.get("features", [])
        self.assertGreater(len(feats), 50)
        sample = feats[0]
        self.assertEqual(sample.get("type"), "Feature")
        self.assertEqual(sample.get("geometry", {}).get("type"), "Point")
        props = sample.get("properties", {})
        for key in ("id", "name", "org", "metrics"):
            self.assertIn(key, props)

        ts = self._load_json("wq_timeseries.json")
        self.assertIsInstance(ts, dict)
        self.assertIn("parameters", ts)
        self.assertIn("series", ts)
        self.assertGreater(len(ts["series"]), 10)

    def test_impaired_streams_and_usgs_snapshot_schema(self) -> None:
        imp = self._load_json("impaired_streams.geojson")
        self.assertEqual(imp.get("type"), "FeatureCollection")
        self.assertGreater(len(imp.get("features", [])), 0)
        props = imp["features"][0]["properties"]
        self.assertIn("au_id", props)
        self.assertIn("on_303d", props)

        snap = self._load_json("usgs_live_snapshot.json")
        self.assertIsInstance(snap, dict)
        sites = server._extract_snapshot_sites(snap)
        self.assertGreater(len(sites), 5)

    def test_wells_schema_and_zero_pii(self) -> None:
        wells = self._load_json("wells.geojson")
        self.assertEqual(wells.get("type"), "FeatureCollection")
        feats = wells.get("features", [])
        self.assertGreater(len(feats), 1000)

        for idx, feat in enumerate(feats):
            props = feat.get("properties") or {}
            lower_keys = {str(k).lower() for k in props.keys()}
            leaked = lower_keys & FORBIDDEN_WELL_PII_KEYS
            self.assertFalse(
                leaked,
                f"PII key(s) {sorted(leaked)} found in wells.geojson feature #{idx}",
            )

        summary = self._load_json("wells_summary.json")
        self.assertEqual(summary.get("total_wells"), len(feats))
        self.assertIn("by_area", summary)
        self.assertIn("wilson_fall_creek", summary["by_area"])

    def test_springs_and_gw_levels_schema(self) -> None:
        springs = self._load_json("springs.geojson")
        self.assertEqual(springs.get("type"), "FeatureCollection")
        self.assertGreater(len(springs.get("features", [])), 10)

        gw = self._load_json("gw_levels.json")
        self.assertIsInstance(gw, dict)
        self.assertIn("sites", gw)
        self.assertGreater(len(gw["sites"]), 10)
        first_site = next(iter(gw["sites"].values()))
        self.assertIn("coords", first_site)
        self.assertIn("history", first_site)

    def test_geology_layers_and_legend_schema(self) -> None:
        detailed = self._load_json("geology_detailed.geojson")
        self.assertEqual(detailed.get("type"), "FeatureCollection")
        self.assertGreater(len(detailed.get("features", [])), 50)
        detailed_props = detailed["features"][0]["properties"]
        for key in ("symbol", "unit_name", "scale", "source", "color_hex"):
            self.assertIn(key, detailed_props)

        bedrock = self._load_json("geology_bedrock.geojson")
        self.assertEqual(bedrock.get("type"), "FeatureCollection")
        self.assertGreater(len(bedrock.get("features", [])), 10)
        self.assertIn("symbol", bedrock["features"][0]["properties"])
        self.assertIn("color_hex", bedrock["features"][0]["properties"])

        surficial = self._load_json("geology_surficial_100k.geojson")
        self.assertEqual(surficial.get("type"), "FeatureCollection")
        self.assertGreater(len(surficial.get("features", [])), 50)
        self.assertIn("map_unit", surficial["features"][0]["properties"])
        self.assertIn("color_hex", surficial["features"][0]["properties"])

        aquifers = self._load_json("aquifers.geojson")
        self.assertEqual(aquifers.get("type"), "FeatureCollection")
        self.assertGreater(len(aquifers.get("features", [])), 10)
        self.assertIn("hs_unit", aquifers["features"][0]["properties"])

        faults = self._load_json("faults.geojson")
        self.assertEqual(faults.get("type"), "FeatureCollection")
        self.assertGreater(len(faults.get("features", [])), 10)
        self.assertIn("name", faults["features"][0]["properties"])

        landslides = self._load_json("landslides.geojson")
        self.assertEqual(landslides.get("type"), "FeatureCollection")
        self.assertGreater(len(landslides.get("features", [])), 10)
        self.assertIn("type", landslides["features"][0]["properties"])

        legend = self._load_json("geology_legend.json")
        for key in ("coverage_note", "detailed", "bedrock", "surficial", "aquifers", "faults"):
            self.assertIn(key, legend, f"geology_legend.json missing key: {key}")
            self.assertTrue(legend[key], f"geology_legend.json[{key}] is empty")

    def test_analog_vectorized_mbtiles_and_catalog(self) -> None:
        analog = self._load_json("geology_analog_vectorized.geojson")
        self.assertEqual(analog.get("type"), "FeatureCollection")
        feats = analog.get("features", [])
        self.assertGreater(len(feats), 500)
        sample_props = feats[0]["properties"]
        for key in ("symbol", "unit_name", "color_hex", "source_tier", "quad_id", "unit_confidence"):
            self.assertIn(key, sample_props)

        catalog = self._load_json("geology_unit_catalog.json")
        self.assertIsInstance(catalog, dict)
        self.assertGreater(len(catalog), 100)

        mbtiles = DATA_DIR / "geology.mbtiles"
        self.assertTrue(mbtiles.is_file())
        con = sqlite3.connect(f"file:{mbtiles}?mode=ro", uri=True)
        try:
            tile_count = con.execute("SELECT COUNT(*) FROM tiles").fetchone()[0]
            self.assertGreater(tile_count, 1000)
            meta = dict(con.execute("SELECT name, value FROM metadata").fetchall())
            self.assertEqual(meta.get("format"), "pbf")
        finally:
            con.close()

    def test_hydro_3d_and_zero_pii(self) -> None:
        wells3d = self._load_json("wells_3d.json")
        cols = [str(c).lower() for c in wells3d.get("columns", [])]
        self.assertFalse(set(cols) & FORBIDDEN_WELL_PII_KEYS)
        self.assertGreater(len(wells3d.get("rows", [])), 5000)
        self.assertIn("landmarks", wells3d)
        self.assertIn("summary", wells3d)

        terrain = self._load_json("terrain_3d.json")
        self.assertIn("regions", terrain)
        for reg in ("wilson_fall_creek", "fish_creek", "flat_creek", "hoback", "all_valley"):
            self.assertIn(reg, terrain["regions"])

        presets = self._load_json("cross_sections_presets.json")
        self.assertGreaterEqual(len(presets.get("presets", [])), 5)

        meta = self._load_json("hydro_grid_meta.json")
        grid_bin = DATA_DIR / "hydro_grid.bin"
        expected_bytes = int(meta["nx"]) * int(meta["ny"]) * 2 * 3
        self.assertEqual(grid_bin.stat().st_size, expected_bytes)

    def test_flow_field_binary_and_meta(self) -> None:
        meta = self._load_json("flow_field_meta.json")
        self.assertEqual(meta.get("version"), 1)
        self.assertEqual(meta.get("bbox"), [-111.06, 43.25, -110.5, 43.68])
        self.assertEqual(meta.get("nx"), 560)
        self.assertEqual(meta.get("ny"), 430)
        self.assertEqual(meta.get("dx_deg"), 0.001)
        self.assertEqual(meta.get("dy_deg"), 0.001)
        self.assertEqual(meta.get("row_order"), "north_to_south")
        self.assertEqual(meta.get("col_order"), "west_to_east")
        self.assertEqual(meta.get("registration"), "cell_center")
        self.assertEqual(meta.get("total_bytes"), 2408000)

        bin_path = DATA_DIR / "flow_field.bin"
        self.assertTrue(bin_path.is_file())
        raw = bin_path.read_bytes()
        self.assertEqual(len(raw), 2408000)

        layers = meta.get("layers") or {}
        expected_layers = {
            "vx_cm_day": (0, 481600, "int16"),
            "vy_cm_day": (481600, 481600, "int16"),
            "wt_ft_x2": (963200, 481600, "uint16"),
            "vadose_ft_x4": (1444800, 481600, "uint16"),
            "geol_class": (1926400, 240800, "uint8"),
            "stream_capture": (2167200, 240800, "uint8"),
        }
        self.assertEqual(set(layers.keys()), set(expected_layers.keys()))
        for name, (off, length, dtype) in expected_layers.items():
            lyr = layers[name]
            self.assertEqual(lyr.get("offset"), off)
            self.assertEqual(lyr.get("byte_length"), length)
            self.assertEqual(lyr.get("dtype"), dtype)
            self.assertIn("scale", lyr)
            self.assertIn("units", lyr)

        hydro_classes = meta.get("hydro_classes") or {}
        self.assertEqual(set(hydro_classes.keys()), {"1", "2", "3", "4", "5", "6"})
        for cid, hc in hydro_classes.items():
            self.assertEqual(hc.get("id"), int(cid))
            for key in ("label", "k_ft_day", "ne", "v_vad_ft_day", "porosity_note"):
                self.assertIn(key, hc)

        stream_regimes = meta.get("stream_regimes") or {}
        self.assertEqual(set(stream_regimes.keys()), {str(i) for i in range(9)})
        for code_s, reg in stream_regimes.items():
            self.assertEqual(reg.get("code"), int(code_s))
            for key in ("key", "stream_id", "label", "gaining", "d_cap_ft", "base_prob"):
                self.assertIn(key, reg)

        presets = meta.get("contaminant_presets") or []
        self.assertEqual(
            [p.get("id") for p in presets],
            ["nitrate", "ecoli", "phosphorus", "benzene", "pfas"],
        )
        for p in presets:
            for key in (
                "id",
                "label",
                "short_label",
                "color_hex",
                "retardation_by_class",
                "half_life_days",
                "vadose_attenuation_mode",
                "vadose_atten_factor",
                "vadose_lambda_ft",
                "max_plume_thickness_ft",
                "mcl_label",
                "local_evidence",
            ):
                self.assertIn(key, p)
            self.assertEqual(set(p["retardation_by_class"].keys()), {"1", "2", "3", "4", "5", "6"})

        scenarios = meta.get("release_scenarios") or []
        self.assertEqual(
            [s.get("id") for s in scenarios],
            ["wilson_septic", "tvwsd_uic", "hoback_septic", "pub_place", "mogul_benzene", "jac_pfas"],
        )
        west, _, _, north = meta["bbox"]
        nx, ny = meta["nx"], meta["ny"]
        dx_deg, dy_deg = meta["dx_deg"], meta["dy_deg"]
        for sc in scenarios:
            r = int((north - sc["lat"]) / dy_deg)
            c = int((sc["lon"] - west) / dx_deg)
            idx = r * nx + c
            gcls = raw[1926400 + idx]
            wt_raw = struct.unpack_from("<H", raw, 963200 + idx * 2)[0]
            vx_raw = struct.unpack_from("<h", raw, idx * 2)[0]
            vy_raw = struct.unpack_from("<h", raw, 481600 + idx * 2)[0]
            self.assertIn(gcls, (1, 2, 3, 4, 5, 6), f"Scenario {sc['id']} not active")
            self.assertGreater(wt_raw, 0, f"Scenario {sc['id']} missing water table")
            self.assertGreater(abs(vx_raw) + abs(vy_raw), 0, f"Scenario {sc['id']} zero velocity")

        geol_bytes = raw[1926400:2167200]
        self.assertLessEqual(max(geol_bytes), 6)
        active_in_bin = sum(1 for b in geol_bytes if b > 0)

        stream_bytes = raw[2167200:2408000]
        self.assertEqual(len(stream_bytes), 240800)
        self.assertLessEqual(max(stream_bytes), 8)
        stream_nonzero = sum(1 for b in stream_bytes if b > 0)
        self.assertGreater(stream_nonzero, 2000)

        cal = meta.get("calibration_stats") or {}
        self.assertEqual(cal.get("active_cells"), active_in_bin)
        self.assertGreater(active_in_bin, 40000)
        sc_counts = cal.get("stream_cell_counts") or {}
        self.assertEqual(set(sc_counts.keys()), {str(i) for i in range(9)})
        self.assertEqual(sum(sc_counts.values()), 240800)
        self.assertEqual(sum(v for k, v in sc_counts.items() if k != "0"), stream_nonzero)
        self.assertIsNotNone(cal.get("usgs_mae_ft"))
        self.assertIsNotNone(cal.get("usgs_median_ae_ft"))
        self.assertIn("velocity_ft_day", cal)
        self.assertIn("scenario_trajectories", cal)
        self.assertEqual(set(cal["scenario_trajectories"].keys()), {s["id"] for s in scenarios})
        self.assertTrue(cal.get("calibration_notes"))
        self.assertIn("jac_outwash_calibration", cal)
        self.assertTrue(cal.get("model_caveats"))

    def test_risk_simulations_schema(self) -> None:
        doc = self._load_json("risk_simulations.json")
        docs_syn = self._load_json("docs_synthesis.json")
        all_doc_risk_ids = {r["id"] for r in docs_syn["risks"]}
        self.assertEqual(len(all_doc_risk_ids), 68)

        for key in ("version", "generated_at", "validation_summary", "scenarios", "outside_model_risks", "risk_index"):
            self.assertIn(key, doc, f"risk_simulations.json missing key: {key}")

        scenarios = doc["scenarios"]
        self.assertEqual(len(scenarios), 11)
        expected_ids = [
            "wilson_septic",
            "wilson_edmiston_ecoli",
            "tvwsd_uic",
            "apwsd_uic",
            "evans_mhp",
            "hoback_septic",
            "pub_place",
            "jackson_wwtp",
            "northern_south_park",
            "mogul_benzene",
            "jac_pfas",
        ]
        self.assertEqual([s["id"] for s in scenarios], expected_ids)

        sim_risk_ids: set[str] = set()
        for sc in scenarios:
            for key in (
                "id",
                "label",
                "lon",
                "lat",
                "default_contaminant",
                "alternate_contaminants",
                "default_release_level",
                "default_depth_ft",
                "default_days",
                "recommended_transect_id",
                "risk_ids",
                "narrative",
                "expected_behavior",
                "benchmark_metrics",
                "published_validation",
            ):
                self.assertIn(key, sc, f"scenario {sc.get('id')} missing {key}")

            bm = sc["benchmark_metrics"]
            for bkey in (
                "stream_discharge_summary",
                "by_stream_y1",
                "by_stream_y5",
                "underflow_pct_y5",
                "y1_mean_mi",
                "y5_mean_mi",
                "y1_wells",
                "y5_wells",
                "earliest_well_day",
            ):
                self.assertIn(bkey, bm, f"scenario {sc['id']} benchmark_metrics missing {bkey}")

            pv = sc["published_validation"]
            for pkey in ("published_benchmark", "model_output", "agreement", "discrepancy_note", "citation"):
                self.assertIn(pkey, pv, f"scenario {sc['id']} published_validation missing {pkey}")
                self.assertTrue(pv[pkey], f"scenario {sc['id']} published_validation.{pkey} empty")
            self.assertIn(pv["agreement"], ("matches", "partial", "differs"))

            sim_risk_ids.update(sc["risk_ids"])

        outside = doc["outside_model_risks"]
        self.assertEqual(len(outside), 5)
        outside_risk_ids: set[str] = set()
        for grp in outside:
            for key in ("id", "label", "reason", "risk_count", "risk_ids", "risks"):
                self.assertIn(key, grp)
            self.assertEqual(grp["risk_count"], len(grp["risk_ids"]))
            for rid in grp["risk_ids"]:
                self.assertNotIn(rid, outside_risk_ids, f"Duplicate outside risk {rid}")
                outside_risk_ids.add(rid)

        self.assertEqual(len(sim_risk_ids), 37)
        self.assertEqual(len(outside_risk_ids), 31)
        self.assertEqual(sim_risk_ids & outside_risk_ids, set())
        self.assertEqual(sim_risk_ids | outside_risk_ids, all_doc_risk_ids)
        self.assertEqual(set(doc["risk_index"].keys()), all_doc_risk_ids)

        vs = doc["validation_summary"]
        self.assertEqual(vs.get("total_document_risks"), 68)
        self.assertEqual(vs.get("simulated_risk_count"), 37)
        self.assertEqual(vs.get("outside_model_risk_count"), 31)
        self.assertIn("flow_field_calibration", vs)
        self.assertIsNotNone(vs["flow_field_calibration"].get("usgs_mae_ft"))

    def test_deploy_manifest_schema(self) -> None:
        doc = self._load_json("deploy_manifest.json")
        self.assertIsInstance(doc, dict)
        for key in (
            "generated_at",
            "bundle_dir",
            "target_url",
            "spaces_region",
            "totals",
            "categories",
            "files",
            "feature_matrix",
        ):
            self.assertIn(key, doc, f"deploy_manifest.json missing key: {key}")

        self.assertEqual(doc["target_url"], "/water/")
        self.assertEqual(doc["spaces_region"], "sfo3")

        totals = doc["totals"]
        self.assertEqual(totals.get("tile_count"), 3843)
        self.assertGreater(totals.get("tile_bytes", 0), 10_000_000)
        self.assertGreater(totals.get("raw_bytes", 0), 20_000_000)
        self.assertGreater(totals.get("initial_map_load_gzip_bytes", 0), 200_000)
        self.assertLess(totals.get("initial_map_load_gzip_bytes", 0), 1_048_576)

        cat_ids = {c["id"] for c in doc["categories"]}
        for required_cat in (
            "app_shell",
            "vendor_libs",
            "core_data",
            "lazy_geology_data",
            "mvt_tiles",
            "social_media",
        ):
            self.assertIn(required_cat, cat_ids)

        statuses = {f["status"] for f in doc["feature_matrix"]}
        self.assertIn("full", statuses)
        self.assertIn("direct_cors", statuses)
        custom_cs = next(
            (f for f in doc["feature_matrix"] if "Cross-Section" in f.get("feature", "") and "Custom" in f.get("feature", "")),
            None,
        )
        self.assertIsNotNone(custom_cs)
        self.assertEqual(custom_cs["status"], "full")
        self.assertIn("hydro_grid.bin", custom_cs["status_label"])

    def test_pfas_3d_comparison_datasets_schema(self) -> None:
        mf6 = self._load_json("mf6_pfas_3d.json")
        self.assertIsInstance(mf6, dict)
        for key in ("generated_at", "model_info", "calibration_metrics", "well_verification_11", "quarterly_summary"):
            self.assertIn(key, mf6, f"mf6_pfas_3d.json missing key: {key}")
        self.assertEqual(len(mf6["well_verification_11"]), 11)
        self.assertGreaterEqual(len(mf6["quarterly_summary"]), 230)
        self.assertGreater(float(mf6["model_info"]["gwt_runtime_s"]), 100.0)
        self.assertIn("2026_today", mf6["calibration_metrics"]["plume_milestones"])
        self.assertIn("2036_outlook", mf6["calibration_metrics"]["plume_milestones"])

        gpu = self._load_json("gpu_pfas_3d.json")
        self.assertIsInstance(gpu, dict)
        for key in ("generated_at", "model_info", "calibration_metrics", "well_verification_11", "quarterly_summary"):
            self.assertIn(key, gpu, f"gpu_pfas_3d.json missing key: {key}")
        self.assertEqual(len(gpu["well_verification_11"]), 11)
        self.assertGreaterEqual(len(gpu["quarterly_summary"]), 230)
        self.assertGreater(float(gpu["model_info"]["transport_2m_s"]), 1.0)
        self.assertIn("before_after_cv", gpu["calibration_metrics"])
        self.assertIn("residential_corridor_sep2025", gpu["model_info"])

        mf6_ids = {w["well_id"] for w in mf6["well_verification_11"]}
        gpu_ids = {w["well_id"] for w in gpu["well_verification_11"]}
        self.assertEqual(mf6_ids, gpu_ids)

        media_dir = ROOT_DIR / "static" / "media"
        for fname in (
            "jac_pfas_3way_compare.mp4",
            "jac_pfas_3way_compare.gif",
            "jac_pfas_3way_2026_today.png",
            "jac_pfas_3way_2036_outlook.png",
        ):
            mp = media_dir / fname
            self.assertTrue(mp.is_file(), f"Missing 3-way comparison media file: {fname}")
            self.assertGreater(mp.stat().st_size, 10_000, f"Unexpectedly small media file: {fname}")

    def test_gpu_3d_studies_schema_and_media(self) -> None:
        fc = self._load_json("gpu_fish_creek_n.json")
        for key in (
            "generated_at",
            "model_info",
            "ab_summary_2036",
            "fish_creek_loads",
            "wilson_wells",
            "calibration_wells",
            "quarterly_a",
            "quarterly_b",
        ):
            self.assertIn(key, fc, f"gpu_fish_creek_n.json missing key: {key}")
        self.assertEqual(len(fc["calibration_wells"]), 7)
        self.assertIn("today_2026", fc["fish_creek_loads"])
        fc_added = fc["fish_creek_loads"]["today_2026"]["source_pct_added"]
        self.assertAlmostEqual(sum(fc_added.values()), 100.0, delta=0.2)
        self.assertGreater(fc["ab_summary_2036"]["fc_added_reduction_pct"], 30.0)

        sp = self._load_json("gpu_south_park_n.json")
        for key in (
            "generated_at",
            "model_info",
            "pub_place_timeseries_cal",
            "well_verification",
            "quarterly_summary",
        ):
            self.assertIn(key, sp, f"gpu_south_park_n.json missing key: {key}")
        self.assertEqual(len(sp["pub_place_timeseries_cal"]), 6)
        self.assertEqual(sp["model_info"]["dry_l1_stalled_particles"], 0)
        self.assertEqual(sp["model_info"]["stoichiometry_max_err_pct"], 0.0)
        wwtp_wells = [w for w in sp["well_verification"] if w.get("group") == "wwtp_nh3"]
        self.assertEqual(len(wwtp_wells), 6)
        self.assertIn("scenario_b_recovery", sp["model_info"])

        jb = self._load_json("gpu_jackson_benzene.json")
        for key in (
            "generated_at",
            "grid_and_physics",
            "flow_solves",
            "scenarios",
            "sensitivity",
        ):
            self.assertIn(key, jb, f"gpu_jackson_benzene.json missing key: {key}")
        for sk in ("S0_0gpm", "S1_150gpm", "S2_400gpm"):
            self.assertIn(sk, jb["scenarios"])
            self.assertIn(sk, jb["flow_solves"])
            self.assertLess(abs(float(jb["flow_solves"][sk]["mass_balance_pct"])), 1e-6)
        self.assertGreater(jb["scenarios"]["S1_150gpm"]["steady_dewater_budget"]["sump_raw_ppb"], 400.0)
        self.assertGreater(jb["scenarios"]["S2_400gpm"]["steady_dewater_budget"]["sump_raw_ppb"], 250.0)
        self.assertIn("biodegradation_half_life", jb["sensitivity"])
        self.assertIn("t_half_30d", jb["sensitivity"]["biodegradation_half_life"])
        self.assertIn("t_half_90d", jb["sensitivity"]["biodegradation_half_life"])
        self.assertIn("secondary_50_s_millward_100ppb_smear", jb["sensitivity"])
        self.assertIn("cumulative_3site_750gpm_on_mogul_plume", jb["sensitivity"])

        media_dir = ROOT_DIR / "static" / "media"
        for fname in (
            "fish_creek_n.mp4",
            "fish_creek_n.gif",
            "fish_creek_n_2026.png",
            "fish_creek_n_2036_ab.png",
            "south_park_n.mp4",
            "south_park_n.gif",
            "south_park_n_2026.png",
            "south_park_n_2036_ab.png",
            "jackson_benzene.mp4",
            "jackson_benzene.gif",
            "jackson_benzene_dewater_2026.png",
            "jackson_benzene_3way_compare.png",
        ):
            mp = media_dir / fname
            self.assertTrue(mp.is_file(), f"Missing 3D GPU study media file: {fname}")
            self.assertGreater(mp.stat().st_size, 10_000, f"Unexpectedly small media file: {fname}")

    def test_export_static_bundle_script(self) -> None:
        scripts_dir = str(ROOT_DIR / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import export_static_bundle  # noqa: E402

        with tempfile.TemporaryDirectory(prefix="powjh_spaces_test_") as tmp:
            out_dir = Path(tmp) / "dist"
            manifest = export_static_bundle.export_static_bundle(
                root_dir=ROOT_DIR,
                out_dir=out_dir,
                manifest_path=None,
                include_legacy_geology=True,
            )
            self.assertEqual(manifest["totals"]["tile_count"], 3843)
            self.assertTrue((out_dir / "index.html").is_file())
            for js_name in (
                "home.js",
                "posts.js",
                "wiki.js",
                "how_it_works.js",
                "wiki_methodology.js",
                "valley_plumes.js",
                "verified_sources.js",
                "transect_slicer.js",
                "transect_modal.js",
                "pfas.js",
                "models_3d.js",
                "records.js",
                "deploy.js",
            ):
                self.assertTrue((out_dir / js_name).is_file(), f"Missing exported JS: {js_name}")
            self.assertTrue((out_dir / "data" / "public_records_guide.json").is_file())
            self.assertTrue((out_dir / "data" / "deploy_manifest.json").is_file())
            self.assertTrue((out_dir / "data" / "flow_field.bin").is_file())
            self.assertTrue((out_dir / "data" / "hydro_grid.bin").is_file())
            self.assertTrue((out_dir / "data" / "hydro_grid_meta.json").is_file())
            self.assertTrue((out_dir / "data" / "valley_plumes_2026_init.bin").is_file())
            self.assertTrue((out_dir / "data" / "plumes" / "hist_nitrate.bin").is_file())
            self.assertTrue((out_dir / "data" / "verified_sources.geojson").is_file())
            self.assertTrue((out_dir / "data" / "valley_30yr_summary.json").is_file())
            self.assertTrue((out_dir / "data" / "mf6_pfas_3d.json").is_file())
            self.assertTrue((out_dir / "data" / "gpu_pfas_3d.json").is_file())
            self.assertTrue((out_dir / "data" / "gpu_fish_creek_n.json").is_file())
            self.assertTrue((out_dir / "data" / "gpu_south_park_n.json").is_file())
            self.assertTrue((out_dir / "data" / "gpu_jackson_benzene.json").is_file())
            self.assertTrue((out_dir / "media" / "jac_pfas_3way_compare.mp4").is_file())
            self.assertTrue((out_dir / "media" / "fish_creek_n.mp4").is_file())
            self.assertTrue((out_dir / "media" / "south_park_n.mp4").is_file())
            self.assertTrue((out_dir / "media" / "jackson_benzene.mp4").is_file())
            self.assertLess(manifest["totals"]["initial_map_load_gzip_bytes"], 1_048_576)
            self.assertFalse((out_dir / "data" / "geology.mbtiles").exists())
            self.assertFalse((out_dir / "data" / "geology_analog_vectorized.geojson").exists())

            sample_tile = out_dir / "tiles" / "geology" / "12" / "787" / "1498.pbf"
            self.assertTrue(sample_tile.is_file())
            tile_bytes = sample_tile.read_bytes()
            self.assertEqual(tile_bytes[:2], b"\x1f\x8b")
            store = server.GeologyTilesStore(DATA_DIR / "geology.mbtiles")
            try:
                expected_tile = store.get_tile(12, 787, 1498)
            finally:
                store.close()
            self.assertEqual(tile_bytes, expected_tile)

    def test_valley_30yr_plumes_and_sources_schema(self) -> None:
        # 1. Verify Tier 1 VPL1 magic & non-gzip raw bytes
        t1_path = DATA_DIR / "valley_plumes_2026_init.bin"
        self.assertTrue(t1_path.is_file())
        t1_hdr = t1_path.read_bytes()[:4]
        self.assertEqual(t1_hdr, b"VPL1")
        self.assertNotEqual(t1_hdr[:2], b"\x1f\x8b")

        # 2. Verify all 6 Tier 2 VPH2 histories & non-gzip raw bytes
        for name in ("nitrate", "pfas", "ammonia", "benzene", "pesticides", "ecoli"):
            p = DATA_DIR / "plumes" / f"hist_{name}.bin"
            self.assertTrue(p.is_file(), f"Missing Tier 2 binary: {p}")
            hdr = p.read_bytes()[:4]
            self.assertEqual(hdr, b"VPH2", f"Bad magic in {p}: {hdr!r}")
            self.assertNotEqual(hdr[:2], b"\x1f\x8b", f"Unexpected gzip header in {p}")

        # Verify no .bin file under data/ is pre-gzipped
        for bin_path in sorted(DATA_DIR.rglob("*.bin")):
            self.assertNotEqual(
                bin_path.read_bytes()[:2],
                b"\x1f\x8b",
                f"Binary file {bin_path} must be raw uncompressed bytes",
            )

        # 3. Verify verified_sources.geojson schema and zero PII
        vsrc = self._load_json("verified_sources.geojson")
        self.assertEqual(vsrc.get("type"), "FeatureCollection")
        feats = vsrc.get("features") or []
        self.assertGreaterEqual(len(feats), 100)
        forbidden_source_pii = FORBIDDEN_WELL_PII_KEYS | {
            "consultant",
            "cons_ph",
            "con_contac",
            "mail_add",
            "vol_email",
            "vol_ph",
            "volunteer",
        }
        for idx, feat in enumerate(feats):
            props = feat.get("properties") or {}
            lower_keys = {str(k).lower() for k in props.keys()}
            leaked = lower_keys & forbidden_source_pii
            self.assertFalse(
                leaked,
                f"PII key(s) {sorted(leaked)} found in verified_sources.geojson feature #{idx}",
            )

        # 4. Verify valley_30yr_summary.json schema
        summary = self._load_json("valley_30yr_summary.json")
        for key in (
            "generated_at",
            "model_id",
            "grid",
            "tracks",
            "horizons",
            "quantization",
            "binary_manifest",
            "calibration_parity",
            "harvest_qa",
            "annual_history_1996_2026",
            "annual_scenario_a_2027_2036",
            "annual_scenario_b_2027_2036",
        ):
            self.assertIn(key, summary, f"valley_30yr_summary.json missing key: {key}")

        self.assertEqual(len(summary["quantization"]), 6)
        self.assertEqual(len(summary["annual_history_1996_2026"]), 31)
        self.assertEqual(summary["annual_history_1996_2026"][0]["year"], 1996)
        self.assertEqual(summary["annual_history_1996_2026"][-1]["year"], 2026)
        self.assertEqual(len(summary["annual_scenario_a_2027_2036"]), 10)
        self.assertEqual(len(summary["annual_scenario_b_2027_2036"]), 10)
        self.assertTrue(summary["harvest_qa"].get("pii_audit_passed"))

    def test_valley_112yr_timeline_invariants_and_ui_defaults(self) -> None:
        # 1. Decode Tier 1 VPL1 header & TOC (48 chunks = 6 contam x 4 horizons x 2 tracks)
        #    Confirm full-res 360x480 8-bit VPL1 integrity & exact E. coli 2026 wellfield peak
        t1_raw = (DATA_DIR / "valley_plumes_2026_init.bin").read_bytes()
        self.assertEqual(len(t1_raw), 452_230, "Tier 1 VPL1 must remain byte-identical (452,230 B)")
        t1_hdr = struct.unpack_from("<4sHHHHBBBBddddIIIIII8s", t1_raw, 0)
        self.assertEqual(t1_hdr[0], b"VPL1")
        t1_nx, t1_ny, t1_nc, t1_nh, t1_nt = t1_hdr[3], t1_hdr[4], t1_hdr[5], t1_hdr[6], t1_hdr[7]
        self.assertEqual((t1_nx, t1_ny, t1_nc, t1_nh, t1_nt), (360, 480, 6, 4, 2))
        t1_contam_off = t1_hdr[16]
        t1_toc_off = t1_hdr[17]
        t1_total_runs = 0
        for cid in range(6):
            cid_runs = 0
            for h in range(4):
                for tr in range(2):
                    idx = (cid * 4 + h) * 2 + tr
                    _, _, n_runs = struct.unpack_from("<III", t1_raw, t1_toc_off + idx * 12)
                    cid_runs += n_runs
            self.assertGreater(cid_runs, 0, f"Tier 1 VPL1 has zero runs for cid={cid}")
            t1_total_runs += cid_runs
        self.assertGreater(t1_total_runs, 10_000)

        # Verify VPL1 full-res 2026 E. coli Town Wellfield (row=221, col=163, L1 verified) >= 800 CFU
        _, t1_e_cmin, t1_e_cmax, _, _, _ = struct.unpack_from("<12sfffff", t1_raw, t1_contam_off + 5 * 32)
        t1_e_ti = (5 * 4 + 0) * 2 + 0
        t1_e_off, _, t1_e_runs = struct.unpack_from("<III", t1_raw, t1_toc_off + t1_e_ti * 12)
        t1_target_pix = 221 * t1_nx + 163
        t1_wf_q = 0
        pos_t1 = t1_e_off
        for _ in range(t1_e_runs):
            st_p = t1_raw[pos_t1] | (t1_raw[pos_t1 + 1] << 8) | (t1_raw[pos_t1 + 2] << 16)
            rlen_t1 = t1_raw[pos_t1 + 3]
            pos_t1 += 4
            if st_p <= t1_target_pix < st_p + rlen_t1:
                t1_wf_q = t1_raw[pos_t1 + (t1_target_pix - st_p)]
                break
            pos_t1 += rlen_t1
        t1_wf_cfu = (
            0.0
            if t1_wf_q == 0
            else 10.0 ** (math.log10(t1_e_cmin) + (t1_wf_q - 1.0) / 254.0 * (math.log10(t1_e_cmax) - math.log10(t1_e_cmin)))
        )
        self.assertGreaterEqual(t1_wf_cfu, 800.0, f"VPL1 2026 Town Wellfield E. coli too low: {t1_wf_cfu:.1f}")

        # 2. Verify all 6 VPH2 headers (79 steps std / 81 benzene, t_fork_idx=59, 180x240, 4-bit anchored),
        #    strict historical zeros, 2025 vs 2026 E. coli causality, size targets (< 4.5 MB raw, < 2.0 MB gz),
        #    and tablet RAM budget
        expected_hist_years = sorted(
            set(range(1915, 1976, 5))
            | set(range(1976, 1995, 2))
            | {1918, 1919, 1945, 1946, 1978, 1979, 1995}
            | set(range(1996, 2027))
        )
        self.assertEqual(len(expected_hist_years), 59)

        def _popcount4(m: int) -> int:
            return ((m >> 0) & 1) + ((m >> 1) & 1) + ((m >> 2) & 1) + ((m >> 3) & 1)

        def _hrank(h: int, h_mask: int) -> int:
            return _popcount4(h_mask & ((1 << h) - 1))

        contam_names = ("nitrate", "pfas", "ammonia", "benzene", "pesticides", "ecoli")
        total_vph2_raw = 0
        total_vph2_gz = 0
        for cid, name in enumerate(contam_names):
            raw = (DATA_DIR / "plumes" / f"hist_{name}.bin").read_bytes()
            total_vph2_raw += len(raw)
            total_vph2_gz += len(gzip.compress(raw, compresslevel=6))

            hdr = struct.unpack_from("<4sHHHHHHHHHBB2sffffIII16s10s", raw, 0)
            (
                magic,
                ver,
                h_cid,
                n_h,
                n_tr,
                q_bits,
                n_steps,
                t_fork,
                nx,
                ny,
                q_adv_bin,
                q_mcl_bin,
                _,
                c_min,
                c_max,
                c_adv,
                c_mcl,
                steps_meta_off,
                toc_off,
                payload_off,
                u4_to_u8_bytes,
                _,
            ) = hdr

            expected_steps = 81 if name == "benzene" else 79
            self.assertEqual(magic, b"VPH2")
            self.assertEqual(ver, 2)
            self.assertEqual(h_cid, cid)
            self.assertEqual((n_h, n_tr, q_bits, nx, ny), (4, 2, 4, 180, 240))
            self.assertEqual((q_adv_bin, q_mcl_bin), (6, 11))
            self.assertEqual(n_steps, expected_steps, f"{name}: expected {expected_steps} steps, got {n_steps}")
            self.assertEqual(t_fork, 59, f"{name}: expected t_fork_idx=59, got {t_fork}")
            self.assertGreater(payload_off, toc_off)

            # Verify anchored 4-bit -> 8-bit LUT preserves exact advisory & MCL contours
            lmin_c = math.log10(c_min)
            lspan_c = math.log10(c_max) - lmin_c
            q_adv_u8 = int(round(1.0 + 254.0 * (math.log10(c_adv) - lmin_c) / lspan_c))
            q_mcl_u8 = int(round(1.0 + 254.0 * (math.log10(c_mcl) - lmin_c) / lspan_c))
            u4_to_u8 = list(u4_to_u8_bytes)
            self.assertEqual(u4_to_u8[0], 0)
            self.assertLess(u4_to_u8[5], q_adv_u8)
            self.assertGreaterEqual(u4_to_u8[6], q_adv_u8)
            self.assertLess(u4_to_u8[10], q_mcl_u8)
            self.assertGreaterEqual(u4_to_u8[11], q_mcl_u8)

            # Verify steps_meta years, scenario tags, h_mask, and toc_base_idx
            step_rows: list[tuple[int, int, int, int]] = []
            running_toc = 0
            for s in range(n_steps):
                yr_f, qtr, tag, h_mask, _, t_base = struct.unpack_from("<fBBBBI", raw, steps_meta_off + s * 12)
                yr_i = int(round(yr_f))
                self.assertEqual(qtr, 4)
                self.assertEqual(t_base, running_toc)
                if s < 59:
                    self.assertEqual(yr_i, expected_hist_years[s])
                    self.assertEqual(tag, 0)
                    expected_mask = 0b1001 if yr_i < 1996 else 0b1111
                    self.assertEqual(h_mask, expected_mask)
                elif s < 69:
                    self.assertEqual(yr_i, 2027 + (s - 59))
                    self.assertEqual(tag, 1)
                    self.assertEqual(h_mask, 0b1111)
                elif s < 79:
                    self.assertEqual(yr_i, 2027 + (s - 69))
                    self.assertEqual(tag, 2)
                    self.assertEqual(h_mask, 0b1111)
                elif s == 79:
                    self.assertEqual(yr_i, 2026)
                    self.assertEqual(tag, 3)
                    self.assertEqual(h_mask, 0b1111)
                else:
                    self.assertEqual(yr_i, 2026)
                    self.assertEqual(tag, 4)
                    self.assertEqual(h_mask, 0b1111)
                step_rows.append((yr_i, tag, h_mask, t_base))
                running_toc += _popcount4(h_mask) * n_tr

            # Strict historical zero guards: PFAS 1915-1978, Pesticides 1915-1945, E. coli Ver 1915-1918
            if name == "pfas":
                for yr_i, tag, h_mask, t_base in step_rows:
                    if tag == 0 and yr_i <= 1978:
                        for p_i in range(_popcount4(h_mask) * n_tr):
                            _, length, n_runs = struct.unpack_from("<III", raw, toc_off + (t_base + p_i) * 12)
                            self.assertEqual((length, n_runs), (0, 0), f"PFAS yr {yr_i} must be strictly 0")
            if name == "pesticides":
                for yr_i, tag, h_mask, t_base in step_rows:
                    if tag == 0 and yr_i <= 1945:
                        for p_i in range(_popcount4(h_mask) * n_tr):
                            _, length, n_runs = struct.unpack_from("<III", raw, toc_off + (t_base + p_i) * 12)
                            self.assertEqual((length, n_runs), (0, 0), f"Pesticides yr {yr_i} must be strictly 0")
            if name == "ecoli":
                for yr_i, tag, h_mask, t_base in step_rows:
                    if tag == 0 and yr_i <= 1918:
                        for h_bit in range(4):
                            if h_mask & (1 << h_bit):
                                t_i = t_base + _hrank(h_bit, h_mask) * n_tr + 0
                                _, length, n_runs = struct.unpack_from("<III", raw, toc_off + t_i * 12)
                                self.assertEqual((length, n_runs), (0, 0), f"E. coli verified yr {yr_i} must be strictly 0")

                # Decode Town Wellfield coarse cell (221//2=110, 163//2=81) L1 verified E. coli in 2025 vs 2026
                target_pix_c = (221 // 2) * nx + (163 // 2)

                def _decode_ecoli_vph2_pix(want_yr: int) -> float:
                    row = next(r for r in step_rows if r[0] == want_yr and r[1] == 0)
                    _, _, h_mask_e, t_base_e = row
                    t_i = t_base_e + _hrank(0, h_mask_e) * n_tr + 0
                    off_e, _, n_runs_e = struct.unpack_from("<III", raw, toc_off + t_i * 12)
                    pos_e = off_e
                    for _ in range(n_runs_e):
                        st_p, rlen_e = struct.unpack_from("<HB", raw, pos_e)
                        pos_e += 3
                        n_bytes_e = (rlen_e + 1) >> 1
                        if st_p <= target_pix_c < st_p + rlen_e:
                            j = target_pix_c - st_p
                            packed_b = raw[pos_e + (j >> 1)]
                            nib = (packed_b & 0x0F) if (j & 1) == 0 else ((packed_b >> 4) & 0x0F)
                            q_val = u4_to_u8[nib]
                            return 0.0 if q_val == 0 else 10.0 ** (lmin_c + (q_val - 1.0) / 254.0 * lspan_c)
                        pos_e += n_bytes_e
                    return 0.0

                wf_2025 = _decode_ecoli_vph2_pix(2025)
                wf_2026 = _decode_ecoli_vph2_pix(2026)
                self.assertEqual(wf_2025, 0.0, f"2025 Town Wellfield E. coli backward leak: {wf_2025:.3f}")
                self.assertGreaterEqual(wf_2026, 800.0, f"2026 Town Wellfield E. coli advisory too low: {wf_2026:.1f}")

        # Compact VPH2 size & tablet RAM budget assertions (< 4.5 MB raw, < 2.0 MB gzip, < 12 MB tablet RAM)
        self.assertLess(total_vph2_raw, 4_500_000, f"Total VPH2 raw {total_vph2_raw:,} >= 4.5 MB")
        self.assertLess(total_vph2_gz, 2_000_000, f"Total VPH2 gzip {total_vph2_gz:,} >= 2.0 MB")
        self.assertLess(total_vph2_raw + 4_000_000, 12_000_000)

        # 3. Verify 112-year summary JSON fields & backward compatibility
        summary = self._load_json("valley_30yr_summary.json")
        self.assertEqual(summary.get("tier2_format"), "VPH2")
        self.assertEqual(summary.get("tier2_n_steps_std"), 79)
        self.assertEqual(summary.get("tier2_n_steps_bz"), 81)
        self.assertEqual(summary.get("tier2_t_fork_idx"), 59)
        self.assertEqual(summary.get("timeline_start_year"), 1915)
        self.assertEqual(summary.get("timeline_end_year"), 2026)
        self.assertEqual(summary.get("projection_end_year"), 2036)
        self.assertEqual(summary.get("t_fork_idx"), 112)
        self.assertEqual(summary.get("t_2026_idx"), 111)
        self.assertEqual(summary.get("n_steps_std"), 132)
        self.assertEqual(summary.get("n_steps_bz"), 134)

        hist112 = summary.get("annual_history_1915_2026") or []
        hist31 = summary.get("annual_history_1996_2026") or []
        self.assertEqual(len(hist112), 112)
        self.assertEqual(hist112[0]["year"], 1915)
        self.assertEqual(hist112[-1]["year"], 2026)
        self.assertEqual(len(hist31), 31)
        self.assertEqual(hist31, hist112[81:])

        inv = summary.get("historical_invariants") or {}
        self.assertEqual(inv.get("pfas_1915_1978_max"), 0.0)
        self.assertEqual(inv.get("pesticides_1915_1945_max"), 0.0)
        self.assertEqual(inv.get("ecoli_ver_1915_1918_max"), 0.0)
        self.assertLess(float(inv.get("ecoli_wellfield_2025_cfu", 999.0)), 1.0)
        self.assertGreaterEqual(float(inv.get("ecoli_wellfield_2026_cfu", 0.0)), 800.0)
        self.assertEqual(inv.get("dry_stalled_max"), 0)
        self.assertTrue(inv.get("zero_dilution_parity_all"))
        self.assertGreaterEqual(len(summary.get("era_milestones") or []), 10)
        self.assertIn("mass_balance", summary.get("hydrology_1915_1978") or {})

        # 3b. Scientific regression guards (P1-1, P1-2, P2-2): no cap-switch cliffs or single-cell zone-5 pins
        by_yr = {r["year"]: r["contaminants"] for r in hist112}
        scen_a_2036 = summary["annual_scenario_a_2027_2036"][-1]["contaminants"]
        scen_b_2036 = summary["annual_scenario_b_2027_2036"][-1]["contaminants"]

        # Pre-1919 Verified E. coli strictly 0.0; 2009 Wilson pre-cutoff stays above 2010 post-cutoff
        for yr_e in (1915, 1916, 1917, 1918):
            self.assertEqual(by_yr[yr_e]["ecoli"]["ver_peak_l1"], 0.0)
        self.assertGreater(by_yr[2009]["ecoli"]["ver_peak_l1"], by_yr[2010]["ecoli"]["ver_peak_l1"] * 1.4)

        # No 1989->1990 nitrate conc_cap_early cliff; no 35.0 mg/L zone-5 flatline in 1995/2000 or 2036B
        self.assertLess(by_yr[1989]["nitrate"]["hol_peak_l1"], 10.0)
        self.assertGreaterEqual(by_yr[1990]["nitrate"]["hol_peak_l1"], by_yr[1989]["nitrate"]["hol_peak_l1"])
        self.assertLess(by_yr[1995]["nitrate"]["ver_peak_l1"], 20.0)
        self.assertLess(by_yr[2000]["nitrate"]["ver_peak_l1"], 20.0)
        self.assertAlmostEqual(by_yr[2026]["nitrate"]["ver_peak_l1"], 52.625, delta=0.05)
        self.assertLess(scen_b_2036["nitrate"]["ver_peak_l1"], 25.0)
        self.assertLess(scen_b_2036["nitrate"]["ver_peak_l1"], scen_a_2036["nitrate"]["ver_peak_l1"] * 0.4)

        # Walton Ranch pesticides VRP (start 2007): localized plume (~4-10 ppb), not pinned at 25.0 cap
        self.assertLess(by_yr[2007]["pesticides"]["ver_peak_l1"], 15.0)
        self.assertGreaterEqual(by_yr[2026]["pesticides"]["ver_peak_l1"], 3.5)
        self.assertLessEqual(by_yr[2026]["pesticides"]["ver_peak_l1"], 12.0)

        # Smooth 1979-1995 PFAS screening proxy ramp (no 1990 step cliff; 1978 strictly 0)
        self.assertEqual(by_yr[1978]["pfas"]["hol_peak_l1"], 0.0)
        self.assertGreater(by_yr[1989]["pfas"]["hol_area_gt_adv_km2"], by_yr[1989]["pfas"]["ver_area_gt_adv_km2"])

        # 4. Verify initial map load gzip budget (< 1.0 MiB)
        manifest = self._load_json("deploy_manifest.json")
        self.assertLess(manifest["totals"]["initial_map_load_gzip_bytes"], 1_048_576)

        # 5. Verify UI defaults: Geology: Off, Light basemap default, Close ✕ button in transect modal
        index_html = (ROOT_DIR / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="btn-toggle-geology"', index_html)
        self.assertIn("Geology: Off", index_html)
        self.assertIn('class="basemap-btn is-active" data-basemap="light" aria-pressed="true"', index_html)
        self.assertIn('min="1915"', index_html)

        map_js = (ROOT_DIR / "static" / "map.js").read_text(encoding="utf-8")
        self.assertIn('setBasemap("light")', map_js)

        transect_js = (ROOT_DIR / "static" / "transect_modal.js").read_text(encoding="utf-8")
        self.assertIn("Close ✕", transect_js)
        self.assertIn('id="tm-btn-close"', transect_js)


class ServerHttpSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.servers = server.create_servers(["127.0.0.1"], 0, base_dir=ROOT_DIR)
        cls.srv = cls.servers[0]
        cls.host, cls.port = cls.srv.server_address[:2]
        cls.base_url = f"http://{cls.host}:{cls.port}"
        cls.thread = threading.Thread(
            target=cls.srv.serve_forever,
            kwargs={"poll_interval": 0.1},
            daemon=True,
        )
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.srv.shutdown()
        cls.srv.server_close()
        cls.thread.join(timeout=2.0)

    def _get(self, path: str, *, accept_gzip: bool = False) -> tuple[int, dict[str, str], bytes]:
        headers = {"Accept-Encoding": "gzip"} if accept_gzip else {}
        req = urllib.request.Request(f"{self.base_url}{path}", headers=headers)
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            if resp_headers.get("content-encoding") == "gzip":
                raw = gzip.decompress(raw)
            return resp.status, resp_headers, raw

    def test_bind_guard_rejects_wildcard(self) -> None:
        with self.assertRaises(ValueError):
            server.parse_bind_list("0.0.0.0")
        with self.assertRaises(ValueError):
            server.parse_bind_list("::")

    def test_root_index_html(self) -> None:
        status, headers, body = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers.get("content-type", ""))
        text = body.decode("utf-8")
        self.assertIn("Teton County Water Explorer", text)
        self.assertIn("./app.js", text)
        for needle in (
            "tab-home",
            "tab-explore",
            "tab-posts",
            "tab-wiki",
            "view-home",
            "view-explore",
            "view-posts",
            "view-wiki",
        ):
            self.assertIn(needle, text)

    def test_api_health(self) -> None:
        status, _, body = self._get("/api/health")
        self.assertEqual(status, 200)
        payload = json.loads(body.decode("utf-8"))
        self.assertEqual(payload.get("status"), "ok")
        self.assertEqual(payload.get("missing_expected_files"), [])
        self.assertGreaterEqual(payload.get("available_count", 0), len(server.EXPECTED_DATA_FILES))

    def test_api_usgs_live(self) -> None:
        status, _, body = self._get("/api/usgs-live")
        self.assertEqual(status, 200)
        payload = json.loads(body.decode("utf-8"))
        self.assertIn(payload.get("source"), ("live", "snapshot"))
        self.assertIsInstance(payload.get("sites"), list)
        self.assertGreater(payload.get("site_count", 0), 0)

    def test_data_endpoints(self) -> None:
        endpoints = (
            ("/data/briefing.json", dict),
            ("/data/docs_synthesis.json", dict),
            ("/data/wq_stations.geojson", dict),
            ("/data/wells.geojson", dict),
            ("/data/geology_detailed.geojson", dict),
            ("/data/geology_bedrock.geojson", dict),
            ("/data/geology_unit_catalog.json", dict),
            ("/data/wells_3d.json", dict),
            ("/data/terrain_3d.json", dict),
            ("/data/cross_sections_presets.json", dict),
            ("/data/flow_field_meta.json", dict),
            ("/data/risk_simulations.json", dict),
            ("/data/deploy_manifest.json", dict),
            ("/data/mf6_pfas_3d.json", dict),
            ("/data/gpu_pfas_3d.json", dict),
            ("/data/gpu_fish_creek_n.json", dict),
            ("/data/gpu_south_park_n.json", dict),
            ("/data/gpu_jackson_benzene.json", dict),
            ("/data/verified_sources.geojson", dict),
            ("/data/valley_30yr_summary.json", dict),
        )
        for path, expected_type in endpoints:
            status, headers, body = self._get(path, accept_gzip=True)
            self.assertEqual(status, 200, f"Unexpected status for {path}")
            self.assertEqual(headers.get("content-encoding"), "gzip", f"Expected gzip on {path}")
            parsed = json.loads(body.decode("utf-8"))
            self.assertIsInstance(parsed, expected_type)

        # Verify nested /data/plumes/*.bin and Tier 1 binary serve cleanly
        for bin_path, expected_magic in (
            ("/data/valley_plumes_2026_init.bin", b"VPL1"),
            ("/data/plumes/hist_nitrate.bin", b"VPH2"),
            ("/data/plumes/hist_pfas.bin", b"VPH2"),
        ):
            st_b, hdrs_b, body_b = self._get(bin_path, accept_gzip=True)
            self.assertEqual(st_b, 200, f"Unexpected status for {bin_path}")
            self.assertEqual(body_b[:4], expected_magic)

    def test_flow_field_binary_endpoint(self) -> None:
        req_gz = urllib.request.Request(
            f"{self.base_url}/data/flow_field.bin",
            headers={"Accept-Encoding": "gzip"},
        )
        with urllib.request.urlopen(req_gz, timeout=15) as resp:
            wire_bytes = resp.read()
            headers = {k.lower(): v for k, v in resp.headers.items()}
            self.assertEqual(resp.status, 200)
            self.assertEqual(headers.get("content-encoding"), "gzip")
            self.assertEqual(headers.get("content-type"), "application/octet-stream")
            self.assertLess(len(wire_bytes), 700_000)
            body = gzip.decompress(wire_bytes)
            self.assertEqual(len(body), 2408000)

        status_raw, headers_raw, body_raw = self._get("/data/flow_field.bin", accept_gzip=False)
        self.assertEqual(status_raw, 200)
        self.assertNotEqual(headers_raw.get("content-encoding"), "gzip")
        self.assertEqual(len(body_raw), 2408000)
        self.assertEqual(body_raw, body)

    def test_geology_vector_tiles_endpoint(self) -> None:
        status, headers, body = self._get("/tiles/geology/12/787/1498.pbf", accept_gzip=True)
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("content-type"), "application/vnd.mapbox-vector-tile")
        self.assertEqual(headers.get("content-encoding"), "gzip")
        self.assertGreater(len(body), 500)

        status_raw, headers_raw, body_raw = self._get("/tiles/geology/12/787/1498.pbf", accept_gzip=False)
        self.assertEqual(status_raw, 200)
        self.assertEqual(body_raw, body)
        self.assertNotEqual(headers_raw.get("content-encoding"), "gzip")

        status_empty, _, body_empty = self._get("/tiles/geology/12/0/0.pbf", accept_gzip=True)
        self.assertEqual(status_empty, 204)
        self.assertEqual(body_empty, b"")

    def test_http_range_partial_content(self) -> None:
        raw_bin = (DATA_DIR / "flow_field.bin").read_bytes()
        conn = http.client.HTTPConnection(self.host, self.port, timeout=15)
        try:
            conn.request("GET", "/data/flow_field.bin", headers={"Range": "bytes=0-15"})
            resp = conn.getresponse()
            body = resp.read()
            headers = {k.lower(): v for k, v in resp.getheaders()}
            self.assertEqual(resp.status, 206)
            self.assertEqual(headers.get("accept-ranges"), "bytes")
            self.assertEqual(headers.get("content-range"), f"bytes 0-15/{len(raw_bin)}")
            self.assertEqual(headers.get("content-length"), "16")
            self.assertEqual(body, raw_bin[:16])

            # Also verify Range works even when Accept-Encoding: gzip is sent (browser <video> behavior)
            conn.request(
                "GET",
                "/data/flow_field.bin",
                headers={"Range": "bytes=16-31", "Accept-Encoding": "gzip"},
            )
            resp2 = conn.getresponse()
            body2 = resp2.read()
            headers2 = {k.lower(): v for k, v in resp2.getheaders()}
            self.assertEqual(resp2.status, 206)
            self.assertEqual(headers2.get("content-range"), f"bytes 16-31/{len(raw_bin)}")
            self.assertEqual(body2, raw_bin[16:32])

            # Unsatisfiable range -> 416
            conn.request("GET", "/data/flow_field.bin", headers={"Range": "bytes=99999999-100000010"})
            resp3 = conn.getresponse()
            resp3.read()
            headers3 = {k.lower(): v for k, v in resp3.getheaders()}
            self.assertEqual(resp3.status, 416)
            self.assertEqual(headers3.get("content-range"), f"bytes */{len(raw_bin)}")
        finally:
            conn.close()

    def test_pfas_and_deploy_routes_assets(self) -> None:
        status, _, html = self._get("/")
        self.assertEqual(status, 200)
        text = html.decode("utf-8")
        for needle in (
            "tab-home",
            "tab-explore",
            "tab-posts",
            "tab-wiki",
            "view-home",
            "view-explore",
            "view-posts",
            "view-wiki",
        ):
            self.assertIn(needle, text)

        for js_path in (
            "/home.js",
            "/posts.js",
            "/wiki.js",
            "/how_it_works.js",
            "/wiki_methodology.js",
            "/valley_plumes.js",
            "/verified_sources.js",
            "/transect_slicer.js",
            "/transect_modal.js",
            "/pfas.js",
            "/records.js",
            "/deploy.js",
        ):
            st, hdrs, body = self._get(js_path, accept_gzip=True)
            self.assertEqual(st, 200, f"Expected 200 for {js_path}")
            self.assertIn("javascript", hdrs.get("content-type", ""))
            self.assertGreater(len(body), 1000)

        # Verify 3-way PFAS comparison MP4 loads cleanly with HTTP Range support
        conn = http.client.HTTPConnection(self.host, self.port, timeout=15)
        try:
            conn.request("GET", "/media/jac_pfas_3way_compare.mp4", headers={"Range": "bytes=0-63"})
            resp = conn.getresponse()
            chunk = resp.read()
            hdrs = {k.lower(): v for k, v in resp.getheaders()}
            self.assertEqual(resp.status, 206)
            self.assertEqual(hdrs.get("content-type"), "video/mp4")
            self.assertEqual(hdrs.get("accept-ranges"), "bytes")
            self.assertEqual(len(chunk), 64)
            self.assertIn(b"ftyp", chunk[:32])
        finally:
            conn.close()

        for media_path, expected_ct in (
            ("/media/jac_pfas_3way_2026_today.png", "image/png"),
            ("/media/jac_pfas_3way_2036_outlook.png", "image/png"),
        ):
            st_m, hdrs_m, body_m = self._get(media_path, accept_gzip=False)
            self.assertEqual(st_m, 200)
            self.assertEqual(hdrs_m.get("content-type"), expected_ct)
            self.assertGreater(len(body_m), 100_000)

    def test_gpu_3d_studies_assets_and_mp4_range(self) -> None:
        st, hdrs, body = self._get("/models_3d.js", accept_gzip=True)
        self.assertEqual(st, 200)
        self.assertIn("javascript", hdrs.get("content-type", ""))
        self.assertGreater(len(body), 1000)

        conn = http.client.HTTPConnection(self.host, self.port, timeout=15)
        try:
            for mp4_path in (
                "/media/fish_creek_n.mp4",
                "/media/south_park_n.mp4",
                "/media/jackson_benzene.mp4",
            ):
                conn.request("GET", mp4_path, headers={"Range": "bytes=0-63"})
                resp = conn.getresponse()
                chunk = resp.read()
                rhdrs = {k.lower(): v for k, v in resp.getheaders()}
                self.assertEqual(resp.status, 206, f"Expected 206 Range response for {mp4_path}")
                self.assertEqual(rhdrs.get("content-type"), "video/mp4")
                self.assertEqual(rhdrs.get("accept-ranges"), "bytes")
                self.assertEqual(len(chunk), 64)
                self.assertIn(b"ftyp", chunk[:32])

                conn.request("HEAD", mp4_path)
                hresp = conn.getresponse()
                hresp.read()
                hhdrs = {k.lower(): v for k, v in hresp.getheaders()}
                self.assertEqual(hresp.status, 200)
                self.assertGreater(int(hhdrs.get("content-length", "0")), 1_000_000)
        finally:
            conn.close()

        for poster_path in (
            "/media/fish_creek_n_2026.png",
            "/media/fish_creek_n_2036_ab.png",
            "/media/south_park_n_2026.png",
            "/media/south_park_n_2036_ab.png",
            "/media/jackson_benzene_dewater_2026.png",
            "/media/jackson_benzene_3way_compare.png",
        ):
            st_p, hdrs_p, body_p = self._get(poster_path, accept_gzip=False)
            self.assertEqual(st_p, 200)
            self.assertEqual(hdrs_p.get("content-type"), "image/png")
            self.assertGreater(len(body_p), 100_000)

    def test_ecoli_route_and_assets(self) -> None:
        status, _, html = self._get("/")
        self.assertEqual(status, 200)
        text = html.decode("utf-8")
        for needle in ("tab-posts", "view-posts", "posts-root"):
            self.assertIn(needle, text)

        for js_path in ("/ecoli_model.js", "/ecoli.js"):
            st, hdrs, body = self._get(js_path, accept_gzip=True)
            self.assertEqual(st, 200)
            self.assertIn("javascript", hdrs.get("content-type", ""))
            self.assertGreater(len(body), 1000)

        st_json, hdrs_json, body_json = self._get("/data/ecoli_jackson_story.json", accept_gzip=True)
        self.assertEqual(st_json, 200)
        self.assertEqual(hdrs_json.get("content-encoding"), "gzip")
        story = json.loads(body_json.decode("utf-8"))
        self.assertEqual(story.get("pwsid"), "WY5600213")
        self.assertEqual(story.get("advisory_duration_hours"), 44)
        self.assertEqual(story.get("confirmed_illnesses"), 0)
        self.assertGreaterEqual(len(story.get("wellfield_permits", [])), 5)
        self.assertGreaterEqual(len(story.get("timeline", [])), 5)

    def test_api_cross_section_endpoint(self) -> None:
        path = "/api/cross-section?lon1=-110.935&lat1=43.497&lon2=-110.810&lat2=43.501&corridor_m=500&samples=120"
        status, _, body = self._get(path, accept_gzip=True)
        self.assertEqual(status, 200)
        payload = json.loads(body.decode("utf-8"))
        profile = payload.get("profile") or {}
        self.assertEqual(len(profile.get("dist_mi", [])), 120)
        self.assertEqual(len(profile.get("ground_ft", [])), 120)
        self.assertEqual(len(profile.get("wt_ft", [])), 120)
        self.assertGreater(len(payload.get("geol_segments", [])), 3)
        self.assertGreater(len(payload.get("wells", [])), 20)

    def test_base_path_subpath_deployment(self) -> None:
        servers = server.create_servers(
            ["127.0.0.1"], 0, base_dir=ROOT_DIR, base_path="/water"
        )
        srv = servers[0]
        host, port = srv.server_address[:2]
        thread = threading.Thread(
            target=srv.serve_forever,
            kwargs={"poll_interval": 0.1},
            daemon=True,
        )
        thread.start()

        def raw_get(path: str, *, accept_gzip: bool = False):
            conn = http.client.HTTPConnection(host, port, timeout=15)
            try:
                headers = {"Accept-Encoding": "gzip"} if accept_gzip else {}
                conn.request("GET", path, headers=headers)
                resp = conn.getresponse()
                body = resp.read()
                resp_headers = {k.lower(): v for k, v in resp.getheaders()}
                return resp.status, resp_headers, body
            finally:
                conn.close()

        try:
            status, headers, _ = raw_get("/water")
            self.assertEqual(status, 308)
            self.assertEqual(headers.get("location"), "/water/")

            status, headers, body = raw_get("/water/")
            self.assertEqual(status, 200)
            self.assertIn("text/html", headers.get("content-type", ""))
            self.assertIn("./app.js", body.decode("utf-8"))

            status, _, body = raw_get("/water/api/health")
            self.assertEqual(status, 200)
            health = json.loads(body.decode("utf-8"))
            self.assertEqual(health.get("status"), "ok")

            status, headers, body = raw_get(
                "/water/data/risk_simulations.json", accept_gzip=True
            )
            self.assertEqual(status, 200)
            self.assertEqual(headers.get("content-encoding"), "gzip")
            parsed = json.loads(gzip.decompress(body).decode("utf-8"))
            self.assertIsInstance(parsed, dict)
            self.assertEqual(len(parsed.get("scenarios", [])), 11)

            status, headers, body = raw_get(
                "/water/tiles/geology/12/787/1498.pbf", accept_gzip=True
            )
            self.assertEqual(status, 200)
            self.assertEqual(headers.get("content-encoding"), "gzip")
            self.assertGreater(len(gzip.decompress(body)), 500)

            status, _, _ = raw_get("/")
            self.assertEqual(status, 404)
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
