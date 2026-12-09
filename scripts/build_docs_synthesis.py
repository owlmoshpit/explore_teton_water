#!/usr/bin/env python3
"""Merge batch_1..5 POWJH document analysis JSONs into data/docs_synthesis.json."""

from __future__ import annotations

import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

BATCH_DIR = Path("/hd2/cache/powjh-water-map/handoff_analysis")
OUT_PATH = Path("/srv/work/powjh-water-map/data/docs_synthesis.json")

AREA_LABELS = {
    "wilson_fall_creek": "Wilson & Fall Creek",
    "fish_creek": "Fish Creek",
    "flat_creek": "Flat Creek",
    "hoback": "Hoback Junction",
    "jackson": "Town of Jackson",
    "teton_county": "Teton County (Countywide)",
    "grand_targhee": "Grand Targhee / Alta",
    "statewide": "Wyoming Statewide / BTNF",
}

ACTION_CATEGORY_LABELS = {
    "regulatory_comment": "Regulatory Comments",
    "permit_oversight": "Permit Oversight (UIC / WYPDES)",
    "petition_or_legal": "Petitions & Formal Objections",
    "monitoring_science": "Monitoring & Science",
    "infrastructure_funding": "Infrastructure & Funding",
    "policy_planning": "Policy & Watershed Planning",
    "public_education": "Public Outreach & Advisories",
    "grant_program": "Grants & Cost-Share",
}

RISK_CATEGORY_LABELS = {
    "drinking_water_health": "Drinking Water & Public Health",
    "septic_shallow_gw": "Septic & Shallow Groundwater",
    "wastewater_uic": "Wastewater & Class V UIC",
    "surface_water_impairment": "Surface Water Impairment & Fishery",
    "stormwater_development": "Stormwater, Snow & Development",
    "regulatory_gap": "Regulatory & Permitting Gaps",
    "monitoring_gap": "Monitoring & Data Gaps",
    "climate_wildfire": "Climate, Flow & Wildfire",
    "financial_capacity": "Organizational & Funding Capacity",
}

SEVERITY_RANK = {"high": 0, "medium": 1, "watch": 2}


def date_sort_key(d: str | None) -> str:
    if not d:
        return "0000-00-00"
    s = str(d).strip()
    # Extract leading YYYY-MM-DD or YYYY-MM or YYYY for chronological sorting
    parts = []
    buf = ""
    for ch in s:
        if ch.isdigit() or ch == "-":
            buf += ch
        elif buf:
            break
    buf = buf.strip("-")
    if len(buf) == 4:
        return f"{buf}-00-00"
    if len(buf) == 7:
        return f"{buf}-00"
    if len(buf) >= 10:
        return buf[:10]
    return s


def main() -> None:
    documents = []
    actions = []
    risks = []
    financials = []

    for i in range(1, 6):
        p = BATCH_DIR / f"batch_{i}.json"
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
        documents.extend(data.get("documents", []))
        actions.extend(data.get("actions", []))
        risks.extend(data.get("risks", []))
        if data.get("financials"):
            financials.extend(data["financials"])

    # Normalize & sort
    documents.sort(key=lambda x: (date_sort_key(x.get("date")), x.get("filename", "")), reverse=True)
    actions.sort(key=lambda x: (date_sort_key(x.get("date")), x.get("id", "")), reverse=True)
    risks.sort(
        key=lambda x: (
            SEVERITY_RANK.get(x.get("severity", "watch"), 9),
            x.get("area", ""),
            x.get("title", ""),
        )
    )
    financials.sort(key=lambda x: int(x.get("year", 0)))

    # Normalize actor buckets for cleaner filtering
    def actor_group(actor: str) -> str:
        a = (actor or "").lower()
        if "joint" in a or "+" in a or "coalition" in a or "srf" in a or "woc" in a:
            return "Joint / Coalition"
        if "powjh" in a or "protect our water" in a or "friends of fish" in a:
            return "POWJH"
        if "wdeq" in a or "deq" in a:
            return "WDEQ"
        if "tcd" in a or "conservation district" in a:
            return "TCD"
        if "town" in a or "teton county" in a or "county" in a or "commissioner" in a:
            return "County / Town"
        return "Other Agency / Partner"

    for a in actions:
        a["actor_group"] = actor_group(a.get("actor", ""))

    doc_map = {d["filename"]: d for d in documents}
    total_pages = sum(int(d.get("pages") or 0) for d in documents)

    actions_by_cat = Counter(a.get("category", "other") for a in actions)
    actions_by_area = Counter(a.get("area", "teton_county") for a in actions)
    actions_by_status = Counter(a.get("status", "unknown") for a in actions)
    actions_by_actor = Counter(a.get("actor_group", "Other") for a in actions)

    risks_by_sev = Counter(r.get("severity", "watch") for r in risks)
    risks_by_cat = Counter(r.get("category", "other") for r in risks)
    risks_by_area = Counter(r.get("area", "teton_county") for r in risks)

    # Area x Severity matrix for compact summary table
    area_risk_matrix = []
    for area_key, area_label in AREA_LABELS.items():
        subset = [r for r in risks if r.get("area") == area_key]
        act_cnt = actions_by_area.get(area_key, 0)
        if not subset and not act_cnt:
            continue
        area_risk_matrix.append(
            {
                "area": area_key,
                "label": area_label,
                "high": sum(1 for r in subset if r.get("severity") == "high"),
                "medium": sum(1 for r in subset if r.get("severity") == "medium"),
                "watch": sum(1 for r in subset if r.get("severity") == "watch"),
                "total_risks": len(subset),
                "total_actions": act_cnt,
            }
        )
    area_risk_matrix.sort(key=lambda x: (-x["high"], -x["total_risks"], x["label"]))

    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "corpus_dir": "/srv/work/handoff/to-dev/protectourwater",
        "summary": {
            "document_count": len(documents),
            "total_pages": total_pages,
            "action_count": len(actions),
            "risk_count": len(risks),
            "high_risk_count": risks_by_sev.get("high", 0),
            "medium_risk_count": risks_by_sev.get("medium", 0),
            "watch_risk_count": risks_by_sev.get("watch", 0),
            "actions_by_category": dict(actions_by_cat),
            "actions_by_area": dict(actions_by_area),
            "actions_by_status": dict(actions_by_status),
            "actions_by_actor_group": dict(actions_by_actor),
            "risks_by_severity": dict(risks_by_sev),
            "risks_by_category": dict(risks_by_cat),
            "risks_by_area": dict(risks_by_area),
            "area_risk_matrix": area_risk_matrix,
            "actions_takeaways": [
                "Regulatory & permit intervention is POWJH's primary lever: formal W.S. 35-11-701(a) groundwater complaints/petitions (Hoback 2020, Town of Jackson WWTP Aug 2025, Pub Place / S. Hwy 89 Sept 2025), Class V UIC & WYPDES permit reviews (Teton Village, Evans Mobile Home Court, Wilson Homestead Trust, Snake River MHP, Jackson Fish Hatchery), and county LDR/zoning/development comments (Wilson Active Transportation, Mogul, 50 S. Millward, Hog Island AMD2025-0001).",
                "Direct science & watershed planning: leveraged a $250K match into Teton County's $1.1M Water Quality Management Plan (adopted June 2024), funded continuous USGS Fish Creek sensors (2024–2027, including a $10K Community Foundation grant in May 2026), launched 2023 E. coli and Bacteroides source tracking on Fish & Flat Creeks, and supported the May 2026 Fish Creek Watershed Plan (38 BMPs, 24 data-gap studies).",
                "Organizational scale-up (2022–2024 Form 990s): revenue grew 84% from $741K (2022) to $1.37M (2023–2024) and headcount doubled from 4 to 8, with net assets rising to $1.19M and legal/advocacy outlays expanding sharply in 2024 while program-expense share shifted from 87.1% (2022) to 68.2% (2024) as fundraising investment rose to 21.3%.",
                "Regional & federal reach: filed formal USFS FEIS objections on Grand Targhee Resort expansion (karst drinking-water risks to Alta Spring and Driggs PWS), commented on BTNF Forest Plan Revision (315 mi of Wild & Scenic rivers) and the 2001 Roadless Rule, and contested proposed WDEQ Chapter 4 spill-reporting rollbacks.",
            ],
            "risks_takeaways": [
                "Active drinking-water nitrate contamination in shallow alluvial & fractured aquifers: Hoback Junction (>10 mg/L MCL; 11 of 51 wells within 100 ft of leachfields, 136 unpermitted/unknown septics) and S. Hwy 89 / Pub Place (WY5601258 climbed to 14.8 mg/L nitrate-N in Mar 2024; O Bar B 6.1 mg/L; Valley View 6.4–7.0+ mg/L near ~55 aging leachfields).",
                "Fish Creek ecosystem decline: 14.7 mi impaired for E. coli (49.7% avg load reduction required; human HF-183 detected in 8/12 upper events) and upper 9.6 mi newly impaired for TN/TP, with Cladophora near 90% of periphyton biovolume and Snake River cutthroat trout down from 305/mi (2010) to 77/mi (2025) in upper Fish Creek and 276/mi (2015) to 38/mi (2024) in lower Fish Creek.",
                "Wastewater treatment & shallow Class V UIC stress: Town of Jackson WWTP influent CBOD is 47% over design basis (310 vs 211 mg/L), winter nitrification collapses under ice (29.4 mg/L NH3, 34.0 mg/L TN, 4.5 mg/L TP), historical groundwater wells hit 7.75 mg/L NH3-N before monitoring stopped in 2012, and POWJH vs Town disagree on $32.2M mechanical plant vs lagoon tweaks. Meanwhile TVWSD injects up to 1.17 MGD at 15–25 ft depth in upper Fish Creek and Evans MHP runs 36 aging septics beside 3 community wells despite a sewer line crossing the parcel.",
                "Severe monitoring and regulatory blind spots: Wyoming's 2022–2024 Integrated Report formally assessed only 1% of Snake River Basin stream miles (0% of lake acres), leaving Fall Creek, Hoback, Gros Ventre, and mainstem Snake River unassessed; Wyoming still lacks numeric nutrient criteria; and urban infill sites like Mogul (3–5 ft groundwater benzene plume) face dewatering pathways into alluvial drinking-water gravels.",
            ],
        },
        "labels": {
            "areas": AREA_LABELS,
            "action_categories": ACTION_CATEGORY_LABELS,
            "risk_categories": RISK_CATEGORY_LABELS,
        },
        "financials": financials,
        "documents": documents,
        "actions": actions,
        "risks": risks,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(
        f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes): "
        f"{len(documents)} docs ({total_pages} pp), {len(actions)} actions, "
        f"{len(risks)} risks (high={risks_by_sev['high']}, med={risks_by_sev['medium']}, watch={risks_by_sev['watch']}), "
        f"{len(financials)} financial years."
    )


if __name__ == "__main__":
    main()
