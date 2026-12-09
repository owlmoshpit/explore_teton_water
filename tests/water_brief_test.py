"""Unit tests for scripts/build_water_brief.py."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_water_brief as bwb  # noqa: E402


# Minimal valid GIF89a 1x1 byte payload and dummy MP4/PNG bytes for tests.
TINY_GIF = (
    b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff!"
    b"\xf9\x04\x01\x00\x00\x00\x00,\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;"
)
TINY_PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
TINY_MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"


class WaterBriefBuilderTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write_asset(self, name: str, data: bytes) -> Path:
        p = self.tmp / "inputs" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return p

    def test_cli_builds_complete_bundle_with_image_and_video(self) -> None:
        gif = self._write_asset("flow_vectors.gif", TINY_GIF)
        mp4 = self._write_asset("flow_vectors.mp4", TINY_MP4)
        out_dir = self.tmp / "bundle_full"

        rc = bwb.main(
            [
                "--title",
                "Shallow vs. Deep Flow Vectors in Jackson Hole",
                "--summary",
                "Seasonal river recharge bends shallow aquifer paths faster than deep horizons.",
                "--body",
                "Groundwater monitoring shows distinct travel paths by depth.",
                "--visual",
                str(gif),
                "--alt",
                "Animated depth-resolved flow vectors",
                "--caption",
                "Modeled shallow and deep groundwater velocity vectors.",
                "--visual",
                str(mp4),
                "--alt",
                "HD animation of groundwater flow vectors",
                "--caption",
                "Full 1080p simulation render.",
                "--source",
                "USGS NWIS Groundwater|Public well monitoring observations|https://waterdata.usgs.gov/wy/nwis/gw",
                "--tag",
                "water",
                "--tag",
                "conservation",
                "--jurisdiction",
                "teton-county-wy",
                "--out-dir",
                str(out_dir),
            ]
        )
        self.assertEqual(rc, 0)

        brief_json = out_dir / "brief.json"
        brief_md = out_dir / "brief.md"
        self.assertTrue(brief_json.is_file())
        self.assertTrue(brief_md.is_file())

        data = json.loads(brief_json.read_text(encoding="utf-8"))
        self.assertEqual(data["schema_version"], 1)
        self.assertEqual(data["slug"], "shallow-vs-deep-flow-vectors-in-jackson-hole")
        self.assertEqual(data["kind"], "water")
        self.assertEqual(data["jurisdiction"], "teton-county-wy")
        self.assertEqual(data["tags"], ["water", "conservation"])
        self.assertEqual(len(data["sources"]), 1)
        self.assertEqual(
            data["sources"][0]["source_url"],
            "https://waterdata.usgs.gov/wy/nwis/gw",
        )
        self.assertEqual(len(data["media"]), 2)

        gif_entry, mp4_entry = data["media"]
        self.assertEqual(gif_entry["rel_path"], "media/flow_vectors.gif")
        self.assertEqual(gif_entry["mime_type"], "image/gif")
        self.assertEqual(gif_entry["kind"], "image")
        self.assertEqual(gif_entry["bytes"], len(TINY_GIF))
        self.assertEqual(gif_entry["sha256"], hashlib.sha256(TINY_GIF).hexdigest())
        self.assertTrue((out_dir / gif_entry["rel_path"]).is_file())

        self.assertEqual(mp4_entry["rel_path"], "media/flow_vectors.mp4")
        self.assertEqual(mp4_entry["mime_type"], "video/mp4")
        self.assertEqual(mp4_entry["kind"], "video")
        self.assertEqual(mp4_entry["sha256"], hashlib.sha256(TINY_MP4).hexdigest())

        md = brief_md.read_text(encoding="utf-8")
        self.assertIn("# Shallow vs. Deep Flow Vectors in Jackson Hole", md)
        self.assertIn("![Animated depth-resolved flow vectors](media/flow_vectors.gif)", md)
        self.assertIn("*Modeled shallow and deep groundwater velocity vectors.*", md)
        self.assertIn("[Watch HD MP4](media/flow_vectors.mp4)", md)
        self.assertIn("## Primary Sources", md)
        self.assertIn("[USGS NWIS Groundwater](https://waterdata.usgs.gov/wy/nwis/gw)", md)

    def test_body_file_and_custom_slug(self) -> None:
        png = self._write_asset("poster.png", TINY_PNG)
        body_path = self.tmp / "narrative.md"
        body_path.write_text("## Key Findings\n\n- Nitrate peaks in late summer.\n", encoding="utf-8")
        out_dir = self.tmp / "bundle_body_file"

        rc = bwb.main(
            [
                "--title",
                "Fish Creek Seasonal Nitrate Snapshot",
                "--summary",
                "Shallow monitoring wells track septic loading along Fish Creek.",
                "--body-file",
                str(body_path),
                "--visual",
                str(png),
                "--source",
                "Teton Conservation District|Groundwater sampling dataset|https://www.tetonconservation.org/water-resources",
                "--slug",
                "fish-creek-nitrate-2026",
                "--out-dir",
                str(out_dir),
            ]
        )
        self.assertEqual(rc, 0)
        data = json.loads((out_dir / "brief.json").read_text(encoding="utf-8"))
        self.assertEqual(data["slug"], "fish-creek-nitrate-2026")
        self.assertEqual(data["tags"], ["water"])
        self.assertIn("## Key Findings", data["body_md"])

    def test_preset_depth_vectors_with_manifest(self) -> None:
        manifest_dir = self.tmp / "flow_vectors"
        manifest_dir.mkdir()
        gif = manifest_dir / "vectors.gif"
        gif.write_bytes(TINY_GIF)
        mp4 = manifest_dir / "vectors.mp4"
        mp4.write_bytes(TINY_MP4)
        manifest_path = manifest_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "title": "Manifest-Driven Flow Vector Brief",
                    "visuals": [
                        {
                            "path": "vectors.gif",
                            "alt": "Flow vector animation",
                            "caption": "Depth-resolved velocities.",
                        },
                        {"path": "vectors.mp4", "alt": "HD video"},
                    ],
                }
            ),
            encoding="utf-8",
        )
        out_dir = self.tmp / "bundle_preset_manifest"

        rc = bwb.main(
            [
                "--preset",
                "depth-vectors",
                "--manifest",
                str(manifest_path),
                "--out-dir",
                str(out_dir),
            ]
        )
        self.assertEqual(rc, 0)
        data = json.loads((out_dir / "brief.json").read_text(encoding="utf-8"))
        self.assertEqual(data["title"], "Manifest-Driven Flow Vector Brief")
        self.assertEqual(len(data["media"]), 2)
        self.assertGreaterEqual(len(data["sources"]), 1)

    def test_preset_depth_vectors_without_manifest_uses_explicit_visual(self) -> None:
        png = self._write_asset("custom_vectors.png", TINY_PNG)
        missing_manifest = self.tmp / "does_not_exist" / "manifest.json"
        out_dir = self.tmp / "bundle_preset_explicit"

        rc = bwb.main(
            [
                "--preset",
                "depth-vectors",
                "--manifest",
                str(missing_manifest),
                "--visual",
                str(png),
                "--out-dir",
                str(out_dir),
            ]
        )
        self.assertEqual(rc, 0)
        data = json.loads((out_dir / "brief.json").read_text(encoding="utf-8"))
        self.assertEqual(len(data["media"]), 1)
        self.assertEqual(data["media"][0]["filename"], "custom_vectors.png")

    def test_requires_at_least_one_source(self) -> None:
        out_dir = self.tmp / "bundle_no_src"
        rc = bwb.main(
            [
                "--title",
                "Missing Sources",
                "--summary",
                "Summary.",
                "--body",
                "Body.",
                "--out-dir",
                str(out_dir),
            ]
        )
        self.assertEqual(rc, 2)
        self.assertFalse((out_dir / "brief.json").exists())

    def test_rejects_summary_over_280_chars(self) -> None:
        out_dir = self.tmp / "bundle_long_summary"
        rc = bwb.main(
            [
                "--title",
                "Valid Title",
                "--summary",
                "x" * 281,
                "--body",
                "Body.",
                "--source",
                "USGS|Data|https://waterdata.usgs.gov",
                "--out-dir",
                str(out_dir),
            ]
        )
        self.assertEqual(rc, 2)

    def test_rejects_more_than_five_tags(self) -> None:
        out_dir = self.tmp / "bundle_too_many_tags"
        rc = bwb.main(
            [
                "--title",
                "Valid Title",
                "--summary",
                "Short dek.",
                "--body",
                "Body.",
                "--source",
                "USGS|Data|https://waterdata.usgs.gov",
                "--tag",
                "water",
                "--tag",
                "conservation",
                "--tag",
                "wildlife",
                "--tag",
                "parks",
                "--tag",
                "climate",
                "--tag",
                "health",
                "--out-dir",
                str(out_dir),
            ]
        )
        self.assertEqual(rc, 2)

    def test_rejects_dangerous_source_url(self) -> None:
        with self.assertRaises(bwb.BriefBuildError):
            bwb.parse_source_arg("Bad|Summary|javascript:alert(1)")

    def test_handles_duplicate_visual_filenames(self) -> None:
        dir_a = self.tmp / "a"
        dir_b = self.tmp / "b"
        dir_a.mkdir()
        dir_b.mkdir()
        v1 = dir_a / "frame.png"
        v2 = dir_b / "frame.png"
        v1.write_bytes(TINY_PNG)
        v2.write_bytes(TINY_PNG + b"\x00")
        out_dir = self.tmp / "bundle_dupes"

        brief = bwb.build_bundle(
            title="Duplicate Filenames",
            summary="Two visuals with same basename.",
            body_md="Narrative body.",
            visuals=[{"path": str(v1)}, {"path": str(v2)}],
            sources=[{"title": "USGS", "body": "Monitoring data", "source_url": "https://waterdata.usgs.gov"}],
            out_dir=out_dir,
        )
        names = [m["filename"] for m in brief["media"]]
        self.assertEqual(names, ["frame.png", "frame_2.png"])


if __name__ == "__main__":
    unittest.main()
