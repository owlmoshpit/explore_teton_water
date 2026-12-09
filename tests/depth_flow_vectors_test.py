#!/usr/bin/env python3
"""Unit tests for depth-selectable 3D groundwater flow vector extraction & CLI."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SCRIPT_PATH = ROOT_DIR / "scripts" / "render_depth_flow_vectors.py"


def _find_sci_python() -> str:
    """Return a Python executable with numpy/cv2/PIL installed."""
    try:
        import numpy  # noqa: F401
        return sys.executable
    except ImportError:
        pass

    candidates = [
        ROOT_DIR / ".venv-gpu" / "bin" / "python",
        Path.home() / ".venv" / "bin" / "python",
        ROOT_DIR / ".venv-mf6" / "bin" / "python",
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    raise RuntimeError("No scientific Python venv with numpy found for depth_flow_vectors_test.")


SCI_PYTHON = _find_sci_python()


class DepthFlowVectorsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Run a single fast physics + dry-run probe using the scientific Python environment
        probe_code = f"""
import json, sys
import numpy as np
sys.path.insert(0, {str(ROOT_DIR / 'scripts')!r})
import render_depth_flow_vectors as mod

# 1. Verify stress period resolution across historical and modern archives
p2026, sp2026 = mod.resolve_stress_periods(2026, 'annual')
p1950, sp1950 = mod.resolve_stress_periods(1950, 'q3')
p1978, sp1978 = mod.resolve_stress_periods(1978, 'q4')

# 2. Load 2026 annual flow field and extract 4 canonical depths
gf = mod.load_grid_and_flow(year=2026, season='annual')
depths = [25, 95, 165, 320]
fields = [mod.extract_depth_field(gf, d) for d in depths]
mod.attach_shear_metrics(fields, gf, ref_depth_ft=95.0)

# 3. Verify dry L1 / vadose cells are strictly zeroed at every depth
max_vadose_speed = {{}}
max_inactive_speed = {{}}
mean_vy_by_depth = {{}}
for df in fields:
    d_key = str(int(df.depth_ft))
    vad_sp = df.speed_ft_d[df.vadose_mask]
    max_vadose_speed[d_key] = float(vad_sp.max()) if vad_sp.size else 0.0
    inact_sp = df.speed_ft_d[~df.sat_mask]
    max_inactive_speed[d_key] = float(inact_sp.max()) if inact_sp.size else 0.0
    mean_vy_by_depth[d_key] = float(df.vy_ft_d[df.sat_mask].mean())

# 4. Verify depth below botm_m[5] clamps cleanly to inactive (-1) and zero velocity
deep_df = mod.extract_depth_field(gf, 5000.0)
deep_active_cells = int(deep_df.sat_mask.sum())
deep_max_speed = float(deep_df.speed_ft_d.max())

# 5. Verify visual step sign convention: vy < 0 (South) -> drow > 0 (downward in image space)
dcol_s, drow_s, _ = mod.StreamlineEnsemble._visual_step(
    np.array([-26.0], dtype=np.float32),
    np.array([-27.5], dtype=np.float32),
)

payload = {{
    'sp2026': sp2026,
    'p2026_name': p2026.name,
    'sp1950': sp1950,
    'p1950_name': p1950.name,
    'sp1978': sp1978,
    'metrics': [df.metrics for df in fields],
    'max_vadose_speed': max_vadose_speed,
    'max_inactive_speed': max_inactive_speed,
    'mean_vy_by_depth': mean_vy_by_depth,
    'deep_active_cells': deep_active_cells,
    'deep_max_speed': deep_max_speed,
    'visual_step_sw': [float(dcol_s[0]), float(drow_s[0])],
}}
print(json.dumps(payload))
"""
        proc = subprocess.run(
            [SCI_PYTHON, "-c", probe_code],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"Physics probe failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        cls.probe = json.loads(proc.stdout)
        cls.by_depth = {m["depth_ft"]: m for m in cls.probe["metrics"]}

    def test_stress_period_mapping(self) -> None:
        self.assertEqual(self.probe["p2026_name"], "gpu_flow_233sp.npz")
        self.assertEqual(self.probe["sp2026"], [189, 190, 191, 192])
        self.assertEqual(self.probe["p1950_name"], "gpu_flow_1915_1978_256sp.npz")
        self.assertEqual(self.probe["sp1950"], [(1950 - 1915) * 4 + 2])
        self.assertEqual(self.probe["sp1978"], [255])

    def test_depth_to_layer_extraction_and_deep_clamp(self) -> None:
        self.assertEqual(self.by_depth[25]["dominant_layer"], "L1")
        self.assertEqual(self.by_depth[95]["dominant_layer"], "L2")
        self.assertEqual(self.by_depth[165]["dominant_layer"], "L3")
        self.assertIn(self.by_depth[320]["dominant_layer"], ("L4", "L5"))
        # Below botm_m[5] must clamp to inactive with zero flow
        self.assertEqual(self.probe["deep_active_cells"], 0)
        self.assertEqual(self.probe["deep_max_speed"], 0.0)

    def test_strict_vadose_mask_and_monotonic_saturation(self) -> None:
        # Every vadose / unsaturated cell must have strictly 0.0 velocity
        for d_key, max_sp in self.probe["max_vadose_speed"].items():
            self.assertEqual(max_sp, 0.0, f"Non-zero velocity leaked into vadose cells at {d_key} ft")
        for d_key, max_sp in self.probe["max_inactive_speed"].items():
            self.assertEqual(max_sp, 0.0, f"Non-zero velocity leaked outside sat_mask at {d_key} ft")

        # Monotonic saturation fraction: 25 < 95 < 165 < 320 ft (both alluvial and full domain)
        s25, s95, s165, s320 = (self.by_depth[d]["sat_pct"] for d in (25, 95, 165, 320))
        self.assertLess(s25, s95)
        self.assertLess(s95, s165)
        self.assertLess(s165, s320)
        # 25 ft alluvial vadose should be substantial (~46%)
        self.assertGreater(self.by_depth[25]["vadose_pct"], 35.0)

        d25, d95, d165, d320 = (self.by_depth[d]["sat_domain_pct"] for d in (25, 95, 165, 320))
        self.assertLess(d25, d95)
        self.assertLess(d95, d165)
        self.assertLess(d165, d320)

    def test_flow_azimuth_and_speed_sanity(self) -> None:
        # JAC Airport at 25 ft is dry (vadose gravel terrace)
        jac25 = self.by_depth[25]["jac_airport"]
        self.assertFalse(jac25["saturated"])
        self.assertEqual(jac25["speed_ft_d"], 0.0)

        # JAC Airport at 95 ft (L2) flows WSW->SSW (195..235 deg) at ~35-42 ft/d
        jac95 = self.by_depth[95]["jac_airport"]
        self.assertTrue(jac95["saturated"])
        self.assertEqual(jac95["layer"], 2)
        self.assertGreaterEqual(jac95["azimuth_deg"], 195.0)
        self.assertLessEqual(jac95["azimuth_deg"], 235.0)
        self.assertGreaterEqual(jac95["speed_ft_d"], 35.0)
        self.assertLessEqual(jac95["speed_ft_d"], 42.0)

        # JAC Airport vertical contrast: 165 ft drops sharply below 95 ft outwash
        jac165 = self.by_depth[165]["jac_airport"]
        self.assertTrue(jac165["saturated"])
        self.assertLess(jac165["speed_ft_d"], 2.0)

        # Valley-wide mean vy is negative (North -> South down Jackson Hole)
        for d_key, mean_vy in self.probe["mean_vy_by_depth"].items():
            self.assertLess(mean_vy, 0.0, f"Expected southward flow (vy < 0) at {d_key} ft")

        # Visual RK2 step for SW flow (vx<0, vy<0) moves left (dcol<0) and DOWN (drow>0)
        dcol, drow = self.probe["visual_step_sw"]
        self.assertLess(dcol, 0.0)
        self.assertGreater(drow, 0.0)

    def test_directional_shear_metrics(self) -> None:
        self.assertEqual(self.by_depth[95]["shear_gt15_pct"], 0.0)
        self.assertGreater(self.by_depth[320]["shear_gt15_pct"], 5.0)

    def test_cli_dry_run_text_and_json(self) -> None:
        proc_txt = subprocess.run(
            [SCI_PYTHON, str(SCRIPT_PATH), "--depths-ft", "25,95,165,320", "--dry-run"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_txt.returncode, 0, proc_txt.stderr)
        self.assertIn("2026 annual", proc_txt.stdout)
        self.assertIn("DRY (vadose)", proc_txt.stdout)
        self.assertIn("95 ft", proc_txt.stdout)

        proc_json = subprocess.run(
            [SCI_PYTHON, str(SCRIPT_PATH), "--depths-ft", "25,95,165,320", "--dry-run", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_json.returncode, 0, proc_json.stderr)
        doc = json.loads(proc_json.stdout)
        self.assertEqual(doc["year"], 2026)
        self.assertEqual(doc["season"], "annual")
        self.assertEqual(len(doc["depths"]), 4)
        self.assertEqual([d["depth_ft"] for d in doc["depths"]], [25, 95, 165, 320])


if __name__ == "__main__":
    unittest.main()
