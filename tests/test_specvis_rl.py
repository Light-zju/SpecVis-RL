import os
import sys
import unittest
import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from demo import InvertPriorWrapper, load_specvis_rl, make_synthetic_floorplan
from specvis_net import SpecVisNet
from specvis_planner_v9 import ConformalLocalCalibratorV9
from unified_sim import CELL_SIZE, FREE, OCCUPIED, SENSOR_RANGE_CELLS, UNKNOWN, UnifiedExploreEnv
from frontier_rl_policy_v4 import run_specvis_rl_v4_episode


class TestSpecVisRL(unittest.TestCase):
    def test_specvisnet_shape_params_and_fusion(self):
        model = SpecVisNet().eval()
        n_params = sum(p.numel() for p in model.parameters())
        self.assertEqual(n_params, 1449329)

        cond = torch.rand(1, 6, 256, 256)
        ctx = torch.tensor([[0.7, 0.3, 0.4, 0.2]], dtype=torch.float32)
        with torch.no_grad():
            y_eager = model(cond, ctx)
            self.assertEqual(tuple(y_eager.shape), (1, 1, 256, 256))
            model.fuse_for_inference()
            y_fused = model(cond, ctx)
        max_diff = float((y_eager - y_fused).abs().max().item())
        self.assertLess(max_diff, 1e-4)

    def test_calibrator_deadband_and_cusum_shift(self):
        h, w = 64, 64
        belief = np.full((h, w), UNKNOWN, dtype=np.uint8)
        belief[:16, :] = FREE
        belief[16:18, :] = OCCUPIED
        raw = np.full((h, w), 0.75, dtype=np.float32)
        raw[belief == FREE] = 1.0
        raw[belief == OCCUPIED] = 0.0

        # Clean predictions stay untouched inside exchangeability deadband
        cal = ConformalLocalCalibratorV9(
            (h, w), cusum_ref=0.28, cusum_thr=0.40, cusum_hard_thr=0.70,
            strict_deadband_bias=True, fallback_decay_cusum=0.05,
        )
        p_out, tau = cal.calibrate(raw, belief, is_real_prior=True)
        self.assertAlmostEqual(tau, 1.0, places=6)
        np.testing.assert_allclose(p_out, raw, atol=1e-6)

        # Repeated severe errors trigger CUSUM shift gate and hard bypass
        bel_next = belief.copy()
        revealed = np.zeros((h, w), dtype=bool)
        revealed[20:30, 10:30] = True  # 200 cells
        bel_next[revealed] = OCCUPIED  # true=0 vs predicted=0.75 -> Brier = 0.5625
        for _ in range(4):
            cal.calibrate(raw, belief, is_real_prior=True)
            cal.update(revealed, bel_next)
        self.assertGreaterEqual(cal.cusum, 0.70)
        self.assertTrue(cal.is_hard_shifted())
        self.assertLess(cal.tau, 0.90)

    def test_end_to_end_cpu_rollout(self):
        gt, reach, start_xy = make_synthetic_floorplan(128)
        predictor, policy, cfg = load_specvis_rl(
            os.path.join(REPO_ROOT, "configs/locked_cfg.json"),
            os.path.join(REPO_ROOT, "weights/specvisnet.pt"),
            os.path.join(REPO_ROOT, "weights/specvis_rl.pt"),
            device="cpu",
        )
        env = UnifiedExploreEnv(
            gt, reach, start_xy,
            sensor_range_cells=SENSOR_RANGE_CELLS,
            cell_size=CELL_SIZE,
            max_dist_m=400.0,
            max_steps=60,
        )
        res = run_specvis_rl_v4_episode(env, predictor, policy, cfg, device="cpu", seed=0, greedy=True)
        self.assertGreater(res["explored_rate"], 0.60)
        self.assertGreater(res["travel_dist"], 0.0)

        # Also verify inverted-prior wrapper executes cleanly with CUSUM gating
        env_inv = UnifiedExploreEnv(
            gt, reach, start_xy,
            sensor_range_cells=SENSOR_RANGE_CELLS,
            cell_size=CELL_SIZE,
            max_dist_m=400.0,
            max_steps=25,
        )
        inv = InvertPriorWrapper(predictor, prob=1.0, seed=0)
        res_inv = run_specvis_rl_v4_episode(env_inv, inv, policy, cfg, device="cpu", seed=0, greedy=True)
        self.assertLess(res_inv["rho_min_obs"], 1.0)


if __name__ == "__main__":
    unittest.main()
