"""Runnable demo for SpecVis-RL autonomous 2D exploration."""
import argparse
import json
import os
import sys
import time
import numpy as np
import torch
from scipy.ndimage import label

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from unified_sim import (
    CELL_SIZE, FREE, OCCUPIED, SENSOR_RANGE_CELLS,
    UnifiedExploreEnv, load_cogniplan_map,
)
from specvis_net import SpecVisPredictorV8
from frontier_rl_policy_v3 import TourFrontierAttnPolicyV3
from frontier_rl_policy_v4 import run_specvis_rl_v4_episode


class InvertPriorWrapper:
    """Invert predicted free-space probabilities with probability `prob`."""

    def __init__(self, base_pred, prob: float = 0.0, seed: int = 0):
        self.base = base_pred
        self.prob = float(prob)
        self.rng = np.random.default_rng(seed)

    def predict_arbitrary_map(self, belief_map, robot_xy=None, **kwargs):
        pm, sd, samples = self.base.predict_arbitrary_map(belief_map, robot_xy, **kwargs)
        if self.prob <= 0.0:
            return pm, sd, samples
        if self.prob >= 1.0:
            out = (1.0 - pm).astype(np.float32)
        else:
            mask = self.rng.random(pm.shape) < self.prob
            out = np.where(mask, 1.0 - pm, pm).astype(np.float32)
        out[belief_map == FREE] = 1.0
        out[belief_map == OCCUPIED] = 0.0
        return out, sd, out[None, ...]


def make_synthetic_floorplan(size: int = 160):
    """Build a compact multi-room indoor floor plan in memory for quick demos."""
    gt = np.full((size, size), OCCUPIED, dtype=np.uint8)
    # Central corridor
    gt[68:92, 16:size - 16] = FREE
    # Upper rooms and doorways
    gt[18:64, 18:60] = FREE
    gt[18:64, 65:108] = FREE
    gt[18:64, 113:size - 18] = FREE
    gt[64:69, 36:43] = FREE
    gt[64:69, 82:89] = FREE
    gt[64:69, 126:133] = FREE
    # Lower rooms and doorways
    gt[96:size - 18, 18:72] = FREE
    gt[96:size - 18, 78:size - 18] = FREE
    gt[91:97, 42:49] = FREE
    gt[91:97, 108:116] = FREE
    # Interior pillars / partitions
    gt[36:52, 84:88] = OCCUPIED
    gt[116:128, 108:124] = OCCUPIED
    start_xy = (26, 80)
    lab, _ = label(gt == FREE)
    reach = lab == lab[start_xy[1], start_xy[0]]
    return gt, reach, start_xy


def load_specvis_rl(cfg_path: str, specvis_ckpt: str, rl_ckpt: str, device: str):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg_bundle = json.load(f)
    cfg = cfg_bundle["cfg"]
    use_bf16 = device.startswith("cuda") and torch.cuda.is_available()
    predictor = SpecVisPredictorV8(
        specvis_ckpt,
        device=device,
        use_bf16=use_bf16,
        use_cuda_graph=False,
    )
    rl_ck = torch.load(rl_ckpt, map_location="cpu", weights_only=False)
    policy = TourFrontierAttnPolicyV3().cpu().eval()
    policy.load_state_dict(rl_ck["state_dict"], strict=True)
    return predictor, policy, cfg


def main():
    ap = argparse.ArgumentParser(description="SpecVis-RL autonomous exploration demo")
    ap.add_argument("--map", type=str, default=None, help="Optional PNG floor plan path (CogniPlan format)")
    ap.add_argument("--config", type=str, default=os.path.join(REPO_ROOT, "configs/locked_cfg.json"))
    ap.add_argument("--specvis-weights", type=str, default=os.path.join(REPO_ROOT, "weights/specvisnet.pt"))
    ap.add_argument("--rl-weights", type=str, default=os.path.join(REPO_ROOT, "weights/specvis_rl.pt"))
    ap.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=120)
    ap.add_argument("--invert-prior", type=float, default=0.0, help="Fraction of prior predictions inverted (0..1)")
    args = ap.parse_args()

    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    if args.map:
        gt, reach, start_xy = load_cogniplan_map(args.map)
        map_desc = args.map
    else:
        gt, reach, start_xy = make_synthetic_floorplan()
        map_desc = "procedural multi-room floor plan (160x160)"

    predictor, policy, cfg = load_specvis_rl(args.config, args.specvis_weights, args.rl_weights, device)
    if args.invert_prior > 0.0:
        predictor = InvertPriorWrapper(predictor, prob=args.invert_prior, seed=args.seed)

    env = UnifiedExploreEnv(
        gt, reach, start_xy,
        sensor_range_cells=SENSOR_RANGE_CELLS,
        cell_size=CELL_SIZE,
        max_dist_m=900.0,
        max_steps=args.max_steps,
        auc_dist_ref_m=600.0,
    )
    t0 = time.perf_counter()
    res = run_specvis_rl_v4_episode(
        env, predictor, policy, cfg, device="cpu", seed=args.seed, greedy=True
    )
    dt = time.perf_counter() - t0

    print(f"Map:            {map_desc}")
    print(f"Device:         {device}  |  Invert prior: {args.invert_prior:.2f}")
    print(f"Done:           {bool(res['success'])} ({res['termination_reason']})")
    print(f"Coverage:       {res['explored_rate'] * 100:.2f}%")
    print(f"Travel dist:    {res['travel_dist']:.2f} m  ({res['steps']} steps)")
    print(f"Revisit ratio:  {res['revisit_ratio']:.4f}")
    print(f"Min trust tau:  {res['rho_min_obs']:.3f}")
    print(f"Wall time:      {dt:.2f} s  (mean step: {res['ms_step_mean']:.1f} ms)")


if __name__ == "__main__":
    main()
