"""Evaluate SpecVis-RL on a directory of PNG floor plans."""
import argparse
import csv
import glob
import os
import sys
import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from demo import InvertPriorWrapper, load_specvis_rl
from unified_sim import CELL_SIZE, SENSOR_RANGE_CELLS, UnifiedExploreEnv, load_cogniplan_map
from unified_sim_v8 import PerturbedExploreEnvV8
from frontier_rl_policy_v4 import run_specvis_rl_v4_episode


def main():
    ap = argparse.ArgumentParser(description="Evaluate SpecVis-RL on PNG floor plans")
    ap.add_argument("--maps-dir", type=str, required=True, help="Directory containing CogniPlan-format PNG maps")
    ap.add_argument("--config", type=str, default=os.path.join(REPO_ROOT, "configs/locked_cfg.json"))
    ap.add_argument("--specvis-weights", type=str, default=os.path.join(REPO_ROOT, "weights/specvisnet.pt"))
    ap.add_argument("--rl-weights", type=str, default=os.path.join(REPO_ROOT, "weights/specvis_rl.pt"))
    ap.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--max-maps", type=int, default=0, help="Limit number of maps (0 = all)")
    ap.add_argument("--max-dist", type=float, default=900.0)
    ap.add_argument("--max-steps", type=int, default=260)
    ap.add_argument("--lidar-sigma-m", type=float, default=0.0)
    ap.add_argument("--lidar-drop", type=float, default=0.0)
    ap.add_argument("--invert-prior", type=float, default=0.0)
    ap.add_argument("--out-csv", type=str, default="eval_results.csv")
    args = ap.parse_args()

    maps = sorted(glob.glob(os.path.join(args.maps_dir, "*.png")))
    if args.max_maps > 0:
        maps = maps[: args.max_maps]
    if not maps:
        raise FileNotFoundError(f"No PNG maps found in {args.maps_dir}")

    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    predictor, policy, cfg = load_specvis_rl(args.config, args.specvis_weights, args.rl_weights, device)

    rows = []
    for idx, mp in enumerate(maps):
        gt, reach, start_xy = load_cogniplan_map(mp)
        if args.lidar_sigma_m > 0.0 or args.lidar_drop > 0.0:
            env = PerturbedExploreEnvV8(
                gt, reach, start_xy,
                sensor_range_cells=SENSOR_RANGE_CELLS,
                cell_size=CELL_SIZE,
                max_dist_m=args.max_dist,
                max_steps=args.max_steps,
                range_sigma_m=args.lidar_sigma_m,
                drop_prob=args.lidar_drop,
                seed=idx,
            )
        else:
            env = UnifiedExploreEnv(
                gt, reach, start_xy,
                sensor_range_cells=SENSOR_RANGE_CELLS,
                cell_size=CELL_SIZE,
                max_dist_m=args.max_dist,
                max_steps=args.max_steps,
            )
        pred_use = InvertPriorWrapper(predictor, args.invert_prior, idx) if args.invert_prior > 0.0 else predictor
        res = run_specvis_rl_v4_episode(env, pred_use, policy, cfg, device="cpu", seed=idx, greedy=True)
        res["map"] = os.path.basename(mp)
        rows.append(res)

    fieldnames = ["map", "success", "termination_reason", "travel_dist", "explored_rate",
                  "cov_auc", "steps", "revisit_ratio", "ms_prior_mean", "ms_plan_mean", "ms_step_mean"]
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    sr = np.mean([r["success"] for r in rows])
    mean_d = np.mean([r["travel_dist"] for r in rows])
    mean_cov = np.mean([r["explored_rate"] for r in rows])
    mean_rev = np.mean([r["revisit_ratio"] for r in rows])
    print(f"Evaluated {len(rows)} maps -> {args.out_csv}")
    print(f"SR: {sr * 100:.1f}%  |  Mean dist: {mean_d:.2f} m  |  Cov: {mean_cov * 100:.2f}%  |  Rev: {mean_rev:.4f}")


if __name__ == "__main__":
    main()
