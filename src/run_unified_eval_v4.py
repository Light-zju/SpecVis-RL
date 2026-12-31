import argparse
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import ray
import torch
from numba import njit
from scipy.ndimage import gaussian_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unified_sim import (
    CELL_SIZE, FREE, OCCUPIED, UNKNOWN, SENSOR_RANGE_CELLS, STEP_CELLS,
    UnifiedExploreEnv, load_cogniplan_map, load_kth_map,
    extract_frontier_clusters, trace_path_from_dist, sensor_work_jit,
)
from planners_baselines import (
    build_items, WGANPredictorWrapper,
    select_goal_nearest, select_goal_ig_frontier, select_goal_ig_hector,
    select_goal_global_tsp_hyst, select_goal_nbvp_rrt, select_goal_map_pred,
)
from flow_prior_v4 import FlowLayoutPredictorV4
from lama_prior import LaMaEnsembleWrapper
from car_flow_v4 import run_car_flow_v4


def cov_at_budget(curve, budget_m: float):
    if not curve:
        return 0.0
    last_c = 0.0
    for d, c in curve:
        if d <= budget_m:
            last_c = c
        else:
            break
    return float(last_c)


@njit(cache=True)
def sensor_work_noisy_jit(cx, cy, sensor_range, belief, gt, n_rays, free_val, occ_val,
                          range_sigma_cells, drop_prob, rng_seed):
    """
    Realistic LiDAR raycasting with additive Gaussian range noise and random beam dropout.
    Updates ONLY belief map (never leaks gt outside sensor hits).
    """
    h, w = gt.shape
    # Simple LCG for deterministic Numba-compatible PRNG
    state = np.uint64(rng_seed * 6364136223846793005 + 1442695040888963407)
    two_pi = 2.0 * np.pi
    for r in range(n_rays):
        state = state * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
        u_drop = float(state >> np.uint64(11)) / float(1 << 53)
        if u_drop < drop_prob:
            continue
        ang = two_pi * r / n_rays
        dx = np.cos(ang)
        dy = np.sin(ang)
        # Box-Muller Gaussian noise on effective range
        noise = 0.0
        if range_sigma_cells > 0.0:
            state = state * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            u1 = max(1e-7, float(state >> np.uint64(11)) / float(1 << 53))
            state = state * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            u2 = float(state >> np.uint64(11)) / float(1 << 53)
            noise = range_sigma_cells * np.sqrt(-2.0 * np.log(u1)) * np.cos(two_pi * u2)
        eff_range = max(2.0, min(float(sensor_range) * 1.15, float(sensor_range) + noise))
        max_steps = int(np.ceil(eff_range))
        for s in range(1, max_steps + 1):
            x = int(round(cx + dx * s))
            y = int(round(cy + dy * s))
            if x < 0 or x >= w or y < 0 or y >= h:
                break
            if gt[y, x] == occ_val:
                # Hit obstacle (with slight range uncertainty)
                belief[y, x] = occ_val
                break
            else:
                belief[y, x] = free_val


class PerturbedExploreEnv(UnifiedExploreEnv):
    """
    Extends UnifiedExploreEnv with realistic robotic perturbations:
      - LiDAR range noise (sigma in meters) & beam dropout rate
      - Bounded odometry / localization drift on the *scanned belief* center
    True robot pose (cx, cy) tracks collision-free ground-truth execution while
    sensor scans use noisy/dropped rays and (optionally) shifted map registration.
    """

    def __init__(self, gt_map, reachable_mask, start_xy, sensor_range_cells=40,
                 max_dist_m=900.0, max_steps=260, auc_dist_ref_m=600.0,
                 lidar_sigma_m=0.0, lidar_drop=0.0, pose_drift_m=0.0, seed=0):
        self.lidar_sigma_cells = float(lidar_sigma_m) / CELL_SIZE
        self.lidar_drop = float(lidar_drop)
        self.pose_drift_cells = float(pose_drift_m) / CELL_SIZE
        self._rng = np.random.default_rng(seed + 7919)
        self._drift_x = 0.0
        self._drift_y = 0.0
        super().__init__(gt_map, reachable_mask, start_xy,
                         sensor_range_cells=sensor_range_cells,
                         max_dist_m=max_dist_m, max_steps=max_steps,
                         auc_dist_ref_m=auc_dist_ref_m)
        if self.lidar_sigma_cells > 0 or self.lidar_drop > 0:
            self.belief.fill(UNKNOWN)
            self._scan(seed_step=0)
            self.belief[self.cy, self.cx] = FREE
            self.explored_rate = self._calc_cov()
            self.curve = [(0.0, self.explored_rate)]

    def _scan(self, seed_step: int):
        # Update bounded random-walk localization error on observation center
        sx, sy = self.cx, self.cy
        if self.pose_drift_cells > 0:
            self._drift_x = float(np.clip(0.85 * self._drift_x + self._rng.normal(0.0, 0.45 * self.pose_drift_cells),
                                          -self.pose_drift_cells, self.pose_drift_cells))
            self._drift_y = float(np.clip(0.85 * self._drift_y + self._rng.normal(0.0, 0.45 * self.pose_drift_cells),
                                          -self.pose_drift_cells, self.pose_drift_cells))
            cand_x = int(np.clip(round(self.cx + self._drift_x), 0, self.w - 1))
            cand_y = int(np.clip(round(self.cy + self._drift_y), 0, self.h - 1))
            if self.gt[cand_y, cand_x] == FREE:
                sx, sy = cand_x, cand_y
        if self.lidar_sigma_cells > 0 or self.lidar_drop > 0:
            sensor_work_noisy_jit(sx, sy, self.sensor_range, self.belief, self.gt, self.n_rays,
                                  FREE, OCCUPIED, self.lidar_sigma_cells, self.lidar_drop, seed_step + 1)
            self.belief[self.cy, self.cx] = FREE
        else:
            sensor_work_jit(sx, sy, self.sensor_range, self.belief, self.gt, self.n_rays, FREE, OCCUPIED, 10)
            self.belief[self.cy, self.cx] = FREE

    def move_along_path(self, path, max_step_cells: int = STEP_CELLS):
        if not path or len(path) < 2:
            return 0.0, 0.0, np.zeros((self.h, self.w), dtype=bool)
        old_belief = self.belief.copy()
        old_cov = self.explored_rate
        acc = 0.0
        nx, ny = self.cx, self.cy
        for px, py in path[1:]:
            if self.gt[py, px] == OCCUPIED:
                break
            seg = float(np.hypot(px - nx, py - ny))
            if acc + seg > max_step_cells + 0.25 and acc > 0.0:
                break
            acc += seg
            nx, ny = px, py
            if acc >= max_step_cells:
                break
        moved_m = acc * self.cell_size
        self.cx, self.cy = int(nx), int(ny)
        self.travel_dist += moved_m
        self.steps += 1
        self._scan(seed_step=self.steps * 131 + int(self._rng.integers(1, 9999)))
        self.explored_rate = self._calc_cov()
        self.curve.append((self.travel_dist, self.explored_rate))
        self._update_milestones()
        key = (self.cx // 4, self.cy // 4)
        if key in self.visited_coarse:
            self.revisit_steps += 1
        self.visited_coarse.add(key)
        delta_cov = self.explored_rate - old_cov
        if moved_m > 0 and delta_cov < 0.002:
            self.low_gain_steps += 1
        self.pose_history.append((self.cx, self.cy))
        if len(self.pose_history) >= 4:
            p1, p2, p3, p4 = self.pose_history[-1], self.pose_history[-2], self.pose_history[-3], self.pose_history[-4]
            if np.hypot(p1[0] - p3[0], p1[1] - p3[1]) <= 3 and np.hypot(p2[0] - p4[0], p2[1] - p4[1]) <= 3:
                self.loop_count += 1
        revealed = (old_belief == UNKNOWN) & (self.belief != UNKNOWN)
        return moved_m, delta_cov, revealed


class CorruptPriorWrapper:
    """Flips unknown-cell predicted probabilities with fraction p_corr (smooth structured inversion)."""
    def __init__(self, base_pred, p_corr: float):
        self.base = base_pred
        self.p_corr = float(p_corr)

    def predict_arbitrary_map(self, belief, robot_xy, n_samples=4, n_steps=4, seed=0, marginal_only=True):
        pm, pe, sb = self.base.predict_arbitrary_map(belief, robot_xy, n_samples=n_samples, n_steps=n_steps,
                                                     seed=seed, marginal_only=marginal_only)
        if self.p_corr <= 0.0:
            return pm, pe, sb
        unk = (belief == UNKNOWN)
        pm_c = pm.copy()
        pe_c = pe.copy()
        sb_c = sb.copy() if sb is not None else None
        if self.p_corr >= 1.0:
            pm_c[unk] = 1.0 - pm_c[unk]
            pe_c[unk] = 1.0 - pe_c[unk]
            if sb_c is not None:
                sb_c[:, unk] = 1.0 - sb_c[:, unk]
        else:
            rng = np.random.default_rng(seed + 42)
            mask = gaussian_filter(rng.random(belief.shape).astype(np.float32), sigma=6.0)
            thr = np.quantile(mask[unk], 1.0 - self.p_corr) if unk.any() else 1.0
            flip = unk & (mask >= thr)
            pm_c[flip] = 1.0 - pm_c[flip]
            pe_c[flip] = 1.0 - pe_c[flip]
            if sb_c is not None:
                sb_c[:, flip] = 1.0 - sb_c[:, flip]
        return pm_c, pe_c, sb_c


def run_baseline_on_env(env, method, predictor=None, seed=0, record_curve=True, record_trace=False):
    hyst_state = {}
    rng = np.random.default_rng(seed + 17)
    traj = [(env.cx, env.cy)] if record_trace else None
    t_prior_list, t_plan_list, t_step_list = [], [], []
    done, reason = False, "max_steps"

    for step_idx in range(env.max_steps):
        if env.explored_rate >= 0.99:
            done, reason = True, "explored_99"
            break
        if env.travel_dist >= env.max_dist_m:
            reason = "max_dist"
            break

        ts0 = time.perf_counter()
        dist_map = env.get_dist_map()
        clusters = extract_frontier_clusters(env.belief, dist_map, min_cluster_size=2, max_clusters=24)
        if not clusters:
            done, reason = True, "no_frontier"
            break

        tp0 = time.perf_counter()
        prob_mean, samples_bin = None, None
        if method.startswith(("det_mappred", "mapex", "upen")):
            if isinstance(predictor, FlowLayoutPredictorV4):
                prob_mean, _, samples_bin = predictor.predict_arbitrary_map(
                    env.belief, (env.cx, env.cy), n_samples=4, n_steps=4,
                    seed=seed * 1000 + step_idx, marginal_only=method.startswith("det_mappred"),
                )
            elif isinstance(predictor, CorruptPriorWrapper):
                prob_mean, _, samples_bin = predictor.predict_arbitrary_map(
                    env.belief, (env.cx, env.cy), n_samples=4, n_steps=4,
                    seed=seed * 1000 + step_idx, marginal_only=method.startswith("det_mappred"),
                )
            elif isinstance(predictor, WGANPredictorWrapper):
                prob_mean, _, samples_bin = predictor.predict_arbitrary_map(
                    env.belief, (env.cx, env.cy), n_samples=4, seed=seed * 1000 + step_idx,
                )
            else:
                prob_mean, _, samples_bin = predictor.predict_arbitrary_map(
                    env.belief, (env.cx, env.cy), n_samples=3, seed=seed * 1000 + step_idx,
                )
        tp1 = time.perf_counter()

        if method == "nearest":
            goal = select_goal_nearest(env, dist_map, clusters)
        elif method == "ig_frontier":
            goal = select_goal_ig_frontier(env, dist_map, clusters)
        elif method == "ig_hector":
            goal = select_goal_ig_hector(env, dist_map, clusters)
        elif method == "global_tsp_hyst":
            goal = select_goal_global_tsp_hyst(env, dist_map, clusters, hyst_state)
        elif method == "nbvp_rrt":
            goal = select_goal_nbvp_rrt(env, dist_map, clusters, rng)
        elif method.startswith("det_mappred"):
            goal = select_goal_map_pred(env, dist_map, clusters, prob_mean, samples_bin, mode="det_mappred")
        elif method.startswith("mapex"):
            goal = select_goal_map_pred(env, dist_map, clusters, prob_mean, samples_bin, mode="mapex")
        elif method.startswith("upen"):
            goal = select_goal_map_pred(env, dist_map, clusters, prob_mean, samples_bin, mode="upen")
        else:
            raise ValueError(f"Unknown method: {method}")
        tp2 = time.perf_counter()

        path = trace_path_from_dist(dist_map, env.cx, env.cy, goal[0], goal[1])
        if len(path) < 2:
            g2 = select_goal_nearest(env, dist_map, clusters)
            path = trace_path_from_dist(dist_map, env.cx, env.cy, g2[0], g2[1])
        if len(path) < 2:
            done, reason = True, "no_path"
            break
        env.move_along_path(path, max_step_cells=STEP_CELLS)
        if record_trace:
            traj.append((env.cx, env.cy))
        t_prior_list.append((tp1 - tp0) * 1000.0)
        t_plan_list.append((tp2 - tp1) * 1000.0)
        t_step_list.append((time.perf_counter() - ts0) * 1000.0)
        if env.explored_rate >= 0.99:
            done, reason = True, "explored_99"
            break

    res = env.summary(done, reason, {
        "ms_step_mean": float(np.mean(t_step_list)) if t_step_list else 0.0,
        "ms_prior_mean": float(np.mean(t_prior_list)) if t_prior_list else 0.0,
        "ms_plan_mean": float(np.mean(t_plan_list)) if t_plan_list else 0.0,
    })
    if record_curve:
        res["curve"] = env.curve
    if record_trace:
        res["traj"] = np.array(traj, dtype=np.int32)
    return res


@ray.remote
class UnifiedV4Worker:
    def __init__(self, prior_type: str, ckpt_path: str = ""):
        torch.set_num_threads(1)
        self.prior_type = prior_type
        self.pred = None
        if prior_type == "flow_v4":
            self.pred = FlowLayoutPredictorV4(ckpt_path, device="cuda", use_bf16=True)
        elif prior_type == "wgan":
            self.pred = WGANPredictorWrapper(device="cuda")
        elif prior_type == "lama":
            self.pred = LaMaEnsembleWrapper(device="cuda", use_ensemble=True)

    def run_job(self, item, method: str, cfg=None, seed: int = 0,
                sensor_range_cells: int = 40, lidar_sigma_m: float = 0.0,
                lidar_drop: float = 0.0, pose_drift_m: float = 0.0,
                p_corrupt: float = 0.0, record_curve: bool = False,
                record_trace: bool = False, snapshot_cov=None):
        if item["dataset"] == "kth":
            gt, reach, st = load_kth_map(item["map_dir"], item["start_xy"])
            max_d, max_s, auc_r, b_cov = 1500.0, 480, 1200.0, 1000.0
        else:
            gt, reach, st = load_cogniplan_map(item["map_path"])
            max_d, max_s, auc_r, b_cov = 900.0, 260, 600.0, 250.0

        if lidar_sigma_m > 0 or lidar_drop > 0 or pose_drift_m > 0:
            env = PerturbedExploreEnv(gt, reach, st, sensor_range_cells=sensor_range_cells,
                                      max_dist_m=max_d, max_steps=max_s, auc_dist_ref_m=auc_r,
                                      lidar_sigma_m=lidar_sigma_m, lidar_drop=lidar_drop,
                                      pose_drift_m=pose_drift_m, seed=seed + item["idx"])
        else:
            env = UnifiedExploreEnv(gt, reach, st, sensor_range_cells=sensor_range_cells,
                                    max_dist_m=max_d, max_steps=max_s, auc_dist_ref_m=auc_r)

        pw = CorruptPriorWrapper(self.pred, p_corrupt) if (self.pred is not None and p_corrupt > 0.0) else self.pred
        if method.startswith("car_"):
            res = run_car_flow_v4(env, pw, cfg, seed=seed, record_curve=record_curve,
                                  record_trace=record_trace, snapshot_cov=snapshot_cov)
        else:
            res = run_baseline_on_env(env, method, predictor=pw, seed=seed,
                                      record_curve=record_curve, record_trace=record_trace)

        res["cov_at_budget"] = cov_at_budget(res.get("curve", env.curve), b_cov)
        res["map_name"] = item["map_name"]
        res["layout"] = item["layout"]
        res["idx"] = item["idx"]
        return res


def interp_curve(curve, grid):
    ds = np.array([c[0] for c in curve], dtype=np.float32)
    cs = np.array([c[1] for c in curve], dtype=np.float32)
    return np.interp(grid, ds, cs, left=cs[0], right=cs[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unified_ckpt", required=True)
    ap.add_argument("--synth_ckpt", required=True)
    ap.add_argument("--locked_cfg_json", required=True)
    ap.add_argument("--out_dir", default="runs/v4_locked")
    ap.add_argument("--mode", choices=["main", "decouple", "ablation", "robust", "traces", "all"], default="all")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    locked = json.load(open(args.locked_cfg_json))
    print("Loaded locked config:", locked, flush=True)
    t_items = build_items("test_150")
    k_items = build_items("kth_test")
    ray.init(ignore_reinit_error=True, logging_level="ERROR")

    def run_batch(pool, items, tag, method, cfg=None, split_name="test_150", **kw):
        t0 = time.perf_counter()
        nw = len(pool)
        res = ray.get([pool[i % nw].run_job.remote(it, method, cfg, 0, **kw) for i, it in enumerate(items)])
        for r in res:
            r["method"] = tag
            r["split"] = split_name
        df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("curve", "traj", "rho_hist", "bias_hist", "brier_hist", "mid_snap")} for r in res])
        print(f"  [{split_name:8s}] {tag:26s} | SR={df['success'].mean():.3f} Dist={df['travel_dist'].mean():7.2f} Lp={int(df['loop_count'].sum()):4d} CovB={df['cov_at_budget'].mean():.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)
        return df, res

    # --- 1. MAIN BENCHMARKS ---
    if args.mode in ("main", "all"):
        rows_t, rows_k = [], []
        g_syn = np.linspace(0, 600, 121)
        g_kth = np.linspace(0, 1500, 151)
        curve_dict = {"grid_test_150": g_syn, "grid_kth_test": g_kth}

        for ptype, ckpt, nw, ng, jobs in [
            ("none", "", 24, 0.0, [
                ("nearest", "nearest", None),
                ("ig_frontier", "ig_frontier", None),
                ("ig_hector", "ig_hector", None),
                ("nbvp_rrt", "nbvp_rrt", None),
                ("global_tsp_hyst", "global_tsp_hyst", None),
            ]),
            ("wgan", "", 18, 0.25, [("upen_wgan", "upen_wgan", None), ("mapex_wgan", "mapex_wgan", None)]),
            ("lama", "", 12, 0.45, [("mapex_lama", "mapex_lama", None)]),
            ("flow_v4", args.unified_ckpt, 21, 0.25, [("car_ours_flow", "car_ours_flow", locked)]),
        ]:
            pool = [UnifiedV4Worker.options(num_gpus=ng).remote(ptype, ckpt) for _ in range(nw)]
            for tag, m, cfg in jobs:
                dft, rest = run_batch(pool, t_items, tag, m, cfg, "test_150", record_curve=True)
                rows_t.append(dft)
                dfk, resk = run_batch(pool, k_items, tag, m, cfg, "kth_test", record_curve=True)
                rows_k.append(dfk)
                if tag in ("nearest", "global_tsp_hyst", "mapex_wgan", "mapex_lama", "car_ours_flow"):
                    mat_t = np.stack([interp_curve(r["curve"], g_syn) for r in rest])
                    curve_dict[f"test_150_{tag}_mean"] = mat_t.mean(0).astype(np.float32)
                    curve_dict[f"test_150_{tag}_std"] = mat_t.std(0).astype(np.float32)
                    mat_k = np.stack([interp_curve(r["curve"], g_kth) for r in resk])
                    curve_dict[f"kth_test_{tag}_mean"] = mat_k.mean(0).astype(np.float32)
                    curve_dict[f"kth_test_{tag}_std"] = mat_k.std(0).astype(np.float32)
            for w in pool: ray.kill(w)
            torch.cuda.empty_cache()

        pd.concat(rows_t, ignore_index=True).to_csv(f"{args.out_dir}/main_test150.csv", index=False)
        pd.concat(rows_k, ignore_index=True).to_csv(f"{args.out_dir}/main_kth_test.csv", index=False)
        np.savez_compressed(f"{args.out_dir}/curves_main_v4.npz", **curve_dict)
        print("SAVED main_test150.csv, main_kth_test.csv, curves_main_v4.npz", flush=True)

    # --- 2. ORTHOGONAL DECOUPLING (Table 4) ---
    if args.mode in ("decouple", "all"):
        rows_d = []
        # (a) Fixed unified FlowV4 prior, varying planner
        pool = [UnifiedV4Worker.options(num_gpus=0.25).remote("flow_v4", args.unified_ckpt) for _ in range(18)]
        for tag, m, cfg in [
            ("fixed_flow_det_mappred", "det_mappred_flow", None),
            ("fixed_flow_upen", "upen_flow", None),
            ("fixed_flow_mapex", "mapex_flow", None),
        ]:
            rows_d.append(run_batch(pool, t_items, tag, m, cfg, "test_150")[0])
            rows_d.append(run_batch(pool, k_items, tag, m, cfg, "kth_test")[0])
        for w in pool: ray.kill(w)
        torch.cuda.empty_cache()

        # (b) Fixed Ours planner, varying prior (WGAN, LaMa, FlowV4-Synth)
        for ptype, ckpt, nw, ng, tag in [
            ("wgan", "", 18, 0.25, "fixed_ours_wgan"),
            ("lama", "", 12, 0.45, "fixed_ours_lama"),
            ("flow_v4", args.synth_ckpt, 18, 0.25, "fixed_ours_flow_synth"),
        ]:
            pool = [UnifiedV4Worker.options(num_gpus=ng).remote(ptype, ckpt) for _ in range(nw)]
            rows_d.append(run_batch(pool, t_items, tag, "car_var", locked, "test_150")[0])
            rows_d.append(run_batch(pool, k_items, tag, "car_var", locked, "kth_test")[0])
            for w in pool: ray.kill(w)
            torch.cuda.empty_cache()
        pd.concat(rows_d, ignore_index=True).to_csv(f"{args.out_dir}/decouple_v4.csv", index=False)
        print("SAVED decouple_v4.csv", flush=True)

    # --- 3. GRANULAR w/o ABLATIONS (Table 6) ---
    if args.mode in ("ablation", "all"):
        # Uses ONLY flags enabled in locked config!
        ab_list = [("Full", dict(locked))]
        for flag, lbl in [
            ("use_prior", "wo_flow_prior"),
            ("use_calib", "wo_online_calib"),
            ("use_bias_shift", "wo_bias_shift"),
            ("use_hall_mem", "wo_hall_mem"),
            ("use_risk_voi", "wo_risk_voi"),
            ("use_standoff", "wo_standoff"),
            ("use_setcover", "wo_setcover"),
            ("use_wall_cost", "wo_wall_cost"),
            ("use_latency", "wo_latency_tour"),
            ("use_pocket", "wo_pocket"),
            ("use_hyst", "wo_hyst"),
            ("use_antiorbit", "wo_antiorbit"),
        ]:
            if locked.get(flag, False):
                c = dict(locked)
                c[flag] = False
                if flag == "use_prior":
                    c["use_calib"] = False
                ab_list.append((lbl, c))
        pool = [UnifiedV4Worker.options(num_gpus=0.25).remote("flow_v4", args.unified_ckpt) for _ in range(21)]
        rows_a = []
        for lbl, cfg in ab_list:
            rows_a.append(run_batch(pool, t_items, lbl, "car_ab", cfg, "test_150")[0])
            rows_a.append(run_batch(pool, k_items, lbl, "car_ab", cfg, "kth_test")[0])
        for w in pool: ray.kill(w)
        torch.cuda.empty_cache()
        pd.concat(rows_a, ignore_index=True).to_csv(f"{args.out_dir}/ablation_v4.csv", index=False)
        print("SAVED ablation_v4.csv", flush=True)

    # --- 4. REALISTIC ROBOTIC ROBUSTNESS (Table 7) ---
    if args.mode in ("robust", "all"):
        rows_r = []
        no_cal_cfg = dict(locked); no_cal_cfg["use_calib"] = False
        no_pri_cfg = dict(locked); no_pri_cfg["use_prior"] = False; no_pri_cfg["use_calib"] = False

        scenarios = [
            ("range_8m",    dict(sensor_range_cells=20)),
            ("range_12m",   dict(sensor_range_cells=30)),
            ("range_16m",   dict(sensor_range_cells=40)),
            ("lidar_mod",   dict(lidar_sigma_m=0.25, lidar_drop=0.20)),
            ("lidar_sev",   dict(lidar_sigma_m=0.50, lidar_drop=0.35)),
            ("pose_drift1", dict(pose_drift_m=0.6)),
            ("pose_drift2", dict(pose_drift_m=1.2)),
            ("prior_inv05", dict(p_corrupt=0.5)),
            ("prior_inv10", dict(p_corrupt=1.0)),
        ]
        pool_f = [UnifiedV4Worker.options(num_gpus=0.25).remote("flow_v4", args.unified_ckpt) for _ in range(21)]
        for sc_name, kw in scenarios:
            for tag, m, cfg in [
                ("car_ours_flow", "car_ours_flow", locked),
                ("car_no_calib", "car_no_calib", no_cal_cfg),
                ("car_no_prior", "car_no_prior", no_pri_cfg),
                ("mapex_flow", "mapex_flow", None),
                ("global_tsp_hyst", "global_tsp_hyst", None),
                ("nearest", "nearest", None),
            ]:
                if sc_name.startswith("prior_inv") and tag in ("global_tsp_hyst", "nearest", "car_no_prior"):
                    continue
                df, _ = run_batch(pool_f, t_items, f"{sc_name}__{tag}", m, cfg, "test_150", **kw)
                df["scenario"] = sc_name
                df["base_method"] = tag
                rows_r.append(df)
        for w in pool_f: ray.kill(w)
        torch.cuda.empty_cache()

        # Zero-shot synth->KTH domain shift test with vs w/o online logit-affine calibration
        pool_s = [UnifiedV4Worker.options(num_gpus=0.25).remote("flow_v4", args.synth_ckpt) for _ in range(14)]
        for tag, cfg in [("zs_ours_calib", locked), ("zs_ours_no_calib", no_cal_cfg)]:
            df, _ = run_batch(pool_s, k_items, f"zs_kth__{tag}", "car_zs", cfg, "kth_test")
            df["scenario"] = "zs_kth"
            df["base_method"] = tag
            rows_r.append(df)
        for w in pool_s: ray.kill(w)
        torch.cuda.empty_cache()

        pd.concat(rows_r, ignore_index=True).to_csv(f"{args.out_dir}/robustness_v4.csv", index=False)
        print("SAVED robustness_v4.csv", flush=True)

    # --- 5. TRACES, QUALITATIVE PREDICTION SNAPSHOTS & HARD CASE (Figs 1,3,4,5,7,9) ---
    if args.mode in ("traces", "all"):
        def pick_lay(lay, pref, fb=10):
            hits = [it for it in t_items if it["layout"] == lay and pref in it["map_name"]]
            if hits: return hits[0]
            all_l = [it for it in t_items if it["layout"] == lay]
            return all_l[min(fb, len(all_l) - 1)]

        hard_k = [it for it in k_items if "50015847" in it["map_name"]][0]
        reps = [
            ("room",    pick_lay("room", "room_19", 10)),
            ("tunnel",  pick_lay("tunnel", "tunnel_8", 10)),
            ("outdoor", pick_lay("outdoor", "outdoor_8", 10)),
            ("kth_ok",  [it for it in k_items if "50052753" in it["map_name"]][0]),
            ("kth_hard", hard_k),
        ]
        save_npz = {}
        meta = {}
        for tag, it in reps:
            meta[f"{tag}_name"] = it["map_name"]
            gt, reach, st = load_kth_map(it["map_dir"], it["start_xy"]) if it["dataset"] == "kth" else load_cogniplan_map(it["map_path"])
            save_npz[f"{tag}_gt"] = gt
            save_npz[f"{tag}_start"] = np.array(st, dtype=np.int32)

        for ptype, ckpt, jobs in [
            ("none", "", [(tag, it, "nearest", None) for tag, it in reps] + [(tag, it, "global_tsp_hyst", None) for tag, it in reps]),
            ("wgan", "", [(tag, it, "mapex_wgan", None) for tag, it in reps]),
            ("lama", "", [(tag, it, "mapex_lama", None) for tag, it in reps]),
            ("flow_v4", args.unified_ckpt, [(tag, it, "car_ours_flow", locked) for tag, it in reps]),
        ]:
            nw = min(len(jobs), 7)
            pool = [UnifiedV4Worker.options(num_gpus=(0.0 if ptype == "none" else 0.30)).remote(ptype, ckpt) for _ in range(nw)]
            res = ray.get([pool[i % nw].run_job.remote(it, m, cfg, 0, record_trace=True, snapshot_cov=(0.35 if m == "car_ours_flow" else None))
                           for i, (tag, it, m, cfg) in enumerate(jobs)])
            for (tag, it, m, cfg), r in zip(jobs, res):
                save_npz[f"{tag}_{m}_traj"] = r["traj"]
                meta[f"{tag}_{m}_sum"] = {
                    "dist": float(r["travel_dist"]), "cov": float(r["explored_rate"]),
                    "sr": int(r["success"]), "loops": int(r["loop_count"]),
                    "reason": str(r["termination_reason"]),
                }
                if m == "car_ours_flow":
                    save_npz[f"{tag}_rho"] = r["rho_hist"]
                    save_npz[f"{tag}_bias"] = r["bias_hist"]
                    save_npz[f"{tag}_brier"] = r["brier_hist"]
                    if r.get("mid_snap") is not None:
                        ms = r["mid_snap"]
                        save_npz[f"{tag}_mid_belief"] = ms["belief"]
                        save_npz[f"{tag}_mid_p_raw"] = ms["p_raw"]
                        save_npz[f"{tag}_mid_p_cal"] = ms["p_cal"]
                        meta[f"{tag}_mid_info"] = {"step": ms["step"], "tau": ms["tau"], "bias": ms["bias"], "cov": ms["cov"]}
            for w in pool: ray.kill(w)
            torch.cuda.empty_cache()

        np.savez_compressed(f"{args.out_dir}/traces_v4.npz", **save_npz)
        with open(f"{args.out_dir}/traces_v4.json", "w") as f:
            json.dump(meta, f, indent=2)
        print("SAVED traces_v4.npz & traces_v4.json", flush=True)

    ray.shutdown()
    print("UNIFIED V4 EVAL COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
