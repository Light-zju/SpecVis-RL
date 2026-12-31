import argparse
import csv
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import ray
import torch
from numba import njit
from scipy.ndimage import gaussian_filter, label as ndi_label

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unified_sim import (
    CELL_SIZE, FREE, OCCUPIED, UNKNOWN, SENSOR_RANGE_CELLS, STEP_CELLS,
    UnifiedExploreEnv, load_cogniplan_map, load_kth_map,
    extract_frontier_clusters, trace_path_from_dist,
    dijkstra_weighted_jit,
    compute_raycast_gain_jit, compute_prob_raycast_gain_jit,
)
from planners_baselines import select_goal_nearest, build_items, WGANPredictorWrapper
from flow_prior import FlowLayoutPredictor


@njit(cache=True)
def _held_karp_latency_jit(d_start, pair_dist, weights, pocket_bonus, omega_lat):
    """
    Exact Held-Karp DP minimizing:
        J(pi) = L_M(pi) + omega_lat * sum_k w_{pi_k} L_k(pi) - pocket_bonus[pi_1]
    using the exact summation-by-parts identity:
        edge_cost(mask, u -> v) = (1 + omega_lat * W_rem(mask)) * d(u, v)
    """
    m = len(d_start)
    full_mask = (1 << m) - 1
    n_masks = 1 << m

    # Precompute remaining weight for every visited mask
    w_rem = np.empty(n_masks, dtype=np.float64)
    w_rem[0] = 1.0
    for mask in range(1, n_masks):
        lsb = mask & (-mask)
        idx = 0
        tmp = lsb
        while tmp > 1:
            tmp >>= 1
            idx += 1
        w_rem[mask] = w_rem[mask ^ lsb] - weights[idx]

    INF = 1e18
    dp = np.full((n_masks, m), INF, dtype=np.float64)
    parent = np.full((n_masks, m), -1, dtype=np.int32)

    start_mult = 1.0 + omega_lat * 1.0
    for i in range(m):
        dp[1 << i, i] = start_mult * d_start[i] - pocket_bonus[i]

    for mask in range(1, n_masks):
        mult = 1.0 + omega_lat * w_rem[mask]
        for last in range(m):
            if (mask & (1 << last)) == 0:
                continue
            cur = dp[mask, last]
            if cur >= INF * 0.5:
                continue
            for nxt in range(m):
                if (mask & (1 << nxt)) != 0:
                    continue
                nm = mask | (1 << nxt)
                cand = cur + mult * pair_dist[last, nxt]
                if cand < dp[nm, nxt]:
                    dp[nm, nxt] = cand
                    parent[nm, nxt] = last

    best_last = 0
    best_val = dp[full_mask, 0]
    for i in range(1, m):
        if dp[full_mask, i] < best_val:
            best_val = dp[full_mask, i]
            best_last = i

    order = np.empty(m, dtype=np.int32)
    mask = full_mask
    cur = best_last
    for pos in range(m - 1, -1, -1):
        order[pos] = cur
        p = parent[mask, cur]
        mask = mask ^ (1 << cur)
        cur = p
    return order


@njit(cache=True)
def _eval_latency_obj_jit(order, d_start, pair_dist, weights, pocket_bonus, omega_lat):
    m = len(order)
    w_rem = 1.0
    total = 0.0
    prev = -1
    for k in range(m):
        u = order[k]
        d = d_start[u] if k == 0 else pair_dist[prev, u]
        total += (1.0 + omega_lat * w_rem) * d
        if k == 0:
            total -= pocket_bonus[u]
        w_rem -= weights[u]
        prev = u
    return total


def solve_info_latency_tour(dist_from_start: np.ndarray, pair_dist: np.ndarray,
                            voi_weights: np.ndarray, pocket_bonus: np.ndarray,
                            omega_lat: float = 1.2):
    """
    Solve Information-Weighted Belief-Space Latency Tour:
        min_pi  L_M(pi) + omega_lat * sum_{k=1}^M w_{pi_k} L_k(pi) - Phi_pocket(pi_1)
    Exact Held-Karp DP for M <= 11; multi-start greedy + 2-opt directly on J(pi) for M > 11.
    """
    m = len(dist_from_start)
    if m == 0:
        return []
    if m == 1:
        return [0]
    d_start = np.asarray(dist_from_start, dtype=np.float64)
    pair = np.asarray(pair_dist, dtype=np.float64)
    w = np.maximum(1e-6, np.asarray(voi_weights, dtype=np.float64))
    w = w / w.sum()
    pb = np.asarray(pocket_bonus, dtype=np.float64)

    if m <= 11:
        order = _held_karp_latency_jit(d_start, pair, w, pb, float(omega_lat))
        return [int(x) for x in order]

    # Multi-start greedy minimizing incremental latency cost + 2-opt on exact J(pi)
    init_scores = (1.0 + omega_lat) * d_start - pb - 12.0 * omega_lat * w * m
    starts = np.argsort(init_scores)[: min(6, m)]
    best_order = None
    best_obj = 1e18
    for s0 in starts:
        rem = list(range(m))
        rem.remove(int(s0))
        order = [int(s0)]
        while rem:
            last = order[-1]
            # Favor closer and higher-VoI nodes next
            nxt = min(rem, key=lambda j: pair[last, j] / (1.0 + omega_lat * w[j] * m))
            order.append(nxt)
            rem.remove(nxt)
        order_arr = np.array(order, dtype=np.int32)
        cur_obj = _eval_latency_obj_jit(order_arr, d_start, pair, w, pb, float(omega_lat))
        # 2-opt optimizing exact J(pi)
        for _ in range(15):
            improved = False
            for i in range(m - 1):
                for j in range(i + 1, m):
                    cand = order_arr.copy()
                    cand[i : j + 1] = order_arr[i : j + 1][::-1]
                    c_obj = _eval_latency_obj_jit(cand, d_start, pair, w, pb, float(omega_lat))
                    if c_obj + 1e-6 < cur_obj:
                        order_arr = cand
                        cur_obj = c_obj
                        improved = True
            if not improved:
                break
        if cur_obj < best_obj:
            best_obj = cur_obj
            best_order = order_arr
    return [int(x) for x in best_order]


class OnlineBeliefCalibrator:
    """
    Tracks online Brier surprise and false-free hallucination rate on newly revealed cells
    to adaptively calibrate global prior trust rho_t in [rho_min, 1.0] plus local hallucination memory.
    """

    def __init__(self, shape, ewma_alpha=0.25, beta_e=6.0, beta_h=3.0, e_ref=0.14, h_ref=0.18,
                 rho_min=0.10, mem_decay=0.88, mem_sigma=6.0, enabled=True):
        self.h, self.w = shape
        self.ewma_alpha = ewma_alpha
        self.beta_e = beta_e
        self.beta_h = beta_h
        self.e_ref = e_ref
        self.h_ref = h_ref
        self.rho_min = rho_min
        self.mem_decay = mem_decay
        self.mem_sigma = mem_sigma
        self.enabled = enabled

        self.prev_prob = None
        self.e_bar = e_ref
        self.h_bar = h_ref
        self.rho = 1.0
        self.hall_mem = np.zeros((self.h, self.w), dtype=np.float32)
        self.history_rho = []
        self.history_brier = []

    def update(self, revealed_mask: np.ndarray, true_belief: np.ndarray):
        if not self.enabled or self.prev_prob is None:
            self.history_rho.append(self.rho)
            return self.rho

        self.hall_mem *= self.mem_decay
        m = revealed_mask & ((true_belief == FREE) | (true_belief == OCCUPIED))
        if int(m.sum()) >= 20:
            y = (true_belief[m] == FREE).astype(np.float32)
            p = np.clip(self.prev_prob[m], 0.0, 1.0)
            brier = float(np.mean((p - y) ** 2))
            occ_m = y < 0.5
            h_rate = float(np.mean(p[occ_m] > 0.5)) if occ_m.sum() >= 5 else self.h_bar
            self.e_bar = (1.0 - self.ewma_alpha) * self.e_bar + self.ewma_alpha * brier
            self.h_bar = (1.0 - self.ewma_alpha) * self.h_bar + self.ewma_alpha * h_rate
            penalty = self.beta_e * max(0.0, self.e_bar - self.e_ref) + self.beta_h * max(0.0, self.h_bar - self.h_ref)
            self.rho = float(np.clip(np.exp(-penalty), self.rho_min, 1.0))
            self.history_brier.append(brier)

            ff = m & (true_belief == OCCUPIED) & (self.prev_prob > 0.58)
            if ff.any():
                spike = gaussian_filter(ff.astype(np.float32), sigma=self.mem_sigma)
                if spike.max() > 1e-6:
                    spike = spike / spike.max()
                self.hall_mem = np.clip(self.hall_mem + 0.8 * spike, 0.0, 2.5)

        self.history_rho.append(self.rho)
        return self.rho

    def calibrate(self, raw_prob: np.ndarray, belief: np.ndarray):
        self.prev_prob = raw_prob.copy()
        if not self.enabled:
            return raw_prob.copy(), np.ones_like(raw_prob, dtype=np.float32)
        loc_trust = self.rho * np.exp(-self.hall_mem)
        p_cal = loc_trust * raw_prob + (1.0 - loc_trust) * 0.5
        p_cal[belief == FREE] = 1.0
        p_cal[belief == OCCUPIED] = 0.0
        return p_cal.astype(np.float32), loc_trust.astype(np.float32)


def estimate_pocket_closure(clusters, belief, p_cal, pocket_scale=14.0):
    """
    Estimate topological pocket area & dead-end closure bonus behind each frontier.
    Small bounded pockets nearby are prioritized immediately to avoid cross-map backtracking.
    """
    m = len(clusters)
    areas = np.zeros(m, dtype=np.float32)
    bonuses = np.zeros(m, dtype=np.float32)
    if m == 0 or pocket_scale <= 0.0:
        return areas, bonuses

    unk = (belief == UNKNOWN)
    pred_free_unk = unk & (p_cal >= 0.45)
    lab, nlab = ndi_label(pred_free_unk, structure=np.ones((3, 3), dtype=int))
    if nlab == 0:
        return areas, bonuses
    comp_sizes = np.bincount(lab.ravel())
    max_comp = float(comp_sizes[1:].max()) if len(comp_sizes) > 1 else 1.0

    h, w = belief.shape
    for i, c in enumerate(clusters):
        cx, cy = c["xy"]
        y0, y1 = max(0, cy - 3), min(h, cy + 4)
        x0, x1 = max(0, cx - 3), min(w, cx + 4)
        ids = lab[y0:y1, x0:x1]
        ids = ids[ids > 0]
        if len(ids) == 0:
            areas[i] = float(c["size"])
            is_local = True
        else:
            uid = np.unique(ids)
            tot_area = float(sum(comp_sizes[u] for u in uid))
            areas[i] = tot_area
            is_local = (tot_area <= 380.0) and (tot_area <= 0.28 * max_comp or len(clusters) <= 6)
        if is_local:
            d_m = c["dist_cells"] * CELL_SIZE
            bonuses[i] = pocket_scale * np.exp(-d_m / 24.0)
    return areas, bonuses


class ConstPriorWrapper:
    """Neutral constant prior for Euclidean/observed-space tour ablation (no learned prior)."""

    def __init__(self, p_val: float = 0.96):
        self.p_val = float(p_val)

    def predict_arbitrary_map(self, belief_map: np.ndarray, robot_cell_xy, **kwargs):
        p = np.full(belief_map.shape, self.p_val, dtype=np.float32)
        p[belief_map == FREE] = 1.0
        p[belief_map == OCCUPIED] = 0.0
        return p, p, None


def run_car_flow_episode(
    gt, reachable, start_xy, predictor, cfg: dict, seed: int = 0,
    max_dist_m: float = 900.0, max_steps: int = 260, auc_dist_ref_m: float = 600.0,
):
    env = UnifiedExploreEnv(gt, reachable, start_xy, max_dist_m=max_dist_m, max_steps=max_steps, auc_dist_ref_m=auc_dist_ref_m)
    calib = OnlineBeliefCalibrator(
        (env.h, env.w),
        ewma_alpha=cfg.get("ewma_alpha", 0.25),
        beta_e=cfg.get("beta_e", 6.0),
        beta_h=cfg.get("beta_h", 3.0),
        e_ref=cfg.get("e_ref", 0.16),
        h_ref=cfg.get("h_ref", 0.22),
        rho_min=cfg.get("rho_min", 0.10),
        enabled=cfg.get("use_calib", True),
    )

    use_risk_pocket = cfg.get("use_risk_pocket", True)
    use_global_tour = cfg.get("use_global_tour", True)
    lam_risk = cfg.get("lam_risk", 0.35)
    gamma_b = cfg.get("gamma_b", 0.2)
    lam_auc = cfg.get("lam_auc", 2.0)
    pocket_scale = cfg.get("pocket_scale", 8.0)
    hyst_ratio = cfg.get("hyst_ratio", 0.15)
    n_samples = cfg.get("n_samples", 4)
    n_steps = cfg.get("n_steps", 4)
    replan_hyst_goal = None

    t_prior_list, t_plan_list, t_step_list = [], [], []
    done = False
    reason = "max_steps"

    for step_idx in range(max_steps):
        if env.explored_rate >= 0.99:
            done = True
            reason = "explored_99"
            break
        if env.travel_dist >= max_dist_m:
            reason = "max_dist"
            break

        ts0 = time.perf_counter()
        dist_map = env.get_dist_map()
        clusters = extract_frontier_clusters(env.belief, dist_map, min_cluster_size=2, max_clusters=20)
        if not clusters:
            done = True
            reason = "no_frontier"
            break

        tp0 = time.perf_counter()
        raw_prob, _, samples_bin = predictor.predict_arbitrary_map(
            env.belief, (env.cx, env.cy), n_samples=n_samples, n_steps=n_steps,
            seed=seed * 1000 + step_idx,
            marginal_only=(cfg.get("prior", "flow") == "flow"),
        )
        p_cal, _ = calib.calibrate(raw_prob, env.belief)
        rho = calib.rho
        tp1 = time.perf_counter()

        m = len(clusters)
        unk_mask = (env.belief == UNKNOWN).astype(np.uint8)
        obs_occ = (env.belief == OCCUPIED).astype(np.uint8)

        # 1. Risk-adjusted Value-of-Information weights w_i
        voi_scores = np.zeros(m, dtype=np.float32)
        for i, c in enumerate(clusters):
            cx, cy = c["xy"]
            g_obs = compute_raycast_gain_jit(cx, cy, obs_occ, unk_mask, env.sensor_range, n_rays=72, max_collision=1, stop_on_unknown=True)
            if use_risk_pocket:
                exp_unk, exp_var = compute_prob_raycast_gain_jit(cx, cy, p_cal, unk_mask, env.sensor_range, n_rays=72)
                # Zero-jitter analytical risk-adjusted VoI: E[IG] - lam_risk * sqrt(Var[IG])
                g_pred = max(0.0, float(exp_unk - lam_risk * np.sqrt(max(0.0, exp_var))))
                voi_scores[i] = max(0.1, float(rho * g_pred + (1.0 - rho) * g_obs))
            else:
                # Ablation: optimistic mean prediction without risk penalty or observed fallback
                occ_pred = (p_cal < 0.5).astype(np.uint8)
                g_pred = compute_raycast_gain_jit(cx, cy, occ_pred, unk_mask, env.sensor_range, n_rays=72, max_collision=1, stop_on_unknown=False)
                voi_scores[i] = max(0.1, float(g_pred))

        a_free = float((env.belief == FREE).sum())
        tot_voi = float(voi_scores.sum())
        u_hat = tot_voi / max(1.0, a_free + tot_voi)
        omega_eff = lam_auc * u_hat
        voi_w = voi_scores / max(1e-6, tot_voi)
        voi_norm = voi_scores / max(1e-6, float(voi_scores.max()))

        if use_risk_pocket:
            _, pocket_bonus = estimate_pocket_closure(clusters, env.belief, p_cal, pocket_scale=pocket_scale)
        else:
            pocket_bonus = np.zeros(m, dtype=np.float32)

        d_start = np.array([c["dist_cells"] for c in clusters], dtype=np.float64)

        if not use_global_tour or m == 1:
            # Greedy 1-step ablation (no global belief-space latency tour)
            scores = (1.0 + omega_eff * 20.0) * voi_norm + (pocket_bonus / 10.0) - (d_start / 30.0)
            best_idx = int(np.argmax(scores))
            goal = clusters[best_idx]["xy"]
        else:
            if m > 14:
                # Guarantee nearest 10 frontiers are never dropped + top-4 remaining by VoI
                by_d = list(np.argsort(d_start))
                keep = by_d[:10] + sorted(by_d[10:], key=lambda k: -voi_scores[k])[:4]
                clusters = [clusters[k] for k in keep]
                d_start = d_start[keep]
                voi_scores = voi_scores[keep]
                voi_w = voi_scores / max(1e-6, float(voi_scores.sum()))
                voi_norm = voi_scores / max(1e-6, float(voi_scores.max()))
                pocket_bonus = pocket_bonus[keep]
                m = len(clusters)

            # Smooth bounded belief-space traversability cost: [1.0, 1.0 + gamma_b]
            belief_cost = np.full((env.h, env.w), 1e9, dtype=np.float32)
            belief_cost[env.belief == FREE] = 1.0
            unk_idx = env.belief == UNKNOWN
            belief_cost[unk_idx] = 1.0 + gamma_b * (1.0 - p_cal[unk_idx])

            pair = np.zeros((m, m), dtype=np.float64)
            for i in range(m):
                di = dijkstra_weighted_jit(belief_cost, clusters[i]["xy"][0], clusters[i]["xy"][1])
                for j in range(i + 1, m):
                    gx, gy = clusters[j]["xy"]
                    d = float(di[gy, gx])
                    if d >= 1e8:
                        d = float(np.hypot(clusters[i]["xy"][0] - gx, clusters[i]["xy"][1] - gy)) * (1.0 + gamma_b)
                    pair[i, j] = pair[j, i] = d

            # Exact Information-Weighted Belief-Space Latency Tour (observable omega_eff)
            order = solve_info_latency_tour(d_start, pair, voi_w, pocket_bonus, omega_lat=omega_eff)
            best_idx = order[0]
            goal = clusters[best_idx]["xy"]

            # Goal-commitment hysteresis preventing tie-break oscillation
            if replan_hyst_goal is not None and hyst_ratio > 0:
                prev_matches = [
                    i for i, c in enumerate(clusters)
                    if np.hypot(c["xy"][0] - replan_hyst_goal[0], c["xy"][1] - replan_hyst_goal[1]) <= 7.0
                ]
                if prev_matches:
                    pi = prev_matches[0]
                    if pi != best_idx:
                        c_best = (1.0 + omega_eff) * d_start[best_idx] - pocket_bonus[best_idx] - 20.0 * omega_eff * voi_w[best_idx] * m
                        c_prev = (1.0 + omega_eff) * d_start[pi] - pocket_bonus[pi] - 20.0 * omega_eff * voi_w[pi] * m
                        if c_prev <= c_best + max(8.0, hyst_ratio * max(12.0, d_start[best_idx])):
                            goal = clusters[pi]["xy"]

        replan_hyst_goal = goal
        tp2 = time.perf_counter()

        path = trace_path_from_dist(dist_map, env.cx, env.cy, goal[0], goal[1])
        if len(path) < 2:
            g2 = select_goal_nearest(env, dist_map, clusters)
            path = trace_path_from_dist(dist_map, env.cx, env.cy, g2[0], g2[1])
        if len(path) < 2:
            done = True
            reason = "no_path"
            break

        _, _, revealed = env.move_along_path(path, max_step_cells=STEP_CELLS)
        calib.update(revealed, env.belief)

        t_prior_list.append((tp1 - tp0) * 1000.0)
        t_plan_list.append((tp2 - tp1) * 1000.0)
        t_step_list.append((time.perf_counter() - ts0) * 1000.0)

        if env.explored_rate >= 0.99:
            done = True
            reason = "explored_99"
            break

    return env.summary(done, reason, {
        "ms_step_mean": float(np.mean(t_step_list)) if t_step_list else 0.0,
        "ms_prior_mean": float(np.mean(t_prior_list)) if t_prior_list else 0.0,
        "ms_plan_mean": float(np.mean(t_plan_list)) if t_plan_list else 0.0,
        "rho_mean": float(np.mean(calib.history_rho)) if calib.history_rho else 1.0,
        "rho_min_obs": float(np.min(calib.history_rho)) if calib.history_rho else 1.0,
        "brier_online_mean": float(np.mean(calib.history_brier)) if calib.history_brier else np.nan,
    })


def get_variant_cfg(variant: str, flow_ckpt: str, lam_auc: float = 2.0, gamma_b: float = 0.2,
                    pocket_scale: float = 8.0, n_samples: int = 4, n_steps: int = 4,
                    e_ref: float = 0.16, h_ref: float = 0.22):
    base = {
        "prior": "flow", "flow_ckpt": flow_ckpt, "n_samples": n_samples, "n_steps": n_steps,
        "use_calib": True, "use_risk_pocket": True, "use_global_tour": True,
        "ewma_alpha": 0.25, "beta_e": 6.0, "beta_h": 3.0, "e_ref": e_ref, "h_ref": h_ref, "rho_min": 0.10,
        "lam_risk": 0.35, "gamma_b": gamma_b, "lam_auc": lam_auc,
        "pocket_scale": pocket_scale, "hyst_ratio": 0.15,
    }
    if variant == "car_flow_full":
        return base
    if variant == "abl_wgan_prior":
        c = dict(base); c["prior"] = "wgan"; c["n_samples"] = 4; return c
    if variant == "car_lama_full":
        c = dict(base); c["prior"] = "lama"; c["n_samples"] = 3; return c
    if variant == "car_lama_no_calib":
        c = dict(base); c["prior"] = "lama"; c["n_samples"] = 3; c["use_calib"] = False; return c
    if variant == "abl_no_calib":
        c = dict(base); c["use_calib"] = False; return c
    if variant == "abl_no_risk_pocket":
        c = dict(base); c["use_risk_pocket"] = False; return c
    if variant == "abl_no_global_tour":
        c = dict(base); c["use_global_tour"] = False; return c
    if variant == "abl_no_prior_euclid":
        c = dict(base); c["prior"] = "const"; c["use_calib"] = False; c["gamma_b"] = 0.0; c["n_samples"] = 1; c["n_steps"] = 1; return c
    raise ValueError(f"Unknown variant: {variant}")


@ray.remote(num_cpus=1)
class CarFlowWorker:
    def __init__(self, variant: str, cfg: dict, device: str):
        torch.set_num_threads(1)
        self.variant = variant
        self.cfg = cfg
        if cfg["prior"] == "flow":
            self.predictor = FlowLayoutPredictor(cfg["flow_ckpt"], device=device)
        elif cfg["prior"] == "lama":
            from lama_prior import LaMaEnsembleWrapper
            self.predictor = LaMaEnsembleWrapper(device=device, use_ensemble=True)
        elif cfg["prior"] == "const":
            self.predictor = ConstPriorWrapper(0.96)
        else:
            self.predictor = WGANPredictorWrapper(device=device)

    def run_task(self, item):
        if item["dataset"] == "synth":
            gt, reach, start = load_cogniplan_map(item["map_path"])
            max_dist, max_steps, auc_ref = 900.0, 260, 600.0
        else:
            gt, reach, start = load_kth_map(item["map_dir"], item["start_xy"], ds=4)
            max_dist, max_steps, auc_ref = 1600.0, 460, 1000.0
        res = run_car_flow_episode(
            gt, reach, start, self.predictor, self.cfg, seed=item["idx"],
            max_dist_m=max_dist, max_steps=max_steps, auc_dist_ref_m=auc_ref
        )
        res["method"] = self.variant
        res["idx"] = item["idx"]
        res["layout"] = item["layout"]
        res["map_name"] = item["map_name"]
        return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=["val_150", "test_150", "kth_dev", "kth_test"])
    parser.add_argument("--variants", default="car_flow_full,abl_wgan_prior,abl_no_calib,abl_no_risk_pocket,abl_no_global_tour")
    parser.add_argument("--flow_ckpt", default="runs/flow_prior_v2/best.pt")
    parser.add_argument("--lam_auc", type=float, default=2.0)
    parser.add_argument("--gamma_b", type=float, default=0.2)
    parser.add_argument("--pocket_scale", type=float, default=8.0)
    parser.add_argument("--n_samples", type=int, default=4)
    parser.add_argument("--n_steps", type=int, default=4)
    parser.add_argument("--e_ref", type=float, default=0.16)
    parser.add_argument("--h_ref", type=float, default=0.22)
    parser.add_argument("--tag", default="")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out_csv", required=True)
    args = parser.parse_args()

    items = build_items(args.split)
    if args.limit > 0:
        items = items[: args.limit]
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)

    ray.init(ignore_reinit_error=True, logging_level="ERROR")
    all_rows = []
    for v in variants:
        cfg = get_variant_cfg(
            v, args.flow_ckpt, lam_auc=args.lam_auc, gamma_b=args.gamma_b,
            pocket_scale=args.pocket_scale, n_samples=args.n_samples, n_steps=args.n_steps,
            e_ref=args.e_ref, h_ref=args.h_ref,
        )
        mname = f"{v}{args.tag}" if args.tag else v
        nw = min(args.num_workers, len(items))
        gpu_frac = 0.0 if cfg["prior"] == "const" else min(0.06, 0.9 / max(1, nw))
        t0 = time.perf_counter()
        print(f"=== Running {mname} on {args.split} (n={len(items)}, lam={args.lam_auc}, gb={args.gamma_b}, pk={args.pocket_scale}, ns={cfg['n_samples']}, st={cfg['n_steps']}) ===", flush=True)
        WCls = CarFlowWorker.options(num_gpus=gpu_frac)
        workers = [WCls.remote(v, cfg, args.device) for _ in range(nw)]
        pending, nxt, rows = {}, 0, []
        for wid, w in enumerate(workers):
            if nxt < len(items):
                pending[w.run_task.remote(items[nxt])] = wid
                nxt += 1
        while pending:
            done_f, _ = ray.wait(list(pending.keys()), num_returns=1)
            for f in done_f:
                wid = pending.pop(f)
                r = ray.get(f)
                r["method"] = mname
                rows.append(r)
                if len(rows) % 30 == 0 or len(rows) == len(items):
                    print(f"  [{mname}] {len(rows)}/{len(items)} done ({time.perf_counter()-t0:.1f}s)", flush=True)
                if nxt < len(items):
                    pending[workers[wid].run_task.remote(items[nxt])] = wid
                    nxt += 1
        for w in workers:
            ray.kill(w)
        rows.sort(key=lambda r: r["idx"])
        all_rows.extend(rows)
        sr = np.mean([r["success"] for r in rows])
        td = np.mean([r["travel_dist"] for r in rows])
        std = np.std([r["travel_dist"] for r in rows])
        auc = np.mean([r["cov_auc"] for r in rows])
        cov = np.mean([r["explored_rate"] for r in rows])
        loops = sum(r["loop_count"] for r in rows)
        rho = np.mean([r["rho_mean"] for r in rows])
        ms = np.mean([r["ms_step_mean"] for r in rows])
        print(f"  DONE {mname:24s}: SR={sr:.3f} Dist={td:.2f}+/-{std:.2f} AUC={auc:.4f} Cov={cov:.4f} Loops={loops:4d} rho={rho:.3f} ms/st={ms:.1f} wall={time.perf_counter()-t0:.1f}s", flush=True)

    ray.shutdown()
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"Saved {len(all_rows)} rows to {args.out_csv}", flush=True)


if __name__ == "__main__":
    main()
