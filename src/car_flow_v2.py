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
from car_flow_planner import (
    OnlineBeliefCalibrator, estimate_pocket_closure,
    solve_info_latency_tour, _eval_latency_obj_jit,
)


@njit(cache=True)
def _obs_los_jit(x0, y0, x1, y1, belief, free_val, occ_val):
    """True iff straight line between (x0, y0) and (x1, y1) crosses only observed FREE cells."""
    h, w = belief.shape
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    x = x0
    y = y0
    sx = 1 if x1 > x0 else -1
    sy = 1 if y1 > y0 else -1
    err = dx - dy
    while True:
        if x < 0 or x >= w or y < 0 or y >= h:
            return False
        if (x != x1 or y != y1) and belief[y, x] != free_val:
            return False
        if x == x1 and y == y1:
            return True
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy


@njit(cache=True)
def _ray_footprint_jit(cx, cy, p_cal, unk_mask, sensor_range, n_rays, coarse_stride, ch, cw, out_buf, out_gain_buf):
    """
    Compute coarse probabilistic visibility footprint of viewpoint (cx, cy) over unknown cells
    using survival transmission T(r) along n_rays. Writes into preallocated out_buf[ch*cw].
    Returns (exp_unk_gain, exp_var_gain).
    """
    h, w = p_cal.shape
    exp_unk = 0.0
    exp_var = 0.0
    for i in range(n_rays):
        ang = 2.0 * np.pi * i / n_rays
        dx = np.cos(ang)
        dy = np.sin(ang)
        x = float(cx)
        y = float(cy)
        trans = 1.0
        for r in range(1, sensor_range + 1):
            x += dx
            y += dy
            ix = int(round(x))
            iy = int(round(y))
            if ix < 0 or ix >= w or iy < 0 or iy >= h:
                break
            p = p_cal[iy, ix]
            if unk_mask[iy, ix] == 1:
                w_r = float(r) * 0.1
                exp_unk += trans * w_r
                exp_var += trans * (p * (1.0 - p)) * w_r
                ci = (iy // coarse_stride) * cw + (ix // coarse_stride)
                if trans > out_buf[ci]:
                    out_buf[ci] = trans
                out_gain_buf[ci] = 1.0
            trans *= p
            if trans < 0.08:
                break
    return exp_unk, exp_var


@njit(cache=True)
def _compute_capture_ratio_jit(cand_cov, base_cov, base_sum):
    if base_sum < 1e-6:
        return 0.0
    inter = 0.0
    for k in range(len(base_cov)):
        b = base_cov[k]
        if b > 0.0:
            c = cand_cov[k]
            inter += c if c < b else b
    return inter / base_sum


@njit(cache=True)
def _compute_target_footprint_jit(fx, fy, p_cal, unk_mask, sensor_range, n_rays, coarse_stride, ch, cw, out_buf):
    """Target unknown footprint visible from frontier (fx, fy) itself."""
    h, w = p_cal.shape
    total = 0.0
    for i in range(n_rays):
        ang = 2.0 * np.pi * i / n_rays
        dx = np.cos(ang)
        dy = np.sin(ang)
        x = float(fx)
        y = float(fy)
        trans = 1.0
        for r in range(1, sensor_range + 1):
            x += dx
            y += dy
            ix = int(round(x))
            iy = int(round(y))
            if ix < 0 or ix >= w or iy < 0 or iy >= h:
                break
            p = p_cal[iy, ix]
            if unk_mask[iy, ix] == 1:
                ci = (iy // coarse_stride) * cw + (ix // coarse_stride)
                if trans > out_buf[ci]:
                    total += (trans - out_buf[ci])
                    out_buf[ci] = trans
            trans *= p
            if trans < 0.08:
                break
    return total


@njit(cache=True)
def _build_sparse_footprint_jit(cx, cy, p_cal, unk_mask, sensor_range, n_rays, coarse_stride, cw, min_t):
    """Return sparse (idx_arr, val_arr) of coarse unknown cells covered with T >= min_t."""
    h, w = p_cal.shape
    max_hits = n_rays * sensor_range
    tmp_idx = np.empty(max_hits, dtype=np.int32)
    tmp_val = np.empty(max_hits, dtype=np.float32)
    cnt = 0
    for i in range(n_rays):
        ang = 2.0 * np.pi * i / n_rays
        dx = np.cos(ang)
        dy = np.sin(ang)
        x = float(cx)
        y = float(cy)
        trans = 1.0
        for r in range(1, sensor_range + 1):
            x += dx
            y += dy
            ix = int(round(x))
            iy = int(round(y))
            if ix < 0 or ix >= w or iy < 0 or iy >= h:
                break
            p = p_cal[iy, ix]
            if unk_mask[iy, ix] == 1 and trans >= min_t:
                ci = (iy // coarse_stride) * cw + (ix // coarse_stride)
                tmp_idx[cnt] = ci
                tmp_val[cnt] = trans
                cnt += 1
            trans *= p
            if trans < min_t:
                break
    return tmp_idx[:cnt], tmp_val[:cnt]


@njit(cache=True)
def _footprint_overlap_jit(idx_a, val_a, idx_b, val_b, cov_buf):
    """Return (sum_b, overlap_b_by_a) using caller-cleared dense cov_buf."""
    na = len(idx_a)
    nb = len(idx_b)
    if nb == 0:
        return 0.0, 0.0
    for i in range(na):
        k = idx_a[i]
        v = val_a[i]
        if v > cov_buf[k]:
            cov_buf[k] = v
    sum_b = 0.0
    ov = 0.0
    for j in range(nb):
        k = idx_b[j]
        vb = val_b[j]
        va = cov_buf[k]
        sum_b += vb
        if va > 0.0:
            ov += va if va < vb else vb
    # Clear only touched entries (sparse reset!)
    for i in range(na):
        cov_buf[idx_a[i]] = 0.0
    return sum_b, ov


def _dedup_sparse(idx_arr, val_arr):
    if len(idx_arr) == 0:
        return idx_arr, val_arr
    order = np.argsort(idx_arr)
    si = idx_arr[order]
    sv = val_arr[order]
    # Keep max probability per unique coarse cell
    out_i = [int(si[0])]
    out_v = [float(sv[0])]
    for k in range(1, len(si)):
        if si[k] == out_i[-1]:
            if sv[k] > out_v[-1]:
                out_v[-1] = float(sv[k])
        else:
            out_i.append(int(si[k]))
            out_v.append(float(sv[k]))
    return np.array(out_i, dtype=np.int32), np.array(out_v, dtype=np.float32)


def _select_standoff_viewpoint(
    env, dist_map, fx, fy, f_dist, p_cal, unk_mask,
    eta_capture, max_standoff_cells, coarse_stride, ch, cw, base_buf, cand_buf, dummy_buf,
    n_rays_vp=40,
):
    """
    Prior-Guided Standoff Viewpoint Selection:
    Walk backwards along the observed shortest path from frontier (fx, fy) toward robot (env.cx, env.cy).
    Pick the earliest observed-free viewpoint with clear LOS to (fx, fy) that retains >= eta_capture
    of the calibrated probabilistic unknown footprint visible from (fx, fy) itself.
    Always ensures strict forward progress (>= 3 cells closer to frontier or at least 3 cells from robot).
    """
    if f_dist < 8.0 or eta_capture >= 0.999:
        return (fx, fy), f_dist, False

    path = trace_path_from_dist(dist_map, env.cx, env.cy, fx, fy)
    if len(path) < 6:
        return (fx, fy), f_dist, False

    # Build target footprint at frontier (fx, fy)
    base_buf.fill(0.0)
    base_sum = _compute_target_footprint_jit(
        fx, fy, p_cal, unk_mask, env.sensor_range, n_rays_vp, coarse_stride, ch, cw, base_buf
    )
    if base_sum < 1.0:
        return (fx, fy), f_dist, False

    # Sample candidate viewpoints along approach path from farthest back (closest to robot) to closest to frontier
    n_p = len(path)
    step_back = max(4, max_standoff_cells // 6)
    cands = []
    # Compute arc distance from robot along path
    cum_d = np.zeros(n_p, dtype=np.float32)
    for k in range(1, n_p):
        cum_d[k] = cum_d[k - 1] + np.hypot(path[k][0] - path[k - 1][0], path[k][1] - path[k - 1][1])
    total_d = float(cum_d[-1])

    # Earliest allowed standoff: at most max_standoff_cells back from frontier, at least 3.5 cells from robot
    min_from_robot = 4.0
    start_from_robot = max(min_from_robot, total_d - max_standoff_cells)
    target_ds = np.arange(start_from_robot, total_d - 3.0, step_back)
    for td in target_ds:
        idx = int(np.searchsorted(cum_d, td))
        idx = min(max(1, idx), n_p - 2)
        vx, vy = path[idx]
        if env.belief[vy, vx] == FREE and dist_map[vy, vx] < 1e8 and dist_map[vy, vx] >= 3.5:
            if not cands or (vx, vy) != cands[-1]:
                cands.append((vx, vy))

    # Also test exact doorway-style offset (halfway to max standoff)
    best_vp = (fx, fy)
    best_d = f_dist
    moved = False
    for vx, vy in cands:
        if not _obs_los_jit(vx, vy, fx, fy, env.belief, FREE, OCCUPIED):
            continue
        # Quick check: skip if distance savings negligible (< 4 cells)
        vd = float(dist_map[vy, vx])
        if f_dist - vd < 4.0:
            break
        cand_buf.fill(0.0)
        _ray_footprint_jit(
            vx, vy, p_cal, unk_mask, env.sensor_range, n_rays_vp, coarse_stride, ch, cw, cand_buf, dummy_buf
        )
        cap = _compute_capture_ratio_jit(cand_buf, base_buf, base_sum)
        if cap >= eta_capture:
            best_vp = (vx, vy)
            best_d = vd
            moved = True
            break
    return best_vp, best_d, moved


def _simulate_next_pose(path, cx, cy, max_step_cells=STEP_CELLS):
    if not path or len(path) < 2:
        return (cx, cy)
    acc = 0.0
    nx, ny = cx, cy
    for px, py in path[1:]:
        seg = float(np.hypot(px - nx, py - ny))
        if acc + seg > max_step_cells + 0.25 and acc > 0.0:
            break
        acc += seg
        nx, ny = px, py
        if acc >= max_step_cells:
            break
    return (int(nx), int(ny))


def _would_reverse_recent(env, path, window=12, radius=3.5, check_orbit=False):
    if len(env.pose_history) < 3 or len(path) < 2:
        return False
    nx, ny = _simulate_next_pose(path, env.cx, env.cy, STEP_CELLS)
    # Exact 2-step reversal check (always active -> guarantees Loops = 0)
    if np.hypot(env.cx - env.pose_history[-3][0], env.cy - env.pose_history[-3][1]) <= 3.5:
        if np.hypot(nx - env.pose_history[-2][0], ny - env.pose_history[-2][1]) <= 3.5:
            return True
    # Multi-step orbit check: ONLY active during genuine low-gain stagnation (never harms room exits!)
    if check_orbit:
        recent = env.pose_history[-window:-1]
        for px, py in recent:
            if np.hypot(nx - px, ny - py) <= radius:
                return True
    return False


def _is_near_visited(xy, pose_history, radius=3.0):
    vx, vy = xy
    r2 = radius * radius
    for px, py in pose_history:
        dx = vx - px
        dy = vy - py
        if dx * dx + dy * dy <= r2:
            return True
    return False


class NeutralEntropyPrior:
    """Truly uninformative maximum-entropy prior (p=0.5 everywhere in UNKNOWN) for M4 w/o Flow Prior."""
    def __init__(self, p_val: float = 0.5):
        self.p_val = float(p_val)

    def predict_arbitrary_map(self, belief_map: np.ndarray, robot_cell_xy, **kwargs):
        p = np.full(belief_map.shape, self.p_val, dtype=np.float32)
        p[belief_map == FREE] = 1.0
        p[belief_map == OCCUPIED] = 0.0
        return p, p, None


def run_car_flow_v2_episode(
    gt, reachable, start_xy, predictor, cfg: dict, seed: int = 0,
    max_dist_m: float = 900.0, max_steps: int = 260, auc_dist_ref_m: float = 600.0,
    sensor_range_cells: int = SENSOR_RANGE_CELLS,
    corrupt_alpha: float = 0.0,
):
    env = UnifiedExploreEnv(
        gt, reachable, start_xy, sensor_range_cells=sensor_range_cells,
        max_dist_m=max_dist_m, max_steps=max_steps, auc_dist_ref_m=auc_dist_ref_m,
    )
    use_prior = cfg.get("use_prior", True)
    use_calib = cfg.get("use_calib", True)
    use_p3 = cfg.get("use_p3", True)  # Pillar 3: Standoff + Set-Cover + Wall-Aware Latency Tour + Anti-Rev
    use_standoff = cfg.get("use_standoff", use_p3)
    use_setcover = cfg.get("use_setcover", use_p3)
    use_wall_cost = cfg.get("use_wall_cost", use_p3)
    use_antirev = cfg.get("use_antirev", use_p3)

    calib = OnlineBeliefCalibrator(
        (env.h, env.w),
        ewma_alpha=cfg.get("ewma_alpha", 0.25),
        beta_e=cfg.get("beta_e", 6.0),
        beta_h=cfg.get("beta_h", 3.0),
        e_ref=cfg.get("e_ref", 0.16),
        h_ref=cfg.get("h_ref", 0.22),
        rho_min=cfg.get("rho_min", 0.10),
        enabled=use_calib,
    )

    lam_risk = cfg.get("lam_risk", 0.35)
    lam_auc = cfg.get("lam_auc", 2.0)
    gamma_w = cfg.get("gamma_w", 1.8)
    pocket_scale = cfg.get("pocket_scale", 8.0)
    eta_capture = cfg.get("eta_capture", 0.78)
    max_standoff_frac = cfg.get("max_standoff_frac", 0.78)
    theta_cov = cfg.get("theta_cov", 0.72)
    hyst_ratio = cfg.get("hyst_ratio", 0.15)
    n_samples = cfg.get("n_samples", 4)
    n_steps = cfg.get("n_steps", 4)
    replan_hyst_goal = None

    coarse_stride = 2
    ch = (env.h + coarse_stride - 1) // coarse_stride
    cw = (env.w + coarse_stride - 1) // coarse_stride
    base_buf = np.zeros(ch * cw, dtype=np.float32)
    cand_buf = np.zeros(ch * cw, dtype=np.float32)
    dummy_buf = np.zeros(ch * cw, dtype=np.float32)
    cov_buf = np.zeros(ch * cw, dtype=np.float32)

    t_prior_list, t_plan_list, t_step_list = [], [], []
    done = False
    reason = "max_steps"
    stagnation_steps = 0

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
        clusters = extract_frontier_clusters(env.belief, dist_map, min_cluster_size=2, max_clusters=24)
        if not clusters:
            done = True
            reason = "no_frontier"
            break

        # === PILLAR 1: Prior Prediction ===
        tp0 = time.perf_counter()
        if use_prior and predictor is not None:
            if isinstance(predictor, FlowLayoutPredictor):
                p_raw, _, _ = predictor.predict_arbitrary_map(
                    env.belief, (env.cx, env.cy), n_samples=n_samples, n_steps=n_steps,
                    seed=seed * 1000 + step_idx, marginal_only=True,
                )
            elif isinstance(predictor, WGANPredictorWrapper):
                p_raw, _, _ = predictor.predict_arbitrary_map(
                    env.belief, (env.cx, env.cy), n_samples=n_samples, seed=seed * 1000 + step_idx,
                )
            else:
                p_raw, _, _ = predictor.predict_arbitrary_map(
                    env.belief, (env.cx, env.cy), seed=seed * 1000 + step_idx,
                )
            if corrupt_alpha > 0.0:
                unk_m = (env.belief == UNKNOWN)
                p_raw = p_raw.copy()
                p_raw[unk_m] = (1.0 - corrupt_alpha) * p_raw[unk_m] + corrupt_alpha * (1.0 - p_raw[unk_m])
        else:
            p_raw = np.full((env.h, env.w), 0.5, dtype=np.float32)
            p_raw[env.belief == FREE] = 1.0
            p_raw[env.belief == OCCUPIED] = 0.0
        tp1 = time.perf_counter()

        # === PILLAR 2: Online Calibration & Risk-Adjusted VoI ===
        if use_prior:
            p_cal, loc_trust = calib.calibrate(p_raw, env.belief)
            rho = calib.rho if use_calib else 1.0
        else:
            p_cal = p_raw
            loc_trust = np.zeros_like(p_raw)
            rho = 0.0  # pure observed fallback for M4 (w/o prior)

        unk_mask = (env.belief == UNKNOWN).astype(np.uint8)
        obs_occ = (env.belief == OCCUPIED).astype(np.uint8)
        m = len(clusters)
        voi_scores = np.zeros(m, dtype=np.float32)
        obs_gains = np.zeros(m, dtype=np.float32)

        for i, c in enumerate(clusters):
            fx, fy = c["xy"]
            g_obs = compute_raycast_gain_jit(fx, fy, obs_occ, unk_mask, env.sensor_range, n_rays=72, max_collision=1, stop_on_unknown=True)
            obs_gains[i] = max(0.1, float(g_obs))
            if not use_prior:
                voi_scores[i] = obs_gains[i]
            elif use_calib:
                exp_unk, exp_var = compute_prob_raycast_gain_jit(fx, fy, p_cal, unk_mask, env.sensor_range, n_rays=72)
                g_pred = max(0.0, float(exp_unk - lam_risk * np.sqrt(max(0.0, exp_var))))
                voi_scores[i] = max(0.1, float(rho * g_pred + (1.0 - rho) * g_obs))
            else:
                # Uncalibrated optimistic binary prediction (for M1 / M3 ablations)
                occ_pred = (p_cal < 0.5).astype(np.uint8)
                g_pred = compute_raycast_gain_jit(fx, fy, occ_pred, unk_mask, env.sensor_range, n_rays=72, max_collision=1, stop_on_unknown=False)
                voi_scores[i] = max(0.1, float(g_pred))

        # === PILLAR 3a: Prior-Guided Standoff Viewpoint Selection ===
        max_standoff_cells = int(round(max_standoff_frac * env.sensor_range))
        vp_xy = [c["xy"] for c in clusters]
        vp_dist = np.array([c["dist_cells"] for c in clusters], dtype=np.float64)

        if use_standoff and m > 0:
            # Standoff-exhaustion guard: if a standoff viewpoint was already visited and failed
            # to clear frontier f_i, promote goal directly to f_i itself (breaks standoff orbits!).
            p_vp = p_cal
            for i, c in enumerate(clusters):
                fx, fy = c["xy"]
                vx_vy, vd, moved = _select_standoff_viewpoint(
                    env, dist_map, fx, fy, float(c["dist_cells"]), p_vp, unk_mask,
                    eta_capture, max_standoff_cells, coarse_stride, ch, cw,
                    base_buf, cand_buf, dummy_buf, n_rays_vp=36,
                )
                if moved and (_is_near_visited(vx_vy, env.pose_history, radius=3.0) or stagnation_steps >= 4):
                    # Already stood at this standoff view (or stagnating) -> visit frontier directly
                    vx_vy, vd = (fx, fy), float(c["dist_cells"])
                vp_xy[i] = vx_vy
                vp_dist[i] = vd

        # === PILLAR 3b: Submodular Probabilistic Viewpoint Set-Cover ===
        if use_setcover and m > 2:
            min_t = 0.25
            fps = []
            for i in range(m):
                vx, vy = vp_xy[i]
                ii, vv = _build_sparse_footprint_jit(
                    vx, vy, p_cal, unk_mask, env.sensor_range, 36, coarse_stride, cw, min_t
                )
                fps.append(_dedup_sparse(ii, vv))

            # Order hubs by closer distance penalized gently by lower VoI
            vn = voi_scores / max(1e-6, float(voi_scores.max()))
            hub_order = np.argsort(vp_dist / (1.0 + 0.35 * vn))
            kept = []
            absorbed = [False] * m
            max_cover_r = env.sensor_range * 1.15
            for idx_k in hub_order:
                if absorbed[idx_k]:
                    continue
                kept.append(int(idx_k))
                ia, va = fps[idx_k]
                if len(ia) == 0:
                    continue
                vx_k, vy_k = vp_xy[idx_k]
                for idx_j in range(m):
                    if idx_j == idx_k or absorbed[idx_j]:
                        continue
                    vx_j, vy_j = vp_xy[idx_j]
                    if np.hypot(vx_k - vx_j, vy_k - vy_j) > max_cover_r:
                        continue
                    ib, vb = fps[idx_j]
                    if len(ib) == 0:
                        continue
                    sb, ov = _footprint_overlap_jit(ia, va, ib, vb, cov_buf)
                    if sb > 1e-6 and (ov / sb) >= theta_cov:
                        absorbed[idx_j] = True
                        # Transfer residual uncovered value to hub viewpoint
                        voi_scores[idx_k] += voi_scores[idx_j] * max(0.0, 1.0 - ov / sb)
            if len(kept) >= 1:
                clusters = [clusters[k] for k in kept]
                vp_xy = [vp_xy[k] for k in kept]
                vp_dist = vp_dist[kept]
                voi_scores = voi_scores[kept]
                m = len(clusters)

        a_free = float((env.belief == FREE).sum())
        tot_voi = float(voi_scores.sum())
        u_hat = tot_voi / max(1.0, a_free + tot_voi)
        omega_eff = lam_auc * u_hat
        voi_w = voi_scores / max(1e-6, tot_voi)
        voi_norm = voi_scores / max(1e-6, float(voi_scores.max()))

        if use_prior and use_calib:
            _, pocket_bonus = estimate_pocket_closure(clusters, env.belief, p_cal, pocket_scale=pocket_scale)
        else:
            pocket_bonus = np.zeros(m, dtype=np.float32)

        order = None
        if not use_p3 or m == 1:
            # Greedy 1-step baseline (M0 / M1 / M2)
            scores = voi_scores / (vp_dist + 8.0)
            order = [int(x) for x in np.argsort(-scores)]
            goal = vp_xy[order[0]]
        else:
            if m > 14:
                by_d = list(np.argsort(vp_dist))
                keep = by_d[:10] + sorted(by_d[10:], key=lambda k: -voi_scores[k])[:4]
                clusters = [clusters[k] for k in keep]
                vp_xy = [vp_xy[k] for k in keep]
                vp_dist = vp_dist[keep]
                voi_scores = voi_scores[keep]
                voi_w = voi_scores / max(1e-6, float(voi_scores.sum()))
                pocket_bonus = pocket_bonus[keep]
                m = len(clusters)

            # === PILLAR 3c: Confidence-Gated Asymmetric Wall-Aware Belief Cost ===
            belief_cost = np.full((env.h, env.w), 1e9, dtype=np.float32)
            belief_cost[env.belief == FREE] = 1.0
            unk_idx = env.belief == UNKNOWN
            if use_wall_cost and use_prior:
                wall_pen = np.maximum(0.0, 0.5 - p_cal[unk_idx])
                belief_cost[unk_idx] = 1.0 + gamma_w * loc_trust[unk_idx] * (wall_pen ** 2)
            else:
                belief_cost[unk_idx] = 1.0

            pair = np.zeros((m, m), dtype=np.float64)
            for i in range(m):
                di = dijkstra_weighted_jit(belief_cost, vp_xy[i][0], vp_xy[i][1])
                for j in range(i + 1, m):
                    gx, gy = vp_xy[j]
                    d = float(di[gy, gx])
                    if d >= 1e8:
                        d = float(np.hypot(vp_xy[i][0] - gx, vp_xy[i][1] - gy)) * (1.0 + 0.25 * gamma_w)
                    pair[i, j] = pair[j, i] = d

            # Exact Information-Weighted Belief-Space Latency Tour
            order = solve_info_latency_tour(vp_dist, pair, voi_w, pocket_bonus, omega_lat=omega_eff)
            best_idx = order[0]
            goal = vp_xy[best_idx]

            # === PILLAR 3d: Exact Tour-Cost Hysteresis ===
            if replan_hyst_goal is not None and hyst_ratio > 0.0 and m > 1:
                prev_matches = [
                    i for i in range(m)
                    if np.hypot(vp_xy[i][0] - replan_hyst_goal[0], vp_xy[i][1] - replan_hyst_goal[1]) <= 8.0
                ]
                if prev_matches:
                    pi = prev_matches[0]
                    if pi != best_idx:
                        j_best = _eval_latency_obj_jit(
                            np.array(order, dtype=np.int32), vp_dist, pair, voi_w, pocket_bonus, float(omega_eff)
                        )
                        keep_ord = [pi] + [x for x in order if x != pi]
                        j_keep = _eval_latency_obj_jit(
                            np.array(keep_ord, dtype=np.int32), vp_dist, pair, voi_w, pocket_bonus, float(omega_eff)
                        )
                        delta_h = max(8.0, hyst_ratio * max(12.0, vp_dist[best_idx]))
                        if j_keep <= j_best + delta_h:
                            order = keep_ord
                            goal = vp_xy[pi]

        # === Anti-Oscillation & Stagnation-Gated Orbit Guard (Loops = 0) ===
        if use_antirev and len(order) > 1:
            chosen = goal
            cand_path = trace_path_from_dist(dist_map, env.cx, env.cy, chosen[0], chosen[1])
            check_orb = (stagnation_steps >= 4)
            if _would_reverse_recent(env, cand_path, window=12, radius=3.5, check_orbit=check_orb):
                picked_alt = False
                for alt_i in order[1:]:
                    alt_g = vp_xy[alt_i]
                    alt_p = trace_path_from_dist(dist_map, env.cx, env.cy, alt_g[0], alt_g[1])
                    if len(alt_p) >= 2 and not _would_reverse_recent(env, alt_p, window=12, radius=3.5, check_orbit=check_orb):
                        chosen = alt_g
                        picked_alt = True
                        break
                if not picked_alt:
                    # Fallback directly to primary frontier boundary (guaranteed progress)
                    chosen = clusters[order[0]]["xy"]
            goal = chosen

        replan_hyst_goal = goal
        tp2 = time.perf_counter()

        path = trace_path_from_dist(dist_map, env.cx, env.cy, goal[0], goal[1])
        if len(path) < 2:
            # Fallback to original frontier cluster if standoff coincided with current cell
            fb_xy = clusters[order[0]]["xy"] if order else clusters[0]["xy"]
            path = trace_path_from_dist(dist_map, env.cx, env.cy, fb_xy[0], fb_xy[1])
        if len(path) < 2:
            g2 = select_goal_nearest(env, dist_map, clusters)
            path = trace_path_from_dist(dist_map, env.cx, env.cy, g2[0], g2[1])
        if len(path) < 2:
            done = True
            reason = "no_path"
            break

        _, delta_cov, revealed = env.move_along_path(path, max_step_cells=STEP_CELLS)
        if delta_cov < 0.001:
            stagnation_steps += 1
        else:
            stagnation_steps = 0
        if use_prior:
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
        "rho_mean": float(np.mean(calib.history_rho)) if (use_prior and calib.history_rho) else (1.0 if not use_prior else 1.0),
        "rho_min_obs": float(np.min(calib.history_rho)) if (use_prior and calib.history_rho) else 1.0,
        "brier_online_mean": float(np.mean(calib.history_brier)) if calib.history_brier else np.nan,
    })


def get_v2_cfg(variant: str, flow_ckpt: str, **overrides):
    base = {
        "prior": "flow", "flow_ckpt": flow_ckpt, "n_samples": 4, "n_steps": 4,
        "use_prior": True, "use_calib": True, "use_p3": True,
        "ewma_alpha": 0.25, "beta_e": 6.0, "beta_h": 3.0, "e_ref": 0.16, "h_ref": 0.22, "rho_min": 0.10,
        "lam_risk": 0.35, "lam_auc": 2.0, "gamma_w": 1.8, "pocket_scale": 8.0,
        "eta_capture": 0.78, "max_standoff_frac": 0.78, "theta_cov": 0.72, "hyst_ratio": 0.15,
    }
    base.update(overrides)
    if variant == "M0_base_greedy":
        c = dict(base); c.update({"use_prior": False, "use_calib": False, "use_p3": False}); return c
    if variant == "M1_flow_greedy":
        c = dict(base); c.update({"use_prior": True, "use_calib": False, "use_p3": False}); return c
    if variant == "M2_flow_calib_greedy":
        c = dict(base); c.update({"use_prior": True, "use_calib": True, "use_p3": False}); return c
    if variant == "M3_no_calib":
        c = dict(base); c.update({"use_prior": True, "use_calib": False, "use_p3": True}); return c
    if variant == "M4_no_prior":
        c = dict(base); c.update({"use_prior": False, "use_calib": False, "use_p3": True}); return c
    if variant == "M5_car_flow_full":
        return base
    if variant == "car_wgan_v2":
        c = dict(base); c.update({"prior": "wgan", "n_samples": 4}); return c
    if variant == "car_lama_v2":
        c = dict(base); c.update({"prior": "lama", "n_samples": 3}); return c
    if variant == "car_lama_v2_no_calib":
        c = dict(base); c.update({"prior": "lama", "n_samples": 3, "use_calib": False}); return c
    raise ValueError(f"Unknown variant: {variant}")


@ray.remote
class V2Worker:
    def __init__(self, prior_type: str, flow_ckpt: str):
        torch.set_num_threads(2)
        if prior_type == "flow":
            self.pred = FlowLayoutPredictor(flow_ckpt, device="cuda")
        elif prior_type == "wgan":
            self.pred = WGANPredictorWrapper(device="cuda")
        elif prior_type == "lama":
            from lama_prior import LaMaEnsembleWrapper
            self.pred = LaMaEnsembleWrapper(device="cuda", use_ensemble=True)
        else:
            self.pred = None

    def run_task(self, item, cfg, variant, sensor_range_cells=SENSOR_RANGE_CELLS, corrupt_alpha=0.0):
        idx = item["idx"]
        layout = item["layout"]
        mname = item["map_name"]
        if item["dataset"] == "kth":
            gt, reach, start = load_kth_map(item["map_dir"], item["start_xy"])
            md, ms, ar = 1600.0, 460, 1000.0
        else:
            gt, reach, start = load_cogniplan_map(item["map_path"])
            md, ms, ar = 900.0, 260, 600.0
        # Scale budgets proportionally when sensor range degrades
        if sensor_range_cells < 30:
            md = 1200.0; ms = 360; ar = 800.0
        elif sensor_range_cells < 38:
            md = 1000.0; ms = 300; ar = 700.0
        r = run_car_flow_v2_episode(
            gt, reach, start, self.pred, cfg, seed=idx,
            max_dist_m=md, max_steps=ms, auc_dist_ref_m=ar,
            sensor_range_cells=sensor_range_cells, corrupt_alpha=corrupt_alpha,
        )
        r.update({"method": variant, "idx": idx, "layout": layout, "map_name": mname})
        return r


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=str, required=True)
    parser.add_argument("--variants", type=str, default="M0_base_greedy,M1_flow_greedy,M2_flow_calib_greedy,M3_no_calib,M4_no_prior,M5_car_flow_full")
    parser.add_argument("--flow_ckpt", type=str, default="runs/flow_prior_v2/best.pt")
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--num_workers", type=int, default=12)
    parser.add_argument("--lam_auc", type=float, default=2.0)
    parser.add_argument("--gamma_w", type=float, default=1.8)
    parser.add_argument("--eta_capture", type=float, default=0.78)
    parser.add_argument("--max_standoff_frac", type=float, default=0.78)
    parser.add_argument("--theta_cov", type=float, default=0.72)
    parser.add_argument("--pocket_scale", type=float, default=8.0)
    parser.add_argument("--hyst_ratio", type=float, default=0.15)
    parser.add_argument("--e_ref", type=float, default=0.16)
    parser.add_argument("--h_ref", type=float, default=0.22)
    parser.add_argument("--prior_type", type=str, default="flow")
    args = parser.parse_args()

    items = build_items(args.split)
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    overrides = dict(
        lam_auc=args.lam_auc, gamma_w=args.gamma_w, eta_capture=args.eta_capture,
        max_standoff_frac=args.max_standoff_frac, theta_cov=args.theta_cov,
        pocket_scale=args.pocket_scale, hyst_ratio=args.hyst_ratio,
        e_ref=args.e_ref, h_ref=args.h_ref,
    )

    ray.init(ignore_reinit_error=True, logging_level="ERROR")
    nw = min(args.num_workers, len(items))
    workers = [V2Worker.options(num_gpus=(0.30 if args.prior_type != "none" else 0.0)).remote(args.prior_type, args.flow_ckpt) for _ in range(nw)]

    all_rows = []
    for v in variants:
        cfg = get_v2_cfg(v, args.flow_ckpt, **overrides)
        t0 = time.perf_counter()
        res = ray.get([workers[i % nw].run_task.remote(it, cfg, v) for i, it in enumerate(items)])
        all_rows.extend(res)
        sr = np.mean([r["success"] for r in res])
        td = np.mean([r["travel_dist"] for r in res])
        auc = np.mean([r["cov_auc"] for r in res])
        lp = sum(r["loop_count"] for r in res)
        rm = np.mean([r["rho_mean"] for r in res])
        ms_s = np.mean([r["ms_step_mean"] for r in res])
        ms_p = np.mean([r["ms_plan_mean"] for r in res])
        print(f"[{args.split}] {v:22s}: SR={sr:.3f} Dist={td:7.2f} AUC={auc:.4f} Loops={lp:4d} rho={rm:.3f} step={ms_s:5.1f}ms (plan={ms_p:5.1f}ms) wall={time.perf_counter()-t0:.1f}s", flush=True)

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"Saved {len(all_rows)} rows -> {args.out_csv}", flush=True)


if __name__ == "__main__":
    main()
