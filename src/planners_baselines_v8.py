import os
import sys
import time
import numpy as np
import torch
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unified_sim import (
    CELL_SIZE,
    FREE,
    OCCUPIED,
    UNKNOWN,
    STEP_CELLS,
    extract_frontier_clusters,
    trace_path_from_dist,
    compute_raycast_gain_jit,
    compute_prob_raycast_gain_jit,
)
from planners_baselines import (
    select_goal_nearest,
    select_goal_global_tsp_hyst,
    select_goal_map_pred,
    WGANPredictorWrapper,
    run_cogniplan_policy_on_unified,
)


def select_goal_dist_adv(env, dist_map, clusters, ig_min: float = 1.5, w_adv: float = 0.65):
    """
    Distance-Advantage frontier exploration (Ericson, Pedro & Jensfelt, ECMR 2025, arXiv:2504.01980).
    Uses observed information gain ONLY as a viability filter, then balances travel
    distance from robot against remoteness from other candidate frontiers so isolated
    pockets are cleared before global backtracking accumulates.
    """
    m = len(clusters)
    if m == 1:
        return clusters[0]["xy"]

    unk_mask = (env.belief == UNKNOWN).astype(np.uint8)
    occ_mask = (env.belief == OCCUPIED).astype(np.uint8)

    igs = np.zeros(m, dtype=np.float64)
    for i, c in enumerate(clusters):
        cx, cy = c["xy"]
        igs[i] = compute_raycast_gain_jit(
            cx, cy, occ_mask, unk_mask, env.sensor_range,
            n_rays=48, max_collision=1, stop_on_unknown=True,
        )

    # Filter low-IG sliver frontiers; fall back to all if filter removes everything
    keep = [i for i in range(m) if igs[i] >= ig_min]
    if not keep:
        keep = list(range(m))
    if len(keep) == 1:
        return clusters[keep[0]]["xy"]

    pts = np.array([clusters[i]["xy"] for i in keep], dtype=np.float64)
    d_rob = np.array([float(clusters[i]["dist_cells"]) * CELL_SIZE for i in keep], dtype=np.float64)

    # Pairwise Euclidean distance proxy between candidate frontiers (in meters)
    diff = pts[:, None, :] - pts[None, :, :]
    d_pair = np.hypot(diff[:, :, 0], diff[:, :, 1]) * CELL_SIZE

    best_idx = 0
    best_score = -1e18
    n = len(keep)
    for a in range(n):
        # Remoteness: mean distance from frontier a to all other remaining frontiers
        rem = float(d_pair[a].sum()) / float(max(1, n - 1))
        # Ericson et al. Distance Advantage: prefer small d(robot, f) and high isolation rem(f)
        score = w_adv * rem - d_rob[a]
        if score > best_score:
            best_score = score
            best_idx = a
    return clusters[keep[best_idx]]["xy"]


@njit(cache=True)
def _accum_pipe_path_gain_jit(
    wp_x, wp_y, prob_free_map, var_map, unk_mask, seen_buf, touched_idx,
    sensor_range, n_rays=36,
):
    """
    Pathwise deduplicated probabilistic visibility gain (PIPE Planner, Baek et al., IROS 2025).
    Marks every raycast-visible unknown cell along waypoints in seen_buf so overlapping
    observations along the path are counted ONCE, preventing overestimation.
    """
    h, w = prob_free_map.shape
    n_t = 0
    gain = 0.0
    max_t = touched_idx.shape[0]
    for k in range(wp_x.shape[0]):
        cx = wp_x[k]
        cy = wp_y[k]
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
                p = prob_free_map[iy, ix]
                if unk_mask[iy, ix] == 1:
                    flat = iy * w + ix
                    if seen_buf[flat] == 0:
                        seen_buf[flat] = 1
                        if n_t < max_t:
                            touched_idx[n_t] = flat
                            n_t += 1
                        # Combine expected visibility survival + prediction variance
                        gain += trans * (1.0 + 3.0 * var_map[iy, ix])
                trans *= p
                if trans < 0.05:
                    break
    # Reset touched entries for O(gain) reuse
    for j in range(n_t):
        seen_buf[touched_idx[j]] = 0
    return gain


def select_goal_pipe(
    env, dist_map, clusters, prob_mean, samples_bin=None,
    pipe_stride: int = STEP_CELLS, n_rays: int = 36, c0: float = 4.0,
    seen_buf=None, touched_idx=None,
):
    """
    PIPE Planner (Baek et al., IROS 2025, arXiv:2503.07504):
    Computes deduplicated pathwise probabilistic information gain over the predicted
    map along the planned shortest path to each frontier cluster, normalized by travel cost.
    """
    if len(clusters) == 1:
        return clusters[0]["xy"]
    h, w = env.h, env.w
    unk_mask = (env.belief == UNKNOWN).astype(np.uint8)
    p_map = prob_mean.astype(np.float32)
    if samples_bin is not None and len(samples_bin) >= 2:
        var_map = np.var(samples_bin, axis=0).astype(np.float32)
    else:
        var_map = (p_map * (1.0 - p_map)).astype(np.float32)

    if seen_buf is None:
        seen_buf = np.zeros(h * w, dtype=np.uint8)
    if touched_idx is None:
        touched_idx = np.empty(h * w, dtype=np.int32)

    best_xy = clusters[0]["xy"]
    best_score = -1e18
    for c in clusters:
        gx, gy = c["xy"]
        d_m = float(c["dist_cells"]) * env.cell_size
        path = trace_path_from_dist(dist_map, env.cx, env.cy, gx, gy)
        if len(path) >= 2:
            wps = path[::pipe_stride]
            if wps[-1] != path[-1]:
                wps.append(path[-1])
            # Cap waypoints per candidate for fair speed on huge KTH corridors
            if len(wps) > 10:
                idxs = np.linspace(0, len(wps) - 1, 10, dtype=int)
                wps = [wps[j] for j in idxs]
            wp_x = np.array([p[0] for p in wps], dtype=np.int32)
            wp_y = np.array([p[1] for p in wps], dtype=np.int32)
        else:
            wp_x = np.array([gx], dtype=np.int32)
            wp_y = np.array([gy], dtype=np.int32)
        gain = _accum_pipe_path_gain_jit(
            wp_x, wp_y, p_map, var_map, unk_mask, seen_buf, touched_idx,
            env.sensor_range, n_rays=n_rays,
        )
        score = float(gain) / (d_m + c0)
        if score > best_score:
            best_score = score
            best_xy = (gx, gy)
    return best_xy


def run_baseline_v8_on_env(
    env, method: str, predictor=None, seed: int = 0,
    record_curve: bool = True, record_trace: bool = False,
    dist_adv_w: float = 0.65, dist_adv_ig: float = 1.5,
):
    """Unified runner for all v8 baseline planners on any UnifiedExploreEnv / PerturbedExploreEnvV8."""
    hyst_state = {}
    seen_buf = np.zeros(env.h * env.w, dtype=np.uint8) if method.startswith("pipe") else None
    touched_idx = np.empty(env.h * env.w, dtype=np.int32) if method.startswith("pipe") else None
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
        p_mean, s_bin = None, None
        if method in ("upen", "mapex", "pipe", "det_mappred", "upen_wgan", "mapex_wgan", "mapex_lama", "pipe_wgan", "pipe_lama"):
            if method.endswith("lama"):
                p_mean, _, s_bin = predictor.predict_arbitrary_map(env.belief, (env.cx, env.cy))
            else:
                p_mean, _, s_bin = predictor.predict_arbitrary_map(
                    env.belief, (env.cx, env.cy), n_samples=4, seed=seed + step_idx * 31
                )
        tp1 = time.perf_counter()

        if method == "nearest":
            goal = select_goal_nearest(env, dist_map, clusters)
        elif method == "global_tsp":
            goal = select_goal_global_tsp_hyst(env, dist_map, clusters, hyst_state)
        elif method == "dist_adv":
            goal = select_goal_dist_adv(env, dist_map, clusters, ig_min=dist_adv_ig, w_adv=dist_adv_w)
        elif method in ("upen", "upen_wgan"):
            goal = select_goal_map_pred(env, dist_map, clusters, p_mean, s_bin, mode="upen")
        elif method in ("mapex", "mapex_wgan", "mapex_lama"):
            goal = select_goal_map_pred(env, dist_map, clusters, p_mean, s_bin, mode="mapex")
        elif method == "det_mappred":
            goal = select_goal_map_pred(env, dist_map, clusters, p_mean, s_bin, mode="det_mappred")
        elif method in ("pipe", "pipe_wgan", "pipe_lama"):
            goal = select_goal_pipe(
                env, dist_map, clusters, p_mean, s_bin,
                seen_buf=seen_buf, touched_idx=touched_idx,
            )
        else:
            raise ValueError(f"Unknown method: {method}")
        tp2 = time.perf_counter()

        path = trace_path_from_dist(dist_map, env.cx, env.cy, goal[0], goal[1])
        if len(path) < 2:
            g2 = select_goal_nearest(env, dist_map, clusters)
            path = trace_path_from_dist(dist_map, env.cx, env.cy, g2[0], g2[1])
        if len(path) < 2:
            done, reason = False, "stuck"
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

    extra = {
        "reason": reason,
        "ms_step_mean": float(np.mean(t_step_list)) if t_step_list else 0.0,
        "ms_prior_mean": float(np.mean(t_prior_list)) if t_prior_list else 0.0,
        "ms_plan_mean": float(np.mean(t_plan_list)) if t_plan_list else 0.0,
    }
    res = env.summary(done, reason, extra)
    if record_curve:
        res["curve"] = env.curve
    if record_trace:
        res["traj"] = np.array(traj, dtype=np.int32)
    return res
