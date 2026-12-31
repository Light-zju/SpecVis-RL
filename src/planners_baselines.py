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
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unified_sim import (
    CELL_SIZE, FREE, OCCUPIED, UNKNOWN, SENSOR_RANGE_CELLS, STEP_CELLS,
    UnifiedExploreEnv, load_cogniplan_map, load_kth_map,
    extract_frontier_clusters, trace_path_from_dist,
    dijkstra_grid_jit,
    compute_raycast_gain_jit, compute_prob_raycast_gain_jit,
)


def solve_open_tsp(dist_from_start: np.ndarray, pair_dist: np.ndarray, node_bonus: np.ndarray = None):
    """
    Open-TSP starting from robot visiting M frontier nodes minimizing total distance
    minus optional first-step priority bonus.
    Exact Held-Karp DP for M <= 11; multi-start nearest-neighbor + 2-opt for M > 11.
    """
    m = len(dist_from_start)
    if m == 0:
        return []
    if m == 1:
        return [0]
    bonus = np.zeros(m, dtype=np.float64) if node_bonus is None else node_bonus.astype(np.float64)

    if m <= 11:
        full_mask = (1 << m) - 1
        INF = 1e18
        dp = np.full((1 << m, m), INF, dtype=np.float64)
        parent = np.full((1 << m, m), -1, dtype=np.int32)
        for i in range(m):
            dp[1 << i, i] = dist_from_start[i] - bonus[i]
        for mask in range(1, full_mask + 1):
            for last in range(m):
                cur = dp[mask, last]
                if cur >= INF * 0.5 or not (mask & (1 << last)):
                    continue
                for nxt in range(m):
                    if mask & (1 << nxt):
                        continue
                    nm = mask | (1 << nxt)
                    cand = cur + pair_dist[last, nxt]
                    if cand < dp[nm, nxt]:
                        dp[nm, nxt] = cand
                        parent[nm, nxt] = last
        best_last = int(np.argmin(dp[full_mask]))
        order = []
        mask = full_mask
        cur = best_last
        while cur != -1:
            order.append(cur)
            p = int(parent[mask, cur])
            mask ^= (1 << cur)
            cur = p
        order.reverse()
        return order

    starts = np.argsort(dist_from_start - bonus)[: min(6, m)]
    best_order, best_cost = None, 1e18
    for s0 in starts:
        rem = set(range(m))
        rem.remove(int(s0))
        order = [int(s0)]
        while rem:
            last = order[-1]
            nxt = min(rem, key=lambda j: pair_dist[last, j])
            order.append(nxt)
            rem.remove(nxt)
        improved = True
        iters = 0
        while improved and iters < 20:
            improved = False
            iters += 1
            for i in range(m - 1):
                for j in range(i + 1, m):
                    a_prev = dist_from_start[order[i]] if i == 0 else pair_dist[order[i - 1], order[i]]
                    b_prev = dist_from_start[order[j]] if i == 0 else pair_dist[order[i - 1], order[j]]
                    a_next = 0.0 if j == m - 1 else pair_dist[order[j], order[j + 1]]
                    b_next = 0.0 if j == m - 1 else pair_dist[order[i], order[j + 1]]
                    if b_prev + b_next + 1e-6 < a_prev + a_next:
                        order[i : j + 1] = order[i : j + 1][::-1]
                        improved = True
        cost = dist_from_start[order[0]] - bonus[order[0]] + sum(pair_dist[order[k], order[k + 1]] for k in range(m - 1))
        if cost < best_cost:
            best_cost = cost
            best_order = order
    return best_order


def select_goal_nearest(env, dist_map, clusters):
    return min(clusters, key=lambda c: c["dist_cells"])["xy"]


def select_goal_ig_frontier(env, dist_map, clusters):
    """Classical Information-Gain over Distance Utility (Gonzalez-Banos & Latombe 2002)."""
    occ_bin = (env.belief == OCCUPIED).astype(np.uint8)
    unk_mask = (env.belief == UNKNOWN).astype(np.uint8)
    best_xy, best_score = clusters[0]["xy"], -1e18
    for c in clusters:
        cx, cy = c["xy"]
        ig = compute_raycast_gain_jit(cx, cy, occ_bin, unk_mask, env.sensor_range, n_rays=72, max_collision=1, stop_on_unknown=True) + 2.0 * c["size"]
        d_m = c["dist_cells"] * env.cell_size
        score = ig * np.exp(-0.04 * d_m)
        if score > best_score:
            best_score = score
            best_xy = (cx, cy)
    return best_xy


def select_goal_ig_hector(env, dist_map, clusters):
    """Augmented Hector Exploration Transform (Shrestha et al., ICRA 2019)."""
    occ_bin = (env.belief == OCCUPIED).astype(np.uint8)
    unk_mask = (env.belief == UNKNOWN).astype(np.uint8)
    igs = np.array([
        compute_raycast_gain_jit(c["xy"][0], c["xy"][1], occ_bin, unk_mask, env.sensor_range, n_rays=72, max_collision=1, stop_on_unknown=True)
        + 2.0 * c["size"]
        for c in clusters
    ], dtype=np.float64)
    max_ig = max(1e-6, igs.max())
    w = 3.5
    best_idx = int(np.argmin([
        c["dist_cells"] + w * (np.sqrt(max_ig) - np.sqrt(max(0.0, igs[i])))
        for i, c in enumerate(clusters)
    ]))
    return clusters[best_idx]["xy"]


def select_goal_global_tsp(env, dist_map, clusters):
    """TARE-style observed-only Global Open-TSP tour over frontier clusters (Cao et al., RSS 2021)."""
    m = len(clusters)
    if m == 1:
        return clusters[0]["xy"]
    free_bin = (env.belief == FREE).astype(np.uint8)
    if m > 16:
        clusters = sorted(clusters, key=lambda c: c["dist_cells"] - 0.5 * c["size"])[:16]
        m = len(clusters)
    d_start = np.array([c["dist_cells"] for c in clusters], dtype=np.float64)
    pair = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        di = dijkstra_grid_jit(free_bin, clusters[i]["xy"][0], clusters[i]["xy"][1])
        for j in range(i + 1, m):
            gx, gy = clusters[j]["xy"]
            d = float(di[gy, gx])
            if d >= 1e8:
                d = float(np.hypot(clusters[i]["xy"][0] - gx, clusters[i]["xy"][1] - gy)) * 3.0
            pair[i, j] = pair[j, i] = d
    order = solve_open_tsp(d_start, pair, node_bonus=None)
    return clusters[order[0]]["xy"]


def select_goal_global_tsp_hyst(env, dist_map, clusters, hyst_state: dict):
    """Hysteresis-stabilized observed-only Global Open-TSP tour (no tie-break oscillation)."""
    m = len(clusters)
    if m == 1:
        g = clusters[0]["xy"]
        hyst_state["prev_goal"] = g
        return g
    free_bin = (env.belief == FREE).astype(np.uint8)
    if m > 16:
        clusters = sorted(clusters, key=lambda c: c["dist_cells"] - 0.5 * c["size"])[:16]
        m = len(clusters)
    d_start = np.array([c["dist_cells"] for c in clusters], dtype=np.float64)
    pair = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        di = dijkstra_grid_jit(free_bin, clusters[i]["xy"][0], clusters[i]["xy"][1])
        for j in range(i + 1, m):
            gx, gy = clusters[j]["xy"]
            d = float(di[gy, gx])
            if d >= 1e8:
                d = float(np.hypot(clusters[i]["xy"][0] - gx, clusters[i]["xy"][1] - gy)) * 3.0
            pair[i, j] = pair[j, i] = d
    order = solve_open_tsp(d_start, pair, node_bonus=None)
    best_idx = order[0]
    goal = clusters[best_idx]["xy"]
    prev_goal = hyst_state.get("prev_goal")
    if prev_goal is not None:
        pm = [i for i, c in enumerate(clusters) if np.hypot(c["xy"][0] - prev_goal[0], c["xy"][1] - prev_goal[1]) <= 7.0]
        if pm and pm[0] != best_idx:
            pi = pm[0]
            if d_start[pi] <= d_start[best_idx] + max(8.0, 0.15 * max(12.0, d_start[best_idx])):
                goal = clusters[pi]["xy"]
    hyst_state["prev_goal"] = goal
    return goal


def select_goal_nbvp_rrt(env, dist_map, clusters, rng: np.random.Generator):
    """Next-Best-View Planner (Bircher et al., ICRA 2016) on 2D occupancy grid."""
    occ_bin = (env.belief == OCCUPIED).astype(np.uint8)
    unk_mask = (env.belief == UNKNOWN).astype(np.uint8)
    free_ys, free_xs = np.where(dist_map < 1e8)
    if len(free_xs) == 0:
        return clusters[0]["xy"]

    nodes = [(env.cx, env.cy)]
    cum_dist = [0.0]
    cum_gain = [0.0]
    n_free = len(free_xs)
    max_iters = 80
    step_len = 12.0
    lam = 0.03

    for _ in range(max_iters):
        if rng.random() < 0.35 and len(clusters) > 0:
            tgt = clusters[int(rng.integers(0, len(clusters)))]["xy"]
            sx, sy = float(tgt[0]), float(tgt[1])
        else:
            ri = int(rng.integers(0, n_free))
            sx, sy = float(free_xs[ri]), float(free_ys[ri])

        best_p, best_d = 0, 1e18
        for idx, (nx, ny) in enumerate(nodes):
            d = (nx - sx) ** 2 + (ny - sy) ** 2
            if d < best_d:
                best_d = d
                best_p = idx
        px, py = nodes[best_p]
        d = float(np.sqrt(best_d))
        if d < 3.0:
            continue
        ratio = min(1.0, step_len / d)
        qx = max(0, min(env.w - 1, int(round(px + (sx - px) * ratio))))
        qy = max(0, min(env.h - 1, int(round(py + (sy - py) * ratio))))
        if env.belief[qy, qx] != FREE or dist_map[qy, qx] >= 1e8:
            continue
        if env.belief[(py + qy) // 2, (px + qx) // 2] != FREE:
            continue
        nd = cum_dist[best_p] + float(np.hypot(qx - px, qy - py))
        g = compute_raycast_gain_jit(qx, qy, occ_bin, unk_mask, env.sensor_range, n_rays=48, max_collision=1, stop_on_unknown=True)
        nodes.append((qx, qy))
        cum_dist.append(nd)
        cum_gain.append(cum_gain[best_p] + g * np.exp(-lam * nd))

    if len(nodes) <= 1 or max(cum_gain) <= 1e-6:
        return select_goal_nearest(env, dist_map, clusters)
    return nodes[int(np.argmax(cum_gain))]


def select_goal_map_pred(env, dist_map, clusters, prob_mean, samples_bin, mode="mapex"):
    """
    Prediction-based frontier baselines:
      - 'det_mappred': deterministic mean-map raycast IG (ignores variance)
      - 'mapex': MapEx ICRA 2025 visvarprob (probabilistic raycast + variance)
      - 'upen': UPEN ICRA 2022 uncertainty-driven frontier scoring
    """
    unk_mask = (env.belief == UNKNOWN).astype(np.uint8)
    p_map = prob_mean.astype(np.float32)
    if samples_bin is not None and len(samples_bin) >= 2:
        var_map = np.var(samples_bin, axis=0).astype(np.float32)
    else:
        var_map = (p_map * (1.0 - p_map)).astype(np.float32)

    best_xy, best_score = clusters[0]["xy"], -1e18
    for c in clusters:
        cx, cy = c["xy"]
        d_m = c["dist_cells"] * env.cell_size
        if mode == "det_mappred":
            occ_pred = (p_map < 0.5).astype(np.uint8)
            ig = compute_raycast_gain_jit(cx, cy, occ_pred, unk_mask, env.sensor_range, n_rays=96, max_collision=1)
            score = ig / (d_m + 4.0)
        elif mode == "mapex":
            exp_unk, exp_var = compute_prob_raycast_gain_jit(cx, cy, p_map, unk_mask, env.sensor_range, n_rays=96)
            score = (exp_unk + 2.5 * exp_var) / (d_m + 4.0)
        elif mode == "upen":
            exp_unk, exp_var = compute_prob_raycast_gain_jit(cx, cy, p_map, unk_mask, env.sensor_range, n_rays=96)
            y0, y1 = max(0, cy - 12), min(env.h, cy + 13)
            x0, x1 = max(0, cx - 12), min(env.w, cx + 13)
            m = unk_mask[y0:y1, x0:x1] == 1
            local_var = float(var_map[y0:y1, x0:x1][m].sum()) if m.any() else 0.0
            score = (exp_unk + 6.0 * exp_var + 0.5 * local_var) * np.exp(-0.03 * d_m)
        else:
            raise ValueError(mode)
        if score > best_score:
            best_score = score
            best_xy = (cx, cy)
    return best_xy


class WGANPredictorWrapper:
    """Wrapper around CogniPlan's official WGAN generator for fair MapEx-WGAN / UPEN-WGAN / Det-MapPred comparisons."""

    def __init__(self, device="cuda", ckpt_path: str = None):
        cog_dir = "repos/CogniPlan"
        if cog_dir not in sys.path:
            sys.path.insert(0, cog_dir)
        from mapinpaint.networks import Generator

        self.device = torch.device(device)
        gen_dir = os.path.join(cog_dir, "checkpoints/wgan_inpainting")
        with open(os.path.join(gen_dir, "config.yaml"), "r") as f:
            cfg = yaml.load(f, Loader=yaml.SafeLoader)
        gen_ckpt_path = ckpt_path if ckpt_path is not None else os.path.join(
            gen_dir, [f for f in os.listdir(gen_dir) if f.startswith("gen") and f.endswith(".pt")][0]
        )
        use_cuda = str(device).startswith("cuda")
        self.netG = Generator(cfg["netG"], use_cuda).to(self.device)
        sd = torch.load(gen_ckpt_path, map_location=self.device, weights_only=False)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        self.netG.load_state_dict(sd, strict=True)
        self.netG.eval()
        self.onehots = torch.tensor(
            [[0.333, 0.333, 0.333], [1, 0, 0], [0, 1, 0], [0, 0, 1],
             [0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6]],
            dtype=torch.float32, device=self.device
        )

    @torch.no_grad()
    def predict_arbitrary_map(self, belief_map: np.ndarray, robot_cell_xy, n_samples: int = 4, **kwargs):
        h, w = belief_map.shape
        if h <= 256 and w <= 256:
            return self._sample_256(belief_map, n_samples)
        rx, ry = int(robot_cell_xy[0]), int(robot_cell_xy[1])
        win_h, win_w = min(256, h), min(256, w)
        y0 = max(0, min(h - win_h, ry - win_h // 2))
        x0 = max(0, min(w - win_w, rx - win_w // 2))
        sub = belief_map[y0 : y0 + win_h, x0 : x0 + win_w]
        p_sub, e_sub, s_sub = self._sample_256(sub, n_samples)
        p_mean = np.full((h, w), 0.5, dtype=np.float32)
        p_mean[belief_map == FREE] = 1.0
        p_mean[belief_map == OCCUPIED] = 0.0
        p_mean[y0 : y0 + win_h, x0 : x0 + win_w] = p_sub
        p_emp = np.full((h, w), 0.5, dtype=np.float32)
        p_emp[belief_map == FREE] = 1.0
        p_emp[belief_map == OCCUPIED] = 0.0
        p_emp[y0 : y0 + win_h, x0 : x0 + win_w] = e_sub
        s_full = np.repeat((p_emp > 0.5)[None], n_samples, axis=0).astype(np.float32)
        s_full[:, belief_map == FREE] = 1.0
        s_full[:, belief_map == OCCUPIED] = 0.0
        s_full[:, y0 : y0 + win_h, x0 : x0 + win_w] = s_sub
        return p_mean, p_emp, s_full

    def _sample_256(self, belief_sub: np.ndarray, n_samples: int = 4):
        h, w = belief_sub.shape
        pt = (256 - h) // 2
        pb = 256 - h - pt
        pl = (256 - w) // 2
        pr = 256 - w - pl
        padded = np.pad(belief_sub, ((pt, pb), (pl, pr)), mode="edge")
        mask = (padded == UNKNOWN).astype(np.float32)
        x_b = torch.from_numpy(padded.astype(np.float32) / 255.0 * 2.0 - 1.0)[None, None].to(self.device)
        m_t = torch.from_numpy(mask)[None, None].to(self.device)
        xb_rep = x_b.expand(n_samples, -1, -1, -1)
        m_rep = m_t.expand(n_samples, -1, -1, -1)
        oh = self.onehots[:n_samples]
        out = self.netG(xb_rep, m_rep, oh)
        inp = out * m_rep + xb_rep * (1.0 - m_rep)
        inp = inp[:, :, pt : pt + h, pl : pl + w].squeeze(1).cpu().numpy()
        p_cont = 1.0 / (1.0 + np.exp(-2.5 * (inp + 0.3)))
        s_bin = (inp > -0.3).astype(np.float32)
        known = belief_sub != UNKNOWN
        is_free = (belief_sub == FREE).astype(np.float32)
        p_mean = np.where(known, is_free, p_cont.mean(axis=0)).astype(np.float32)
        s_bin = np.where(known[None], is_free[None], s_bin).astype(np.float32)
        return p_mean, s_bin.mean(axis=0), s_bin


def run_episode_unified(gt, reachable, start_xy, method, predictor=None, seed=0,
                        max_dist_m=900.0, max_steps=260, auc_dist_ref_m=600.0, n_samples=4):
    env = UnifiedExploreEnv(gt, reachable, start_xy,
                            max_dist_m=max_dist_m, max_steps=max_steps, auc_dist_ref_m=auc_dist_ref_m)
    rng = np.random.default_rng(seed)
    hyst_state = {}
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
        clusters = extract_frontier_clusters(env.belief, dist_map)
        if not clusters:
            done = True
            reason = "no_frontier"
            break

        tp0 = time.perf_counter()
        prob_mean, samples_bin = None, None
        if method in ("det_mappred_wgan", "mapex_wgan", "upen_wgan", "det_mappred_flow", "mapex_flow", "upen_flow", "mapex_lama"):
            prob_mean, _, samples_bin = predictor.predict_arbitrary_map(
                env.belief, (env.cx, env.cy), n_samples=n_samples, seed=seed * 1000 + step_idx
            )
        tp1 = time.perf_counter()

        if method == "nearest":
            goal = select_goal_nearest(env, dist_map, clusters)
        elif method == "ig_frontier":
            goal = select_goal_ig_frontier(env, dist_map, clusters)
        elif method == "ig_hector":
            goal = select_goal_ig_hector(env, dist_map, clusters)
        elif method == "global_tsp":
            goal = select_goal_global_tsp(env, dist_map, clusters)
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
            done = True
            reason = "no_path"
            break

        env.move_along_path(path, max_step_cells=STEP_CELLS)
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
    })


def run_cogniplan_policy_on_unified(gt, reachable, start_xy, device="cuda", n_samples=4,
                                    max_dist_m=900.0, max_steps=260, auc_dist_ref_m=600.0, ckpt_cache=None):
    """Evaluate official CoRL 2025 CogniPlan PolicyNet inside UnifiedExploreEnv."""
    cog_dir = "repos/CogniPlan"
    if cog_dir not in sys.path:
        sys.path.insert(0, cog_dir)
    import planner.parameter as param
    from planner.model import PolicyNet
    from planner.utils import MapInfo
    from planner.agent import Agent
    from planner.node_manager import NodeManager
    from planner.ground_truth_node_manager import GroundTruthNodeManager

    net, pred, dev = ckpt_cache
    env = UnifiedExploreEnv(gt, reachable, start_xy, max_dist_m=max_dist_m, max_steps=max_steps, auc_dist_ref_m=auc_dist_ref_m)
    orig_x = -np.round(start_xy[0] * CELL_SIZE, 1)
    orig_y = -np.round(start_xy[1] * CELL_SIZE, 1)

    class _NoPred:
        device = dev
        nsample = 0

    robot = Agent(net, _NoPred(), device=str(dev), plot=False)
    location_history = []
    loop_detected = False
    path_to_nf = []
    t_prior_list, t_plan_list, t_step_list = [], [], []
    done = False
    reason = "max_steps"

    def _to_coords(cx, cy):
        return np.array([np.round(cx * CELL_SIZE + orig_x, 1), np.round(cy * CELL_SIZE + orig_y, 1)])

    def _to_cell(coords):
        return (int(round((coords[0] - orig_x) / CELL_SIZE)), int(round((coords[1] - orig_y) / CELL_SIZE)))

    def _sync_agent():
        loc_c = _to_coords(env.cx, env.cy)
        belief_f = env.belief.astype(float)
        if env.h <= 250 and env.w <= 250:
            crop_b, ox, oy = belief_f, orig_x, orig_y
            local_xy = (env.cx, env.cy)
        else:
            wh, ww = min(250, env.h), min(250, env.w)
            y0 = max(0, min(env.h - wh, env.cy - wh // 2))
            x0 = max(0, min(env.w - ww, env.cx - ww // 2))
            crop_b = belief_f[y0 : y0 + wh, x0 : x0 + ww]
            ox = np.round(orig_x + x0 * CELL_SIZE, 1)
            oy = np.round(orig_y + y0 * CELL_SIZE, 1)
            local_xy = (env.cx - x0, env.cy - y0)
            robot.node_manager = NodeManager(plot=False)
        map_info = MapInfo(crop_b, ox, oy, CELL_SIZE)
        robot.update_map(map_info)
        try:
            robot.update_location(loc_c)
        except AttributeError:
            robot.node_manager = NodeManager(plot=False)
            robot.location = loc_c
        robot.update_updating_map(loc_c)
        robot.update_frontiers()
        robot.node_manager.update_graph(loc_c, robot.frontier, robot.updating_map_info, robot.map_info)
        tp0 = time.perf_counter()
        if n_samples > 0:
            p_mean, _, s_bin = pred.predict_arbitrary_map(crop_b.astype(np.uint8), local_xy, n_samples=n_samples)
            p_mean_255 = p_mean * 255.0
            p_max_255 = np.where(s_bin.max(axis=0) > 0.5, FREE, OCCUPIED)
            robot.pred_mean_map_info = MapInfo(p_mean_255, ox, oy, CELL_SIZE)
            robot.pred_max_map_info = MapInfo(p_max_255, ox, oy, CELL_SIZE)
        else:
            robot.pred_mean_map_info = MapInfo(crop_b.copy(), ox, oy, CELL_SIZE)
            robot.pred_max_map_info = MapInfo(crop_b.copy(), ox, oy, CELL_SIZE)
        tp1 = time.perf_counter()
        robot.pred_node_manager = GroundTruthNodeManager(robot.node_manager, robot.pred_max_map_info, device=str(dev), plot=False)
        obs = [t.to(dev) for t in robot.get_observation()]
        return obs, (tp1 - tp0) * 1000.0

    try:
        obs, p_ms = _sync_agent()
    except Exception as e:
        return env.summary(False, f"init_err:{type(e).__name__}", {"ms_step_mean": 0.0, "ms_prior_mean": 0.0, "ms_plan_mean": 0.0})

    for step_idx in range(max_steps):
        if env.explored_rate >= 0.99:
            done = True
            reason = "explored_99"
            break
        if env.travel_dist >= max_dist_m:
            reason = "max_dist"
            break
        ts0 = time.perf_counter()
        loc_c = _to_coords(env.cx, env.cy)
        location_history.append(loc_c.copy())
        try:
            if len(location_history) >= 4 and np.array_equal(location_history[-1], location_history[-3]) and np.array_equal(location_history[-2], location_history[-4]):
                loop_detected = True
                path_to_nf = list(robot.pred_node_manager.path_to_nearest_frontier)
            if loop_detected and len(path_to_nf) > 0:
                nxt_c = np.array(path_to_nf.pop(0))
                if not path_to_nf:
                    loop_detected = False
            else:
                loop_detected = False
                nxt_c, _ = robot.select_next_waypoint(obs, greedy=True)
            gx, gy = max(0, min(env.w - 1, _to_cell(nxt_c)[0])), max(0, min(env.h - 1, _to_cell(nxt_c)[1]))
            tp_end = time.perf_counter()
            if np.hypot(gx - env.cx, gy - env.cy) <= 22.0 and env.gt[gy, gx] == FREE:
                env.move_to_exact(gx, gy)
            else:
                dmap = env.get_dist_map()
                path = trace_path_from_dist(dmap, env.cx, env.cy, gx, gy)
                if len(path) < 2:
                    cl = extract_frontier_clusters(env.belief, dmap)
                    if not cl:
                        done = True
                        reason = "no_frontier"
                        break
                    g2 = select_goal_nearest(env, dmap, cl)
                    path = trace_path_from_dist(dmap, env.cx, env.cy, g2[0], g2[1])
                env.move_along_path(path, max_step_cells=STEP_CELLS)
                # Snap node manager if off-grid
                robot.node_manager = NodeManager(plot=False)
                loc_c2 = _to_coords(env.cx, env.cy)
                pass
            obs, p_ms = _sync_agent()
        except Exception as e:
            reason = f"step_err:{type(e).__name__}:{str(e)[:40]}"
            break
        t_prior_list.append(p_ms)
        t_plan_list.append((tp_end - ts0) * 1000.0)
        t_step_list.append((time.perf_counter() - ts0) * 1000.0)

        if not (robot.utility > 0).any():
            dmap = env.get_dist_map()
            cl = extract_frontier_clusters(env.belief, dmap)
            if not cl:
                done = True
                reason = "no_frontier"
                break
            g2 = select_goal_nearest(env, dmap, cl)
            path = trace_path_from_dist(dmap, env.cx, env.cy, g2[0], g2[1])
            if len(path) >= 2:
                env.move_along_path(path, max_step_cells=STEP_CELLS)
                try:
                    obs, _ = _sync_agent()
                except Exception:
                    pass

    return env.summary(done, reason, {
        "ms_step_mean": float(np.mean(t_step_list)) if t_step_list else 0.0,
        "ms_prior_mean": float(np.mean(t_prior_list)) if t_prior_list else 0.0,
        "ms_plan_mean": float(np.mean(t_plan_list)) if t_plan_list else 0.0,
    })


@ray.remote(num_cpus=1)
class BaselineWorker:
    def __init__(self, method: str, device: str, n_samples: int, flow_ckpt: str):
        torch.set_num_threads(1)
        self.method = method
        self.device = device
        self.n_samples = n_samples
        self.predictor = None
        self.cog_cache = None
        if method in ("det_mappred_wgan", "mapex_wgan", "upen_wgan"):
            self.predictor = WGANPredictorWrapper(device=device)
        elif method in ("det_mappred_flow", "mapex_flow", "upen_flow"):
            from flow_prior import FlowLayoutPredictor
            self.predictor = FlowLayoutPredictor(flow_ckpt, device=device)
        elif method == "mapex_lama":
            from lama_prior import LaMaEnsembleWrapper
            self.predictor = LaMaEnsembleWrapper(device=device, use_ensemble=True)
        elif method.startswith("cogniplan_"):
            cog_dir = "repos/CogniPlan"
            sys.path.insert(0, cog_dir)
            import planner.parameter as param
            from planner.model import PolicyNet
            dev = torch.device(device)
            net = PolicyNet(param.NODE_INPUT_DIM, param.EMBEDDING_DIM).to(dev)
            ck = torch.load(os.path.join(cog_dir, "checkpoints/cogniplan_exp_pred7/checkpoint.pth"),
                            weights_only=True, map_location=dev)
            net.load_state_dict(ck["policy_model"])
            net.eval()
            pred = WGANPredictorWrapper(device=device) if n_samples > 0 else None
            self.cog_cache = (net, pred, dev)

    def run_task(self, item):
        if item["dataset"] == "synth":
            gt, reach, start = load_cogniplan_map(item["map_path"])
            max_dist, max_steps, auc_ref = 900.0, 260, 600.0
        else:
            gt, reach, start = load_kth_map(item["map_dir"], item["start_xy"], ds=4)
            max_dist, max_steps, auc_ref = 1600.0, 460, 1000.0

        if self.method.startswith("cogniplan_"):
            res = run_cogniplan_policy_on_unified(
                gt, reach, start, device=self.device, n_samples=self.n_samples,
                max_dist_m=max_dist, max_steps=max_steps, auc_dist_ref_m=auc_ref, ckpt_cache=self.cog_cache
            )
        else:
            res = run_episode_unified(
                gt, reach, start, method=self.method, predictor=self.predictor,
                seed=item["idx"], max_dist_m=max_dist, max_steps=max_steps,
                auc_dist_ref_m=auc_ref, n_samples=self.n_samples
            )
        res["method"] = self.method
        res["idx"] = item["idx"]
        res["layout"] = item["layout"]
        res["map_name"] = item["map_name"]
        return res


def build_items(split_name: str, splits_path: str = "data/splits.json"):
    with open(splits_path) as f:
        sp = json.load(f)
    items = []
    if split_name in ("val_150", "test_150"):
        for i, p in enumerate(sp[split_name]):
            bn = os.path.basename(p)
            lay = "room" if "room" in bn else ("tunnel" if "tunnel" in bn else "outdoor")
            items.append({"dataset": "synth", "idx": i, "map_path": p, "map_name": bn, "layout": lay})
    elif split_name in ("kth_dev", "kth_test"):
        for i, e in enumerate(sp[split_name]):
            items.append({
                "dataset": "kth", "idx": i, "map_dir": e["map_dir"], "start_xy": e["start_xy"],
                "map_name": f"{e['map_name']}_s{e['start_id']}", "layout": "kth"
            })
    else:
        raise ValueError(split_name)
    return items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=["val_150", "test_150", "kth_dev", "kth_test"])
    parser.add_argument("--methods", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--n_samples", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--flow_ckpt", default="runs/flow_prior/best.pt")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out_csv", required=True)
    args = parser.parse_args()

    items = build_items(args.split)
    if args.limit > 0:
        items = items[: args.limit]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)

    ray.init(ignore_reinit_error=True)
    all_rows = []
    for m in methods:
        ns = 0 if m in ("nearest", "ig_frontier", "ig_hector", "global_tsp", "nbvp_rrt", "cogniplan_n0") else (7 if m == "cogniplan_n7" else args.n_samples)
        uses_gpu = m in ("det_mappred_wgan", "mapex_wgan", "upen_wgan", "det_mappred_flow", "mapex_flow", "upen_flow", "mapex_lama", "cogniplan_n0", "cogniplan_n4", "cogniplan_n7")
        dev = args.device if uses_gpu else "cpu"
        gpu_frac = min(0.06, 0.9 / max(1, args.num_workers)) if dev == "cuda" else 0.0
        nw = min(args.num_workers, len(items))
        t0 = time.perf_counter()
        print(f"=== Running {m} on {args.split} (n={len(items)}, dev={dev}, workers={nw}, ns={ns}) ===", flush=True)
        WCls = BaselineWorker.options(num_gpus=gpu_frac)
        workers = [WCls.remote(m, dev, ns, args.flow_ckpt) for _ in range(nw)]
        pending = {}
        nxt = 0
        rows = []
        for wid, w in enumerate(workers):
            if nxt < len(items):
                pending[w.run_task.remote(items[nxt])] = wid
                nxt += 1
        while pending:
            done_f, _ = ray.wait(list(pending.keys()), num_returns=1)
            for f in done_f:
                wid = pending.pop(f)
                rows.append(ray.get(f))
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
        ms = np.mean([r["ms_step_mean"] for r in rows])
        print(f"  DONE {m:18s}: SR={sr:.3f} Dist={td:.2f}+/-{std:.2f} AUC={auc:.4f} Cov={cov:.4f} Loops={loops:4d} ms/st={ms:.1f} wall={time.perf_counter()-t0:.1f}s", flush=True)

    ray.shutdown()
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"Saved {len(all_rows)} rows to {args.out_csv}", flush=True)


if __name__ == "__main__":
    main()
