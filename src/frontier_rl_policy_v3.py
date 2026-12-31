"""
SpecVis-RL v3: Scale-Invariant Tour-Conditioned Frontier-Graph Attention Policy (~0.18M params).

Upgrades over v2:
  1) MAX_K_V3 = 18 so large KTH buildings never drop nearby corridor frontiers.
  2) Log-compressed + median-relative geodesic distances (zero clipping OOD on large buildings).
  3) Pocket-aware Horizon-Latency tour conditioning (clears dead-end rooms before backtracking).
  4) Trained with exact joint Area + AUC-regret + Distance reward (see train_frontier_ppo_v8_final.py).
"""
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unified_sim import (
    CELL_SIZE, FREE, OCCUPIED, UNKNOWN, STEP_CELLS,
    extract_frontier_clusters, trace_path_from_dist,
    compute_raycast_gain_jit, compute_prob_raycast_gain_jit,
)
from car_flow_v2 import _is_near_visited, _would_reverse_recent
from car_flow_v5 import (
    _pairwise_dijkstra_coarse_jit,
    _extract_fp_sparse_list_jit, _select_standoff_viewpoint_fast,
    viewpoint_overlap_merge_sparse,
)
from car_flow_v7 import _count_free_jit, _build_cost_coarse_2x_jit
from probe_ray_calib_v8 import _corr_prob_raycast_jit, _corr_pipe_gain_jit
from specvis_planner_v8 import _denoise_2pass_jit, solve_horizon_latency_tour, ConformalLocalCalibrator
from planners_baselines import select_goal_nearest
from frontier_rl_policy import EdgeBiasedAttnBlock, FrontierWorkspace

MAX_K_V3 = 18
NODE_FEAT_DIM_V3 = 24
GLOBAL_CTX_DIM_V3 = 5


class TourFrontierAttnPolicyV3(nn.Module):
    """Scale-Invariant Tour-Conditioned Frontier-Graph Attention Actor-Critic (~0.18M params)."""

    def __init__(self, node_dim: int = NODE_FEAT_DIM_V3, global_dim: int = GLOBAL_CTX_DIM_V3,
                 d_model: int = 96, n_heads: int = 4, n_layers: int = 2):
        super().__init__()
        self.node_enc = nn.Sequential(
            nn.Linear(node_dim + global_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(inplace=True),
            nn.Linear(d_model, d_model),
        )
        self.layers = nn.ModuleList([
            EdgeBiasedAttnBlock(d_model=d_model, n_heads=n_heads, ffn_dim=d_model * 2)
            for _ in range(n_layers)
        ])
        self.pool_score = nn.Linear(d_model, 1)
        self.actor_head = nn.Sequential(
            nn.Linear(d_model * 2, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )
        self.critic_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, node_feats, pair_dist_norm, global_ctx, valid_mask):
        B, K, _ = node_feats.shape
        g_exp = global_ctx.unsqueeze(1).expand(B, K, -1)
        x = self.node_enc(torch.cat([node_feats, g_exp], dim=-1))
        x = x * valid_mask.unsqueeze(-1).to(x.dtype)
        for blk in self.layers:
            x = blk(x, pair_dist_norm, valid_mask)
        pw = self.pool_score(x).squeeze(-1).masked_fill(~valid_mask, -1e9)
        pw = F.softmax(pw, dim=-1).unsqueeze(-1)
        g_pool = (x * pw).sum(dim=1)
        g_cat = g_pool.unsqueeze(1).expand(B, K, -1)
        logits = self.actor_head(torch.cat([x, g_cat], dim=-1)).squeeze(-1)
        logits = logits.masked_fill(~valid_mask, -1e9)
        value = self.critic_head(g_pool).squeeze(-1)
        return logits, value

    def get_action_and_value(self, node_feats, pair_dist_norm, global_ctx, valid_mask, action=None, greedy=False):
        logits, value = self.forward(node_feats, pair_dist_norm, global_ctx, valid_mask)
        dist = Categorical(logits=logits)
        if action is None:
            action = logits.argmax(dim=-1) if greedy else dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value


def _open_tsp_len(order, vp_dist, pair_dist):
    if len(order) == 0:
        return 0.0
    total = float(vp_dist[order[0]])
    for k in range(1, len(order)):
        total += float(pair_dist[order[k - 1], order[k]])
    return total


def extract_tour_graph_obs_v3(
    env, dist_map, clusters, bel_plan, p_cal, tau_t, r_free_obs, n_free_obs,
    ws: FrontierWorkspace, prev_goal=None, heading_vec=(0.0, 0.0),
    use_prior: bool = True, use_viewpoint: bool = True,
    eta_capture: float = 0.65, theta_marg: float = 0.58, max_so_frac: float = 0.85,
    ray_pow: float = 0.22, occ_thr: float = 0.40, stagnation_steps: int = 0,
    use_scale_damp: bool = True, damp_mult: float = 3.0, w_pock: float = 0.35,
):
    unk_mask = (bel_plan == UNKNOWN).astype(np.uint8)
    occ_mask = (env.belief == OCCUPIED).astype(np.uint8)
    var_map = (p_cal * (1.0 - p_cal)).astype(np.float32)
    sr = float(env.sensor_range)
    max_so = int(max_so_frac * env.sensor_range)

    m = len(clusters)
    exp_unk = np.zeros(m, dtype=np.float64)
    corr_unk = np.zeros(m, dtype=np.float64)
    exp_var = np.zeros(m, dtype=np.float64)
    vois = np.zeros(m, dtype=np.float64)
    raw_dist = np.array([float(c["dist_cells"]) for c in clusters], dtype=np.float64)
    cl_sizes = np.array([float(c.get("size", 4)) for c in clusters], dtype=np.float64)

    for i, c in enumerate(clusters):
        fx, fy = c["xy"]
        if use_prior:
            eu_s, ev_s = compute_prob_raycast_gain_jit(fx, fy, p_cal, unk_mask, env.sensor_range, n_rays=36)
            eu_c, ev_c = _corr_prob_raycast_jit(fx, fy, p_cal, unk_mask, env.sensor_range, n_rays=36, ray_pow=ray_pow, occ_thr=occ_thr)
            exp_unk[i] = eu_s
            corr_unk[i] = eu_c
            exp_var[i] = 0.5 * (ev_s + ev_c)
            vois[i] = max(0.5, eu_c + 4.0 * ev_c)
        else:
            eu_g = compute_raycast_gain_jit(fx, fy, occ_mask, unk_mask, env.sensor_range, n_rays=36, max_collision=1, stop_on_unknown=True)
            exp_unk[i] = eu_g
            corr_unk[i] = eu_g
            exp_var[i] = 0.0
            vois[i] = max(0.5, eu_g)

    vp_xy = [c["xy"] for c in clusters]
    vp_dist = raw_dist.copy()
    if use_viewpoint and m >= 1:
        for i, c in enumerate(clusters):
            fx, fy = c["xy"]
            vxy, vd, moved = _select_standoff_viewpoint_fast(
                env, dist_map, fx, fy, raw_dist[i], p_cal, unk_mask,
                eta_capture, max_so, ws.cs, ws.cw, ws.cos36, ws.sin36,
                ws.base_buf, ws.cand_buf, ws.touched_b, ws.touched_c,
            )
            if moved and (_is_near_visited(vxy, env.pose_history, radius=3.0) or stagnation_steps >= 4):
                vxy, vd = (fx, fy), raw_dist[i]
            vp_xy[i] = vxy; vp_dist[i] = vd
        if m > 2:
            fp_idxs, fp_vals, fp_sums = [], [], []
            for i in range(m):
                vx, vy = vp_xy[i]
                ix, vl, fs = _extract_fp_sparse_list_jit(
                    vx, vy, p_cal, unk_mask, env.sensor_range,
                    ws.cos36, ws.sin36, ws.cs, ws.cw, ws.base_buf,
                )
                fp_idxs.append(ix); fp_vals.append(vl); fp_sums.append(fs)
            keep, v_upd = viewpoint_overlap_merge_sparse(
                fp_idxs, fp_vals, fp_sums, vois, vp_xy, vp_dist, sr, theta_cov=theta_marg,
            )
            if keep:
                clusters = [clusters[i] for i in keep]
                vp_xy = [vp_xy[i] for i in keep]
                vp_dist = vp_dist[keep]
                raw_dist = raw_dist[keep]
                cl_sizes = cl_sizes[keep]
                exp_unk = exp_unk[keep]
                corr_unk = corr_unk[keep]
                exp_var = exp_var[keep]
                vois = v_upd[keep]
                m = len(clusters)

    if m > MAX_K_V3:
        idx_near = list(np.argsort(vp_dist)[:13])
        rem = [i for i in range(m) if i not in idx_near]
        idx_voi = sorted(rem, key=lambda i: -vois[i])[: MAX_K_V3 - 13]
        keep_k = sorted(set(idx_near + idx_voi))
        clusters = [clusters[i] for i in keep_k]
        vp_xy = [vp_xy[i] for i in keep_k]
        vp_dist = vp_dist[keep_k]
        raw_dist = raw_dist[keep_k]
        cl_sizes = cl_sizes[keep_k]
        exp_unk = exp_unk[keep_k]
        corr_unk = corr_unk[keep_k]
        exp_var = exp_var[keep_k]
        vois = vois[keep_k]
        m = len(clusters)

    # Exact coarse pairwise geodesic distances (SENTINEL = -1.0!)
    pair_dist = np.full((m, m), -1.0, dtype=np.float64)
    for i in range(m):
        pair_dist[i, i] = 0.0
    if m > 1:
        _build_cost_coarse_2x_jit(bel_plan, OCCUPIED, ws.ch, ws.cw, ws.c_coarse)
        vx_c = np.array([min(ws.cw - 1, vx // ws.cs) for vx, _ in vp_xy], dtype=np.int32)
        vy_c = np.array([min(ws.ch - 1, vy // ws.cs) for _, vy in vp_xy], dtype=np.int32)
        ws.stamp_buf.fill(0)
        _pairwise_dijkstra_coarse_jit(
            ws.c_coarse, vx_c, vy_c, ws.ch, ws.cw, ws.dist_buf, ws.stamp_buf,
            ws.heap_d, ws.heap_y, ws.heap_x, pair_dist, vp_dist,
        )
    for i in range(m):
        for j in range(m):
            if pair_dist[i, j] < 0.0:
                pair_dist[i, j] = float(np.hypot(vp_xy[i][0] - vp_xy[j][0], vp_xy[i][1] - vp_xy[j][1])) * 1.25

    if use_prior:
        pu = p_cal[unk_mask == 1]
        rem_mass = float(pu[pu >= 0.40].sum()) if pu.size > 0 else 0.0
        obs_progress = float(n_free_obs) / (float(n_free_obs) + rem_mass + 1.0)
        rem_frac = 1.0 - obs_progress
    else:
        obs_progress = 1.0
        rem_frac = 0.0

    # Scale-coupled horizon damping: synthetic stays in AUC-aware latency mode;
    # large multi-wing buildings smoothly transition toward wing-completing tour mode.
    scale_ratio = float(n_free_obs) / (float(damp_mult) * math.pi * sr * sr)
    damp = (1.0 / (1.0 + scale_ratio * scale_ratio)) if use_scale_damp else 1.0

    # Distance-Advantage isolation pocket closure bonus: clear nearby peripheral rooms before crossing wings
    pocket_bonus = np.zeros(m, dtype=np.float64)
    if m > 1:
        mean_pd_arr = np.array([float(pair_dist[i].sum()) / float(m - 1) for i in range(m)], dtype=np.float64)
        med_mpd = float(np.median(mean_pd_arr))
        for i in range(m):
            min_nb = min(pair_dist[i, j] for j in range(m) if j != i)
            if vp_dist[i] <= 0.75 * sr and min_nb >= 1.15 * sr:
                pocket_bonus[i] = 0.25 * sr
            if w_pock > 0.0 and vp_dist[i] <= 1.2 * sr and mean_pd_arr[i] > med_mpd:
                iso_b = float(w_pock) * max(0.0, mean_pd_arr[i] - vp_dist[i])
                if iso_b > pocket_bonus[i]:
                    pocket_bonus[i] = iso_b

    # Combinatorial global tours: Open-TSP & Scale-Damped Pocket-Aware Info-Latency Tour
    zero_p = np.zeros(m, dtype=np.float64)
    if m == 1:
        ord_tsp = [0]
        ord_lat = [0]
    else:
        pb_tsp = pocket_bonus if (use_scale_damp and scale_ratio > 0.8) else zero_p
        ord_tsp, _ = solve_horizon_latency_tour(vp_dist, pair_dist, vois, pb_tsp, omega_eff=0.0, tour_w=1.0)
        omega_lat = 40.0 * max(0.05, rem_frac) * damp if use_prior else 0.0
        tour_w_lat = float(np.clip(1.0 - 0.35 * rem_frac * damp, 0.55, 1.0)) if use_prior else 1.0
        ord_lat, _ = solve_horizon_latency_tour(vp_dist, pair_dist, vois, pocket_bonus, omega_eff=omega_lat, tour_w=tour_w_lat)

    pos_tsp = np.zeros(m, dtype=np.int32)
    pos_lat = np.zeros(m, dtype=np.int32)
    for rk, idx in enumerate(ord_tsp):
        pos_tsp[idx] = rk
    for rk, idx in enumerate(ord_lat):
        pos_lat[idx] = rk
    len_tsp_opt = _open_tsp_len(ord_tsp, vp_dist, pair_dist)

    rank_d = np.empty(m, dtype=np.float64)
    for rk, idx in enumerate(np.argsort(vp_dist)):
        rank_d[idx] = float(rk) / float(max(1, m - 1))

    med_d = float(max(sr, np.median(vp_dist))) if m > 0 else sr
    hx, hy = heading_vec
    h_norm = math.hypot(hx, hy)

    node_feats = np.zeros((MAX_K_V3, NODE_FEAT_DIM_V3), dtype=np.float32)
    pair_norm = np.zeros((MAX_K_V3, MAX_K_V3), dtype=np.float32)
    valid_mask = np.zeros(MAX_K_V3, dtype=bool)
    valid_mask[:m] = True
    # Scale-safe log-compressed pairwise geodesic distances (zero clipping OOD on large KTH maps!)
    pair_norm[:m, :m] = np.clip(np.log1p(pair_dist / (2.0 * sr)), 0.0, 5.0).astype(np.float32)

    for i in range(m):
        vx, vy = vp_xy[i]
        d_rob = float(vp_dist[i])
        d_m = d_rob * CELL_SIZE
        d_euc = float(math.hypot(vx - env.cx, vy - env.cy))
        detour = float(np.clip(d_rob / max(1.0, d_euc), 1.0, 4.0))
        d_rel_med = float(np.clip(math.log1p(d_rob / med_d), 0.0, 4.0))

        y0, y1 = max(0, vy - 10), min(env.h, vy + 11)
        x0, x1 = max(0, vx - 10), min(env.w, vx + 11)
        um = unk_mask[y0:y1, x0:x1] == 1
        loc_unc = float(var_map[y0:y1, x0:x1][um].sum()) if (use_prior and um.any()) else 0.0

        if use_prior:
            path_i = trace_path_from_dist(dist_map, env.cx, env.cy, vx, vy)
            if len(path_i) >= 2:
                wps = path_i[::STEP_CELLS]
                if wps[-1] != path_i[-1]:
                    wps.append(path_i[-1])
                if len(wps) > 7:
                    wps = [wps[j] for j in np.linspace(0, len(wps) - 1, 7, dtype=int)]
                wx = np.array([p[0] for p in wps], dtype=np.int32)
                wy = np.array([p[1] for p in wps], dtype=np.int32)
            else:
                wx = np.array([vx], dtype=np.int32); wy = np.array([vy], dtype=np.int32)
            pipe_g = float(_corr_pipe_gain_jit(
                wx, wy, p_cal, var_map, unk_mask, ws.seen_buf, ws.touched_pipe,
                env.sensor_range, n_rays=20, ray_pow=ray_pow, occ_thr=occ_thr, beta_var=3.0,
            ))
        else:
            pipe_g = float(corr_unk[i])

        pipe_rate = pipe_g / (d_m + 4.0)
        voi_rate = (corr_unk[i] + 3.0 * exp_var[i]) / (d_m + 4.0)
        so_save = (raw_dist[i] - d_rob) / sr

        if m > 1:
            row = pair_dist[i]
            mean_pd = float(row.sum()) / float(m - 1)
            min_pd = float(min(row[j] for j in range(m) if j != i))
        else:
            mean_pd, min_pd = 0.0, 0.0
        two_step = math.log1p((d_rob + min_pd) / sr)

        cos_h = float(((vx - env.cx) * hx + (vy - env.cy) * hy) / (d_euc * h_norm)) if (h_norm > 1e-3 and d_euc > 1e-3) else 0.0
        near_prev = float(math.exp(-math.hypot(vx - prev_goal[0], vy - prev_goal[1]) / 8.0)) if prev_goal is not None else 0.0

        tsp_rk = float(pos_tsp[i]) / float(max(1, m - 1))
        lat_rk = float(pos_lat[i]) / float(max(1, m - 1))
        is_tsp_0 = 1.0 if i == ord_tsp[0] else 0.0
        is_lat_0 = 1.0 if i == ord_lat[0] else 0.0
        if i == ord_tsp[0] or m <= 1:
            regret = 0.0
        else:
            alt_ord = [i] + [x for x in ord_tsp if x != i]
            regret = math.log1p(max(0.0, (_open_tsp_len(alt_ord, vp_dist, pair_dist) - len_tsp_opt) / sr))

        node_feats[i] = np.array([
            np.clip(math.log1p(d_rob / sr), 0.0, 4.0),
            np.clip(math.log1p(d_euc / sr), 0.0, 4.0),
            d_rel_med,
            detour,
            rank_d[i],
            np.clip(exp_unk[i] / 200.0, 0.0, 6.0),
            np.clip(corr_unk[i] / 400.0, 0.0, 6.0),
            np.clip(exp_var[i] / 40.0, 0.0, 6.0),
            np.clip(loc_unc / 60.0, 0.0, 6.0),
            np.clip(pipe_g / 600.0, 0.0, 6.0),
            np.clip(pipe_rate / 40.0, 0.0, 6.0),
            np.clip(voi_rate / 30.0, 0.0, 6.0),
            np.clip(so_save, -1.0, 2.0),
            np.clip(math.log1p(cl_sizes[i]) / 4.0, 0.0, 2.0),
            np.clip(math.log1p(mean_pd / sr), 0.0, 4.0),
            np.clip(math.log1p(min_pd / sr), 0.0, 4.0),
            np.clip(two_step, 0.0, 5.0),
            cos_h,
            near_prev,
            tsp_rk,
            lat_rk,
            is_tsp_0,
            is_lat_0,
            np.clip(regret, 0.0, 4.0),
        ], dtype=np.float32)

    global_ctx = np.array([
        float(r_free_obs),
        float(tau_t),
        float(m) / float(MAX_K_V3),
        float(np.clip(obs_progress, 0.0, 1.0)),
        float(np.clip(rem_frac, 0.0, 1.0)),
    ], dtype=np.float32)

    # Precompute mean pairwise geodesic distance & Euclidean frontier-cloud spatial span (in R_s units)
    mean_pd_arr = np.array([float(pair_dist[i].sum()) / float(m - 1) if m > 1 else 0.0 for i in range(m)], dtype=np.float64)
    if m > 1:
        pts_v = np.array(vp_xy, dtype=np.float64)
        d_euc_mat = np.hypot(pts_v[:, None, 0] - pts_v[None, :, 0], pts_v[:, None, 1] - pts_v[None, :, 1])
        diam_sr = float(d_euc_mat.max()) / sr
    else:
        diam_sr = 0.0

    obs = {
        "node_feats": node_feats,
        "pair_dist_norm": pair_norm,
        "global_ctx": global_ctx,
        "valid_mask": valid_mask,
        "mean_pd_arr": mean_pd_arr,
        "diam_sr": diam_sr,
    }
    return obs, vp_xy, clusters, vp_dist, vois, ord_lat


def run_specvis_rl_v3_episode(
    env, predictor, policy: TourFrontierAttnPolicyV3, cfg: dict,
    device="cpu", seed: int = 0, greedy: bool = True,
    record_curve: bool = False, record_trace: bool = False, snapshot_cov: float = None,
):
    use_prior = bool(cfg.get("use_prior", True))
    use_calib = bool(cfg.get("use_calib", True))
    use_viewpoint = bool(cfg.get("use_viewpoint", True))
    use_rl = bool(cfg.get("use_rl", True))
    non_rl_mode = cfg.get("non_rl_mode", "rate")  # "rate" | "lat_tour"
    eta_loc = float(cfg.get("eta_loc", 0.50))
    eta_loc_clean = float(cfg.get("eta_loc_clean", 0.25))
    eta_loc_shift = float(cfg.get("eta_loc_shift", 0.85))
    use_scale_damp = bool(cfg.get("use_scale_damp", False))
    damp_mult = float(cfg.get("damp_mult", 3.0))
    w_pock = float(cfg.get("w_pock", 0.0))
    lam_wing = float(cfg.get("lam_wing", 0.0))
    diam_thr = float(cfg.get("diam_thr", 3.8))
    beta_early = float(cfg.get("beta_early", 0.0))
    use_noise_gate = bool(cfg.get("use_noise_gate", True))
    tau_fallback = float(cfg.get("tau_fallback", 0.45))
    ray_pow = float(cfg.get("ray_pow", 0.22))
    occ_thr = float(cfg.get("occ_thr", 0.40))
    eta_capture = float(cfg.get("eta_capture", 0.65))
    theta_marg = float(cfg.get("theta_marg", 0.58))
    max_so_frac = float(cfg.get("max_so_frac", 0.85))
    use_antiorbit = bool(cfg.get("use_antiorbit", True))

    calib = ConformalLocalCalibrator(
        env.gt.shape,
        ewma_alpha=cfg.get("ewma_alpha", 0.12),
        beta_e=cfg.get("beta_e", 4.5),
        e_ref=cfg.get("e_ref", 0.16),
        c_conf=cfg.get("c_conf", 0.18),
        deadband_m=cfg.get("deadband_m", 0.04),
        use_local_res=(use_calib and use_prior),
        loc_decay=float(cfg.get("loc_decay", 0.92)),
        eta_loc=eta_loc,
        loc_clip=float(cfg.get("loc_clip", 1.2)),
        enabled=(use_calib and use_prior),
    )
    ws = FrontierWorkspace(env.h, env.w, env.sensor_range, coarse_stride=2)

    prev_goal = None
    heading_vec = (0.0, 0.0)
    stagnation_steps = 0
    noisy_latch = 0
    t_prior_list, t_plan_list, t_step_list = [], [], []
    traj = [(env.cx, env.cy)] if record_trace else None
    cov_hist = [float(env.explored_rate)] if record_trace else None
    mid_snap = None
    done, reason = False, "max_steps"

    dev = torch.device(device)
    if policy is not None:
        policy.eval()

    for step_idx in range(env.max_steps):
        if env.explored_rate >= 0.99:
            done, reason = True, "explored_99"; break
        if env.travel_dist >= env.max_dist_m:
            reason = "max_dist"; break

        ts0 = time.perf_counter()
        dist_map = env.get_dist_map()
        noisy_mode = False
        bel_pred = env.belief
        speck_ratio = 0.0
        if use_calib:
            bel_den, n_specks, n_free_obs = _denoise_2pass_jit(env.belief, FREE, OCCUPIED, UNKNOWN, 5, 6)
            speck_ratio = float(n_specks) / float(max(1, n_free_obs))
            is_speck = (n_specks >= 3 and n_free_obs >= 60 and speck_ratio >= 0.0010)
            if is_speck:
                noisy_latch = 12
            else:
                noisy_latch = max(0, noisy_latch - 1)
            if noisy_latch > 0:
                bel_pred = bel_den
                noisy_mode = True
        else:
            n_free_obs = _count_free_jit(env.belief, FREE)

        # Keep frontier clusters strictly aligned with env.belief & dist_map (zero mismatch!)
        clusters = extract_frontier_clusters(
            env.belief, dist_map, min_cluster_size=2, max_clusters=24,
        )
        if not clusters:
            done, reason = True, "no_frontier"; break

        # Conformal sensing-noise & prior-shift safety gate (strictly zero-GT)
        use_prior_eff = use_prior
        if use_calib and use_prior and use_noise_gate:
            if noisy_mode or calib.tau < tau_fallback:
                use_prior_eff = False

        tp0 = time.perf_counter()
        if use_prior_eff and predictor is not None:
            p_raw, _, _ = predictor.predict_arbitrary_map(
                bel_pred, (env.cx, env.cy), n_samples=1, n_steps=1,
                seed=seed + step_idx * 31, marginal_only=True,
            )
        else:
            p_raw = np.where(env.belief == FREE, 1.0, 0.0).astype(np.float32)
        tp1 = time.perf_counter()

        # Soft conformal gating for local residual memory: minimal overhead on clean maps,
        # full residual correction under distribution shift (e.g. KTH / corrupted priors).
        if use_calib and use_prior_eff:
            if calib.tau >= 0.90 and not noisy_mode and calib.e_bar <= calib.e_ref:
                calib.eta_loc = eta_loc_clean
            else:
                excess = float(np.clip((calib.e_bar - calib.e_ref) / 0.12, 0.0, 1.0))
                calib.eta_loc = eta_loc_clean + (eta_loc_shift - eta_loc_clean) * max(excess, 1.0 - calib.tau)

        p_cal, tau_t = calib.calibrate(p_raw, env.belief)
        r_anc = float(calib.history_r_free[-1])
        if snapshot_cov is not None and mid_snap is None and env.explored_rate >= snapshot_cov:
            mid_snap = {
                "step": int(step_idx), "belief": env.belief.copy(),
                "p_raw": p_raw.copy(), "p_cal": p_cal.copy(),
                "tau": float(tau_t), "bias": float(calib.bias),
                "r_free": r_anc, "cov": float(env.explored_rate),
            }

        obs, vp_xy, clusters, vp_dist, vois, ord_lat = extract_tour_graph_obs_v3(
            env, dist_map, clusters, env.belief, p_cal, tau_t, r_anc, n_free_obs, ws,
            prev_goal=prev_goal, heading_vec=heading_vec,
            use_prior=use_prior_eff, use_viewpoint=use_viewpoint,
            eta_capture=eta_capture, theta_marg=theta_marg, max_so_frac=max_so_frac,
            ray_pow=ray_pow, occ_thr=occ_thr, stagnation_steps=stagnation_steps,
            use_scale_damp=use_scale_damp, damp_mult=damp_mult, w_pock=w_pock,
        )
        m = len(vp_xy)
        if m == 1:
            order = [0]
        elif use_rl and policy is not None:
            with torch.no_grad():
                nf = torch.from_numpy(obs["node_feats"]).unsqueeze(0).to(dev)
                pd = torch.from_numpy(obs["pair_dist_norm"]).unsqueeze(0).to(dev)
                gc = torch.from_numpy(obs["global_ctx"]).unsqueeze(0).to(dev)
                vm = torch.from_numpy(obs["valid_mask"]).unsqueeze(0).to(dev)
                logits, _ = policy(nf, pd, gc, vm)
                z = logits[0, :m].cpu().numpy().astype(np.float64)
                if lam_wing > 0.0 and obs["diam_sr"] > diam_thr:
                    wing_gate = float(np.clip(obs["diam_sr"] - diam_thr, 0.0, 6.0))
                    iso_adv = (obs["mean_pd_arr"] - vp_dist) / float(env.sensor_range)
                    z = z + lam_wing * wing_gate * iso_adv
                if beta_early > 0.0 and use_prior_eff and obs["diam_sr"] <= diam_thr:
                    rem_frac_obs = float(obs["global_ctx"][4])
                    pipe_rate_n = obs["node_feats"][:m, 10].astype(np.float64)
                    z = z + beta_early * rem_frac_obs * pipe_rate_n
                if greedy:
                    order = np.argsort(-z).tolist()
                else:
                    zt = torch.from_numpy(z).float()
                    a = Categorical(logits=zt).sample().item()
                    order = [a] + [i for i in range(m) if i != a]
        else:
            if non_rl_mode == "lat_tour":
                order = list(ord_lat)
            else:
                scores = vois / np.maximum(4.0, vp_dist * CELL_SIZE)
                order = list(np.argsort(-scores))

        goal = vp_xy[order[0]]
        if use_antiorbit and m >= 2 and stagnation_steps >= 2:
            cand_p = trace_path_from_dist(dist_map, env.cx, env.cy, goal[0], goal[1])
            check_orb = stagnation_steps >= 4
            if _would_reverse_recent(env, cand_p, window=12, radius=3.5, check_orbit=check_orb):
                for alt_i in order[1:]:
                    ag = vp_xy[alt_i]
                    ap = trace_path_from_dist(dist_map, env.cx, env.cy, ag[0], ag[1])
                    if len(ap) >= 2 and not _would_reverse_recent(env, ap, window=12, radius=3.5, check_orbit=check_orb):
                        goal = ag; break
        tp2 = time.perf_counter()

        old_x, old_y = env.cx, env.cy
        path = trace_path_from_dist(dist_map, env.cx, env.cy, goal[0], goal[1])
        if len(path) < 2:
            g2 = select_goal_nearest(env, dist_map, clusters)
            path = trace_path_from_dist(dist_map, env.cx, env.cy, g2[0], g2[1])
        if len(path) < 2:
            done, reason = False, "stuck"; break

        _, _, revealed = env.move_along_path(path)
        heading_vec = (float(env.cx - old_x), float(env.cy - old_y))
        prev_goal = goal
        stagnation_steps = stagnation_steps + 1 if int(revealed.sum()) < 30 else 0
        calib.update(revealed, env.belief)

        if record_trace:
            traj.append((env.cx, env.cy))
            cov_hist.append(float(env.explored_rate))
        t_prior_list.append((tp1 - tp0) * 1000.0)
        t_plan_list.append((tp2 - tp1) * 1000.0)
        t_step_list.append((time.perf_counter() - ts0) * 1000.0)

        if env.explored_rate >= 0.99:
            done, reason = True, "explored_99"; break

    extra = {
        "reason": reason,
        "ms_step_mean": float(np.mean(t_step_list)) if t_step_list else 0.0,
        "ms_prior_mean": float(np.mean(t_prior_list)) if t_prior_list else 0.0,
        "ms_plan_mean": float(np.mean(t_plan_list)) if t_plan_list else 0.0,
        "rho_mean": float(np.mean(calib.history_tau)) if calib.history_tau else 1.0,
        "rho_min_obs": float(np.min(calib.history_tau)) if calib.history_tau else 1.0,
        "bias_mean": float(np.mean(calib.history_bias)) if calib.history_bias else 0.0,
        "brier_online_mean": float(np.mean(calib.history_brier)) if calib.history_brier else np.nan,
    }
    res = env.summary(done, reason, extra)
    if record_curve:
        res["curve"] = env.curve
    if record_trace:
        res["traj"] = np.array(traj, dtype=np.int32)
        res["cov_hist"] = np.array(cov_hist, dtype=np.float32)
        res["tau_hist"] = np.array(calib.history_tau, dtype=np.float32)
        res["bias_hist"] = np.array(calib.history_bias, dtype=np.float32)
        res["brier_step_hist"] = np.array(calib.history_brier_step, dtype=np.float32)
        res["e_bar_hist"] = np.array(calib.history_e_bar, dtype=np.float32)
        res["m_bar_hist"] = np.array(calib.history_m_bar, dtype=np.float32)
        res["n_rev_hist"] = np.array(calib.history_n_rev, dtype=np.int32)
        res["r_free_hist"] = np.array(calib.history_r_free, dtype=np.float32)
    if mid_snap is not None:
        res["mid_snap"] = mid_snap
    return res
