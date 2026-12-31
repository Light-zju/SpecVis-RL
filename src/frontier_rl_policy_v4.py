"""
SpecVis-RL v4 Execution Engine (reuses locked 0.180M TourFrontierAttnPolicyV3 weights).

Fixes 3 verified root causes from v3:
  1) Zero-prior footprint collapse: when use_prior_eff=False (w/o Prior or noise/shift
     fallback), builds geometric visibility p_vis = (belief != OCCUPIED) instead of zeros
     on UNKNOWN, so Standoff-Cover & Set-Cover work properly without loops.
  2) Calibrator self-locking: uses ConformalLocalCalibratorV9 with strict exchangeability
     deadband (zero clean/pose-jitter leakage), fast Conformal CUSUM shift detector, and
     never overwrites prev_prob with dummy zeros during bypass steps.
  3) Speed & dual-regime shaping: Numba-JIT solve_horizon_latency_tour_jit (~200x faster
     than Python DP), compact-floor early-coverage AUC shaping, and sprawling multi-wing
     Euclidean completion + optional local wing visibility shaping.
"""
import math
import time
import cv2
import numpy as np
import torch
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
from probe_ray_calib_v8 import _corr_pipe_gain_jit
from specvis_planner_v9 import (
    _denoise_2pass_jit, solve_horizon_latency_tour_jit, ConformalLocalCalibratorV9,
    _fused_prob_raycast_jit, _trace_wps_jit,
)
from planners_baselines import select_goal_nearest, select_goal_global_tsp
from frontier_rl_policy import FrontierWorkspace
from frontier_rl_policy_v3 import (
    MAX_K_V3, NODE_FEAT_DIM_V3, GLOBAL_CTX_DIM_V3,
    TourFrontierAttnPolicyV3, _open_tsp_len,
)


def extract_tour_graph_obs_v4(
    env, dist_map, clusters, bel_plan, p_cal, tau_t, r_free_obs, n_free_obs,
    ws: FrontierWorkspace, prev_goal=None, heading_vec=(0.0, 0.0),
    use_prior: bool = True, use_viewpoint: bool = True,
    eta_capture: float = 0.65, theta_marg: float = 0.58, max_so_frac: float = 0.85,
    ray_pow: float = 0.22, occ_thr: float = 0.40, stagnation_steps: int = 0,
    use_scale_damp: bool = False, damp_mult: float = 3.0, w_pock: float = 0.0,
    geo_standoff: bool = True,
    diam_thr: float = 4.5, wing_zero_lat: bool = True,
    theta_marg_wing: float = 0.80, w_geo_wing: float = 0.0, wing_var_damp: float = 1.0,
    horizon_mult: float = 1.0,
    standoff_vis_mode: str = "prior",
    frontier_horizon_mult: float = 0.0,
    endgame_rem_thr: float = 0.0,
    endgame_small_cl: int = 0,
    omega_lat_scale: float = 1.0,
    min_standoff_stride: float = 0.0,
    min_standoff_wing_only: bool = True,
    wing_geo_standoff: bool = True,
):
    unk_mask = (bel_plan == UNKNOWN).astype(np.uint8)
    occ_mask = (env.belief == OCCUPIED).astype(np.uint8)
    sr = float(env.sensor_range)
    max_so = int(max_so_frac * env.sensor_range)

    m = len(clusters)
    if m > 1:
        pts_raw = np.array([c["xy"] for c in clusters], dtype=np.float64)
        d_raw_mat = np.hypot(pts_raw[:, None, 0] - pts_raw[None, :, 0], pts_raw[:, None, 1] - pts_raw[None, :, 1])
        raw_diam_sr = float(d_raw_mat.max()) / sr
    else:
        raw_diam_sr = 0.0
    is_wing = (raw_diam_sr > diam_thr)

    p_geo = np.where(env.belief == OCCUPIED, 0.0, 1.0).astype(np.float32)
    if use_prior:
        if standoff_vis_mode == "geo":
            p_vis = p_geo
        elif standoff_vis_mode == "corridor":
            p_vis = np.where(p_cal >= occ_thr, np.power(np.clip(p_cal, 1e-4, 1.0), ray_pow), p_cal).astype(np.float32)
        elif is_wing and w_geo_wing > 0.0:
            p_vis = ((1.0 - w_geo_wing) * p_cal + w_geo_wing * p_geo).astype(np.float32)
        else:
            p_vis = p_cal
        var_map = (p_cal * (1.0 - p_cal)).astype(np.float32)
        if is_wing and wing_var_damp < 1.0:
            var_map = (var_map * wing_var_damp).astype(np.float32)
    else:
        p_vis = p_geo
        var_map = None

    exp_unk = np.zeros(m, dtype=np.float64)
    corr_unk = np.zeros(m, dtype=np.float64)
    exp_var = np.zeros(m, dtype=np.float64)
    vois = np.zeros(m, dtype=np.float64)
    raw_dist = np.array([float(c["dist_cells"]) for c in clusters], dtype=np.float64)
    cl_sizes = np.array([float(c.get("size", 4)) for c in clusters], dtype=np.float64)

    for i, c in enumerate(clusters):
        fx, fy = c["xy"]
        if use_prior:
            eu_s, ev_s, eu_c, ev_c = _fused_prob_raycast_jit(
                fx, fy, p_cal, unk_mask, env.sensor_range, 36, ray_pow, occ_thr
            )
            if is_wing and wing_var_damp < 1.0:
                ev_s *= wing_var_damp
                ev_c *= wing_var_damp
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
    do_vp = use_viewpoint and (use_prior or (geo_standoff and (wing_geo_standoff or not is_wing)))
    theta_eff = theta_marg_wing if (is_wing and use_prior) else theta_marg
    if do_vp and m >= 1:
        for i, c in enumerate(clusters):
            fx, fy = c["xy"]
            if endgame_small_cl > 0 and cl_sizes[i] <= endgame_small_cl:
                vp_xy[i] = (fx, fy)
                vp_dist[i] = raw_dist[i]
                continue
            vxy, vd, moved = _select_standoff_viewpoint_fast(
                env, dist_map, fx, fy, raw_dist[i], p_vis, unk_mask,
                eta_capture, max_so, ws.cs, ws.cw, ws.cos36, ws.sin36,
                ws.base_buf, ws.cand_buf, ws.touched_b, ws.touched_c,
            )
            if moved and (_is_near_visited(vxy, env.pose_history, radius=3.0) or stagnation_steps >= 4):
                vxy, vd = (fx, fy), raw_dist[i]
            if moved and min_standoff_stride > 0.0 and (not min_standoff_wing_only or is_wing) and raw_dist[i] >= min_standoff_stride and vd < min_standoff_stride:
                vxy, vd = (fx, fy), raw_dist[i]
            vp_xy[i] = vxy
            vp_dist[i] = vd
        if m > 2:
            fp_idxs, fp_vals, fp_sums = [], [], []
            for i in range(m):
                vx, vy = vp_xy[i]
                ix, vl, fs = _extract_fp_sparse_list_jit(
                    vx, vy, p_vis, unk_mask, env.sensor_range,
                    ws.cos36, ws.sin36, ws.cs, ws.cw, ws.base_buf,
                )
                fp_idxs.append(ix)
                fp_vals.append(vl)
                fp_sums.append(fs)
            keep, v_upd = viewpoint_overlap_merge_sparse(
                fp_idxs, fp_vals, fp_sums, vois, vp_xy, vp_dist, sr, theta_cov=theta_eff,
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
        if frontier_horizon_mult > 0.0:
            ch4, cw4 = unk_mask[::4, ::4].shape
            f_seed = np.zeros((ch4, cw4), dtype=np.uint8)
            for c in clusters:
                fx4 = min(cw4 - 1, max(0, int(c["xy"][0]) // 4))
                fy4 = min(ch4 - 1, max(0, int(c["xy"][1]) // 4))
                f_seed[fy4, fx4] = 1
            rad = max(2, int(round(frontier_horizon_mult * sr / 4.0)))
            kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
            hor_c = cv2.dilate(f_seed, kern)
            unk_c = (unk_mask[::4, ::4] == 1) & (hor_c == 1)
            pc = p_cal[::4, ::4]
            pu = pc[unk_c]
            rem_mass = float(pu[pu >= 0.40].sum()) * 16.0 if pu.size > 0 else 0.0
        elif is_wing and horizon_mult > 0.0:
            ds_free = (env.belief[::4, ::4] == FREE).astype(np.uint8)
            rad = max(2, int(round(horizon_mult * sr / 4.0)))
            k_sz = 2 * rad + 1
            kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
            hor_c = cv2.dilate(ds_free, kern)
            unk_c = (unk_mask[::4, ::4] == 1) & (hor_c == 1)
            pc = p_cal[::4, ::4]
            pu = pc[unk_c]
            rem_mass = float(pu[pu >= 0.40].sum()) * 16.0 if pu.size > 0 else 0.0
        else:
            pu = p_cal[unk_mask == 1]
            rem_mass = float(pu[pu >= 0.40].sum()) if pu.size > 0 else 0.0
        obs_progress = float(n_free_obs) / (float(n_free_obs) + rem_mass + 1.0)
        rem_frac = 1.0 - obs_progress
    else:
        obs_progress = 1.0
        rem_frac = 0.0

    scale_ratio = float(n_free_obs) / (float(damp_mult) * math.pi * sr * sr)
    damp = (1.0 / (1.0 + scale_ratio * scale_ratio)) if use_scale_damp else 1.0

    pocket_bonus = np.zeros(m, dtype=np.float64)
    if m > 1:
        mean_pd_arr = pair_dist.sum(axis=1) / float(m - 1)
        med_mpd = float(np.median(mean_pd_arr))
        for i in range(m):
            min_nb = min(pair_dist[i, j] for j in range(m) if j != i)
            if vp_dist[i] <= 0.75 * sr and min_nb >= 1.15 * sr:
                pocket_bonus[i] = 0.25 * sr
            if w_pock > 0.0 and vp_dist[i] <= 1.2 * sr and mean_pd_arr[i] > med_mpd:
                iso_b = float(w_pock) * max(0.0, mean_pd_arr[i] - vp_dist[i])
                if iso_b > pocket_bonus[i]:
                    pocket_bonus[i] = iso_b
    else:
        mean_pd_arr = np.zeros(m, dtype=np.float64)

    zero_p = np.zeros(m, dtype=np.float64)
    if m == 1:
        ord_tsp = [0]
        ord_lat = [0]
    else:
        pb_tsp = pocket_bonus if (use_scale_damp and scale_ratio > 0.8) else zero_p
        ord_tsp, _ = solve_horizon_latency_tour_jit(vp_dist, pair_dist, vois, pb_tsp, 0.0, 1.0)
        end_scale = 1.0
        if endgame_rem_thr > 0.0 and rem_frac < endgame_rem_thr:
            end_scale = float(np.clip(rem_frac / endgame_rem_thr, 0.0, 1.0))
        if use_prior and not (is_wing and wing_zero_lat) and end_scale > 0.05 and omega_lat_scale > 0.0:
            eff_sc = end_scale * omega_lat_scale
            omega_lat = 40.0 * max(0.05, rem_frac) * damp * eff_sc
            tour_w_lat = float(np.clip(1.0 - 0.35 * rem_frac * damp * eff_sc, 0.55, 1.0))
            ord_lat, _ = solve_horizon_latency_tour_jit(vp_dist, pair_dist, vois, pocket_bonus, omega_lat, tour_w_lat)
        else:
            ord_lat = list(ord_tsp)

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
    pair_norm[:m, :m] = np.clip(np.log1p(pair_dist / (2.0 * sr)), 0.0, 5.0).astype(np.float32)

    # Pre-allocate scratch buffers for fast Numba waypoint tracing
    if not hasattr(ws, "px_buf"):
        max_pl = env.h * env.w
        ws.px_buf = np.empty(max_pl, dtype=np.int32)
        ws.py_buf = np.empty(max_pl, dtype=np.int32)
        ws.wx_buf = np.empty(7, dtype=np.int32)
        ws.wy_buf = np.empty(7, dtype=np.int32)

    for i in range(m):
        vx, vy = vp_xy[i]
        d_rob = float(vp_dist[i])
        d_m = d_rob * CELL_SIZE
        d_euc = float(math.hypot(vx - env.cx, vy - env.cy))
        detour = float(np.clip(d_rob / max(1.0, d_euc), 1.0, 4.0))
        d_rel_med = float(np.clip(math.log1p(d_rob / med_d), 0.0, 4.0))

        if use_prior:
            y0, y1 = max(0, vy - 10), min(env.h, vy + 11)
            x0, x1 = max(0, vx - 10), min(env.w, vx + 11)
            um = unk_mask[y0:y1, x0:x1] == 1
            loc_unc = float(var_map[y0:y1, x0:x1][um].sum()) if um.any() else 0.0
            nw = _trace_wps_jit(
                dist_map, env.cx, env.cy, vx, vy, STEP_CELLS, 7,
                ws.wx_buf, ws.wy_buf, ws.px_buf, ws.py_buf,
            )
            pipe_g = float(_corr_pipe_gain_jit(
                ws.wx_buf[:nw], ws.wy_buf[:nw], p_cal, var_map, unk_mask, ws.seen_buf, ws.touched_pipe,
                env.sensor_range, n_rays=20, ray_pow=ray_pow, occ_thr=occ_thr, beta_var=3.0,
            ))
        else:
            loc_unc = 0.0
            pipe_g = float(corr_unk[i])

        pipe_rate = pipe_g / (d_m + 4.0)
        voi_rate = (corr_unk[i] + 3.0 * exp_var[i]) / (d_m + 4.0)
        so_save = (raw_dist[i] - d_rob) / sr

        if m > 1:
            row = pair_dist[i]
            mean_pd = float(mean_pd_arr[i])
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


def run_specvis_rl_v4_episode(
    env, predictor, policy: TourFrontierAttnPolicyV3, cfg: dict,
    device="cpu", seed: int = 0, greedy: bool = True,
    record_curve: bool = False, record_trace: bool = False, snapshot_cov: float = None,
):
    use_prior = bool(cfg.get("use_prior", True))
    use_calib = bool(cfg.get("use_calib", True))
    use_viewpoint = bool(cfg.get("use_viewpoint", True))
    use_rl = bool(cfg.get("use_rl", True))
    non_rl_mode = cfg.get("non_rl_mode", "rate")
    geo_standoff = bool(cfg.get("geo_standoff", True))

    eta_loc_clean = float(cfg.get("eta_loc_clean", 0.0))
    eta_loc_shift = float(cfg.get("eta_loc_shift", 0.85))
    use_scale_damp = bool(cfg.get("use_scale_damp", False))
    damp_mult = float(cfg.get("damp_mult", 3.0))
    w_pock = float(cfg.get("w_pock", 0.0))

    diam_thr = float(cfg.get("diam_thr", 4.5))
    lam_wing = float(cfg.get("lam_wing", 10.0))
    beta_wing = float(cfg.get("beta_wing", 0.0))
    beta_early = float(cfg.get("beta_early", 1.0))
    early_pow = float(cfg.get("early_pow", 1.0))
    wing_zero_lat = bool(cfg.get("wing_zero_lat", True))
    theta_marg_wing = float(cfg.get("theta_marg_wing", 0.80))
    w_geo_wing = float(cfg.get("w_geo_wing", 0.0))
    wing_var_damp = float(cfg.get("wing_var_damp", 1.0))
    horizon_mult = float(cfg.get("horizon_mult", 1.0))
    wing_prior_mode = str(cfg.get("wing_prior_mode", "blend"))  # "full" | "blend" | "early_only"
    wing_early_frac = float(cfg.get("wing_early_frac", 0.55))
    standoff_vis_mode = str(cfg.get("standoff_vis_mode", "prior"))
    frontier_horizon_mult = float(cfg.get("frontier_horizon_mult", 0.0))
    endgame_rem_thr = float(cfg.get("endgame_rem_thr", 0.0))
    endgame_small_cl = int(cfg.get("endgame_small_cl", 0))
    wing_geo_after_free = int(cfg.get("wing_geo_after_free", 0))
    closure_thr = float(cfg.get("closure_thr", 0.0))
    closure_p_thr = float(cfg.get("closure_p_thr", 0.45))
    closure_horizon = float(cfg.get("closure_horizon", 0.0))
    closure_mode = str(cfg.get("closure_mode", "wo_prior_rl"))  # "wo_prior_rl" | "open_tsp"
    closure_min_free = int(cfg.get("closure_min_free", 300))
    closure_consec = int(cfg.get("closure_consec", 2))
    omega_lat_scale = float(cfg.get("omega_lat_scale", 1.0))
    lam_regret = float(cfg.get("lam_regret", 0.0))
    lam_iso_all = float(cfg.get("lam_iso_all", 0.0))
    raw_tsp_after_rho = float(cfg.get("raw_tsp_after_rho", 0.0))
    regret_prog_floor = float(cfg.get("regret_prog_floor", 1.0))
    strict_deadband_bias = bool(cfg.get("strict_deadband_bias", False))
    fallback_decay_cusum = float(cfg.get("fallback_decay_cusum", 0.0))
    min_standoff_stride = float(cfg.get("min_standoff_stride", 0.0))
    min_standoff_wing_only = bool(cfg.get("min_standoff_wing_only", True))
    wing_geo_standoff = bool(cfg.get("wing_geo_standoff", True))
    sprawl_span_thr = float(cfg.get("sprawl_span_thr", 0.0))
    sprawl_lam_iso = float(cfg.get("sprawl_lam_iso", 40.0))

    use_noise_gate = bool(cfg.get("use_noise_gate", True))
    tau_fallback = float(cfg.get("tau_fallback", 0.30))
    cusum_ref = float(cfg.get("cusum_ref", 0.25))
    cusum_thr = float(cfg.get("cusum_thr", 0.30))
    cusum_hard_thr = float(cfg.get("cusum_hard_thr", 0.55))
    use_cusum_fallback = bool(cfg.get("use_cusum_fallback", True))

    ray_pow = float(cfg.get("ray_pow", 0.22))
    occ_thr = float(cfg.get("occ_thr", 0.40))
    eta_capture = float(cfg.get("eta_capture", 0.65))
    theta_marg = float(cfg.get("theta_marg", 0.58))
    max_so_frac = float(cfg.get("max_so_frac", 0.85))
    use_antiorbit = bool(cfg.get("use_antiorbit", True))
    speck_min = int(cfg.get("speck_min", 3))
    speck_ratio_thr = float(cfg.get("speck_ratio_thr", 0.0010))

    calib = ConformalLocalCalibratorV9(
        env.gt.shape,
        ewma_alpha=float(cfg.get("ewma_alpha", 0.14)),
        beta_e=float(cfg.get("beta_e", 5.0)),
        e_ref=float(cfg.get("e_ref", 0.18)),
        c_conf=float(cfg.get("c_conf", 0.18)),
        deadband_m=float(cfg.get("deadband_m", 0.07)),
        slew_tau=float(cfg.get("slew_tau", 0.08)),
        slew_tau_fast=float(cfg.get("slew_tau_fast", 0.30)),
        cusum_ref=cusum_ref,
        cusum_thr=cusum_thr,
        cusum_hard_thr=cusum_hard_thr,
        use_local_res=(use_calib and use_prior),
        loc_decay=float(cfg.get("loc_decay", 0.92)),
        eta_loc_clean=eta_loc_clean,
        eta_loc_shift=eta_loc_shift,
        loc_clip=float(cfg.get("loc_clip", 1.3)),
        err_sig_thr=float(cfg.get("err_sig_thr", 0.35)),
        enabled=(use_calib and use_prior),
        strict_deadband_bias=strict_deadband_bias,
        fallback_decay_cusum=fallback_decay_cusum,
    )
    ws = FrontierWorkspace(env.h, env.w, env.sensor_range, coarse_stride=2)

    prev_goal = None
    heading_vec = (0.0, 0.0)
    stagnation_steps = 0
    noisy_latch = 0
    closure_latched = False
    closure_cnt = 0
    closure_steps = 0
    raw_tsp_latched = False
    raw_tsp_cnt = 0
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
            done, reason = True, "explored_99"
            break
        if env.travel_dist >= env.max_dist_m:
            reason = "max_dist"
            break

        ts0 = time.perf_counter()
        dist_map = env.get_dist_map()
        noisy_mode = False
        bel_pred = env.belief
        if use_calib:
            bel_den, n_specks, n_free_obs = _denoise_2pass_jit(env.belief, FREE, OCCUPIED, UNKNOWN, 5, 6)
            speck_ratio = float(n_specks) / float(max(1, n_free_obs))
            is_speck = (n_specks >= speck_min and n_free_obs >= 60 and speck_ratio >= speck_ratio_thr)
            if is_speck:
                noisy_latch = 12
            else:
                noisy_latch = max(0, noisy_latch - 1)
            if noisy_latch > 0:
                bel_pred = bel_den
                noisy_mode = True
        else:
            n_free_obs = _count_free_jit(env.belief, FREE)

        clusters = extract_frontier_clusters(env.belief, dist_map, min_cluster_size=2, max_clusters=24)
        if not clusters:
            done, reason = True, "no_frontier"
            break

        # Conformal sensing-noise & catastrophic-shift safety gate (strictly zero-GT)
        use_prior_eff = use_prior and (not closure_latched)
        if closure_latched:
            closure_steps += 1
        if use_prior_eff and use_calib and use_noise_gate:
            hard_shift = use_cusum_fallback and calib.is_hard_shifted()
            if noisy_mode or calib.tau < tau_fallback or hard_shift:
                use_prior_eff = False

        # Observable campus-scale free-space span check (zero GT, zero domain ID)
        is_sprawl = False
        if sprawl_span_thr > 0.0:
            ys_f, xs_f = np.nonzero(env.belief[::2, ::2] == FREE)
            if xs_f.size > 0:
                span_cells = 2.0 * float(np.hypot(float(xs_f.max() - xs_f.min()), float(ys_f.max() - ys_f.min())))
                is_sprawl = (span_cells / float(env.sensor_range)) > sprawl_span_thr
        if is_sprawl:
            use_prior_eff = False

        # Observable multi-wing horizon check (zero domain ID)
        is_wing_step = False
        if len(clusters) > 1:
            pts_c = np.array([c["xy"] for c in clusters], dtype=np.float64)
            dc_max = float(np.hypot(pts_c[:, None, 0] - pts_c[None, :, 0], pts_c[:, None, 1] - pts_c[None, :, 1]).max())
            is_wing_step = (dc_max / float(env.sensor_range)) > diam_thr
        if use_prior_eff and is_wing_step and wing_geo_after_free > 0 and n_free_obs > wing_geo_after_free:
            use_prior_eff = False
        elif use_prior_eff and is_wing_step and wing_prior_mode == "early_only":
            # In sprawling multi-wing buildings, keep SpecVisNet active during early wing discovery
            # (captures high AUC) and smoothly transition to geometric wing-completion once sprawling.
            if n_free_obs > int(wing_early_frac * 3.14159 * env.sensor_range * env.sensor_range * 2.5):
                use_prior_eff = False

        tp0 = time.perf_counter()
        if use_prior_eff and predictor is not None:
            p_raw, _, _ = predictor.predict_arbitrary_map(
                bel_pred, (env.cx, env.cy), n_samples=1, n_steps=1,
                seed=seed + step_idx * 31, marginal_only=True,
            )
            p_cal, tau_t = calib.calibrate(p_raw, env.belief, is_real_prior=True, noisy_mode=noisy_mode)
            if closure_thr > 0.0 and (not closure_latched) and n_free_obs >= closure_min_free and tau_t >= 0.50:
                if closure_horizon > 0.0:
                    unk_c = (env.belief[::4, ::4] == UNKNOWN)
                    ch4, cw4 = unk_c.shape
                    f_seed = np.zeros((ch4, cw4), dtype=np.uint8)
                    for c in clusters:
                        f_seed[min(ch4 - 1, max(0, int(c["xy"][1]) // 4)), min(cw4 - 1, max(0, int(c["xy"][0]) // 4))] = 1
                    rad = max(2, int(round(closure_horizon * float(env.sensor_range) / 4.0)))
                    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
                    hor_c = cv2.dilate(f_seed, kern) > 0
                    pu = p_cal[::4, ::4][unk_c & hor_c]
                    rem_m = float(pu[pu >= closure_p_thr].sum()) * 16.0 if pu.size > 0 else 0.0
                else:
                    pu = p_cal[env.belief == UNKNOWN]
                    rem_m = float(pu[pu >= closure_p_thr].sum()) if pu.size > 0 else 0.0
                rho_hat = float(n_free_obs) / (float(n_free_obs) + rem_m + 1.0)
                if rho_hat >= closure_thr:
                    closure_cnt += 1
                    if closure_cnt >= closure_consec:
                        closure_latched = True
                else:
                    closure_cnt = 0
            if raw_tsp_after_rho > 0.0 and (not raw_tsp_latched) and n_free_obs >= closure_min_free and tau_t >= 0.50:
                pu_r = p_cal[env.belief == UNKNOWN]
                rem_r = float(pu_r[pu_r >= closure_p_thr].sum()) if pu_r.size > 0 else 0.0
                rho_r = float(n_free_obs) / (float(n_free_obs) + rem_r + 1.0)
                if rho_r >= raw_tsp_after_rho:
                    raw_tsp_cnt += 1
                    if raw_tsp_cnt >= 2:
                        raw_tsp_latched = True
                else:
                    raw_tsp_cnt = 0
        else:
            # Geometric fallback: do NOT overwrite calib.prev_prob with dummy zeros!
            p_raw = np.where(env.belief == FREE, 1.0, 0.0).astype(np.float32)
            p_cal, tau_t = calib.calibrate(p_raw, env.belief, is_real_prior=False, noisy_mode=noisy_mode)
        tp1 = time.perf_counter()

        r_anc = float(calib.history_r_free[-1])
        if snapshot_cov is not None and mid_snap is None and env.explored_rate >= snapshot_cov:
            mid_snap = {
                "step": int(step_idx), "belief": env.belief.copy(),
                "p_raw": p_raw.copy(), "p_cal": p_cal.copy(),
                "tau": float(tau_t), "bias": float(calib.bias),
                "r_free": r_anc, "cov": float(env.explored_rate),
            }

        if raw_tsp_latched:
            tp_raw0 = time.perf_counter()
            goal = select_goal_global_tsp(env, dist_map, clusters)
            tp2 = time.perf_counter()
            old_x, old_y = env.cx, env.cy
            path = trace_path_from_dist(dist_map, env.cx, env.cy, goal[0], goal[1])
            if len(path) < 2:
                g2 = select_goal_nearest(env, dist_map, clusters)
                path = trace_path_from_dist(dist_map, env.cx, env.cy, g2[0], g2[1])
            if len(path) < 2:
                done, reason = False, "stuck"
                break
            _, _, revealed = env.move_along_path(path)
            heading_vec = (float(env.cx - old_x), float(env.cy - old_y))
            prev_goal = goal
            stagnation_steps = stagnation_steps + 1 if int(revealed.sum()) < 30 else 0
            if record_trace:
                traj.append((env.cx, env.cy))
                cov_hist.append(float(env.explored_rate))
            t_prior_list.append(0.0)
            t_plan_list.append((tp2 - tp_raw0) * 1000.0)
            t_step_list.append((time.perf_counter() - ts0) * 1000.0)
            closure_steps += 1
            if env.explored_rate >= 0.99:
                done, reason = True, "explored_99"
                break
            continue

        obs, vp_xy, clusters, vp_dist, vois, ord_lat = extract_tour_graph_obs_v4(
            env, dist_map, clusters, env.belief, p_cal, tau_t, r_anc, n_free_obs, ws,
            prev_goal=prev_goal, heading_vec=heading_vec,
            use_prior=use_prior_eff, use_viewpoint=(use_viewpoint and (not is_sprawl)),
            eta_capture=eta_capture, theta_marg=theta_marg, max_so_frac=max_so_frac,
            ray_pow=ray_pow, occ_thr=occ_thr, stagnation_steps=stagnation_steps,
            use_scale_damp=use_scale_damp, damp_mult=damp_mult, w_pock=w_pock,
            geo_standoff=geo_standoff,
            diam_thr=diam_thr, wing_zero_lat=wing_zero_lat,
            theta_marg_wing=theta_marg_wing, w_geo_wing=w_geo_wing, wing_var_damp=wing_var_damp,
            horizon_mult=horizon_mult,
            standoff_vis_mode=standoff_vis_mode,
            frontier_horizon_mult=frontier_horizon_mult,
            endgame_rem_thr=endgame_rem_thr,
            endgame_small_cl=endgame_small_cl,
            omega_lat_scale=omega_lat_scale,
            min_standoff_stride=min_standoff_stride,
            min_standoff_wing_only=min_standoff_wing_only,
            wing_geo_standoff=wing_geo_standoff,
        )
        m = len(vp_xy)
        if m == 1:
            order = [0]
        elif closure_latched and closure_mode == "open_tsp" and obs["diam_sr"] <= diam_thr:
            # ord_lat equals exact geometric Open-TSP (ord_tsp) whenever use_prior_eff=False
            order = list(ord_lat)
        elif use_rl and policy is not None:
            with torch.no_grad():
                nf = torch.from_numpy(obs["node_feats"]).unsqueeze(0).to(dev)
                pd = torch.from_numpy(obs["pair_dist_norm"]).unsqueeze(0).to(dev)
                gc = torch.from_numpy(obs["global_ctx"]).unsqueeze(0).to(dev)
                vm = torch.from_numpy(obs["valid_mask"]).unsqueeze(0).to(dev)
                logits, _ = policy(nf, pd, gc, vm)
                z = logits[0, :m].cpu().numpy().astype(np.float64)
                rem_frac_obs = float(obs["global_ctx"][4])
                pipe_rate_n = obs["node_feats"][:m, 10].astype(np.float64)
                if is_sprawl and m > 1:
                    iso_adv_s = (obs["mean_pd_arr"] - vp_dist) / float(env.sensor_range)
                    z = z + sprawl_lam_iso * iso_adv_s
                elif obs["diam_sr"] > diam_thr:
                    if lam_wing > 0.0:
                        wing_gate = float(np.clip(obs["diam_sr"] - diam_thr, 0.0, 6.0))
                        iso_adv = (obs["mean_pd_arr"] - vp_dist) / float(env.sensor_range)
                        z = z + lam_wing * wing_gate * iso_adv
                    if beta_wing > 0.0 and use_prior_eff:
                        z = z + beta_wing * (rem_frac_obs ** early_pow) * pipe_rate_n
                else:
                    if beta_early > 0.0 and use_prior_eff:
                        e_sc = 1.0 if (endgame_rem_thr <= 0.0 or rem_frac_obs >= endgame_rem_thr) else float(np.clip(rem_frac_obs / endgame_rem_thr, 0.0, 1.0))
                        z = z + beta_early * e_sc * (rem_frac_obs ** early_pow) * pipe_rate_n
                    if lam_iso_all > 0.0 and m > 1:
                        obs_prog_c = float(obs["global_ctx"][3])
                        p_sc = regret_prog_floor + (1.0 - regret_prog_floor) * obs_prog_c
                        iso_adv_c = (obs["mean_pd_arr"] - vp_dist) / float(env.sensor_range)
                        z = z + lam_iso_all * p_sc * iso_adv_c
                if (not is_sprawl) and lam_regret > 0.0 and m > 1:
                    obs_prog_r = float(obs["global_ctx"][3])
                    p_sc_r = 1.0 if obs["diam_sr"] > diam_thr else (regret_prog_floor + (1.0 - regret_prog_floor) * obs_prog_r)
                    regret_n = obs["node_feats"][:m, 23].astype(np.float64)
                    z = z - lam_regret * p_sc_r * regret_n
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
                        goal = ag
                        break
        tp2 = time.perf_counter()

        old_x, old_y = env.cx, env.cy
        path = trace_path_from_dist(dist_map, env.cx, env.cy, goal[0], goal[1])
        if len(path) < 2:
            g2 = select_goal_nearest(env, dist_map, clusters)
            path = trace_path_from_dist(dist_map, env.cx, env.cy, g2[0], g2[1])
        if len(path) < 2:
            done, reason = False, "stuck"
            break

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
            done, reason = True, "explored_99"
            break

    extra = {
        "reason": reason,
        "ms_step_mean": float(np.mean(t_step_list)) if t_step_list else 0.0,
        "ms_prior_mean": float(np.mean(t_prior_list)) if t_prior_list else 0.0,
        "ms_plan_mean": float(np.mean(t_plan_list)) if t_plan_list else 0.0,
        "rho_mean": float(np.mean(calib.history_tau)) if calib.history_tau else 1.0,
        "rho_min_obs": float(np.min(calib.history_tau)) if calib.history_tau else 1.0,
        "bias_mean": float(np.mean(calib.history_bias)) if calib.history_bias else 0.0,
        "brier_online_mean": float(np.mean(calib.history_brier)) if calib.history_brier else np.nan,
        "phase2_frac": float(closure_steps) / float(max(1, len(t_step_list))),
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
        res["cusum_hist"] = np.array(calib.history_cusum, dtype=np.float32)
    if mid_snap is not None:
        res["mid_snap"] = mid_snap
    return res
