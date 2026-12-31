import sys
import os
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unified_sim import (
    CELL_SIZE,
    FREE,
    OCCUPIED,
    UNKNOWN,
    UnifiedExploreEnv,
    extract_frontier_clusters,
    trace_path_from_dist,
    compute_raycast_gain_jit,
    compute_prob_raycast_gain_jit,
)
from planners_baselines import select_goal_nearest
from car_flow_planner import (
    solve_info_latency_tour,
    _eval_latency_obj_jit,
)
from car_flow_v2 import _is_near_visited, _would_reverse_recent
from car_flow_v5 import (
    _get_ray_dirs,
    _pairwise_dijkstra_coarse_jit,
    _extract_fp_sparse_list_jit,
    _select_standoff_viewpoint_fast,
    viewpoint_overlap_merge_sparse,
    OnlineBaseRateCalibrator,
)


@njit(cache=True)
def _denoise_and_count_jit(belief, free_val, unk_val, min_free_nb=5):
    """
    Single-pass Numba kernel (<0.12 ms):
    - Counts observed FREE cells (eliminates separate np.sum scan).
    - Counts & fills isolated 1-cell UNKNOWN specks surrounded by >= min_free_nb FREE 8-neighbors.
    Returns (denoised_belief, n_specks, n_free_obs).
    """
    h, w = belief.shape
    out = belief.copy()
    n_specks = 0
    n_free = 0
    for y in range(h):
        for x in range(w):
            v = belief[y, x]
            if v == free_val:
                n_free += 1
            elif v == unk_val and 0 < y < h - 1 and 0 < x < w - 1:
                fn = 0
                if belief[y - 1, x - 1] == free_val: fn += 1
                if belief[y - 1, x] == free_val: fn += 1
                if belief[y - 1, x + 1] == free_val: fn += 1
                if belief[y, x - 1] == free_val: fn += 1
                if belief[y, x + 1] == free_val: fn += 1
                if belief[y + 1, x - 1] == free_val: fn += 1
                if belief[y + 1, x] == free_val: fn += 1
                if belief[y + 1, x + 1] == free_val: fn += 1
                if fn >= min_free_nb:
                    out[y, x] = free_val
                    n_specks += 1
    return out, n_specks, n_free


@njit(cache=True)
def _count_free_jit(belief, free_val):
    h, w = belief.shape
    n = 0
    for y in range(h):
        for x in range(w):
            if belief[y, x] == free_val:
                n += 1
    return n


@njit(cache=True)
def _build_cost_coarse_2x_jit(belief, occ_val, ch, cw, out):
    """Direct 1-pass conservative 2x coarse cost grid directly from belief."""
    h, w = belief.shape
    for cy in range(ch):
        y0 = cy * 2
        y1 = y0 + 2 if y0 + 2 < h else h
        for cx in range(cw):
            x0 = cx * 2
            x1 = x0 + 2 if x0 + 2 < w else w
            has_open = 0
            for y in range(y0, y1):
                for x in range(x0, x1):
                    if belief[y, x] != occ_val:
                        has_open = 1
                        break
                if has_open == 1:
                    break
            out[cy, cx] = 1.0 if has_open == 1 else 1e6


def run_car_flow_v7(
    env: UnifiedExploreEnv,
    predictor,
    cfg: dict,
    seed: int = 0,
    record_curve: bool = False,
    record_trace: bool = False,
    snapshot_cov: float = None,
):
    use_prior = bool(cfg.get("use_prior", True))
    use_calib = bool(cfg.get("use_calib", True))
    use_speckle_filter = bool(cfg.get("use_speckle_filter", True))
    use_bias_shift = bool(cfg.get("use_bias_shift", True))
    use_base_rate = bool(cfg.get("use_base_rate", True))
    use_standoff = bool(cfg.get("use_standoff", True))
    use_setcover = bool(cfg.get("use_setcover", True))
    use_latency = bool(cfg.get("use_latency", True))
    use_hyst = bool(cfg.get("use_hyst", True))
    use_antiorbit = bool(cfg.get("use_antiorbit", True))
    marginal_only = bool(cfg.get("marginal_only", True))
    use_drop_routing = bool(cfg.get("use_drop_routing", False))

    n_samples = int(cfg.get("n_samples", 4))
    n_steps = int(cfg.get("n_steps", 4))
    lam_auc = float(cfg.get("lam_auc", 18.0))
    gamma_nf = float(cfg.get("gamma_nf", 0.20))
    beta_var = float(cfg.get("beta_var", 6.0))
    kth_damp = float(cfg.get("kth_damp", 8000.0))
    voi_pow = float(cfg.get("voi_pow", 1.0))
    eta_capture = float(cfg.get("eta_capture", 0.65))
    max_standoff_cells = int(float(cfg.get("max_standoff_frac", 0.85)) * env.sensor_range)
    theta_marg = float(cfg.get("theta_marg", 0.58))
    hyst_ratio = float(cfg.get("hyst_ratio", 0.15))
    stag_min_cells = int(cfg.get("stag_min_cells", 30))
    voi_rays = int(cfg.get("voi_rays", 48))
    orbit_window = int(cfg.get("orbit_window", 12))
    orbit_stag_thr = int(cfg.get("orbit_stag_thr", 4))

    speck_min_nb = int(cfg.get("speck_min_nb", 5))
    speck_thr = int(cfg.get("speck_thr", 12))
    speck_dens_thr = float(cfg.get("speck_dens_thr", 0.0018))
    speck_min_free = int(cfg.get("speck_min_free", 400))

    speckle_on = bool(use_calib and use_speckle_filter)

    calib = OnlineBaseRateCalibrator(
        env.gt.shape,
        ewma_alpha=cfg.get("ewma_alpha", 0.10),
        beta_e=cfg.get("beta_e", 4.0),
        beta_h=cfg.get("beta_h", 0.0),
        e_ref=cfg.get("e_ref", 0.18),
        h_ref=cfg.get("h_ref", 0.25),
        deadband_e=cfg.get("deadband_e", 0.015),
        deadband_m=cfg.get("deadband_m", 0.03),
        tau_min=cfg.get("tau_min", 0.15),
        slew_tau=cfg.get("slew_tau", 0.06),
        kappa_b=cfg.get("kappa_b", 1.5),
        b_max=cfg.get("b_max", 1.2),
        slew_b=cfg.get("slew_b", 0.06),
        min_reveal=cfg.get("min_reveal", 25),
        r_lo=cfg.get("r_lo", 0.62),
        r_hi=cfg.get("r_hi", 0.86),
        use_base_rate=use_base_rate,
        enabled=(use_calib and use_prior),
        use_bias_shift=use_bias_shift,
    )

    coarse_stride = 2
    ch = (env.h + coarse_stride - 1) // coarse_stride
    cw = (env.w + coarse_stride - 1) // coarse_stride
    n_coarse = ch * cw
    base_buf = np.zeros(n_coarse, dtype=np.float32)
    cand_buf = np.zeros(n_coarse, dtype=np.float32)
    touched_b = np.empty(48 * env.sensor_range + 64, dtype=np.int32)
    touched_c = np.empty(48 * env.sensor_range + 64, dtype=np.int32)
    c_coarse = np.empty((ch, cw), dtype=np.float32)
    dist_buf = np.zeros((ch, cw), dtype=np.float32)
    stamp_buf = np.zeros((ch, cw), dtype=np.int32)
    heap_cap = n_coarse * 3 + 32
    heap_d = np.empty(heap_cap, dtype=np.float32)
    heap_y = np.empty(heap_cap, dtype=np.int32)
    heap_x = np.empty(heap_cap, dtype=np.int32)
    cos36, sin36 = _get_ray_dirs(36)
    zero_pocket = np.zeros(32, dtype=np.float64)

    replan_hyst_goal = None
    stagnation_steps = 0
    t_prior_list, t_plan_list, t_step_list = [], [], []
    dp_exact_steps = 0
    two_opt_steps = 0
    traj = [(env.cx, env.cy)] if record_trace else None
    cov_hist = [float(env.explored_rate)] if record_trace else None
    mid_snap = None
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

        drop_mode = False
        bel_plan = env.belief
        if speckle_on:
            bel_den, n_specks, n_free_obs = _denoise_and_count_jit(
                env.belief, FREE, UNKNOWN, speck_min_nb
            )
            if (
                n_specks >= speck_thr
                and n_free_obs >= speck_min_free
                and float(n_specks) >= speck_dens_thr * float(n_free_obs)
            ):
                bel_plan = bel_den
                drop_mode = use_drop_routing
        else:
            n_free_obs = _count_free_jit(env.belief, FREE)

        clusters = extract_frontier_clusters(
            bel_plan, dist_map, min_cluster_size=2, max_clusters=24
        )
        if not clusters and bel_plan is not env.belief:
            clusters = extract_frontier_clusters(
                env.belief, dist_map, min_cluster_size=2, max_clusters=24
            )
            bel_plan = env.belief
            drop_mode = False
        if not clusters:
            done, reason = True, "no_frontier"
            break

        tp0 = time.perf_counter()
        if use_prior and predictor is not None:
            p_raw, _, _ = predictor.predict_arbitrary_map(
                env.belief,
                (env.cx, env.cy),
                n_samples=n_samples,
                n_steps=n_steps,
                seed=seed + step_idx * 31,
                marginal_only=marginal_only,
            )
        else:
            p_raw = np.where(env.belief == FREE, 1.0, 0.0).astype(np.float32)
        tp1 = time.perf_counter()

        p_cal, tau_t = calib.calibrate(p_raw, env.belief)
        r_anc = float(calib.history_r_free[-1])
        p_ray = p_cal

        if (
            snapshot_cov is not None
            and mid_snap is None
            and env.explored_rate >= snapshot_cov
        ):
            mid_snap = {
                "step": int(step_idx),
                "belief": env.belief.copy(),
                "p_raw": p_raw.copy(),
                "p_cal": p_cal.copy(),
                "tau": float(tau_t),
                "bias": float(calib.bias if use_bias_shift else 0.0),
                "r_free": r_anc,
                "cov": float(env.explored_rate),
            }

        unk_mask = (bel_plan == UNKNOWN).astype(np.uint8)
        occ_mask = (env.belief == OCCUPIED).astype(np.uint8)
        m = len(clusters)
        vois = np.zeros(m, dtype=np.float64)
        for i, c in enumerate(clusters):
            fx, fy = c["xy"]
            if use_prior:
                e_unk, e_var = compute_prob_raycast_gain_jit(
                    fx, fy, p_ray, unk_mask, env.sensor_range, n_rays=voi_rays
                )
                vois[i] = max(0.5, float(e_unk) + beta_var * float(e_var))
            else:
                e_unk = compute_raycast_gain_jit(
                    fx, fy, occ_mask, unk_mask, env.sensor_range,
                    n_rays=voi_rays, max_collision=1, stop_on_unknown=True,
                )
                vois[i] = max(0.5, float(e_unk))

        vp_xy = [c["xy"] for c in clusters]
        vp_dist = np.array([float(c["dist_cells"]) for c in clusters], dtype=np.float64)
        if use_standoff and m >= 1 and not drop_mode:
            for i, c in enumerate(clusters):
                fx, fy = c["xy"]
                vxy, vd, moved = _select_standoff_viewpoint_fast(
                    env, dist_map, fx, fy, float(c["dist_cells"]), p_ray, unk_mask,
                    eta_capture, max_standoff_cells, coarse_stride, cw,
                    cos36, sin36, base_buf, cand_buf, touched_b, touched_c,
                )
                if moved and (
                    _is_near_visited(vxy, env.pose_history, radius=3.0)
                    or stagnation_steps >= 4
                ):
                    vxy, vd = (fx, fy), float(c["dist_cells"])
                vp_xy[i] = vxy
                vp_dist[i] = vd

        if use_setcover and m > 2 and not drop_mode:
            fp_idxs, fp_vals, fp_sums = [], [], []
            for i in range(m):
                vx, vy = vp_xy[i]
                ix, vl, fs = _extract_fp_sparse_list_jit(
                    vx, vy, p_ray, unk_mask, env.sensor_range,
                    cos36, sin36, coarse_stride, cw, base_buf,
                )
                fp_idxs.append(ix)
                fp_vals.append(vl)
                fp_sums.append(fs)
            keep, v_upd = viewpoint_overlap_merge_sparse(
                fp_idxs, fp_vals, fp_sums, vois, vp_xy, vp_dist,
                float(env.sensor_range), theta_cov=theta_marg,
            )
            if keep:
                clusters = [clusters[i] for i in keep]
                vp_xy = [vp_xy[i] for i in keep]
                vp_dist = vp_dist[keep]
                vois = v_upd[keep]
                m = len(clusters)

        if (not use_latency) or drop_mode or m == 1:
            if (not use_latency) or drop_mode:
                scores = (vois ** voi_pow) / np.maximum(4.0, vp_dist * CELL_SIZE)
                order = list(np.argsort(-scores))
            else:
                order = [0]
            goal = vp_xy[order[0]]
        elif m == 2:
            d01 = float(np.hypot(vp_xy[0][0] - vp_xy[1][0], vp_xy[0][1] - vp_xy[1][1])) * 1.15
            tot_voi = float(vois.sum())
            omega_eff = lam_auc * tot_voi / max(1.0, gamma_nf * float(n_free_obs) + tot_voi)
            if kth_damp > 0.0:
                omega_eff /= (1.0 + (float(n_free_obs) / kth_damp) ** 2)
            vp0 = vois[0] ** voi_pow
            vp1 = vois[1] ** voi_pow
            vs = max(1e-6, vp0 + vp1)
            w0, w1 = float(vp0 / vs), float(vp1 / vs)
            j01 = (vp_dist[0] + d01) + omega_eff * (w0 * vp_dist[0] + w1 * (vp_dist[0] + d01))
            j10 = (vp_dist[1] + d01) + omega_eff * (w1 * vp_dist[1] + w0 * (vp_dist[1] + d01))
            dp_exact_steps += 1
            order = [0, 1] if j01 <= j10 else [1, 0]
            goal = vp_xy[order[0]]
        else:
            if m > 14:
                idx_near = list(np.argsort(vp_dist)[:10])
                rem = [i for i in range(m) if i not in idx_near]
                idx_voi = sorted(rem, key=lambda i: -vois[i])[:4]
                keep_h = sorted(set(idx_near + idx_voi))
                clusters = [clusters[i] for i in keep_h]
                vp_xy = [vp_xy[i] for i in keep_h]
                vp_dist = vp_dist[keep_h]
                vois = vois[keep_h]
                m = len(clusters)

            _build_cost_coarse_2x_jit(env.belief, OCCUPIED, ch, cw, c_coarse)
            xs_c = np.array([min(cw - 1, vx // coarse_stride) for vx, _ in vp_xy], dtype=np.int32)
            ys_c = np.array([min(ch - 1, vy // coarse_stride) for _, vy in vp_xy], dtype=np.int32)
            pair_dist = np.full((m, m), -1.0, dtype=np.float64)
            for i in range(m):
                pair_dist[i, i] = 0.0
            stamp_buf.fill(0)
            _pairwise_dijkstra_coarse_jit(
                c_coarse, xs_c, ys_c, ch, cw, dist_buf, stamp_buf,
                heap_d, heap_y, heap_x, pair_dist, vp_dist,
            )

            tot_voi = float(vois.sum())
            omega_eff = lam_auc * tot_voi / max(1.0, gamma_nf * float(n_free_obs) + tot_voi)
            if kth_damp > 0.0:
                omega_eff /= (1.0 + (float(n_free_obs) / kth_damp) ** 2)
            vois_w = (vois ** voi_pow) if voi_pow != 1.0 else vois
            pocket_bonus = zero_pocket[:m]
            if m <= 11:
                dp_exact_steps += 1
            else:
                two_opt_steps += 1
            order = solve_info_latency_tour(vp_dist, pair_dist, vois_w, pocket_bonus, omega_lat=omega_eff)
            goal = vp_xy[order[0]]

            if use_hyst and replan_hyst_goal is not None and len(order) > 1:
                prev_x, prev_y = replan_hyst_goal
                dists_prev = [np.hypot(vx - prev_x, vy - prev_y) for vx, vy in vp_xy]
                pi = int(np.argmin(dists_prev))
                if dists_prev[pi] <= 8.0 and pi != order[0]:
                    w_norm = vois_w / max(1e-6, float(vois_w.sum()))
                    j_best = _eval_latency_obj_jit(
                        np.array(order, dtype=np.int32), vp_dist, pair_dist, w_norm, pocket_bonus, omega_eff
                    )
                    keep_ord = [pi] + [x for x in order if x != pi]
                    j_keep = _eval_latency_obj_jit(
                        np.array(keep_ord, dtype=np.int32), vp_dist, pair_dist, w_norm, pocket_bonus, omega_eff
                    )
                    delta_h = max(8.0, hyst_ratio * max(12.0, vp_dist[order[0]]))
                    if j_keep <= j_best + delta_h:
                        order = keep_ord
                        goal = vp_xy[pi]

        if use_antiorbit and len(order) >= 1 and not drop_mode:
            chosen = goal
            cand_path = trace_path_from_dist(dist_map, env.cx, env.cy, chosen[0], chosen[1])
            check_orb = stagnation_steps >= orbit_stag_thr
            if _would_reverse_recent(env, cand_path, window=orbit_window, radius=3.5, check_orbit=check_orb):
                picked_alt = False
                for alt_i in order[1:]:
                    alt_g = vp_xy[alt_i]
                    alt_p = trace_path_from_dist(dist_map, env.cx, env.cy, alt_g[0], alt_g[1])
                    if len(alt_p) >= 2 and not _would_reverse_recent(env, alt_p, window=orbit_window, radius=3.5, check_orbit=check_orb):
                        chosen = alt_g
                        picked_alt = True
                        break
                if not picked_alt:
                    raw_f = clusters[order[0]]["xy"]
                    raw_p = trace_path_from_dist(dist_map, env.cx, env.cy, raw_f[0], raw_f[1])
                    if len(raw_p) >= 2 and not _would_reverse_recent(env, raw_p, window=orbit_window, radius=3.5, check_orbit=check_orb):
                        chosen = raw_f
                    else:
                        chosen = select_goal_nearest(env, dist_map, clusters)
            goal = chosen

        replan_hyst_goal = goal
        tp2 = time.perf_counter()

        path = trace_path_from_dist(dist_map, env.cx, env.cy, goal[0], goal[1])
        if len(path) < 2:
            fb_xy = clusters[order[0]]["xy"] if order else clusters[0]["xy"]
            path = trace_path_from_dist(dist_map, env.cx, env.cy, fb_xy[0], fb_xy[1])
        if len(path) < 2:
            g2 = select_goal_nearest(env, dist_map, clusters)
            path = trace_path_from_dist(dist_map, env.cx, env.cy, g2[0], g2[1])
        if len(path) < 2:
            done, reason = False, "stuck"
            break

        moved_m, _, revealed = env.move_along_path(path)
        if int(revealed.sum()) < stag_min_cells:
            stagnation_steps += 1
        else:
            stagnation_steps = 0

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
        "dp_exact_steps": int(dp_exact_steps),
        "two_opt_steps": int(two_opt_steps),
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
