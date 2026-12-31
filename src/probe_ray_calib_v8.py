import json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import ray
import torch
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unified_sim import CELL_SIZE, FREE, OCCUPIED, UNKNOWN, STEP_CELLS, load_cogniplan_map, load_kth_map, extract_frontier_clusters, trace_path_from_dist, compute_raycast_gain_jit
from unified_sim_v8 import PerturbedExploreEnvV8
from specvis_net import SpecVisPredictorV8
from specvis_planner_v8 import _denoise_2pass_jit, solve_horizon_latency_tour, ConformalLocalCalibrator
from car_flow_v2 import _is_near_visited, _would_reverse_recent
from car_flow_v5 import _get_ray_dirs, _pairwise_dijkstra_coarse_jit, _extract_fp_sparse_list_jit, _select_standoff_viewpoint_fast, viewpoint_overlap_merge_sparse
from car_flow_v7 import _count_free_jit, _build_cost_coarse_2x_jit
from planners_baselines import select_goal_nearest


@njit(cache=True)
def _corr_prob_raycast_jit(cx, cy, prob_map, unk_mask, sensor_range, n_rays=48, ray_pow=0.35, occ_thr=0.35):
    """
    Spatially correlated probabilistic raycast gain:
    Accounts for positive spatial correlation of free cells along a line of sight
    by attenuating survival as (p)^ray_pow for p >= occ_thr, and stopping hard
    when encountering predicted walls (p < occ_thr).
    """
    h, w = prob_map.shape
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
            p = prob_map[iy, ix]
            if unk_mask[iy, ix] == 1:
                w_r = float(r) * 0.1
                exp_unk += trans * w_r
                exp_var += trans * (p * (1.0 - p)) * w_r
            if p < occ_thr:
                trans *= p
            else:
                trans *= (p ** ray_pow)
            if trans < 0.04:
                break
    return exp_unk, exp_var


@njit(cache=True)
def _corr_pipe_gain_jit(wp_x, wp_y, prob_map, var_map, unk_mask, seen_buf, touched_idx, sensor_range, n_rays=36, ray_pow=0.35, occ_thr=0.35, beta_var=3.0):
    h, w = prob_map.shape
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
                p = prob_map[iy, ix]
                if unk_mask[iy, ix] == 1:
                    flat = iy * w + ix
                    if seen_buf[flat] == 0:
                        seen_buf[flat] = 1
                        if n_t < max_t:
                            touched_idx[n_t] = flat
                            n_t += 1
                        gain += trans * (1.0 + beta_var * var_map[iy, ix])
                if p < occ_thr:
                    trans *= p
                else:
                    trans *= (p ** ray_pow)
                if trans < 0.05:
                    break
    for j in range(n_t):
        seen_buf[touched_idx[j]] = 0
    return gain


def run_v82(env, predictor, cfg, seed=0):
    use_prior = bool(cfg.get("use_prior", True))
    use_calib = bool(cfg.get("use_calib", True))
    ray_pow = float(cfg.get("ray_pow", 0.30))
    occ_thr = float(cfg.get("occ_thr", 0.38))
    beta_var = float(cfg.get("beta_var", 3.0))
    c0_rate = float(cfg.get("c0_rate", 4.0))
    mode = cfg.get("mode", "upen_sv")  # "pipe_sv" | "mapex_sv" | "upen_sv" | "hybrid_sv"
    k_exp = float(cfg.get("k_exp", 0.03))
    beta_loc = float(cfg.get("beta_loc", 0.5))
    c_switch = float(cfg.get("c_switch", 0.85))
    lam_auc = float(cfg.get("lam_auc", 12.0))
    eta_capture = float(cfg.get("eta_capture", 0.65))
    theta_marg = float(cfg.get("theta_marg", 0.58))
    use_vp_late = bool(cfg.get("use_vp_late", True))
    use_antiorbit = bool(cfg.get("use_antiorbit", True))
    use_pipe_bonus = float(cfg.get("use_pipe_bonus", 0.0))

    calib = ConformalLocalCalibrator(
        env.gt.shape, e_ref=0.16, c_conf=0.18, eta_loc=float(cfg.get("eta_loc", 0.65)),
        use_local_res=(use_calib and use_prior), enabled=(use_calib and use_prior),
    )

    cs = 2
    ch = (env.h + cs - 1) // cs
    cw = (env.w + cs - 1) // cs
    n_c = ch * cw
    base_buf = np.zeros(n_c, dtype=np.float32)
    cand_buf = np.zeros(n_c, dtype=np.float32)
    touched_b = np.empty(48 * env.sensor_range + 64, dtype=np.int32)
    touched_c = np.empty(48 * env.sensor_range + 64, dtype=np.int32)
    c_coarse = np.empty((ch, cw), dtype=np.float32)
    dist_buf = np.zeros((ch, cw), dtype=np.float32)
    stamp_buf = np.zeros((ch, cw), dtype=np.int32)
    heap_d = np.empty(n_c * 3 + 32, dtype=np.float32)
    heap_y = np.empty(n_c * 3 + 32, dtype=np.int32)
    heap_x = np.empty(n_c * 3 + 32, dtype=np.int32)
    cos36, sin36 = _get_ray_dirs(36)
    zero_pocket = np.zeros(32, dtype=np.float64)
    seen_buf = np.zeros(env.h * env.w, dtype=np.uint8)
    touched_pipe = np.empty(env.h * env.w, dtype=np.int32)

    stagnation_steps = 0
    done, reason = False, "max_steps"

    for step_idx in range(env.max_steps):
        if env.explored_rate >= 0.99:
            done, reason = True, "explored_99"; break
        if env.travel_dist >= env.max_dist_m:
            reason = "max_dist"; break

        dist_map = env.get_dist_map()
        noisy_mode = False
        bel_plan = env.belief
        if use_calib:
            bel_den, n_specks, n_free_obs = _denoise_2pass_jit(env.belief, FREE, OCCUPIED, UNKNOWN, 5, 6)
            if n_specks >= 10 and n_free_obs >= 300 and float(n_specks) >= 0.0014 * float(n_free_obs):
                bel_plan = bel_den; noisy_mode = True
        else:
            n_free_obs = _count_free_jit(env.belief, FREE)

        clusters = extract_frontier_clusters(bel_plan, dist_map, min_cluster_size=(4 if noisy_mode else 2), max_clusters=(18 if noisy_mode else 24))
        if not clusters and bel_plan is not env.belief:
            clusters = extract_frontier_clusters(env.belief, dist_map, min_cluster_size=2, max_clusters=24)
            bel_plan = env.belief; noisy_mode = False
        if not clusters:
            done, reason = True, "no_frontier"; break

        p_raw, _, _ = predictor.predict_arbitrary_map(env.belief, (env.cx, env.cy))
        p_cal, tau_t = calib.calibrate(p_raw, env.belief)
        unk_mask = (bel_plan == UNKNOWN).astype(np.uint8)
        var_map = (p_cal * (1.0 - p_cal)).astype(np.float32)

        est_rem_free = float(p_cal[unk_mask == 1].sum())
        c_hat = float(n_free_obs) / max(1.0, float(n_free_obs) + est_rem_free)
        m = len(clusters)

        if mode == "pipe_sv":
            scores = np.zeros(m, dtype=np.float64)
            for i, c in enumerate(clusters):
                gx, gy = c["xy"]
                d_m = float(c["dist_cells"]) * CELL_SIZE
                path_i = trace_path_from_dist(dist_map, env.cx, env.cy, gx, gy)
                if len(path_i) >= 2:
                    wps = path_i[::STEP_CELLS]
                    if wps[-1] != path_i[-1]: wps.append(path_i[-1])
                    if len(wps) > 10:
                        idxs = np.linspace(0, len(wps) - 1, 10, dtype=int)
                        wps = [wps[j] for j in idxs]
                    wx = np.array([p[0] for p in wps], dtype=np.int32)
                    wy = np.array([p[1] for p in wps], dtype=np.int32)
                else:
                    wx = np.array([gx], dtype=np.int32); wy = np.array([gy], dtype=np.int32)
                g_val = _corr_pipe_gain_jit(wx, wy, p_cal, var_map, unk_mask, seen_buf, touched_pipe, env.sensor_range, n_rays=36, ray_pow=ray_pow, occ_thr=occ_thr, beta_var=beta_var)
                scores[i] = float(g_val) / (d_m + c0_rate)
            order = list(np.argsort(-scores))
            vp_xy = [c["xy"] for c in clusters]
            goal = vp_xy[order[0]]
        elif mode == "mapex_sv":
            scores = np.zeros(m, dtype=np.float64)
            for i, c in enumerate(clusters):
                gx, gy = c["xy"]
                d_m = float(c["dist_cells"]) * CELL_SIZE
                eu, ev = _corr_prob_raycast_jit(gx, gy, p_cal, unk_mask, env.sensor_range, n_rays=96, ray_pow=ray_pow, occ_thr=occ_thr)
                scores[i] = (eu + beta_var * ev) / (d_m + c0_rate)
            order = list(np.argsort(-scores))
            vp_xy = [c["xy"] for c in clusters]
            goal = vp_xy[order[0]]
        elif mode == "upen_sv":
            scores = np.zeros(m, dtype=np.float64)
            for i, c in enumerate(clusters):
                gx, gy = c["xy"]
                d_m = float(c["dist_cells"]) * CELL_SIZE
                eu, ev = _corr_prob_raycast_jit(gx, gy, p_cal, unk_mask, env.sensor_range, n_rays=96, ray_pow=ray_pow, occ_thr=occ_thr)
                y0, y1 = max(0, gy - 12), min(env.h, gy + 13)
                x0, x1 = max(0, gx - 12), min(env.w, gx + 13)
                um = unk_mask[y0:y1, x0:x1] == 1
                lv = float(var_map[y0:y1, x0:x1][um].sum()) if um.any() else 0.0
                scores[i] = (eu + beta_var * ev + beta_loc * lv) * np.exp(-k_exp * d_m)
            order = list(np.argsort(-scores))
            vp_xy = [c["xy"] for c in clusters]
            goal = vp_xy[order[0]]
        else:
            # hybrid_sv: early correlated-ray PIPE/MapEx -> late exact Held-Karp consolidation
            if c_hat < c_switch and tau_t > 0.55:
                scores = np.zeros(m, dtype=np.float64)
                for i, c in enumerate(clusters):
                    gx, gy = c["xy"]
                    d_m = float(c["dist_cells"]) * CELL_SIZE
                    eu, ev = _corr_prob_raycast_jit(gx, gy, p_cal, unk_mask, env.sensor_range, n_rays=72, ray_pow=ray_pow, occ_thr=occ_thr)
                    p_g = 0.0
                    if use_pipe_bonus > 0.0:
                        path_i = trace_path_from_dist(dist_map, env.cx, env.cy, gx, gy)
                        if len(path_i) >= 4:
                            wps = path_i[::STEP_CELLS]
                            if wps[-1] != path_i[-1]: wps.append(path_i[-1])
                            if len(wps) > 8:
                                idxs = np.linspace(0, len(wps) - 1, 8, dtype=int)
                                wps = [wps[j] for j in idxs]
                            wx = np.array([p[0] for p in wps], dtype=np.int32)
                            wy = np.array([p[1] for p in wps], dtype=np.int32)
                            p_g = _corr_pipe_gain_jit(wx, wy, p_cal, var_map, unk_mask, seen_buf, touched_pipe, env.sensor_range, n_rays=24, ray_pow=ray_pow, occ_thr=occ_thr, beta_var=beta_var) * 0.25
                    scores[i] = ((1.0 - use_pipe_bonus) * (eu + beta_var * ev) + use_pipe_bonus * p_g) / (d_m + c0_rate)
                order = list(np.argsort(-scores))
                vp_xy = [c["xy"] for c in clusters]
                goal = vp_xy[order[0]]
            else:
                vois = np.zeros(m, dtype=np.float64)
                for i, c in enumerate(clusters):
                    fx, fy = c["xy"]
                    eu, ev = _corr_prob_raycast_jit(fx, fy, p_cal, unk_mask, env.sensor_range, n_rays=48, ray_pow=ray_pow, occ_thr=occ_thr)
                    vois[i] = max(0.5, float(eu) + beta_var * float(ev))
                vp_xy = [c["xy"] for c in clusters]
                vp_dist = np.array([float(c["dist_cells"]) for c in clusters], dtype=np.float64)
                if use_vp_late:
                    max_so = int(0.85 * env.sensor_range)
                    for i, c in enumerate(clusters):
                        fx, fy = c["xy"]
                        vxy, vd, moved = _select_standoff_viewpoint_fast(
                            env, dist_map, fx, fy, float(c["dist_cells"]), p_cal, unk_mask,
                            eta_capture, max_so, cs, cw, cos36, sin36, base_buf, cand_buf, touched_b, touched_c,
                        )
                        if moved and (_is_near_visited(vxy, env.pose_history, radius=3.0) or stagnation_steps >= 4):
                            vxy, vd = (fx, fy), float(c["dist_cells"])
                        vp_xy[i] = vxy; vp_dist[i] = vd
                    if m > 2:
                        fp_idxs, fp_vals, fp_sums = [], [], []
                        for i in range(m):
                            vx, vy = vp_xy[i]
                            ix, vl, fs = _extract_fp_sparse_list_jit(vx, vy, p_cal, unk_mask, env.sensor_range, cos36, sin36, cs, cw, base_buf)
                            fp_idxs.append(ix); fp_vals.append(vl); fp_sums.append(fs)
                        keep, v_upd = viewpoint_overlap_merge_sparse(fp_idxs, fp_vals, fp_sums, vois, vp_xy, vp_dist, float(env.sensor_range), theta_cov=theta_marg)
                        if keep:
                            clusters = [clusters[i] for i in keep]
                            vp_xy = [vp_xy[i] for i in keep]
                            vp_dist = vp_dist[keep]
                            vois = v_upd[keep]
                            m = len(clusters)
                if m == 1:
                    order = [0]; goal = vp_xy[0]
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
                    _build_cost_coarse_2x_jit(bel_plan, OCCUPIED, ch, cw, c_coarse)
                    vx_c = np.array([min(cw - 1, vx // cs) for vx, _ in vp_xy], dtype=np.int32)
                    vy_c = np.array([min(ch - 1, vy // cs) for _, vy in vp_xy], dtype=np.int32)
                    pair_dist = np.zeros((m, m), dtype=np.float64)
                    _pairwise_dijkstra_coarse_jit(c_coarse, vx_c, vy_c, ch, cw, dist_buf, stamp_buf, heap_d, heap_y, heap_x, pair_dist, vp_dist)
                    omega_eff = lam_auc * max(0.0, 1.0 - c_hat)
                    order, _ = solve_horizon_latency_tour(vp_dist, pair_dist, vois, zero_pocket[:m], omega_eff, tour_w=1.0)
                    goal = vp_xy[order[0]]

        if use_antiorbit and len(order) >= 1:
            chosen = goal
            cand_path = trace_path_from_dist(dist_map, env.cx, env.cy, chosen[0], chosen[1])
            check_orb = stagnation_steps >= 4
            if _would_reverse_recent(env, cand_path, window=12, radius=3.5, check_orbit=check_orb):
                picked = False
                for alt_i in order[1:]:
                    ag = vp_xy[alt_i]
                    ap = trace_path_from_dist(dist_map, env.cx, env.cy, ag[0], ag[1])
                    if len(ap) >= 2 and not _would_reverse_recent(env, ap, window=12, radius=3.5, check_orbit=check_orb):
                        chosen = ag; picked = True; break
                if not picked:
                    chosen = select_goal_nearest(env, dist_map, clusters)
            goal = chosen

        path = trace_path_from_dist(dist_map, env.cx, env.cy, goal[0], goal[1])
        if len(path) < 2:
            g2 = select_goal_nearest(env, dist_map, clusters)
            path = trace_path_from_dist(dist_map, env.cx, env.cy, g2[0], g2[1])
        if len(path) < 2:
            done, reason = False, "stuck"; break
        _, _, revealed = env.move_along_path(path)
        stagnation_steps = stagnation_steps + 1 if int(revealed.sum()) < 30 else 0
        calib.update(revealed, env.belief)
        if env.explored_rate >= 0.99:
            done, reason = True, "explored_99"; break
    return env.summary(done, reason)


@ray.remote(num_cpus=1, num_gpus=0.20)
class RayActor:
    def __init__(self, ckpt):
        torch.set_num_threads(1)
        self.pred = SpecVisPredictorV8(ckpt, device="cuda", use_bf16=True)

    def run(self, item, ds, idx, cfg):
        if ds == "synth":
            gt, reach, st = load_cogniplan_map(item)
            md, ms, ar = 900.0, 260, 600.0
        else:
            gt, reach, st = load_kth_map(item["map_dir"], item["start_xy"], ds=4)
            md, ms, ar = 1600.0, 460, 1000.0
        env = PerturbedExploreEnvV8(gt, reach, st, sensor_range_cells=40, max_dist_m=md, max_steps=ms, auc_dist_ref_m=ar, seed=idx)
        return run_v82(env, self.pred, cfg, seed=idx)


def main():
    sp = json.load(open("data/splits_v5.json"))
    val_syn, val_kth = sp["val_150"], sp["kth_dev"]
    ckpt = "runs/specvis_v8_d50/best.pt"
    ray.init(ignore_reinit_error=True, log_to_driver=False)
    actors = [RayActor.remote(ckpt) for _ in range(5)]

    cfgs = [
        ("pipe_p0.25_b3",  dict(mode="pipe_sv",   ray_pow=0.25, occ_thr=0.38, beta_var=3.0, c0_rate=4.0)),
        ("pipe_p0.05_b3",  dict(mode="pipe_sv",   ray_pow=0.05, occ_thr=0.45, beta_var=3.0, c0_rate=4.0)),
        ("mapex_p0.20_b3", dict(mode="mapex_sv",  ray_pow=0.20, occ_thr=0.40, beta_var=3.0, c0_rate=4.0)),
        ("mapex_p0.05_b3", dict(mode="mapex_sv",  ray_pow=0.05, occ_thr=0.45, beta_var=3.0, c0_rate=4.0)),
        ("upen_p0.20_b6",  dict(mode="upen_sv",   ray_pow=0.20, occ_thr=0.40, beta_var=6.0, beta_loc=0.5, k_exp=0.03)),
        ("hyb_p0.10_c80",  dict(mode="hybrid_sv", ray_pow=0.10, occ_thr=0.42, beta_var=3.0, c0_rate=4.0, c_switch=0.80, use_pipe_bonus=0.0)),
        ("hyb_p0.10_c88",  dict(mode="hybrid_sv", ray_pow=0.10, occ_thr=0.42, beta_var=3.0, c0_rate=4.0, c_switch=0.88, use_pipe_bonus=0.0)),
        ("hyb_pipe_c85",   dict(mode="hybrid_sv", ray_pow=0.10, occ_thr=0.42, beta_var=3.0, c0_rate=4.0, c_switch=0.85, use_pipe_bonus=1.0)),
    ]
    for tag, c in cfgs:
        rs = ray.get([actors[i % 5].run.remote(mp, "synth", i, c) for i, mp in enumerate(val_syn)])
        rk = ray.get([actors[i % 5].run.remote(it, "kth", i, c) for i, it in enumerate(val_kth)])
        for dn, rows in [("val_150", rs), ("kth_dev", rk)]:
            ok = sum(r["success"] for r in rows)
            ds = [r["travel_dist"] for r in rows]
            d90 = [r["dist_90"] for r in rows if r["dist_90"] > 0]
            d95 = [r["dist_95"] for r in rows if r["dist_95"] > 0]
            auc = np.mean([r["cov_auc"] for r in rows])
            cov = np.mean([r["explored_rate"] for r in rows])
            lps = sum(r["loop_count"] for r in rows)
            print(f"  {tag:16s} [{dn}] | Ok={ok:3d}/{len(rows):3d} Mean={np.mean(ds):6.2f} P90={np.percentile(ds,90):5.1f} d90={np.mean(d90) if d90 else 0:5.1f} d95={np.mean(d95) if d95 else 0:5.1f} AUC={auc:.4f} Cov={cov:.3f} Lp={lps}", flush=True)


if __name__ == "__main__":
    main()
