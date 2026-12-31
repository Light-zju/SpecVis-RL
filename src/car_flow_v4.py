import sys
import os
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unified_sim import (
    CELL_SIZE, FREE, OCCUPIED, UNKNOWN, SENSOR_RANGE_CELLS, STEP_CELLS,
    UnifiedExploreEnv, extract_frontier_clusters, trace_path_from_dist,
    dijkstra_weighted_jit, compute_raycast_gain_jit, compute_prob_raycast_gain_jit,
)
from planners_baselines import select_goal_nearest
from car_flow_planner import (
    estimate_pocket_closure, solve_info_latency_tour, _eval_latency_obj_jit,
)
from car_flow_v2 import (
    _obs_los_jit, _ray_footprint_jit, _select_standoff_viewpoint,
    _is_near_visited, _simulate_next_pose, _would_reverse_recent,
)


def _logit_np(p: np.ndarray, eps: float = 1e-3):
    pc = np.clip(p, eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc)).astype(np.float32)


def _sigmoid_np(z: np.ndarray):
    zc = np.clip(z, -20.0, 20.0)
    return (1.0 / (1.0 + np.exp(-zc))).astype(np.float32)


class OnlineLogitAffineCalibrator:
    """
    Slew-rate-damped online logit-affine calibrator:
        p_cal(q) = sigmoid(tau_t * exp(-H_t(q)) * logit(p_raw(q)) + b_t)
    Updates strictly on newly revealed cells Delta_Omega_t = {B_t==UNK and B_{t+1}!=UNK}:
      - tau_t in [tau_min, 1.0]: reliability slope driven by damped EWMA Brier & false-free error
      - b_t   in [-b_max, b_max]: global free-space logit bias shift correcting domain density drift
      - H_t(q): optional spatial hallucination memory suppressing repeated false-free walls
    Zero ground-truth access: uses only newly observed belief cells in B_{t+1}.
    """

    def __init__(
        self,
        shape,
        ewma_alpha: float = 0.08,
        beta_e: float = 4.0,
        beta_h: float = 2.0,
        e_ref: float = 0.14,
        h_ref: float = 0.18,
        tau_min: float = 0.15,
        slew_tau: float = 0.04,
        deadband_e: float = 0.015,
        kappa_b: float = 2.2,
        b_max: float = 1.4,
        slew_b: float = 0.06,
        min_reveal: int = 25,
        mem_decay: float = 0.88,
        mem_sigma: float = 6.0,
        enabled: bool = True,
        use_bias_shift: bool = True,
        use_hall_mem: bool = True,
    ):
        self.h, self.w = shape
        self.ewma_alpha = float(ewma_alpha)
        self.beta_e = float(beta_e)
        self.beta_h = float(beta_h)
        self.e_ref = float(e_ref)
        self.h_ref = float(h_ref)
        self.tau_min = float(tau_min)
        self.slew_tau = float(slew_tau)
        self.deadband_e = float(deadband_e)
        self.kappa_b = float(kappa_b)
        self.b_max = float(b_max)
        self.slew_b = float(slew_b)
        self.min_reveal = int(min_reveal)
        self.mem_decay = float(mem_decay)
        self.mem_sigma = float(mem_sigma)
        self.enabled = bool(enabled)
        self.use_bias_shift = bool(use_bias_shift)
        self.use_hall_mem = bool(use_hall_mem)

        self.prev_prob = None
        self.e_bar = float(e_ref)
        self.h_bar = float(h_ref)
        self.m_bar = 0.0  # signed residual E[y - p_raw]
        self.tau = 1.0
        self.bias = 0.0
        self.hall_mem = np.zeros((self.h, self.w), dtype=np.float32)

        self.history_tau = []
        self.history_bias = []
        self.history_brier = []

    def calibrate(self, raw_prob: np.ndarray, belief: np.ndarray):
        """Step t calibration BEFORE action execution; caches p_raw^(t) for step t+1 update."""
        self.prev_prob = raw_prob.copy()
        if not self.enabled:
            self.history_tau.append(1.0)
            self.history_bias.append(0.0)
            return raw_prob.copy(), np.ones_like(raw_prob, dtype=np.float32)

        loc_slope = self.tau * np.exp(-self.hall_mem) if self.use_hall_mem else np.full_like(raw_prob, self.tau, dtype=np.float32)
        b_eff = self.bias if self.use_bias_shift else 0.0
        logits = _logit_np(raw_prob, eps=1e-3)
        p_cal = _sigmoid_np(loc_slope * logits + b_eff)
        p_cal[belief == FREE] = 1.0
        p_cal[belief == OCCUPIED] = 0.0
        self.history_tau.append(float(self.tau))
        self.history_bias.append(float(b_eff))
        return p_cal.astype(np.float32), loc_slope.astype(np.float32)

    def update(self, revealed_mask: np.ndarray, belief_next: np.ndarray):
        """Post-step update on Delta_Omega_t = {B_t==UNK and B_{t+1}!=UNK}."""
        if not self.enabled or self.prev_prob is None:
            return self.tau, self.bias

        if self.use_hall_mem:
            self.hall_mem *= self.mem_decay

        m = revealed_mask & ((belief_next == FREE) | (belief_next == OCCUPIED))
        if int(m.sum()) >= self.min_reveal:
            y = (belief_next[m] == FREE).astype(np.float32)
            p = np.clip(self.prev_prob[m], 0.0, 1.0)
            brier = float(np.mean((p - y) ** 2))
            signed_err = float(np.mean(y - p))
            occ_m = y < 0.5
            h_rate = float(np.mean(p[occ_m] > 0.5)) if int(occ_m.sum()) >= 5 else self.h_bar

            a = self.ewma_alpha
            self.e_bar = (1.0 - a) * self.e_bar + a * brier
            self.h_bar = (1.0 - a) * self.h_bar + a * h_rate
            self.m_bar = (1.0 - a) * self.m_bar + a * signed_err
            self.history_brier.append(brier)

            e_exc = max(0.0, self.e_bar - self.e_ref - self.deadband_e)
            h_exc = max(0.0, self.h_bar - self.h_ref - self.deadband_e)
            tau_tgt = float(np.clip(np.exp(-self.beta_e * e_exc - self.beta_h * h_exc), self.tau_min, 1.0))
            d_tau = float(np.clip(tau_tgt - self.tau, -self.slew_tau, self.slew_tau))
            self.tau = float(np.clip(self.tau + d_tau, self.tau_min, 1.0))

            if self.use_bias_shift:
                b_tgt = float(np.clip(self.kappa_b * self.m_bar, -self.b_max, self.b_max))
                d_b = float(np.clip(b_tgt - self.bias, -self.slew_b, self.slew_b))
                self.bias = float(np.clip(self.bias + d_b, -self.b_max, self.b_max))

            if self.use_hall_mem:
                ff = m & (belief_next == OCCUPIED) & (self.prev_prob > 0.60)
                if ff.any():
                    spike = gaussian_filter(ff.astype(np.float32), sigma=self.mem_sigma)
                    if spike.max() > 1e-6:
                        spike = spike / spike.max()
                    self.hall_mem = np.clip(self.hall_mem + 0.55 * spike, 0.0, 2.0)

        return self.tau, self.bias


def submodular_prob_set_cover(fps, vois, vp_xy, sensor_range: float, theta_cov: float = 0.58,
                              max_cover_frac: float = 1.15):
    """
    Distance-bounded greedy weighted set-cover for the monotone submodular coverage objective:
        F(V) = sum_q w_q * (1 - prod_{v in V} (1 - psi(v, q)))
    where psi(v, q) in [0, 1] is the survival transmission footprint of viewpoint v on coarse cell q.
    Orders hubs by distance gently weighted by utility, absorbs any nearby viewpoint j
    (within max_cover_frac * sensor_range) whose footprint is at least theta_cov-covered
    by the chosen hub k, and transfers j's residual uncovered value to hub k.
    """
    m = len(fps)
    if m <= 2:
        return list(range(m)), vois.copy()
    fmat = np.clip(np.stack(fps, axis=0).astype(np.float32), 0.0, 1.0)
    f_sums = fmat.sum(axis=1)
    # Use caller-supplied vp distances? Recover hub ordering from vois & spatial clustering:
    v_out = vois.astype(np.float64).copy()
    vn = v_out / max(1e-6, float(v_out.max()))
    hub_order = np.argsort(-vn)  # overridden in run_car_flow_v4 when vp_dist provided
    kept = []
    absorbed = [False] * m
    max_r = float(max_cover_frac * sensor_range)
    for k in hub_order:
        if absorbed[k]:
            continue
        kept.append(int(k))
        if f_sums[k] <= 1e-6:
            continue
        xk, yk = vp_xy[k]
        fk = fmat[k]
        for j in range(m):
            if j == k or absorbed[j] or f_sums[j] <= 1e-6:
                continue
            xj, yj = vp_xy[j]
            if np.hypot(xk - xj, yk - yj) > max_r:
                continue
            fj = fmat[j]
            ov = float(np.minimum(fk, fj).sum())
            cov_ratio = ov / float(f_sums[j])
            if cov_ratio >= theta_cov:
                absorbed[j] = True
                v_out[k] += v_out[j] * max(0.0, 1.0 - cov_ratio)
    return kept, v_out


def submodular_prob_set_cover_dist(fps, vois, vp_xy, vp_dist, sensor_range: float,
                                   theta_cov: float = 0.58, max_cover_frac: float = 1.15):
    """Same distance-bounded greedy submodular set-cover, prioritizing closer high-value hubs."""
    m = len(fps)
    if m <= 2:
        return list(range(m)), vois.copy()
    fmat = np.clip(np.stack(fps, axis=0).astype(np.float32), 0.0, 1.0)
    f_sums = fmat.sum(axis=1)
    v_out = vois.astype(np.float64).copy()
    vn = v_out / max(1e-6, float(v_out.max()))
    hub_order = np.argsort(np.asarray(vp_dist, dtype=np.float64) / (1.0 + 0.35 * vn))
    kept = []
    absorbed = [False] * m
    max_r = float(max_cover_frac * sensor_range)
    for k in hub_order:
        if absorbed[k]:
            continue
        kept.append(int(k))
        if f_sums[k] <= 1e-6:
            continue
        xk, yk = vp_xy[k]
        fk = fmat[k]
        for j in range(m):
            if j == k or absorbed[j] or f_sums[j] <= 1e-6:
                continue
            xj, yj = vp_xy[j]
            if np.hypot(xk - xj, yk - yj) > max_r:
                continue
            fj = fmat[j]
            ov = float(np.minimum(fk, fj).sum())
            cov_ratio = ov / float(f_sums[j])
            if cov_ratio >= theta_cov:
                absorbed[j] = True
                v_out[k] += v_out[j] * max(0.0, 1.0 - cov_ratio)
    return kept, v_out


def run_car_flow_v4(env: UnifiedExploreEnv, predictor, cfg: dict, seed: int = 0,
                    record_curve: bool = False, record_trace: bool = False,
                    snapshot_cov: float = None):
    """
    Closed-loop planner with:
      - Zero ground-truth access inside planner logic (stagnation uses only revealed.sum())
      - Consistent time indexing: B_t -> p_raw^(t) -> calib(tau_t, b_t) -> plan -> move -> B_{t+1}, revealed -> update
      - Granular module toggles for clean w/o ablations
    """
    use_prior = cfg.get("use_prior", True)
    use_calib = cfg.get("use_calib", True)
    use_bias_shift = cfg.get("use_bias_shift", True)
    use_hall_mem = cfg.get("use_hall_mem", True)
    use_risk_voi = cfg.get("use_risk_voi", True)
    use_standoff = cfg.get("use_standoff", True)
    use_setcover = cfg.get("use_setcover", True)
    use_wall_cost = cfg.get("use_wall_cost", True)
    use_latency = cfg.get("use_latency", True)
    use_antiorbit = cfg.get("use_antiorbit", True)
    use_pocket = cfg.get("use_pocket", True)
    use_hyst = cfg.get("use_hyst", True)

    calib = OnlineLogitAffineCalibrator(
        (env.h, env.w),
        ewma_alpha=cfg.get("ewma_alpha", 0.08),
        beta_e=cfg.get("beta_e", 4.0),
        beta_h=cfg.get("beta_h", 2.0),
        e_ref=cfg.get("e_ref", 0.14),
        h_ref=cfg.get("h_ref", 0.18),
        tau_min=cfg.get("tau_min", 0.15),
        slew_tau=cfg.get("slew_tau", 0.04),
        deadband_e=cfg.get("deadband_e", 0.015),
        kappa_b=cfg.get("kappa_b", 2.2),
        b_max=cfg.get("b_max", 1.4),
        slew_b=cfg.get("slew_b", 0.06),
        min_reveal=cfg.get("min_reveal", 25),
        enabled=(use_prior and use_calib),
        use_bias_shift=use_bias_shift,
        use_hall_mem=use_hall_mem,
    )

    lam_risk = cfg.get("lam_risk", 0.30)
    lam_auc = cfg.get("lam_auc", 2.0)
    gamma_w = cfg.get("gamma_w", 1.8)
    pocket_scale = cfg.get("pocket_scale", 8.0)
    eta_capture = cfg.get("eta_capture", 0.65)
    max_standoff_frac = cfg.get("max_standoff_frac", 0.85)
    theta_marg = cfg.get("theta_marg", 0.12)
    hyst_ratio = cfg.get("hyst_ratio", 0.15)
    stag_min_cells = int(cfg.get("stag_min_cells", 12))
    max_standoff_cells = max(4, int(round(max_standoff_frac * env.sensor_range)))
    coarse_stride = 2
    ch = (env.h + coarse_stride - 1) // coarse_stride
    cw = (env.w + coarse_stride - 1) // coarse_stride
    base_buf = np.zeros(ch * cw, dtype=np.float32)
    cand_buf = np.zeros(ch * cw, dtype=np.float32)
    dummy_buf = np.zeros(ch * cw, dtype=np.float32)

    t_prior_list, t_plan_list, t_step_list = [], [], []
    dp_exact_steps, two_opt_steps = 0, 0
    stagnation_steps = 0
    replan_hyst_goal = None
    traj = [(env.cx, env.cy)] if record_trace else None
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
        clusters = extract_frontier_clusters(env.belief, dist_map, min_cluster_size=2, max_clusters=24)
        if not clusters:
            done, reason = True, "no_frontier"
            break

        # 1. Probabilistic Layout Prior at time t (B_t -> p_raw^(t))
        tp0 = time.perf_counter()
        if use_prior and predictor is not None:
            p_raw, _, _ = predictor.predict_arbitrary_map(
                env.belief, (env.cx, env.cy),
                n_samples=cfg.get("n_samples", 4),
                n_steps=cfg.get("n_steps", 4),
                seed=seed * 1000 + step_idx,
                marginal_only=cfg.get("marginal_only", True),
            )
        else:
            p_raw = np.full((env.h, env.w), 0.5, dtype=np.float32)
            p_raw[env.belief == FREE] = 1.0
            p_raw[env.belief == OCCUPIED] = 0.0
        tp1 = time.perf_counter()

        # 2. Online Logit-Affine Calibration using (tau_t, b_t)
        if use_prior:
            p_cal, _ = calib.calibrate(p_raw, env.belief)
            tau_t = calib.tau if use_calib else 1.0
        else:
            p_cal = p_raw
            tau_t = 0.0

        if snapshot_cov is not None and mid_snap is None and env.explored_rate >= snapshot_cov:
            mid_snap = {
                "step": step_idx,
                "belief": env.belief.copy(),
                "p_raw": p_raw.copy(),
                "p_cal": p_cal.copy(),
                "tau": float(tau_t),
                "bias": float(calib.bias if use_bias_shift else 0.0),
                "cov": float(env.explored_rate),
            }

        # 3. Value of Information (VoI)
        unk_mask = (env.belief == UNKNOWN).astype(np.uint8)
        m = len(clusters)
        vois = np.zeros(m, dtype=np.float64)
        for i, c in enumerate(clusters):
            fx, fy = c["xy"]
            if use_prior:
                e_unk, e_var = compute_prob_raycast_gain_jit(fx, fy, p_cal, unk_mask, env.sensor_range, n_rays=48)
                vois[i] = max(0.5, float(e_unk) + (lam_risk * float(e_var) if use_risk_voi else 0.0))
            else:
                e_unk = compute_raycast_gain_jit(
                    fx, fy, (env.belief == OCCUPIED).astype(np.uint8), unk_mask,
                    env.sensor_range, n_rays=48, max_collision=1, stop_on_unknown=True,
                )
                vois[i] = max(0.5, float(e_unk))

        # 4. Prior-Guided Standoff Viewpoint Selection
        vp_xy = [c["xy"] for c in clusters]
        vp_dist = np.array([float(c["dist_cells"]) for c in clusters], dtype=np.float64)
        if use_standoff and m >= 1:
            p_vp = p_cal if use_prior else np.where(env.belief == OCCUPIED, 0.0, np.where(env.belief == FREE, 1.0, 0.7)).astype(np.float32)
            for i, c in enumerate(clusters):
                fx, fy = c["xy"]
                vx_vy, vd, moved = _select_standoff_viewpoint(
                    env, dist_map, fx, fy, float(c["dist_cells"]), p_vp, unk_mask,
                    eta_capture, max_standoff_cells, coarse_stride, ch, cw,
                    base_buf, cand_buf, dummy_buf, n_rays_vp=36,
                )
                if moved and (_is_near_visited(vx_vy, env.pose_history, radius=3.0) or stagnation_steps >= 4):
                    vx_vy, vd = (fx, fy), float(c["dist_cells"])
                vp_xy[i] = vx_vy
                vp_dist[i] = vd

        # 5. Monotone Submodular Probabilistic Viewpoint Set-Cover (distance-bounded + utility transfer)
        if use_setcover and m > 2:
            p_fp = p_cal if use_prior else np.where(env.belief == OCCUPIED, 0.0, np.where(env.belief == FREE, 1.0, 0.7)).astype(np.float32)
            fps = []
            for i in range(m):
                vx, vy = vp_xy[i]
                base_buf.fill(0.0)
                dummy_buf.fill(0.0)
                _ray_footprint_jit(vx, vy, p_fp, unk_mask, env.sensor_range, 36, coarse_stride, ch, cw, base_buf, dummy_buf)
                fps.append(base_buf.copy())
            keep, v_upd = submodular_prob_set_cover_dist(fps, vois, vp_xy, vp_dist, float(env.sensor_range), theta_cov=theta_marg)
            if keep:
                clusters = [clusters[i] for i in keep]
                vp_xy = [vp_xy[i] for i in keep]
                vp_dist = vp_dist[keep]
                vois = v_upd[keep]
                m = len(clusters)

        # 6. Select goal via Belief-Space Latency Tour (or Greedy when use_latency=False)
        if not use_latency or m == 1:
            if not use_latency:
                scores = vois / np.maximum(4.0, vp_dist * CELL_SIZE)
                order = list(np.argsort(-scores))
            else:
                order = [0]
            goal = vp_xy[order[0]]
        else:
            # Retain top-14 hubs (10 nearest + 4 highest VoI) if m > 14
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

            # Asymmetric wall-aware belief traversal cost
            if use_wall_cost and use_prior:
                wall_pen = np.maximum(0.0, 0.5 - p_cal) ** 2
                c_belief = np.where(
                    env.belief == FREE, 1.0,
                    np.where(env.belief == OCCUPIED, 1e6, 1.0 + gamma_w * tau_t * wall_pen),
                ).astype(np.float32)
            else:
                c_belief = np.where(env.belief == OCCUPIED, 1e6, 1.0).astype(np.float32)

            pair_dist = np.zeros((m, m), dtype=np.float64)
            for i in range(m):
                vx, vy = vp_xy[i]
                dm_i = dijkstra_weighted_jit(c_belief, vx, vy)
                for j in range(i + 1, m):
                    ux, uy = vp_xy[j]
                    d_ij = float(dm_i[uy, ux])
                    if d_ij > 1e7:
                        d_ij = float(vp_dist[i] + vp_dist[j])
                    pair_dist[i, j] = d_ij
                    pair_dist[j, i] = d_ij

            # Zero-GT observable remaining-uncertainty ratio: u_hat = sum(VoI) / (|FREE_obs| + sum(VoI))
            obs_free_cnt = float(np.sum(env.belief == FREE))
            tot_voi = float(vois.sum())
            u_hat = tot_voi / max(1.0, obs_free_cnt + tot_voi)
            omega_eff = lam_auc * u_hat
            if use_pocket:
                _, pocket_bonus = estimate_pocket_closure(clusters, env.belief, p_cal, pocket_scale=pocket_scale)
            else:
                pocket_bonus = np.zeros(m, dtype=np.float64)

            if m <= 11:
                dp_exact_steps += 1
            else:
                two_opt_steps += 1
            order = solve_info_latency_tour(vp_dist, pair_dist, vois, pocket_bonus, omega_lat=omega_eff)
            goal = vp_xy[order[0]]

            if use_hyst and replan_hyst_goal is not None and len(order) > 1:
                prev_x, prev_y = replan_hyst_goal
                dists_prev = [np.hypot(vx - prev_x, vy - prev_y) for vx, vy in vp_xy]
                pi = int(np.argmin(dists_prev))
                if dists_prev[pi] <= 8.0 and pi != order[0]:
                    w_norm = vois / max(1e-6, vois.sum())
                    j_best = _eval_latency_obj_jit(np.array(order, dtype=np.int32), vp_dist, pair_dist, w_norm, pocket_bonus, omega_eff)
                    keep_ord = [pi] + [x for x in order if x != pi]
                    j_keep = _eval_latency_obj_jit(np.array(keep_ord, dtype=np.int32), vp_dist, pair_dist, w_norm, pocket_bonus, omega_eff)
                    delta_h = max(8.0, hyst_ratio * max(12.0, vp_dist[order[0]]))
                    if j_keep <= j_best + delta_h:
                        order = keep_ord
                        goal = vp_xy[pi]

        # 7. Anti-Reversal & Stagnation-Gated Anti-Orbit Guard (uses ONLY revealed.sum() stagnation!)
        if use_antiorbit and len(order) >= 1:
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
                    # Try raw frontier boundary directly (breaks single-viewpoint standoff orbits!)
                    raw_f = clusters[order[0]]["xy"]
                    raw_p = trace_path_from_dist(dist_map, env.cx, env.cy, raw_f[0], raw_f[1])
                    if len(raw_p) >= 2 and not _would_reverse_recent(env, raw_p, window=12, radius=3.5, check_orbit=check_orb):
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
            done, reason = True, "no_path"
            break

        # Execute action -> B_{t+1}, revealed = Delta_Omega_t
        _, _, revealed = env.move_along_path(path, max_step_cells=STEP_CELLS)
        # ZERO-GT stagnation check: counts ONLY newly observed cells (B_{t+1} \ B_t)
        if int(revealed.sum()) < stag_min_cells:
            stagnation_steps += 1
        else:
            stagnation_steps = 0

        # Post-step calibrator update (tau_{t+1}, b_{t+1}) on Delta_Omega_t
        if use_prior:
            calib.update(revealed, env.belief)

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
        res["rho_hist"] = np.array(calib.history_tau, dtype=np.float32)
        res["bias_hist"] = np.array(calib.history_bias, dtype=np.float32)
        res["brier_hist"] = np.array(calib.history_brier, dtype=np.float32)
    if snapshot_cov is not None:
        res["mid_snap"] = mid_snap
    return res
