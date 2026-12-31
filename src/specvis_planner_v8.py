import sys
import os
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
from numba import njit
from scipy.ndimage import uniform_filter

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
from car_flow_v2 import _is_near_visited, _would_reverse_recent
from car_flow_v5 import (
    _get_ray_dirs,
    _pairwise_dijkstra_coarse_jit,
    _extract_fp_sparse_list_jit,
    _select_standoff_viewpoint_fast,
    viewpoint_overlap_merge_sparse,
)
from car_flow_v7 import _count_free_jit, _build_cost_coarse_2x_jit


@njit(cache=True)
def _denoise_2pass_jit(belief, free_val, occ_val, unk_val, min_free_p1=5, min_free_p2=6):
    """
    Two-pass Numba morphological denoiser (<0.2 ms):
      - Pass 1: Fills isolated 1-cell UNKNOWN specks with >= min_free_p1 FREE 8-neighbors.
      - Pass 2: Fills burst-dropout 2-cell gaps & isolated false OCC noise inside open space
                (UNKNOWN with >= min_free_p2 FREE 8-neighbors after Pass 1).
    Returns (denoised_belief, n_specks, n_free_obs).
    """
    h, w = belief.shape
    tmp = belief.copy()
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
                if fn >= min_free_p1:
                    tmp[y, x] = free_val
                    n_specks += 1

    if n_specks < 4:
        return tmp, n_specks, n_free

    out = tmp.copy()
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            if tmp[y, x] == unk_val:
                fn = 0
                if tmp[y - 1, x - 1] == free_val: fn += 1
                if tmp[y - 1, x] == free_val: fn += 1
                if tmp[y - 1, x + 1] == free_val: fn += 1
                if tmp[y, x - 1] == free_val: fn += 1
                if tmp[y, x + 1] == free_val: fn += 1
                if tmp[y + 1, x - 1] == free_val: fn += 1
                if tmp[y + 1, x] == free_val: fn += 1
                if tmp[y + 1, x + 1] == free_val: fn += 1
                if fn >= min_free_p2:
                    out[y, x] = free_val
                    n_specks += 1
    return out, n_specks, n_free


@njit(cache=True)
def _eval_horizon_latency_obj_jit(order, d_start, pair_dist, w_norm, pocket_bonus, omega_eff, tour_w):
    """
    Progress-coupled horizon-latency objective:
        J(pi) = tour_w * L_|V|(pi) + omega_eff * sum_k w_{pi_k} * t_k(pi) - sum_k pocket_bonus(k)
    where tour_w = clamp(1.0 - alpha_early * s_rem, tour_w_min, 1.0).
    """
    m = order.shape[0]
    if m == 0:
        return 0.0
    t = d_start[order[0]]
    lat = w_norm[order[0]] * t
    p_sum = pocket_bonus[order[0]]
    for k in range(1, m):
        t += pair_dist[order[k - 1], order[k]]
        lat += w_norm[order[k]] * t
        if k == 0:
            p_sum += pocket_bonus[order[k]]
    return tour_w * t + omega_eff * lat - pocket_bonus[order[0]]


def solve_horizon_latency_tour(
    d_start: np.ndarray,
    pair_dist: np.ndarray,
    vois: np.ndarray,
    pocket_bonus: np.ndarray,
    omega_eff: float,
    tour_w: float = 1.0,
):
    """
    Exact Held-Karp DP for m <= 11; greedy latency init + 2-opt polish for m > 11.
    Returns (order_list, used_exact_dp).
    """
    m = len(d_start)
    if m <= 1:
        return list(range(m)), True
    vs = float(vois.sum())
    w_norm = (vois / vs).astype(np.float64) if vs > 1e-8 else np.full(m, 1.0 / m, dtype=np.float64)
    pb = pocket_bonus.astype(np.float64)

    if m <= 11:
        # Held-Karp DP over subsets (mask, last_node) tracking exact residual-weight arrival cost!
        # Let rem_w(mask) = 1.0 - sum_{j in mask} w_j (future weight incurring every subsequent edge).
        full = (1 << m) - 1
        dp = np.full((1 << m, m), 1e18, dtype=np.float64)
        parent = np.full((1 << m, m), -1, dtype=np.int32)
        rem_w = np.ones(1 << m, dtype=np.float64)
        for mask in range(1, 1 << m):
            lsb = mask & -mask
            idx = lsb.bit_length() - 1
            rem_w[mask] = rem_w[mask ^ lsb] - w_norm[idx]
        for i in range(m):
            # Step 0 edge incurs tour_w + omega_eff * 1.0 (since all nodes wait!)
            dp[1 << i, i] = (tour_w + omega_eff * 1.0) * d_start[i] - pb[i]
        for mask in range(1, 1 << m):
            rw = rem_w[mask]
            if rw < 0.0:
                rw = 0.0
            edge_mult = tour_w + omega_eff * rw
            row = dp[mask]
            for u in range(m):
                if not (mask & (1 << u)):
                    continue
                cur = row[u]
                if cur >= 1e17:
                    continue
                for v in range(m):
                    if mask & (1 << v):
                        continue
                    nmask = mask | (1 << v)
                    cand = cur + edge_mult * pair_dist[u, v]
                    if cand < dp[nmask, v]:
                        dp[nmask, v] = cand
                        parent[nmask, v] = u
        last = int(np.argmin(dp[full]))
        order = [0] * m
        mask = full
        for k in range(m - 1, -1, -1):
            order[k] = last
            prv = int(parent[mask, last])
            mask ^= (1 << last)
            last = prv
        return order, True

    # Greedy initialization minimizing weighted edge cost per node gain + 2-opt refinement
    rem = set(range(m))
    order = []
    cur = None
    rem_w_cur = 1.0
    while rem:
        best_v, best_c = None, 1e18
        for v in rem:
            step_d = d_start[v] if cur is None else pair_dist[cur, v]
            c = (tour_w + omega_eff * rem_w_cur) * step_d - (pb[v] if cur is None else 0.0)
            # Bias slightly toward higher VoI when early
            score = c / (0.4 + 0.6 * w_norm[v] * m)
            if score < best_c:
                best_c = score
                best_v = v
        order.append(best_v)
        rem.remove(best_v)
        rem_w_cur = max(0.0, rem_w_cur - w_norm[best_v])
        cur = best_v

    arr = np.array(order, dtype=np.int32)
    best_j = _eval_horizon_latency_obj_jit(arr, d_start, pair_dist, w_norm, pb, omega_eff, tour_w)
    improved = True
    it = 0
    while improved and it < 20:
        improved = False
        it += 1
        for i in range(m - 1):
            for j in range(i + 1, m):
                arr[i : j + 1] = arr[i : j + 1][::-1]
                cj = _eval_horizon_latency_obj_jit(arr, d_start, pair_dist, w_norm, pb, omega_eff, tour_w)
                if cj < best_j - 1e-6:
                    best_j = cj
                    improved = True
                else:
                    arr[i : j + 1] = arr[i : j + 1][::-1]
    return list(arr.tolist()), False


def _logit_scalar(p: float, eps: float = 1e-3):
    p = float(np.clip(p, eps, 1.0 - eps))
    return float(np.log(p / (1.0 - p)))


class ConformalLocalCalibrator:
    """
    Two-level zero-GT online visibility calibrator:
      1. Finite-sample conformal shift-gated global logit-affine calibration:
         Only activates tau < 1 or b != 0 when EWMA Brier exceeds the conformal
         threshold e_ref + c_conf / sqrt(max(1, n_rev_cum)), avoiding clean-map misfires.
      2. Decaying local spatial residual memory field (R_loc on 4x coarse grid):
         Records observed contradictions (predicted free vs real wall, or predicted wall
         vs real free) and applies smooth local logit correction around discrepancies.
    """
    def __init__(
        self, shape,
        ewma_alpha: float = 0.12,
        beta_e: float = 4.5,
        e_ref: float = 0.16,
        c_conf: float = 0.18,
        deadband_m: float = 0.04,
        tau_min: float = 0.15,
        slew_tau: float = 0.07,
        kappa_b: float = 1.6,
        b_max: float = 1.2,
        slew_b: float = 0.07,
        min_reveal: int = 25,
        r_lo: float = 0.62,
        r_hi: float = 0.86,
        # Local spatial residual memory
        use_local_res: bool = True,
        loc_stride: int = 4,
        loc_decay: float = 0.92,
        eta_loc: float = 0.85,
        loc_clip: float = 1.4,
        enabled: bool = True,
    ):
        self.h, self.w = shape
        self.ewma_alpha = float(ewma_alpha)
        self.beta_e = float(beta_e)
        self.e_ref = float(e_ref)
        self.c_conf = float(c_conf)
        self.deadband_m = float(deadband_m)
        self.tau_min = float(tau_min)
        self.slew_tau = float(slew_tau)
        self.kappa_b = float(kappa_b)
        self.b_max = float(b_max)
        self.slew_b = float(slew_b)
        self.min_reveal = int(min_reveal)
        self.r_lo = float(r_lo)
        self.r_hi = float(r_hi)
        self.use_local_res = bool(use_local_res)
        self.loc_stride = int(loc_stride)
        self.loc_decay = float(loc_decay)
        self.eta_loc = float(eta_loc)
        self.loc_clip = float(loc_clip)
        self.enabled = bool(enabled)

        self.ch = (self.h + self.loc_stride - 1) // self.loc_stride
        self.cw = (self.w + self.loc_stride - 1) // self.loc_stride
        self.r_loc = np.zeros((self.ch, self.cw), dtype=np.float32)

        self.prev_prob = None
        self.e_bar = float(min(e_ref, 0.12))
        self.m_bar = 0.0
        self.n_rev_cum = 0
        self.tau = 1.0
        self.bias = 0.0
        self.l0_last = 0.0

        self.history_tau = []
        self.history_bias = []
        self.history_brier = []
        self.history_brier_step = []
        self.history_e_bar = []
        self.history_m_bar = []
        self.history_n_rev = []
        self.history_r_free = []

    def _obs_l0(self, belief: np.ndarray):
        n_free = float(np.sum(belief == FREE))
        n_occ = float(np.sum(belief == OCCUPIED))
        r_free = n_free / max(1.0, n_free + n_occ)
        r_anc = float(np.clip(r_free, self.r_lo, self.r_hi))
        return _logit_scalar(r_anc, eps=1e-3), r_anc

    def calibrate(self, raw_prob: np.ndarray, belief: np.ndarray):
        self.prev_prob = raw_prob.copy()
        l0, r_anc = self._obs_l0(belief)
        self.l0_last = l0
        self.history_r_free.append(r_anc)
        if not self.enabled:
            self.history_tau.append(1.0)
            self.history_bias.append(0.0)
            return raw_prob.copy(), 1.0

        has_global = (abs(self.tau - 1.0) >= 1e-6) or (abs(self.bias) >= 1e-6)
        has_local = self.use_local_res and (float(np.abs(self.r_loc).max()) >= 0.02)
        if not has_global and not has_local:
            self.history_tau.append(float(self.tau))
            self.history_bias.append(float(self.bias))
            return raw_prob.copy(), float(self.tau)

        unk = (belief == UNKNOWN)
        p_clip = np.clip(raw_prob[unk], 1e-3, 1.0 - 1e-3)
        lg = np.log(p_clip / (1.0 - p_clip))
        if has_global:
            lg = l0 + self.tau * (lg - l0) + self.bias
        if has_local:
            ys, xs = np.nonzero(unk)
            cy = np.minimum(self.ch - 1, ys // self.loc_stride)
            cx = np.minimum(self.cw - 1, xs // self.loc_stride)
            lg = lg + np.clip(self.eta_loc * self.r_loc[cy, cx], -self.loc_clip, self.loc_clip)
        p_out = raw_prob.copy()
        p_out[unk] = (1.0 / (1.0 + np.exp(-np.clip(lg, -12.0, 12.0)))).astype(np.float32)
        p_out[belief == FREE] = 1.0
        p_out[belief == OCCUPIED] = 0.0
        self.history_tau.append(float(self.tau))
        self.history_bias.append(float(self.bias))
        return p_out, float(self.tau)

    def update(self, revealed_mask: np.ndarray, belief_next: np.ndarray):
        m = revealed_mask & ((belief_next == FREE) | (belief_next == OCCUPIED))
        n_rev = int(m.sum())
        self.history_n_rev.append(n_rev)
        if self.prev_prob is not None and n_rev >= 1:
            y_all = (belief_next[m] == FREE).astype(np.float32)
            p_all = np.clip(self.prev_prob[m], 0.0, 1.0)
            brier_raw = float(np.mean((p_all - y_all) ** 2))
        else:
            brier_raw = np.nan
        self.history_brier_step.append(brier_raw)

        if not self.enabled or self.prev_prob is None:
            self.history_e_bar.append(self.e_bar)
            self.history_m_bar.append(self.m_bar)
            return self.tau, self.bias

        # 1. Update local spatial residual field on revealed contradictions
        if self.use_local_res:
            self.r_loc *= self.loc_decay
            if n_rev >= 8:
                ys, xs = np.nonzero(m)
                y_v = (belief_next[ys, xs] == FREE).astype(np.float32)
                p_v = np.clip(self.prev_prob[ys, xs], 0.0, 1.0)
                err = y_v - p_v  # positive if predicted wall but actually free; negative if hallucinated free
                # Focus on strong surprises (|err| > 0.25) so clean accurate areas stay untouched
                sig = np.abs(err) > 0.25
                if sig.any():
                    cy = np.minimum(self.ch - 1, ys[sig] // self.loc_stride)
                    cx = np.minimum(self.cw - 1, xs[sig] // self.loc_stride)
                    np.add.at(self.r_loc, (cy, cx), err[sig] * 0.25)
                    self.r_loc = np.clip(uniform_filter(self.r_loc, size=3, mode="nearest"), -self.loc_clip, self.loc_clip).astype(np.float32)

        # 2. Update finite-sample conformal shift-gated global calibration
        if n_rev >= self.min_reveal:
            self.n_rev_cum += n_rev
            y = (belief_next[m] == FREE).astype(np.float32)
            p = np.clip(self.prev_prob[m], 0.0, 1.0)
            brier = float(np.mean((p - y) ** 2))
            signed_err = float(np.mean(y - p))

            a = self.ewma_alpha
            self.e_bar = (1.0 - a) * self.e_bar + a * brier
            self.m_bar = (1.0 - a) * self.m_bar + a * signed_err
            self.history_brier.append(brier)

            # Finite-sample conformal threshold (wider early when evidence is small)
            eps_conf = self.e_ref + self.c_conf / np.sqrt(max(1.0, float(self.n_rev_cum)))
            e_exc = max(0.0, self.e_bar - eps_conf)
            tau_tgt = float(np.clip(np.exp(-self.beta_e * e_exc), self.tau_min, 1.0))
            d_tau = float(np.clip(tau_tgt - self.tau, -self.slew_tau, self.slew_tau))
            self.tau = float(np.clip(self.tau + d_tau, self.tau_min, 1.0))

            # Only shift global bias when error exceeds conformal threshold OR bias is persistently large
            db_m = self.deadband_m + (0.04 if self.e_bar <= eps_conf else 0.0)
            abs_m = abs(self.m_bar)
            m_eff = np.sign(self.m_bar) * max(0.0, abs_m - db_m) if abs_m > db_m else 0.0
            b_tgt = float(np.clip(self.kappa_b * m_eff, -self.b_max, self.b_max))
            d_b = float(np.clip(b_tgt - self.bias, -self.slew_b, self.slew_b))
            self.bias = float(np.clip(self.bias + d_b, -self.b_max, self.b_max))

        self.history_e_bar.append(float(self.e_bar))
        self.history_m_bar.append(float(self.m_bar))
        return self.tau, self.bias


def run_specvis_exp_v8(
    env: UnifiedExploreEnv,
    predictor,
    cfg: dict,
    seed: int = 0,
    record_curve: bool = False,
    record_trace: bool = False,
    snapshot_cov: float = None,
):
    """
    SpecVis-Exp v8: Spectral-Spatial Visibility Field + Conformal Local-Residual
    Calibration & 2-Pass Denoising + Standoff-Cover Viewpoint Compression +
    Progress-Coupled Visibility-Horizon Latency Routing.
    """
    use_prior = bool(cfg.get("use_prior", True))
    use_calib = bool(cfg.get("use_calib", True))
    use_local_res = bool(cfg.get("use_local_res", True))
    use_speckle_filter = bool(cfg.get("use_speckle_filter", True))
    use_standoff = bool(cfg.get("use_standoff", True))
    use_setcover = bool(cfg.get("use_setcover", True))
    use_latency = bool(cfg.get("use_latency", True))
    use_hyst = bool(cfg.get("use_hyst", True))
    use_antiorbit = bool(cfg.get("use_antiorbit", True))

    lam_auc = float(cfg.get("lam_auc", 22.0))
    gamma_nf = float(cfg.get("gamma_nf", 0.22))
    alpha_early = float(cfg.get("alpha_early", 0.55))
    tour_w_min = float(cfg.get("tour_w_min", 0.20))
    beta_var = float(cfg.get("beta_var", 6.0))
    beta_loc = float(cfg.get("beta_loc", 0.35))
    loc_rad = int(cfg.get("loc_rad", 10))
    kth_damp = float(cfg.get("kth_damp", 8000.0))
    voi_pow = float(cfg.get("voi_pow", 1.0))
    eta_capture = float(cfg.get("eta_capture", 0.65))
    max_standoff_cells = int(float(cfg.get("max_standoff_frac", 0.85)) * env.sensor_range)
    theta_marg = float(cfg.get("theta_marg", 0.58))
    hyst_ratio = float(cfg.get("hyst_ratio", 0.14))
    stag_min_cells = int(cfg.get("stag_min_cells", 30))
    voi_rays = int(cfg.get("voi_rays", 48))
    orbit_window = int(cfg.get("orbit_window", 12))
    orbit_stag_thr = int(cfg.get("orbit_stag_thr", 4))

    speck_min_nb = int(cfg.get("speck_min_nb", 5))
    speck_thr = int(cfg.get("speck_thr", 10))
    speck_dens_thr = float(cfg.get("speck_dens_thr", 0.0014))
    speck_min_free = int(cfg.get("speck_min_free", 300))

    speckle_on = bool(use_calib and use_speckle_filter)

    calib = ConformalLocalCalibrator(
        env.gt.shape,
        ewma_alpha=cfg.get("ewma_alpha", 0.12),
        beta_e=cfg.get("beta_e", 4.5),
        e_ref=cfg.get("e_ref", 0.16),
        c_conf=cfg.get("c_conf", 0.18),
        deadband_m=cfg.get("deadband_m", 0.04),
        tau_min=cfg.get("tau_min", 0.15),
        slew_tau=cfg.get("slew_tau", 0.07),
        kappa_b=cfg.get("kappa_b", 1.6),
        b_max=cfg.get("b_max", 1.2),
        slew_b=cfg.get("slew_b", 0.07),
        min_reveal=cfg.get("min_reveal", 25),
        r_lo=cfg.get("r_lo", 0.62),
        r_hi=cfg.get("r_hi", 0.86),
        use_local_res=(use_calib and use_prior and use_local_res),
        loc_stride=int(cfg.get("loc_stride", 4)),
        loc_decay=float(cfg.get("loc_decay", 0.92)),
        eta_loc=float(cfg.get("eta_loc", 0.85)),
        loc_clip=float(cfg.get("loc_clip", 1.4)),
        enabled=(use_calib and use_prior),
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

        noisy_mode = False
        bel_plan = env.belief
        if speckle_on:
            bel_den, n_specks, n_free_obs = _denoise_2pass_jit(
                env.belief, FREE, OCCUPIED, UNKNOWN, speck_min_nb, speck_min_nb + 1
            )
            if (
                n_specks >= speck_thr
                and n_free_obs >= speck_min_free
                and float(n_specks) >= speck_dens_thr * float(n_free_obs)
            ):
                bel_plan = bel_den
                noisy_mode = True
        else:
            n_free_obs = _count_free_jit(env.belief, FREE)

        min_csz = 4 if noisy_mode else 2
        max_cl = 18 if noisy_mode else 24
        clusters = extract_frontier_clusters(
            bel_plan, dist_map, min_cluster_size=min_csz, max_clusters=max_cl
        )
        if not clusters and bel_plan is not env.belief:
            clusters = extract_frontier_clusters(
                env.belief, dist_map, min_cluster_size=2, max_clusters=24
            )
            bel_plan = env.belief
            noisy_mode = False
        if not clusters:
            done, reason = True, "no_frontier"
            break

        tp0 = time.perf_counter()
        if use_prior and predictor is not None:
            p_raw, _, _ = predictor.predict_arbitrary_map(
                env.belief, (env.cx, env.cy), n_samples=1, n_steps=1,
                seed=seed + step_idx * 31, marginal_only=True,
            )
        else:
            p_raw = np.where(env.belief == FREE, 1.0, 0.0).astype(np.float32)
        tp1 = time.perf_counter()

        p_cal, tau_t = calib.calibrate(p_raw, env.belief)
        p_ray = p_cal

        if snapshot_cov is not None and mid_snap is None and env.explored_rate >= snapshot_cov:
            mid_snap = {
                "step": int(step_idx),
                "belief": env.belief.copy(),
                "p_raw": p_raw.copy(),
                "p_cal": p_cal.copy(),
                "tau": float(tau_t),
                "bias": float(calib.bias),
                "r_free": float(calib.history_r_free[-1]),
                "cov": float(env.explored_rate),
            }

        unk_mask = (bel_plan == UNKNOWN).astype(np.uint8)
        occ_mask = (env.belief == OCCUPIED).astype(np.uint8)
        var_map = (p_ray * (1.0 - p_ray)).astype(np.float32) if (use_prior and beta_loc > 0.0) else None
        m = len(clusters)
        vois = np.zeros(m, dtype=np.float64)
        for i, c in enumerate(clusters):
            fx, fy = c["xy"]
            if use_prior:
                e_unk, e_var = compute_prob_raycast_gain_jit(
                    fx, fy, p_ray, unk_mask, env.sensor_range, n_rays=voi_rays
                )
                l_unc = 0.0
                if beta_loc > 0.0 and var_map is not None:
                    y0, y1 = max(0, fy - loc_rad), min(env.h, fy + loc_rad + 1)
                    x0, x1 = max(0, fx - loc_rad), min(env.w, fx + loc_rad + 1)
                    um = unk_mask[y0:y1, x0:x1] == 1
                    if um.any():
                        l_unc = float(var_map[y0:y1, x0:x1][um].sum())
                vois[i] = max(0.5, float(e_unk) + beta_var * float(e_var) + beta_loc * l_unc)
            else:
                e_unk = compute_raycast_gain_jit(
                    fx, fy, occ_mask, unk_mask, env.sensor_range,
                    n_rays=voi_rays, max_collision=1, stop_on_unknown=True,
                )
                vois[i] = max(0.5, float(e_unk))

        vp_xy = [c["xy"] for c in clusters]
        vp_dist = np.array([float(c["dist_cells"]) for c in clusters], dtype=np.float64)
        if use_standoff and m >= 1:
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

        if use_setcover and m > 2:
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

        if (not use_latency) or m == 1:
            if not use_latency:
                scores = (vois ** voi_pow) / np.maximum(4.0, vp_dist * CELL_SIZE)
                order = list(np.argsort(-scores))
            else:
                order = [0]
            goal = vp_xy[order[0]]
        elif m == 2:
            d01 = float(np.hypot(vp_xy[0][0] - vp_xy[1][0], vp_xy[0][1] - vp_xy[1][1])) * 1.15
            tot_voi = float(vois.sum())
            s_rem = tot_voi / max(1.0, gamma_nf * float(n_free_obs) + tot_voi)
            omega_eff = lam_auc * s_rem
            if kth_damp > 0.0:
                omega_eff /= (1.0 + (float(n_free_obs) / kth_damp) ** 2)
            tour_w = float(np.clip(1.0 - alpha_early * s_rem, tour_w_min, 1.0))
            vp0 = vois[0] ** voi_pow
            vp1 = vois[1] ** voi_pow
            vs = max(1e-6, vp0 + vp1)
            w0, w1 = float(vp0 / vs), float(vp1 / vs)
            j01 = tour_w * (vp_dist[0] + d01) + omega_eff * (w0 * vp_dist[0] + w1 * (vp_dist[0] + d01))
            j10 = tour_w * (vp_dist[1] + d01) + omega_eff * (w1 * vp_dist[1] + w0 * (vp_dist[1] + d01))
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

            _build_cost_coarse_2x_jit(bel_plan, OCCUPIED, ch, cw, c_coarse)
            vx_c = np.array([min(cw - 1, vx // coarse_stride) for vx, _ in vp_xy], dtype=np.int32)
            vy_c = np.array([min(ch - 1, vy // coarse_stride) for _, vy in vp_xy], dtype=np.int32)
            pair_dist = np.full((m, m), -1.0, dtype=np.float64)
            for i in range(m):
                pair_dist[i, i] = 0.0
            stamp_buf.fill(0)
            _pairwise_dijkstra_coarse_jit(
                c_coarse, vx_c, vy_c, ch, cw, dist_buf, stamp_buf,
                heap_d, heap_y, heap_x, pair_dist, vp_dist,
            )
            tot_voi = float(vois.sum())
            s_rem = tot_voi / max(1.0, gamma_nf * float(n_free_obs) + tot_voi)
            omega_eff = lam_auc * s_rem
            if kth_damp > 0.0:
                omega_eff /= (1.0 + (float(n_free_obs) / kth_damp) ** 2)
            tour_w = float(np.clip(1.0 - alpha_early * s_rem, tour_w_min, 1.0))

            vois_w = (vois ** voi_pow).astype(np.float64)
            pocket_bonus = zero_pocket[:m]
            order, used_dp = solve_horizon_latency_tour(
                vp_dist, pair_dist, vois_w, pocket_bonus, omega_eff, tour_w=tour_w
            )
            if used_dp:
                dp_exact_steps += 1
            else:
                two_opt_steps += 1
            goal = vp_xy[order[0]]

            if use_hyst and replan_hyst_goal is not None and m >= 2:
                dists_prev = [np.hypot(vx - replan_hyst_goal[0], vy - replan_hyst_goal[1]) for vx, vy in vp_xy]
                pi = int(np.argmin(dists_prev))
                if dists_prev[pi] <= 8.0 and pi != order[0]:
                    w_norm = vois_w / max(1e-6, float(vois_w.sum()))
                    j_best = _eval_horizon_latency_obj_jit(
                        np.array(order, dtype=np.int32), vp_dist, pair_dist, w_norm, pocket_bonus, omega_eff, tour_w
                    )
                    keep_ord = [pi] + [x for x in order if x != pi]
                    j_keep = _eval_horizon_latency_obj_jit(
                        np.array(keep_ord, dtype=np.int32), vp_dist, pair_dist, w_norm, pocket_bonus, omega_eff, tour_w
                    )
                    delta_h = max(8.0, hyst_ratio * max(12.0, vp_dist[order[0]]))
                    if j_keep <= j_best + delta_h:
                        order = keep_ord
                        goal = vp_xy[pi]

        if use_antiorbit and len(order) >= 1:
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
