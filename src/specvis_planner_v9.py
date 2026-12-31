"""
SpecVis-RL v9 Core Planning & Calibration Primitives:
  1) Numba-JIT solve_horizon_latency_tour_jit (exact Held-Karp DP for m<=11, greedy+2-opt for m>11).
  2) ConformalLocalCalibratorV9:
     - Strict conformal exchangeability deadband (eta_loc_eff = 0.0 when e_bar <= eps_conf, tau >= 0.98, clean).
     - Zero-GT Conformal CUSUM shift detector for rapid catastrophic prior-corruption recovery.
     - Safe update_from_raw() that NEVER feeds synthetic all-zero arrays into Brier/tau tracking.
  3) Fast Numba 2-pass morphological denoiser imported cleanly.
"""
import numpy as np
from numba import njit
from scipy.ndimage import uniform_filter

from unified_sim import FREE, OCCUPIED, UNKNOWN
from specvis_planner_v8 import _denoise_2pass_jit, _logit_scalar


@njit(cache=True)
def _fused_prob_raycast_jit(cx, cy, prob_map, unk_mask, sensor_range, n_rays=36, ray_pow=0.22, occ_thr=0.40):
    """
    Fused single-pass dual probabilistic raycast (exact match to calling
    compute_prob_raycast_gain_jit and _corr_prob_raycast_jit separately, ~2x faster).
    Returns (exp_unk_std, exp_var_std, exp_unk_corr, exp_var_corr).
    """
    h, w = prob_map.shape
    eu_s = 0.0
    ev_s = 0.0
    eu_c = 0.0
    ev_c = 0.0
    two_pi = 6.283185307179586
    for i in range(n_rays):
        ang = two_pi * i / n_rays
        dx = np.cos(ang)
        dy = np.sin(ang)
        x = float(cx)
        y = float(cy)
        tr_s = 1.0
        tr_c = 1.0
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
                pv = p * (1.0 - p) * w_r
                if tr_s >= 0.03:
                    eu_s += tr_s * w_r
                    ev_s += tr_s * pv
                if tr_c >= 0.04:
                    eu_c += tr_c * w_r
                    ev_c += tr_c * pv
            if tr_s >= 0.03:
                tr_s *= p
            if tr_c >= 0.04:
                if p < occ_thr:
                    tr_c *= p
                else:
                    tr_c *= (p ** ray_pow)
            if tr_s < 0.03 and tr_c < 0.04:
                break
    return eu_s, ev_s, eu_c, ev_c


@njit(cache=True)
def _trace_wps_jit(dist_map, sx, sy, gx, gy, step_cells, max_wps, out_wx, out_wy, path_x, path_y):
    """
    Numba-JIT geodesic descent + uniform waypoint subsampling (zero Python list alloc).
    Returns number of waypoints written to out_wx[:nw], out_wy[:nw].
    """
    h, w = dist_map.shape
    if dist_map[gy, gx] >= 1e8:
        out_wx[0] = gx
        out_wy[0] = gy
        return 1
    max_len = path_x.shape[0]
    cx = gx
    cy = gy
    n = 1
    path_x[0] = gx
    path_y[0] = gy
    while n < max_len:
        if cx == sx and cy == sy:
            break
        bd = dist_map[cy, cx]
        bx = cx
        by = cy
        for dy in (-1, 0, 1):
            ny = cy + dy
            if ny < 0 or ny >= h:
                continue
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx = cx + dx
                if nx < 0 or nx >= w:
                    continue
                nd = dist_map[ny, nx]
                if nd < bd - 1e-6:
                    bd = nd
                    bx = nx
                    by = ny
        if bx == cx and by == cy:
            break
        cx = bx
        cy = by
        path_x[n] = cx
        path_y[n] = cy
        n += 1
    if n < 2:
        out_wx[0] = gx
        out_wy[0] = gy
        return 1
    # path_x[0..n-1] is reversed (goal -> start); subsample forward indices
    n_stride = (n + step_cells - 1) // step_cells
    if (n - 1) % step_cells != 0:
        n_stride += 1
    if n_stride <= max_wps:
        nw = 0
        fwd = 0
        while fwd < n and nw < max_wps:
            ri = n - 1 - fwd
            out_wx[nw] = path_x[ri]
            out_wy[nw] = path_y[ri]
            nw += 1
            fwd += step_cells
        if nw < max_wps and (out_wx[nw - 1] != gx or out_wy[nw - 1] != gy):
            out_wx[nw] = gx
            out_wy[nw] = gy
            nw += 1
        return nw
    # Evenly sample max_wps waypoints from start to goal
    for j in range(max_wps):
        fwd = (j * (n - 1)) // (max_wps - 1)
        ri = n - 1 - fwd
        out_wx[j] = path_x[ri]
        out_wy[j] = path_y[ri]
    return max_wps


@njit(cache=True)
def _eval_horizon_latency_obj_jit(order, d_start, pair_dist, w_norm, pocket_bonus, omega_eff, tour_w):
    m = order.shape[0]
    if m == 0:
        return 0.0
    t = d_start[order[0]]
    lat = w_norm[order[0]] * t
    for k in range(1, m):
        t += pair_dist[order[k - 1], order[k]]
        lat += w_norm[order[k]] * t
    return tour_w * t + omega_eff * lat - pocket_bonus[order[0]]


@njit(cache=True)
def _solve_held_karp_jit(d_start, pair_dist, w_norm, pb, omega_eff, tour_w):
    m = d_start.shape[0]
    full = (1 << m) - 1
    n_masks = 1 << m
    dp = np.full((n_masks, m), 1e18, dtype=np.float64)
    parent = np.full((n_masks, m), -1, dtype=np.int32)
    rem_w = np.ones(n_masks, dtype=np.float64)
    for mask in range(1, n_masks):
        lsb = mask & -mask
        # find index of lowest set bit
        idx = 0
        tmp = lsb
        while tmp > 1:
            tmp >>= 1
            idx += 1
        rw = rem_w[mask ^ lsb] - w_norm[idx]
        rem_w[mask] = rw if rw > 0.0 else 0.0

    edge0 = tour_w + omega_eff
    for i in range(m):
        dp[1 << i, i] = edge0 * d_start[i] - pb[i]

    for mask in range(1, n_masks):
        edge_mult = tour_w + omega_eff * rem_w[mask]
        for u in range(m):
            if not (mask & (1 << u)):
                continue
            cur = dp[mask, u]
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

    last = 0
    best_v = dp[full, 0]
    for i in range(1, m):
        if dp[full, i] < best_v:
            best_v = dp[full, i]
            last = i

    order = np.empty(m, dtype=np.int32)
    mask = full
    for k in range(m - 1, -1, -1):
        order[k] = last
        prv = parent[mask, last]
        mask ^= (1 << last)
        last = prv
    return order


@njit(cache=True)
def _solve_greedy_2opt_jit(d_start, pair_dist, w_norm, pb, omega_eff, tour_w):
    m = d_start.shape[0]
    used = np.zeros(m, dtype=np.uint8)
    order = np.empty(m, dtype=np.int32)
    cur = -1
    rem_w_cur = 1.0
    for step in range(m):
        best_v = 0
        best_c = 1e18
        for v in range(m):
            if used[v] != 0:
                continue
            step_d = d_start[v] if cur < 0 else pair_dist[cur, v]
            c = (tour_w + omega_eff * rem_w_cur) * step_d - (pb[v] if cur < 0 else 0.0)
            score = c / (0.4 + 0.6 * w_norm[v] * m)
            if score < best_c:
                best_c = score
                best_v = v
        order[step] = best_v
        used[best_v] = 1
        rem_w_cur -= w_norm[best_v]
        if rem_w_cur < 0.0:
            rem_w_cur = 0.0
        cur = best_v

    best_j = _eval_horizon_latency_obj_jit(order, d_start, pair_dist, w_norm, pb, omega_eff, tour_w)
    for _ in range(20):
        improved = False
        for i in range(m - 1):
            for j in range(i + 1, m):
                # reverse in place
                a, b = i, j
                while a < b:
                    t_idx = order[a]
                    order[a] = order[b]
                    order[b] = t_idx
                    a += 1
                    b -= 1
                cj = _eval_horizon_latency_obj_jit(order, d_start, pair_dist, w_norm, pb, omega_eff, tour_w)
                if cj < best_j - 1e-6:
                    best_j = cj
                    improved = True
                else:
                    a, b = i, j
                    while a < b:
                        t_idx = order[a]
                        order[a] = order[b]
                        order[b] = t_idx
                        a += 1
                        b -= 1
        if not improved:
            break
    return order


def solve_horizon_latency_tour_jit(
    d_start: np.ndarray,
    pair_dist: np.ndarray,
    vois: np.ndarray,
    pocket_bonus: np.ndarray,
    omega_eff: float,
    tour_w: float = 1.0,
):
    m = len(d_start)
    if m <= 1:
        return list(range(m)), True
    vs = float(vois.sum())
    w_norm = (vois / vs).astype(np.float64) if vs > 1e-8 else np.full(m, 1.0 / m, dtype=np.float64)
    ds = np.ascontiguousarray(d_start, dtype=np.float64)
    pd = np.ascontiguousarray(pair_dist, dtype=np.float64)
    pb = np.ascontiguousarray(pocket_bonus, dtype=np.float64)
    if m <= 11:
        arr = _solve_held_karp_jit(ds, pd, w_norm, pb, float(omega_eff), float(tour_w))
        return arr.tolist(), True
    arr = _solve_greedy_2opt_jit(ds, pd, w_norm, pb, float(omega_eff), float(tour_w))
    return arr.tolist(), False


class ConformalLocalCalibratorV9:
    """
    Two-level zero-GT online visibility calibrator with strict conformal deadband
    and fast Conformal CUSUM shift detection:
      1. Exchangeability deadband: when EWMA Brier e_bar <= eps_conf, tau >= 0.98, and
         not noisy_mode, local residual gain eta_loc_eff = 0.0 and global bias/tau stay at
         (0, 1) — zero interference on clean maps or mild pose jitter!
      2. Conformal CUSUM detector: S_t = max(0, S_{t-1} + (brier_step - cusum_ref)).
         When S_t > cusum_thr, triggers rapid trust decay (slew_tau_fast = 0.30) to catch
         catastrophic prior inversions within 2-3 steps instead of 10-12 steps.
      3. Clean separation between prior-evaluated steps and bypassed noise/fallback steps
         so synthetic all-zero arrays never poison e_bar or tau (eliminating self-lock).
    """
    def __init__(
        self, shape,
        ewma_alpha: float = 0.14,
        beta_e: float = 5.0,
        e_ref: float = 0.18,
        c_conf: float = 0.18,
        deadband_m: float = 0.07,
        tau_min: float = 0.15,
        slew_tau: float = 0.08,
        slew_tau_fast: float = 0.30,
        kappa_b: float = 1.6,
        b_max: float = 1.2,
        slew_b: float = 0.08,
        min_reveal: int = 25,
        r_lo: float = 0.62,
        r_hi: float = 0.86,
        cusum_ref: float = 0.25,
        cusum_thr: float = 0.30,
        cusum_hard_thr: float = 0.55,
        use_local_res: bool = True,
        loc_stride: int = 4,
        loc_decay: float = 0.92,
        eta_loc_clean: float = 0.0,
        eta_loc_shift: float = 0.85,
        loc_clip: float = 1.3,
        err_sig_thr: float = 0.35,
        enabled: bool = True,
        strict_deadband_bias: bool = False,
        fallback_decay_cusum: float = 0.0,
    ):
        self.h, self.w = shape
        self.ewma_alpha = float(ewma_alpha)
        self.beta_e = float(beta_e)
        self.e_ref = float(e_ref)
        self.c_conf = float(c_conf)
        self.deadband_m = float(deadband_m)
        self.tau_min = float(tau_min)
        self.slew_tau = float(slew_tau)
        self.slew_tau_fast = float(slew_tau_fast)
        self.kappa_b = float(kappa_b)
        self.b_max = float(b_max)
        self.slew_b = float(slew_b)
        self.min_reveal = int(min_reveal)
        self.r_lo = float(r_lo)
        self.r_hi = float(r_hi)
        self.cusum_ref = float(cusum_ref)
        self.cusum_thr = float(cusum_thr)
        self.cusum_hard_thr = float(cusum_hard_thr)
        self.use_local_res = bool(use_local_res)
        self.loc_stride = int(loc_stride)
        self.loc_decay = float(loc_decay)
        self.eta_loc_clean = float(eta_loc_clean)
        self.eta_loc_shift = float(eta_loc_shift)
        self.eta_loc = float(eta_loc_clean)
        self.loc_clip = float(loc_clip)
        self.err_sig_thr = float(err_sig_thr)
        self.enabled = bool(enabled)
        self.strict_deadband_bias = bool(strict_deadband_bias)
        self.fallback_decay_cusum = float(fallback_decay_cusum)

        self.ch = (self.h + self.loc_stride - 1) // self.loc_stride
        self.cw = (self.w + self.loc_stride - 1) // self.loc_stride
        self.r_loc = np.zeros((self.ch, self.cw), dtype=np.float32)

        self.prev_prob = None
        self.prev_was_real_prior = False
        self.e_bar = float(min(e_ref, 0.11))
        self.m_bar = 0.0
        self.cusum = 0.0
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
        self.history_cusum = []

    def _obs_l0(self, belief: np.ndarray):
        n_free = float(np.sum(belief == FREE))
        n_occ = float(np.sum(belief == OCCUPIED))
        r_free = n_free / max(1.0, n_free + n_occ)
        r_anc = float(np.clip(r_free, self.r_lo, self.r_hi))
        return _logit_scalar(r_anc, eps=1e-3), r_anc

    def _eps_conf(self):
        return self.e_ref + self.c_conf / np.sqrt(max(1.0, float(self.n_rev_cum)))

    def is_hard_shifted(self) -> bool:
        return self.enabled and (self.cusum >= self.cusum_hard_thr)

    def calibrate(self, raw_prob: np.ndarray, belief: np.ndarray, is_real_prior: bool = True, noisy_mode: bool = False):
        if is_real_prior:
            self.prev_prob = raw_prob.copy()
            self.prev_was_real_prior = True
        else:
            # Do NOT overwrite prev_prob with geometric mask zeros!
            self.prev_was_real_prior = False

        l0, r_anc = self._obs_l0(belief)
        self.l0_last = l0
        self.history_r_free.append(r_anc)
        if not self.enabled or not is_real_prior:
            self.history_tau.append(float(self.tau))
            self.history_bias.append(float(self.bias))
            return raw_prob.copy(), float(self.tau)

        eps_conf = self._eps_conf()
        in_deadband = (self.e_bar <= eps_conf) and (self.tau >= 0.98) and (self.cusum < self.cusum_thr) and (not noisy_mode)
        if in_deadband:
            self.eta_loc = self.eta_loc_clean
        else:
            excess = float(np.clip((self.e_bar - eps_conf) / 0.12, 0.0, 1.0))
            cu_fac = float(np.clip(self.cusum / max(0.05, self.cusum_thr), 0.0, 1.0))
            shift_s = max(excess, 1.0 - self.tau, cu_fac if self.cusum >= self.cusum_thr else 0.0)
            self.eta_loc = self.eta_loc_clean + (self.eta_loc_shift - self.eta_loc_clean) * shift_s

        has_global = (abs(self.tau - 1.0) >= 1e-6) or (abs(self.bias) >= 1e-6)
        has_local = self.use_local_res and (self.eta_loc > 1e-4) and (float(np.abs(self.r_loc).max()) >= 0.02)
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

        if (not self.enabled) or (self.prev_prob is None) or (not self.prev_was_real_prior):
            if self.enabled and (not self.prev_was_real_prior) and self.fallback_decay_cusum > 0.0:
                self.cusum = max(0.0, float(self.cusum) - self.fallback_decay_cusum)
                if self.cusum < self.cusum_hard_thr and self.tau < 0.35:
                    self.tau = min(0.50, float(self.tau) + 0.05)
            self.history_brier_step.append(np.nan)
            self.history_e_bar.append(float(self.e_bar))
            self.history_m_bar.append(float(self.m_bar))
            self.history_cusum.append(float(self.cusum))
            return self.tau, self.bias

        if n_rev >= 1:
            y_all = (belief_next[m] == FREE).astype(np.float32)
            p_all = np.clip(self.prev_prob[m], 0.0, 1.0)
            brier_raw = float(np.mean((p_all - y_all) ** 2))
        else:
            brier_raw = np.nan
        self.history_brier_step.append(brier_raw)

        # 1. Local spatial residual memory (updated from real prior predictions only)
        if self.use_local_res:
            self.r_loc *= self.loc_decay
            if n_rev >= 8:
                ys, xs = np.nonzero(m)
                y_v = (belief_next[ys, xs] == FREE).astype(np.float32)
                p_v = np.clip(self.prev_prob[ys, xs], 0.0, 1.0)
                err = y_v - p_v
                sig = np.abs(err) > self.err_sig_thr
                if sig.any():
                    cy = np.minimum(self.ch - 1, ys[sig] // self.loc_stride)
                    cx = np.minimum(self.cw - 1, xs[sig] // self.loc_stride)
                    np.add.at(self.r_loc, (cy, cx), err[sig] * 0.25)
                    self.r_loc = np.clip(uniform_filter(self.r_loc, size=3, mode="nearest"), -self.loc_clip, self.loc_clip).astype(np.float32)

        # 2. Finite-sample conformal + CUSUM shift-gated global calibration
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

            # Conformal CUSUM: accumulates excess Brier above normal upper quantile
            self.cusum = float(np.clip(self.cusum + (brier - self.cusum_ref), 0.0, 1.5))

            eps_conf = self._eps_conf()
            e_exc = max(0.0, self.e_bar - eps_conf)
            if self.cusum >= self.cusum_thr:
                # Rapid trust decay under sustained catastrophic prior corruption
                tau_tgt = self.tau_min
                step_cap = self.slew_tau_fast
            else:
                tau_tgt = float(np.clip(np.exp(-self.beta_e * e_exc), self.tau_min, 1.0))
                step_cap = self.slew_tau
            d_tau = float(np.clip(tau_tgt - self.tau, -step_cap, self.slew_tau))
            self.tau = float(np.clip(self.tau + d_tau, self.tau_min, 1.0))

            if self.strict_deadband_bias and (self.e_bar <= eps_conf) and (self.cusum < self.cusum_thr):
                b_tgt = 0.0
            else:
                db_m = self.deadband_m + (0.04 if self.e_bar <= eps_conf else 0.0)
                abs_m = abs(self.m_bar)
                m_eff = np.sign(self.m_bar) * max(0.0, abs_m - db_m) if abs_m > db_m else 0.0
                b_tgt = float(np.clip(self.kappa_b * m_eff, -self.b_max, self.b_max))
            d_b = float(np.clip(b_tgt - self.bias, -self.slew_b, self.slew_b))
            self.bias = float(np.clip(self.bias + d_b, -self.b_max, self.b_max))

        self.history_e_bar.append(float(self.e_bar))
        self.history_m_bar.append(float(self.m_bar))
        self.history_cusum.append(float(self.cusum))
        return self.tau, self.bias
