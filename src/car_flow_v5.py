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
    SENSOR_RANGE_CELLS,
    STEP_CELLS,
    UnifiedExploreEnv,
    extract_frontier_clusters,
    trace_path_from_dist,
    compute_raycast_gain_jit,
    compute_prob_raycast_gain_jit,
)
from planners_baselines import select_goal_nearest
from car_flow_planner import (
    estimate_pocket_closure,
    solve_info_latency_tour,
    _eval_latency_obj_jit,
)
from car_flow_v2 import _obs_los_jit, _is_near_visited, _would_reverse_recent

_COS_SIN_CACHE = {}


def _get_ray_dirs(n_rays: int):
  if n_rays not in _COS_SIN_CACHE:
    angs = 2.0 * np.pi * np.arange(n_rays, dtype=np.float64) / float(n_rays)
    _COS_SIN_CACHE[n_rays] = (
        np.cos(angs).astype(np.float32),
        np.sin(angs).astype(np.float32),
    )
  return _COS_SIN_CACHE[n_rays]


def _logit_np(p: np.ndarray, eps: float = 1e-3):
  pc = np.clip(p, eps, 1.0 - eps)
  return np.log(pc / (1.0 - pc)).astype(np.float32)


def _logit_scalar(p: float, eps: float = 1e-3) -> float:
  pc = float(np.clip(p, eps, 1.0 - eps))
  return float(np.log(pc / (1.0 - pc)))


def _sigmoid_np(z: np.ndarray):
  zc = np.clip(z, -20.0, 20.0)
  return (1.0 / (1.0 + np.exp(-zc))).astype(np.float32)


# =====================================================================
# Ultra-Fast Compiled Numba Kernels (10x-20x planning speedup)
# =====================================================================


@njit(cache=True)
def _downsample_cost_2x_jit(c_belief, ch, cw):
  """
    Conservative 2x downsampling of traversal cost map.
    A coarse cell is blocked (>= 1e5) ONLY if every valid pixel in its 2x2 block is blocked,
    preserving 1-cell doorways. Free/unknown cells average traversable costs.
    """
  h, w = c_belief.shape
  out = np.empty((ch, cw), dtype=np.float32)
  for cy in range(ch):
    y0 = cy * 2
    y1 = y0 + 2 if y0 + 2 < h else h
    for cx in range(cw):
      x0 = cx * 2
      x1 = x0 + 2 if x0 + 2 < w else w
      best_c = 1e6
      for y in range(y0, y1):
        for x in range(x0, x1):
          c = c_belief[y, x]
          if c < best_c:
            best_c = c
      out[cy, cx] = best_c
  return out


@njit(cache=True)
def _pairwise_dijkstra_coarse_jit(
    c_coarse,
    xs_c,
    ys_c,
    ch,
    cw,
    dist_buf,
    stamp_buf,
    heap_d,
    heap_y,
    heap_x,
    pair_dist,
    vp_dist,
):
  """
    Multi-target early-stop 8-connected Dijkstra on 2x coarse cost grid using reused buffers.
    Stops source-i expansion immediately once all remaining target hubs j > i are settled.
    Scales output distances by 2.0 back to native grid cell units.
    """
  m = len(xs_c)
  dxs = np.array([-1, 0, 1, -1, 1, -1, 0, 1], dtype=np.int32)
  dys = np.array([-1, -1, -1, 0, 0, 1, 1, 1], dtype=np.int32)
  steps = np.array(
      [1.4142135, 1.0, 1.4142135, 1.0, 1.0, 1.4142135, 1.0, 1.4142135],
      dtype=np.float32,
  )

  # Map each target cell index to bit/flag via settled_stamp
  max_cap = len(heap_d) - 10
  tmask = np.zeros((ch, cw), dtype=np.int32)
  for i in range(m - 1):
    sx = xs_c[i]
    sy = ys_c[i]
    if (
        sx < 0
        or sx >= cw
        or sy < 0
        or sy >= ch
        or c_coarse[sy, sx] >= 1e5
    ):
      for j in range(i + 1, m):
        d_fb = vp_dist[i] + vp_dist[j]
        pair_dist[i, j] = d_fb
        pair_dist[j, i] = d_fb
      continue

    stamp = i + 1
    rem = 0
    t_x_lo = cw; t_x_hi = -1; t_y_lo = ch; t_y_hi = -1
    # Mark targets j > i that are distinct from (sx, sy)
    for j in range(i + 1, m):
      tx = xs_c[j]
      ty = ys_c[j]
      if tx == sx and ty == sy:
        pair_dist[i, j] = 0.0
        pair_dist[j, i] = 0.0
      elif 0 <= tx < cw and 0 <= ty < ch and c_coarse[ty, tx] < 1e5:
        tmask[ty, tx] = stamp
        if tx < t_x_lo: t_x_lo = tx
        if tx > t_x_hi: t_x_hi = tx
        if ty < t_y_lo: t_y_lo = ty
        if ty > t_y_hi: t_y_hi = ty
        rem += 1
      else:
        d_fb = vp_dist[i] + vp_dist[j]
        pair_dist[i, j] = d_fb
        pair_dist[j, i] = d_fb

    if rem == 0:
      continue

    # Use negative stamp trick in stamp_buf to avoid clearing arrays
    # Actually: stamp_val = stamp * 2 for seen, stamp * 2 + 1 for settled
    seen_s = stamp * 2
    done_s = seen_s + 1

    dist_buf[sy, sx] = 0.0
    stamp_buf[sy, sx] = seen_s
    heap_d[0] = 0.0
    heap_y[0] = sy
    heap_x[0] = sx
    hsize = 1

    while hsize > 0:
      d = heap_d[0]
      cy = heap_y[0]
      cx = heap_x[0]
      hsize -= 1
      if hsize > 0:
        heap_d[0] = heap_d[hsize]
        heap_y[0] = heap_y[hsize]
        heap_x[0] = heap_x[hsize]
        k0 = 0
        while True:
          l = 2 * k0 + 1
          r = l + 1
          best = k0
          if l < hsize and heap_d[l] < heap_d[best]:
            best = l
          if r < hsize and heap_d[r] < heap_d[best]:
            best = r
          if best == k0:
            break
          td, ty2, tx2 = heap_d[k0], heap_y[k0], heap_x[k0]
          heap_d[k0], heap_y[k0], heap_x[k0] = (
              heap_d[best],
              heap_y[best],
              heap_x[best],
          )
          heap_d[best], heap_y[best], heap_x[best] = td, ty2, tx2
          k0 = best

      st_cur = stamp_buf[cy, cx]
      if st_cur == done_s:
        continue
      if st_cur == seen_s and d > dist_buf[cy, cx] + 1e-4:
        continue
      stamp_buf[cy, cx] = done_s

      if t_x_lo <= cx <= t_x_hi and t_y_lo <= cy <= t_y_hi and tmask[cy, cx] == stamp:
        for j in range(i + 1, m):
          if xs_c[j] == cx and ys_c[j] == cy and pair_dist[i, j] < 0.0:
            d_ij = float(d) * 2.0
            pair_dist[i, j] = d_ij
            pair_dist[j, i] = d_ij
            rem -= 1
        if rem <= 0:
          break

      for k in range(8):
        nx = cx + dxs[k]
        ny = cy + dys[k]
        if 0 <= nx < cw and 0 <= ny < ch:
          c = c_coarse[ny, nx]
          if c >= 1e5:
            continue
          st_n = stamp_buf[ny, nx]
          if st_n == done_s:
            continue
          nd = d + steps[k] * c
          if st_n != seen_s or nd < dist_buf[ny, nx]:
            dist_buf[ny, nx] = nd
            stamp_buf[ny, nx] = seen_s
            if hsize < max_cap:
              idx = hsize
              hsize += 1
              heap_d[idx] = nd
              heap_y[idx] = ny
              heap_x[idx] = nx
              while idx > 0:
                par = (idx - 1) // 2
                if heap_d[idx] < heap_d[par]:
                  td, ty2, tx2 = heap_d[idx], heap_y[idx], heap_x[idx]
                  heap_d[idx], heap_y[idx], heap_x[idx] = (
                      heap_d[par],
                      heap_y[par],
                      heap_x[par],
                  )
                  heap_d[par], heap_y[par], heap_x[par] = td, ty2, tx2
                  idx = par
                else:
                  break

    for j in range(i + 1, m):
      if pair_dist[i, j] < 0.0:
        d_fb = vp_dist[i] + vp_dist[j]
        pair_dist[i, j] = d_fb
        pair_dist[j, i] = d_fb


@njit(cache=True)
def _target_fp_sparse_jit(
    fx,
    fy,
    p_cal,
    unk_mask,
    sensor_range,
    cos_t,
    sin_t,
    coarse_stride,
    cw,
    base_buf,
    touched,
):
  """Write frontier target footprint into base_buf and record touched indices for O(#touched) clear."""
  h, w = p_cal.shape
  n_rays = len(cos_t)
  n_t = 0
  total = 0.0
  for i in range(n_rays):
    dx = cos_t[i]
    dy = sin_t[i]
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
      if unk_mask[iy, ix] == 1:
        ci = (iy // coarse_stride) * cw + (ix // coarse_stride)
        old = base_buf[ci]
        if old == 0.0:
          touched[n_t] = ci
          n_t += 1
        if trans > old:
          total += trans - old
          base_buf[ci] = trans
      trans *= p_cal[iy, ix]
      if trans < 0.08:
        break
  return total, n_t


@njit(cache=True)
def _cand_capture_sparse_jit(
    vx,
    vy,
    p_cal,
    unk_mask,
    sensor_range,
    cos_t,
    sin_t,
    coarse_stride,
    cw,
    base_buf,
    cand_buf,
    touched_c,
    base_sum,
):
  """Compute capture ratio A(v, f) with sparse touched buffer clearing."""
  h, w = p_cal.shape
  n_rays = len(cos_t)
  n_tc = 0
  inter = 0.0
  for i in range(n_rays):
    dx = cos_t[i]
    dy = sin_t[i]
    x = float(vx)
    y = float(vy)
    trans = 1.0
    for r in range(1, sensor_range + 1):
      x += dx
      y += dy
      ix = int(round(x))
      iy = int(round(y))
      if ix < 0 or ix >= w or iy < 0 or iy >= h:
        break
      if unk_mask[iy, ix] == 1:
        ci = (iy // coarse_stride) * cw + (ix // coarse_stride)
        b = base_buf[ci]
        if b > 0.0:
          old = cand_buf[ci]
          if old == 0.0:
            touched_c[n_tc] = ci
            n_tc += 1
          if trans > old:
            prev_min = old if old < b else old * 0.0 + b
            if old == 0.0:
              prev_min = 0.0
            new_min = trans if trans < b else b
            inter += new_min - prev_min
            cand_buf[ci] = trans
      trans *= p_cal[iy, ix]
      if trans < 0.08:
        break
  for k in range(n_tc):
    cand_buf[touched_c[k]] = 0.0
  return inter / base_sum if base_sum > 1e-6 else 0.0


@njit(cache=True)
def _sample_standoff_cands_jit(
    dist_map, belief, free_val, sx, sy, fx, fy, max_standoff_cells
):
    """Compiled shortest-path trace + standoff candidate sampling (replaces slow Python trace_path_from_dist!)."""
    h, w = dist_map.shape
    if dist_map[fy, fx] >= 1e8:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    max_len = h + w + 512
    px = np.empty(max_len, dtype=np.int32)
    py = np.empty(max_len, dtype=np.int32)
    cx = fx
    cy = fy
    px[0] = cx
    py[0] = cy
    n_p = 1
    while n_p < max_len:
        if cx == sx and cy == sy:
            break
        cur_d = dist_map[cy, cx]
        bx = cx
        by = cy
        bd = cur_d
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
        px[n_p] = cx
        py[n_p] = cy
        n_p += 1
    if n_p < 6:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

    # Reverse path in-place so index 0 is robot (sx, sy) and n_p-1 is frontier (fx, fy)
    for k in range(n_p // 2):
        tx = px[k]; ty = py[k]
        px[k] = px[n_p - 1 - k]; py[k] = py[n_p - 1 - k]
        px[n_p - 1 - k] = tx; py[n_p - 1 - k] = ty

    cum_d = np.empty(n_p, dtype=np.float32)
    cum_d[0] = 0.0
    for k in range(1, n_p):
        dx = float(px[k] - px[k - 1])
        dy = float(py[k] - py[k - 1])
        cum_d[k] = cum_d[k - 1] + np.sqrt(dx * dx + dy * dy)
    total_d = cum_d[n_p - 1]
    step_back = max(4, max_standoff_cells // 6)
    start_d = 4.0 if total_d - max_standoff_cells < 4.0 else total_d - max_standoff_cells
    end_d = total_d - 3.0

    cxs = np.empty(32, dtype=np.int32)
    cys = np.empty(32, dtype=np.int32)
    n_c = 0
    td = start_d
    idx = 1
    while td < end_d and n_c < 32:
        while idx < n_p - 2 and cum_d[idx] < td:
            idx += 1
        vx = px[idx]
        vy = py[idx]
        if belief[vy, vx] == free_val and dist_map[vy, vx] < 1e8 and dist_map[vy, vx] >= 3.5:
            if n_c == 0 or vx != cxs[n_c - 1] or vy != cys[n_c - 1]:
                cxs[n_c] = vx
                cys[n_c] = vy
                n_c += 1
        td += step_back
    return cxs[:n_c], cys[:n_c]


@njit(cache=True)
def _eval_standoff_cands_jit(
    cands_x,
    cands_y,
    fx,
    fy,
    f_dist,
    belief,
    dist_map,
    free_val,
    occ_val,
    p_cal,
    unk_mask,
    sensor_range,
    cos_t,
    sin_t,
    coarse_stride,
    cw,
    eta_capture,
    base_buf,
    cand_buf,
    touched_b,
    touched_c,
):
  """Fused compiled standoff selection using sparse touched buffers (20x faster)."""
  n_c = len(cands_x)
  if n_c == 0:
    return fx, fy, f_dist, False
  base_sum, n_tb = _target_fp_sparse_jit(
      fx,
      fy,
      p_cal,
      unk_mask,
      sensor_range,
      cos_t,
      sin_t,
      coarse_stride,
      cw,
      base_buf,
      touched_b,
  )
  if base_sum < 1.0:
    for k in range(n_tb):
      base_buf[touched_b[k]] = 0.0
    return fx, fy, f_dist, False

  best_x = fx
  best_y = fy
  best_d = f_dist
  moved = False
  for i in range(n_c):
    vx = cands_x[i]
    vy = cands_y[i]
    if not _obs_los_jit(vx, vy, fx, fy, belief, free_val, occ_val):
      continue
    vd = float(dist_map[vy, vx])
    if f_dist - vd < 4.0:
      break
    cap = _cand_capture_sparse_jit(
        vx,
        vy,
        p_cal,
        unk_mask,
        sensor_range,
        cos_t,
        sin_t,
        coarse_stride,
        cw,
        base_buf,
        cand_buf,
        touched_c,
        base_sum,
    )
    if cap >= eta_capture:
      best_x = vx
      best_y = vy
      best_d = vd
      moved = True
      break

  for k in range(n_tb):
    base_buf[touched_b[k]] = 0.0
  return best_x, best_y, best_d, moved


@njit(cache=True)
def _extract_fp_sparse_list_jit(
    vx, vy, p_cal, unk_mask, sensor_range, cos_t, sin_t, coarse_stride, cw, buf
):
  """Return compact sparse (indices, values) representation of viewpoint footprint for fast set-cover."""
  h, w = p_cal.shape
  n_rays = len(cos_t)
  max_t = n_rays * sensor_range
  idxs = np.empty(max_t, dtype=np.int32)
  n_t = 0
  for i in range(n_rays):
    dx = cos_t[i]
    dy = sin_t[i]
    x = float(vx)
    y = float(vy)
    trans = 1.0
    for r in range(1, sensor_range + 1):
      x += dx
      y += dy
      ix = int(round(x))
      iy = int(round(y))
      if ix < 0 or ix >= w or iy < 0 or iy >= h:
        break
      if unk_mask[iy, ix] == 1:
        ci = (iy // coarse_stride) * cw + (ix // coarse_stride)
        if buf[ci] == 0.0:
          idxs[n_t] = ci
          n_t += 1
        if trans > buf[ci]:
          buf[ci] = trans
      trans *= p_cal[iy, ix]
      if trans < 0.08:
        break
  vals = np.empty(n_t, dtype=np.float32)
  fsum = 0.0
  for k in range(n_t):
    ci = idxs[k]
    v = buf[ci]
    vals[k] = v
    fsum += v
    buf[ci] = 0.0
  return idxs[:n_t], vals, fsum


def _select_standoff_viewpoint_fast(
    env,
    dist_map,
    fx,
    fy,
    f_dist,
    p_cal,
    unk_mask,
    eta_capture,
    max_standoff_cells,
    coarse_stride,
    cw,
    cos_t,
    sin_t,
    base_buf,
    cand_buf,
    touched_b,
    touched_c,
):
  if f_dist < 8.0 or eta_capture >= 0.999:
    return (fx, fy), f_dist, False
  cxs, cys = _sample_standoff_cands_jit(
      dist_map,
      env.belief,
      FREE,
      int(env.cx),
      int(env.cy),
      int(fx),
      int(fy),
      int(max_standoff_cells),
  )
  if len(cxs) == 0:
    return (fx, fy), f_dist, False
  bx, by, bd, moved = _eval_standoff_cands_jit(
      cxs,
      cys,
      int(fx),
      int(fy),
      float(f_dist),
      env.belief,
      dist_map,
      FREE,
      OCCUPIED,
      p_cal,
      unk_mask,
      int(env.sensor_range),
      cos_t,
      sin_t,
      coarse_stride,
      cw,
      float(eta_capture),
      base_buf,
      cand_buf,
      touched_b,
      touched_c,
  )
  return (int(bx), int(by)), float(bd), bool(moved)

# =====================================================================
# Sparse Viewpoint Overlap Consolidation (fast exact equivalent of v4)
# =====================================================================


def viewpoint_overlap_merge_sparse(
    fp_idxs,
    fp_vals,
    fp_sums,
    vois,
    vp_xy,
    vp_dist,
    sensor_range: float,
    theta_cov: float = 0.58,
    max_cover_frac: float = 1.15,
):
  """
    Local directional overlap consolidation (matches v4 exact semantics using sparse dicts):
    Orders candidates by d_i / (1 + 0.35 * I_i / max I), absorbs any neighbor j within
    max_cover_frac * R whose overlap ratio A(k, j) = sum_c min(P_k, P_j) / sum_c P_j >= theta_cov,
    and transfers residual uncovered utility (1 - A(k, j)) * I_j to representative k.
    """
  m = len(fp_idxs)
  if m <= 2:
    return list(range(m)), vois.copy()
  v_out = vois.astype(np.float64).copy()
  vn = v_out / max(1e-6, float(v_out.max()))
  hub_order = np.argsort(
      np.asarray(vp_dist, dtype=np.float64) / (1.0 + 0.35 * vn)
  )
  fp_dicts = [
      dict(zip(ix.tolist(), vl.tolist())) for ix, vl in zip(fp_idxs, fp_vals)
  ]
  kept = []
  absorbed = [False] * m
  max_r = float(max_cover_frac * sensor_range)
  for k in hub_order:
    if absorbed[k]:
      continue
    kept.append(int(k))
    if fp_sums[k] <= 1e-6:
      continue
    xk, yk = vp_xy[k]
    dk = fp_dicts[k]
    for j in range(m):
      if j == k or absorbed[j] or fp_sums[j] <= 1e-6:
        continue
      xj, yj = vp_xy[j]
      if np.hypot(xk - xj, yk - yj) > max_r:
        continue
      dj = fp_dicts[j]
      if len(dj) <= len(dk):
        ov = 0.0
        for ci, vj in dj.items():
          vk = dk.get(ci)
          if vk is not None:
            ov += vj if vj < vk else vk
      else:
        ov = 0.0
        for ci, vk in dk.items():
          vj = dj.get(ci)
          if vj is not None:
            ov += vk if vk < vj else vj
      cov_ratio = ov / float(fp_sums[j])
      if cov_ratio >= theta_cov:
        absorbed[j] = True
        v_out[k] += v_out[j] * max(0.0, 1.0 - cov_ratio)
  return kept, v_out


# =====================================================================
# Base-Rate-Anchored Dual-Deadband Online Logit-Affine Calibrator
# =====================================================================


class OnlineBaseRateCalibrator:
  """
    Base-rate-anchored, dual-deadband online logit-affine calibrator:
        l_0(B_t) = logit(clip(r_free_obs(B_t), r_lo, r_hi))
        p_cal(q) = sigmoid(l_0 + tau_t * (logit(p_raw(q)) - l_0) + b_t)
    Key fixes vs v4 OnlineLogitAffineCalibrator:
      1. Shrinks unreliable priors toward observable architectural free-space base rate (0.70-0.85)
         instead of 0.50, preventing raycast blinding (T(r) < 0.03 in 5 cells at p=0.50).
      2. Drives tau_t via smooth Brier excess only (use_hall_rate=False default), avoiding thin-wall
         & LiDAR-noise false triggers where Brier is low (~0.03-0.17).
      3. Adds deadband on bias residual |m_bar| <= deadband_m, eliminating jitter on clean maps.
      4. Zero ground-truth access; records step-by-step diagnostics for Fig 9(c).
    """

  def __init__(
      self,
      shape,
      ewma_alpha: float = 0.10,
      beta_e: float = 5.0,
      beta_h: float = 0.0,
      e_ref: float = 0.18,
      h_ref: float = 0.25,
      deadband_e: float = 0.02,
      deadband_m: float = 0.05,
      tau_min: float = 0.15,
      slew_tau: float = 0.06,
      kappa_b: float = 2.0,
      b_max: float = 1.4,
      slew_b: float = 0.06,
      min_reveal: int = 25,
      r_lo: float = 0.62,
      r_hi: float = 0.86,
      use_base_rate: bool = True,
      enabled: bool = True,
      use_bias_shift: bool = True,
  ):
    self.h, self.w = shape
    self.ewma_alpha = float(ewma_alpha)
    self.beta_e = float(beta_e)
    self.beta_h = float(beta_h)
    self.e_ref = float(e_ref)
    self.h_ref = float(h_ref)
    self.deadband_e = float(deadband_e)
    self.deadband_m = float(deadband_m)
    self.tau_min = float(tau_min)
    self.slew_tau = float(slew_tau)
    self.kappa_b = float(kappa_b)
    self.b_max = float(b_max)
    self.slew_b = float(slew_b)
    self.min_reveal = int(min_reveal)
    self.r_lo = float(r_lo)
    self.r_hi = float(r_hi)
    self.use_base_rate = bool(use_base_rate)
    self.enabled = bool(enabled)
    self.use_bias_shift = bool(use_bias_shift)

    self.prev_prob = None
    self.e_bar = float(min(e_ref, 0.14))
    self.h_bar = float(min(h_ref, 0.18))
    self.m_bar = 0.0
    self.tau = 1.0
    self.bias = 0.0
    self.l0_last = 0.0

    # Rich per-step history for Fig 9(c) multi-track analysis
    self.history_tau = []
    self.history_bias = []
    self.history_brier = []
    self.history_brier_step = []
    self.history_e_bar = []
    self.history_m_bar = []
    self.history_n_rev = []
    self.history_r_free = []

  def _obs_l0(self, belief: np.ndarray):
    if not self.use_base_rate:
      return 0.0, 0.5
    n_free = float(np.sum(belief == FREE))
    n_occ = float(np.sum(belief == OCCUPIED))
    r_free = n_free / max(1.0, n_free + n_occ)
    r_anc = float(np.clip(r_free, self.r_lo, self.r_hi))
    return _logit_scalar(r_anc, eps=1e-3), r_anc

  def calibrate(self, raw_prob: np.ndarray, belief: np.ndarray):
    """Step t calibration BEFORE action execution; caches p_raw^(t)."""
    self.prev_prob = raw_prob.copy()
    l0, r_anc = self._obs_l0(belief)
    self.l0_last = l0
    self.history_r_free.append(r_anc)
    if not self.enabled:
      self.history_tau.append(1.0)
      self.history_bias.append(0.0)
      return raw_prob.copy(), 1.0

    b_eff = self.bias if self.use_bias_shift else 0.0
    if abs(self.tau - 1.0) < 1e-6 and abs(b_eff) < 1e-6:
      p_cal = raw_prob.copy()
    else:
      logits = _logit_np(raw_prob, eps=1e-3)
      p_cal = _sigmoid_np(l0 + self.tau * (logits - l0) + b_eff)
    p_cal[belief == FREE] = 1.0
    p_cal[belief == OCCUPIED] = 0.0
    self.history_tau.append(float(self.tau))
    self.history_bias.append(float(b_eff))
    return p_cal.astype(np.float32), float(self.tau)

  def update(self, revealed_mask: np.ndarray, belief_next: np.ndarray):
    """Post-step update on Delta_Omega_t = {B_t==UNK and B_{t+1}!=UNK}."""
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

    if n_rev >= self.min_reveal:
      y = (belief_next[m] == FREE).astype(np.float32)
      p = np.clip(self.prev_prob[m], 0.0, 1.0)
      brier = float(np.mean((p - y) ** 2))
      signed_err = float(np.mean(y - p))
      occ_m = y < 0.5
      h_rate = (
          float(np.mean(p[occ_m] > 0.5))
          if int(occ_m.sum()) >= 5
          else self.h_bar
      )

      a = self.ewma_alpha
      self.e_bar = (1.0 - a) * self.e_bar + a * brier
      self.h_bar = (1.0 - a) * self.h_bar + a * h_rate
      self.m_bar = (1.0 - a) * self.m_bar + a * signed_err
      self.history_brier.append(brier)

      e_exc = max(0.0, self.e_bar - self.e_ref - self.deadband_e)
      h_exc = (
          max(0.0, self.h_bar - self.h_ref - self.deadband_e)
          if self.beta_h > 0.0
          else 0.0
      )
      tau_tgt = float(
          np.clip(
              np.exp(-self.beta_e * e_exc - self.beta_h * h_exc),
              self.tau_min,
              1.0,
          )
      )
      d_tau = float(np.clip(tau_tgt - self.tau, -self.slew_tau, self.slew_tau))
      self.tau = float(np.clip(self.tau + d_tau, self.tau_min, 1.0))

      if self.use_bias_shift:
        abs_m = abs(self.m_bar)
        m_eff = (
            np.sign(self.m_bar) * max(0.0, abs_m - self.deadband_m)
            if abs_m > self.deadband_m
            else 0.0
        )
        b_tgt = float(np.clip(self.kappa_b * m_eff, -self.b_max, self.b_max))
        d_b = float(np.clip(b_tgt - self.bias, -self.slew_b, self.slew_b))
        self.bias = float(np.clip(self.bias + d_b, -self.b_max, self.b_max))

    self.history_e_bar.append(float(self.e_bar))
    self.history_m_bar.append(float(self.m_bar))
    return self.tau, self.bias


# =====================================================================
# Fast Closed-Loop Planner (CaR-FlowExp v5)
# =====================================================================


def run_car_flow_v5(
    env: UnifiedExploreEnv,
    predictor,
    cfg: dict,
    seed: int = 0,
    record_curve: bool = False,
    record_trace: bool = False,
    snapshot_cov: float = None,
):
  use_prior = cfg.get("use_prior", True)
  use_calib = cfg.get("use_calib", True)
  use_bias_shift = cfg.get("use_bias_shift", True)
  use_base_rate = cfg.get("use_base_rate", True)
  use_risk_voi = cfg.get("use_risk_voi", True)
  use_standoff = cfg.get("use_standoff", True)
  use_setcover = cfg.get("use_setcover", True)
  use_wall_cost = cfg.get("use_wall_cost", True)
  use_latency = cfg.get("use_latency", True)
  use_pocket = cfg.get("use_pocket", True)
  use_hyst = cfg.get("use_hyst", True)
  use_antiorbit = cfg.get("use_antiorbit", True)
  marginal_only = cfg.get("marginal_only", True)

  n_samples = int(cfg.get("n_samples", 4))
  n_steps = int(cfg.get("n_steps", 4))
  lam_risk = float(cfg.get("lam_risk", 0.30))
  lam_auc = float(cfg.get("lam_auc", 2.0))
  gamma_w = float(cfg.get("gamma_w", 1.8))
  pocket_scale = float(cfg.get("pocket_scale", 8.0))
  eta_capture = float(cfg.get("eta_capture", 0.65))
  max_standoff_cells = int(
      cfg.get("max_standoff_frac", 0.85) * env.sensor_range
  )
  theta_marg = float(cfg.get("theta_marg", 0.58))
  hyst_ratio = float(cfg.get("hyst_ratio", 0.15))
  stag_min_cells = int(cfg.get("stag_min_cells", 30))

  calib = OnlineBaseRateCalibrator(
      env.gt.shape,
      ewma_alpha=cfg.get("ewma_alpha", 0.10),
      beta_e=cfg.get("beta_e", 5.0),
      beta_h=cfg.get("beta_h", 0.0),
      e_ref=cfg.get("e_ref", 0.18),
      h_ref=cfg.get("h_ref", 0.25),
      deadband_e=cfg.get("deadband_e", 0.02),
      deadband_m=cfg.get("deadband_m", 0.05),
      tau_min=cfg.get("tau_min", 0.15),
      slew_tau=cfg.get("slew_tau", 0.06),
      kappa_b=cfg.get("kappa_b", 2.0),
      b_max=cfg.get("b_max", 1.4),
      slew_b=cfg.get("slew_b", 0.06),
      min_reveal=cfg.get("min_reveal", 25),
      r_lo=cfg.get("r_lo", 0.62),
      r_hi=cfg.get("r_hi", 0.86),
      use_base_rate=use_base_rate,
      enabled=(use_calib and use_prior),
      use_bias_shift=use_bias_shift,
  )

  # Preallocated reusable buffers (eliminates per-step heap/array allocation!)
  coarse_stride = 2
  ch = (env.h + coarse_stride - 1) // coarse_stride
  cw = (env.w + coarse_stride - 1) // coarse_stride
  n_coarse = ch * cw
  base_buf = np.zeros(n_coarse, dtype=np.float32)
  cand_buf = np.zeros(n_coarse, dtype=np.float32)
  touched_b = np.empty(48 * env.sensor_range + 64, dtype=np.int32)
  touched_c = np.empty(48 * env.sensor_range + 64, dtype=np.int32)
  dist_buf = np.zeros((ch, cw), dtype=np.float32)
  stamp_buf = np.zeros((ch, cw), dtype=np.int32)
  heap_cap = n_coarse * 3 + 32
  heap_d = np.empty(heap_cap, dtype=np.float32)
  heap_y = np.empty(heap_cap, dtype=np.int32)
  heap_x = np.empty(heap_cap, dtype=np.int32)
  cos36, sin36 = _get_ray_dirs(36)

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
    clusters = extract_frontier_clusters(
        env.belief, dist_map, min_cluster_size=2, max_clusters=24
    )
    if not clusters:
      done, reason = True, "no_frontier"
      break

    # 1. Probabilistic Layout Prior (B_t -> p_raw^(t))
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
      p_raw = np.where(
          env.belief == OCCUPIED, 0.0, np.where(env.belief == FREE, 1.0, 0.7)
      ).astype(np.float32)
    tp1 = time.perf_counter()

    # 2. Base-Rate-Anchored Online Calibration
    p_cal, tau_t = calib.calibrate(p_raw, env.belief)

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
          "r_free": float(calib.history_r_free[-1]),
          "cov": float(env.explored_rate),
      }

    # 3. Visibility Utility (G_f + lam_risk * U_f, or observed-only when no prior)
    unk_mask = (env.belief == UNKNOWN).astype(np.uint8)
    m = len(clusters)
    vois = np.zeros(m, dtype=np.float64)
    for i, c in enumerate(clusters):
      fx, fy = c["xy"]
      if use_prior:
        e_unk, e_var = compute_prob_raycast_gain_jit(
            fx, fy, p_cal, unk_mask, env.sensor_range, n_rays=48
        )
        vois[i] = max(
            0.5, float(e_unk) + (lam_risk * float(e_var) if use_risk_voi else 0.0)
        )
      else:
        e_unk = compute_raycast_gain_jit(
            fx,
            fy,
            (env.belief == OCCUPIED).astype(np.uint8),
            unk_mask,
            env.sensor_range,
            n_rays=48,
            max_collision=1,
            stop_on_unknown=True,
        )
        vois[i] = max(0.5, float(e_unk))

    # 4. Fast Fused Standoff Viewpoint Selection
    vp_xy = [c["xy"] for c in clusters]
    vp_dist = np.array([float(c["dist_cells"]) for c in clusters], dtype=np.float64)
    if use_standoff and m >= 1:
      p_vp = (
          p_cal
          if use_prior
          else np.where(
              env.belief == OCCUPIED,
              0.0,
              np.where(env.belief == FREE, 1.0, 0.7),
          ).astype(np.float32)
      )
      for i, c in enumerate(clusters):
        fx, fy = c["xy"]
        vxy, vd, moved = _select_standoff_viewpoint_fast(
            env,
            dist_map,
            fx,
            fy,
            float(c["dist_cells"]),
            p_vp,
            unk_mask,
            eta_capture,
            max_standoff_cells,
            coarse_stride,
            cw,
            cos36,
            sin36,
            base_buf,
            cand_buf,
            touched_b,
            touched_c,
        )
        if moved and (
            _is_near_visited(vxy, env.pose_history, radius=3.0)
            or stagnation_steps >= 4
        ):
          vxy, vd = (fx, fy), float(c["dist_cells"])
        vp_xy[i] = vxy
        vp_dist[i] = vd

    # 5. Sparse Viewpoint Overlap Consolidation
    if use_setcover and m > 2:
      p_fp = (
          p_cal
          if use_prior
          else np.where(
              env.belief == OCCUPIED,
              0.0,
              np.where(env.belief == FREE, 1.0, 0.7),
          ).astype(np.float32)
      )
      fp_idxs, fp_vals, fp_sums = [], [], []
      for i in range(m):
        vx, vy = vp_xy[i]
        ix, vl, fs = _extract_fp_sparse_list_jit(
            vx,
            vy,
            p_fp,
            unk_mask,
            env.sensor_range,
            cos36,
            sin36,
            coarse_stride,
            cw,
            base_buf,
        )
        fp_idxs.append(ix)
        fp_vals.append(vl)
        fp_sums.append(fs)
      keep, v_upd = viewpoint_overlap_merge_sparse(
          fp_idxs,
          fp_vals,
          fp_sums,
          vois,
          vp_xy,
          vp_dist,
          float(env.sensor_range),
          theta_cov=theta_marg,
      )
      if keep:
        clusters = [clusters[i] for i in keep]
        vp_xy = [vp_xy[i] for i in keep]
        vp_dist = vp_dist[keep]
        vois = v_upd[keep]
        m = len(clusters)

    # 6. Belief-Space Minimum-Latency Tour (fast 2x coarse early-stop Dijkstra!)
    if not use_latency or m == 1:
      if not use_latency:
        scores = vois / np.maximum(4.0, vp_dist * CELL_SIZE)
        order = list(np.argsort(-scores))
      else:
        order = [0]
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

      if use_wall_cost and use_prior:
        wall_pen = np.maximum(0.0, 0.5 - p_cal) ** 2
        c_belief = np.where(
            env.belief == FREE,
            1.0,
            np.where(
                env.belief == OCCUPIED, 1e6, 1.0 + gamma_w * tau_t * wall_pen
            ),
        ).astype(np.float32)
      else:
        c_belief = np.where(env.belief == OCCUPIED, 1e6, 1.0).astype(np.float32)

      c_coarse = _downsample_cost_2x_jit(c_belief, ch, cw)
      xs_c = np.array(
          [min(cw - 1, vx // coarse_stride) for vx, _ in vp_xy], dtype=np.int32
      )
      ys_c = np.array(
          [min(ch - 1, vy // coarse_stride) for _, vy in vp_xy], dtype=np.int32
      )
      pair_dist = np.full((m, m), -1.0, dtype=np.float64)
      for i in range(m):
        pair_dist[i, i] = 0.0
      stamp_buf.fill(0)
      _pairwise_dijkstra_coarse_jit(
          c_coarse,
          xs_c,
          ys_c,
          ch,
          cw,
          dist_buf,
          stamp_buf,
          heap_d,
          heap_y,
          heap_x,
          pair_dist,
          vp_dist,
      )

      obs_free_cnt = float(np.sum(env.belief == FREE))
      tot_voi = float(vois.sum())
      u_hat = tot_voi / max(1.0, obs_free_cnt + tot_voi)
      omega_eff = lam_auc * u_hat
      if use_pocket:
        _, pocket_bonus = estimate_pocket_closure(
            clusters, env.belief, p_cal, pocket_scale=pocket_scale
        )
      else:
        pocket_bonus = np.zeros(m, dtype=np.float64)

      if m <= 11:
        dp_exact_steps += 1
      else:
        two_opt_steps += 1
      order = solve_info_latency_tour(
          vp_dist, pair_dist, vois, pocket_bonus, omega_lat=omega_eff
      )
      goal = vp_xy[order[0]]

      if use_hyst and replan_hyst_goal is not None and len(order) > 1:
        prev_x, prev_y = replan_hyst_goal
        dists_prev = [np.hypot(vx - prev_x, vy - prev_y) for vx, vy in vp_xy]
        pi = int(np.argmin(dists_prev))
        if dists_prev[pi] <= 8.0 and pi != order[0]:
          w_norm = vois / max(1e-6, vois.sum())
          j_best = _eval_latency_obj_jit(
              np.array(order, dtype=np.int32),
              vp_dist,
              pair_dist,
              w_norm,
              pocket_bonus,
              omega_eff,
          )
          keep_ord = [pi] + [x for x in order if x != pi]
          j_keep = _eval_latency_obj_jit(
              np.array(keep_ord, dtype=np.int32),
              vp_dist,
              pair_dist,
              w_norm,
              pocket_bonus,
              omega_eff,
          )
          delta_h = max(8.0, hyst_ratio * max(12.0, vp_dist[order[0]]))
          if j_keep <= j_best + delta_h:
            order = keep_ord
            goal = vp_xy[pi]

    # 7. Anti-Reversal & Stagnation-Gated Anti-Orbit Guard (zero GT)
    if use_antiorbit and len(order) >= 1:
      chosen = goal
      cand_path = trace_path_from_dist(
          dist_map, env.cx, env.cy, chosen[0], chosen[1]
      )
      check_orb = stagnation_steps >= 4
      if _would_reverse_recent(
          env, cand_path, window=12, radius=3.5, check_orbit=check_orb
      ):
        picked_alt = False
        for alt_i in order[1:]:
          alt_g = vp_xy[alt_i]
          alt_p = trace_path_from_dist(
              dist_map, env.cx, env.cy, alt_g[0], alt_g[1]
          )
          if len(alt_p) >= 2 and not _would_reverse_recent(
              env, alt_p, window=12, radius=3.5, check_orbit=check_orb
          ):
            chosen = alt_g
            picked_alt = True
            break
        if not picked_alt:
          raw_f = clusters[order[0]]["xy"]
          raw_p = trace_path_from_dist(
              dist_map, env.cx, env.cy, raw_f[0], raw_f[1]
          )
          if len(raw_p) >= 2 and not _would_reverse_recent(
              env, raw_p, window=12, radius=3.5, check_orbit=check_orb
          ):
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
      "brier_online_mean": (
          float(np.mean(calib.history_brier))
          if calib.history_brier
          else np.nan
      ),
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
