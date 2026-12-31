import heapq
import os
import numpy as np
from numba import njit
from PIL import Image
from scipy.integrate import trapezoid
from scipy.ndimage import binary_dilation, label
from skimage.measure import block_reduce

CELL_SIZE = 0.4
NODE_RESOLUTION = 3.6  # meters (9 cells)
STEP_CELLS = int(round(NODE_RESOLUTION / CELL_SIZE))  # 9 cells
SENSOR_RANGE_M = 16.0
SENSOR_RANGE_CELLS = int(round(SENSOR_RANGE_M / CELL_SIZE))  # 40 cells
FREE = 255
OCCUPIED = 1
UNKNOWN = 127


@njit(cache=True)
def _ray_cast_jit(x0, y0, x1, y1, ground_truth, robot_belief, max_collision, free_val, occ_val):
    h, w = ground_truth.shape
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    x = x0
    y = y0
    error = dx - dy
    x_inc = 1 if x1 > x0 else -1
    y_inc = 1 if y1 > y0 else -1
    dx2 = dx * 2
    dy2 = dy * 2
    collision_flag = 0
    while 0 <= x < w and 0 <= y < h:
        k = ground_truth[y, x]
        if k == occ_val and collision_flag < max_collision:
            collision_flag += 1
            if collision_flag >= max_collision:
                break
        if k != occ_val and collision_flag > 0:
            break
        if x == x1 and y == y1:
            break
        robot_belief[y, x] = k
        if error > 0:
            x += x_inc
            error -= dy2
        else:
            y += y_inc
            error += dx2


@njit(cache=True)
def sensor_work_jit(cx, cy, sensor_range, robot_belief, ground_truth, n_rays=720, free_val=255, occ_val=1, max_collision=10):
    for i in range(n_rays):
        ang = 2.0 * np.pi * i / n_rays
        x1 = int(round(cx + np.cos(ang) * sensor_range))
        y1 = int(round(cy + np.sin(ang) * sensor_range))
        _ray_cast_jit(cx, cy, x1, y1, ground_truth, robot_belief, max_collision, free_val, occ_val)
    return robot_belief


@njit(cache=True)
def compute_raycast_gain_jit(cx, cy, occ_map, unknown_mask, sensor_range, n_rays=90, max_collision=1, stop_on_unknown=False):
    """Count unknown cells visible along rays from (cx, cy).
    - For observed-only baselines: stop_on_unknown=True (counts first visible unknown cell per ray weighted by remaining range / area).
    - For predicted-map methods: stop_on_unknown=False (passes through predicted free unknown cells until predicted obstacle).
    """
    h, w = occ_map.shape
    seen = 0.0
    for i in range(n_rays):
        ang = 2.0 * np.pi * i / n_rays
        dx = np.cos(ang)
        dy = np.sin(ang)
        x = float(cx)
        y = float(cy)
        for r in range(1, sensor_range + 1):
            x += dx
            y += dy
            ix = int(round(x))
            iy = int(round(y))
            if ix < 0 or ix >= w or iy < 0 or iy >= h:
                break
            if unknown_mask[iy, ix] == 1:
                seen += float(r) * 0.1
                if stop_on_unknown:
                    break
            if occ_map[iy, ix] == 1:
                break
    return seen


@njit(cache=True)
def compute_prob_raycast_gain_jit(cx, cy, prob_free_map, unknown_mask, sensor_range, n_rays=96):
    """
    Probabilistic raycast expected visibility (MapEx visvarprob style):
    ray survival probability T(r) multiplies by prob_free(cell) at each step.
    Returns (expected_unknown_gain, expected_var_gain).
    """
    h, w = prob_free_map.shape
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
            p = prob_free_map[iy, ix]
            if unknown_mask[iy, ix] == 1:
                # Weight by annulus factor r so rays approximate area uniformly
                w_r = float(r) * 0.1
                exp_unk += trans * w_r
                exp_var += trans * (p * (1.0 - p)) * w_r
            trans *= p
            if trans < 0.03:
                break
    return exp_unk, exp_var


@njit(cache=True)
def dijkstra_grid_jit(free_mask, sx, sy, max_dist=1e9):
    """
    Fast 8-connected geodesic distance map from (sx, sy) over free_mask (uint8, 1=traversable).
    Uses a simple binary heap implemented in arrays for Numba speed.
    """
    h, w = free_mask.shape
    n = h * w
    dist = np.full((h, w), 1e9, dtype=np.float32)
    if sx < 0 or sx >= w or sy < 0 or sy >= h or free_mask[sy, sx] == 0:
        return dist
    dist[sy, sx] = 0.0

    # Min-heap arrays
    heap_d = np.empty(n * 2 + 16, dtype=np.float32)
    heap_y = np.empty(n * 2 + 16, dtype=np.int32)
    heap_x = np.empty(n * 2 + 16, dtype=np.int32)
    hsize = 1
    heap_d[0] = 0.0
    heap_y[0] = sy
    heap_x[0] = sx

    dxs = np.array([-1, 0, 1, -1, 1, -1, 0, 1], dtype=np.int32)
    dys = np.array([-1, -1, -1, 0, 0, 1, 1, 1], dtype=np.int32)
    costs = np.array([1.4142135, 1.0, 1.4142135, 1.0, 1.0, 1.4142135, 1.0, 1.4142135], dtype=np.float32)

    while hsize > 0:
        d = heap_d[0]
        cy = heap_y[0]
        cx = heap_x[0]
        hsize -= 1
        if hsize > 0:
            heap_d[0] = heap_d[hsize]
            heap_y[0] = heap_y[hsize]
            heap_x[0] = heap_x[hsize]
            i = 0
            while True:
                l = 2 * i + 1
                r = l + 1
                best = i
                if l < hsize and heap_d[l] < heap_d[best]:
                    best = l
                if r < hsize and heap_d[r] < heap_d[best]:
                    best = r
                if best == i:
                    break
                td, ty, tx = heap_d[i], heap_y[i], heap_x[i]
                heap_d[i], heap_y[i], heap_x[i] = heap_d[best], heap_y[best], heap_x[best]
                heap_d[best], heap_y[best], heap_x[best] = td, ty, tx
                i = best

        if d > dist[cy, cx] + 1e-5 or d > max_dist:
            continue

        for k in range(8):
            nx = cx + dxs[k]
            ny = cy + dys[k]
            if 0 <= nx < w and 0 <= ny < h and free_mask[ny, nx] == 1:
                nd = d + costs[k]
                if nd < dist[ny, nx]:
                    dist[ny, nx] = nd
                    if hsize >= heap_d.shape[0]:
                        continue
                    i = hsize
                    hsize += 1
                    heap_d[i] = nd
                    heap_y[i] = ny
                    heap_x[i] = nx
                    while i > 0:
                        p = (i - 1) // 2
                        if heap_d[i] < heap_d[p]:
                            td, ty, tx = heap_d[p], heap_y[p], heap_x[p]
                            heap_d[p], heap_y[p], heap_x[p] = heap_d[i], heap_y[i], heap_x[i]
                            heap_d[i], heap_y[i], heap_x[i] = td, ty, tx
                            i = p
                        else:
                            break
    return dist


@njit(cache=True)
def dijkstra_weighted_jit(cost_map, sx, sy, max_cost=1e9):
    """
    8-connected Dijkstra with per-cell traversal multiplier cost_map (>= 1.0 or inf for blocked).
    """
    h, w = cost_map.shape
    n = h * w
    dist = np.full((h, w), 1e9, dtype=np.float32)
    if sx < 0 or sx >= w or sy < 0 or sy >= h or cost_map[sy, sx] >= 1e8:
        return dist
    dist[sy, sx] = 0.0

    heap_d = np.empty(n * 3 + 16, dtype=np.float32)
    heap_y = np.empty(n * 3 + 16, dtype=np.int32)
    heap_x = np.empty(n * 3 + 16, dtype=np.int32)
    hsize = 1
    heap_d[0] = 0.0
    heap_y[0] = sy
    heap_x[0] = sx

    dxs = np.array([-1, 0, 1, -1, 1, -1, 0, 1], dtype=np.int32)
    dys = np.array([-1, -1, -1, 0, 0, 1, 1, 1], dtype=np.int32)
    steps = np.array([1.4142135, 1.0, 1.4142135, 1.0, 1.0, 1.4142135, 1.0, 1.4142135], dtype=np.float32)

    while hsize > 0:
        d = heap_d[0]
        cy = heap_y[0]
        cx = heap_x[0]
        hsize -= 1
        if hsize > 0:
            heap_d[0] = heap_d[hsize]
            heap_y[0] = heap_y[hsize]
            heap_x[0] = heap_x[hsize]
            i = 0
            while True:
                l = 2 * i + 1
                r = l + 1
                best = i
                if l < hsize and heap_d[l] < heap_d[best]:
                    best = l
                if r < hsize and heap_d[r] < heap_d[best]:
                    best = r
                if best == i:
                    break
                td, ty, tx = heap_d[i], heap_y[i], heap_x[i]
                heap_d[i], heap_y[i], heap_x[i] = heap_d[best], heap_y[best], heap_x[best]
                heap_d[best], heap_y[best], heap_x[best] = td, ty, tx
                i = best

        if d > dist[cy, cx] + 1e-5 or d > max_cost:
            continue

        for k in range(8):
            nx = cx + dxs[k]
            ny = cy + dys[k]
            if 0 <= nx < w and 0 <= ny < h:
                c = cost_map[ny, nx]
                if c < 1e8:
                    nd = d + steps[k] * c
                    if nd < dist[ny, nx]:
                        dist[ny, nx] = nd
                        if hsize >= heap_d.shape[0]:
                            continue
                        i = hsize
                        hsize += 1
                        heap_d[i] = nd
                        heap_y[i] = ny
                        heap_x[i] = nx
                        while i > 0:
                            p = (i - 1) // 2
                            if heap_d[i] < heap_d[p]:
                                td, ty, tx = heap_d[p], heap_y[p], heap_x[p]
                                heap_d[p], heap_y[p], heap_x[p] = heap_d[i], heap_y[i], heap_x[i]
                                heap_d[i], heap_y[i], heap_x[i] = td, ty, tx
                                i = p
                            else:
                                break
    return dist


def trace_path_from_dist(dist_map: np.ndarray, sx: int, sy: int, gx: int, gy: int):
    """Trace shortest 8-connected path from (sx, sy) to (gx, gy) by descending dist_map."""
    h, w = dist_map.shape
    if dist_map[gy, gx] >= 1e8:
        return []
    path = [(gx, gy)]
    cx, cy = gx, gy
    for _ in range(h * w):
        if cx == sx and cy == sy:
            break
        cur_d = dist_map[cy, cx]
        bx, by, bd = cx, cy, cur_d
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < w and 0 <= ny < h:
                    nd = dist_map[ny, nx]
                    if nd < bd - 1e-6:
                        bd = nd
                        bx, by = nx, ny
        if bx == cx and by == cy:
            break
        cx, cy = bx, by
        path.append((cx, cy))
    path.reverse()
    return path


def load_cogniplan_map(map_path: str):
    """Exact loader matching CogniPlan/planner/env.py."""
    arr = np.array(Image.open(map_path).convert("L"), dtype=np.int32)
    ys, xs = np.nonzero(arr == 208)
    idx = min(10, len(xs) - 1)
    start_xy = (int(xs[idx]), int(ys[idx]))
    free_mask = (arr > 150) | ((arr <= 80) & (arr >= 50))
    gt = np.where(free_mask, FREE, OCCUPIED).astype(np.uint8)
    # Reachable mask: connected component containing robot start
    lab, _ = _label_free(gt == FREE)
    lcc_id = lab[start_xy[1], start_xy[0]]
    reachable = (lab == lcc_id) if lcc_id > 0 else (gt == FREE)
    return gt, reachable, start_xy


def load_kth_map(kth_dir: str, start_xy, ds: int = 4):
    occ = np.load(os.path.join(kth_dir, "occ_map.npy"))
    H, W = (occ.shape[0] // ds) * ds, (occ.shape[1] // ds) * ds
    occ_ds = block_reduce(occ[:H, :W], (ds, ds), np.min)
    gt = np.where(occ_ds == 254, FREE, OCCUPIED).astype(np.uint8)
    sx, sy = int(start_xy[0]), int(start_xy[1])
    lab, _ = _label_free(gt == FREE)
    lcc_id = lab[sy, sx]
    reachable = (lab == lcc_id) if lcc_id > 0 else (gt == FREE)
    return gt, reachable, (sx, sy)


def _label_free(free_bool):
    return label(free_bool)


def extract_frontier_clusters(belief: np.ndarray, dist_map: np.ndarray, min_cluster_size: int = 2, max_clusters: int = 24):
    """
    Extract reachable frontier cells and cluster them into navigable viewpoint centroids
    on the observed FREE map (strictly reachable according to dist_map).
    Returns list of dicts: {xy, size, dist_cells, cells}.
    """
    h, w = belief.shape
    unk = (belief == UNKNOWN)
    # 8-neighbor unknown check
    unk_pad = np.pad(unk, 1, mode="constant", constant_values=False)
    adj_unk = (
        unk_pad[:-2, :-2] | unk_pad[:-2, 1:-1] | unk_pad[:-2, 2:] |
        unk_pad[1:-1, :-2] | unk_pad[1:-1, 2:] |
        unk_pad[2:, :-2] | unk_pad[2:, 1:-1] | unk_pad[2:, 2:]
    )
    free_reach = (belief == FREE) & (dist_map < 1e8)
    fmask = free_reach & adj_unk
    if not fmask.any():
        return []

    lab, nlab = label(fmask, structure=np.ones((3, 3), dtype=int))
    clusters = []
    # Split very large frontier ribbons into chunks (~18 cells / 7.2 m) for sharper targeting
    for cid in range(1, nlab + 1):
        ys, xs = np.where(lab == cid)
        sz = len(xs)
        if sz < min_cluster_size:
            continue
        if sz <= 22:
            sub_groups = [(xs, ys)]
        else:
            # Sort along principal axis and split into ~16-cell segments
            pts = np.stack([xs, ys], axis=1).astype(np.float32)
            cov = np.cov(pts.T)
            eigvals, eigvecs = np.linalg.eigh(cov)
            proj = (pts - pts.mean(0)) @ eigvecs[:, -1]
            order = np.argsort(proj)
            n_sub = max(2, int(np.ceil(sz / 16)))
            sub_groups = []
            for part in np.array_split(order, n_sub):
                if len(part) >= min_cluster_size:
                    sub_groups.append((xs[part], ys[part]))

        for sx_arr, sy_arr in sub_groups:
            mx, my = float(sx_arr.mean()), float(sy_arr.mean())
            idx = int(np.argmin((sx_arr - mx) ** 2 + (sy_arr - my) ** 2))
            cx, cy = int(sx_arr[idx]), int(sy_arr[idx])
            clusters.append({
                "xy": (cx, cy),
                "size": int(len(sx_arr)),
                "dist_cells": float(dist_map[cy, cx]),
                "cells": np.stack([sx_arr, sy_arr], axis=1),
            })

    if len(clusters) > max_clusters:
        # Keep mix of nearest and largest clusters
        by_dist = sorted(clusters, key=lambda c: c["dist_cells"])
        keep_ids = set(id(c) for c in by_dist[: max_clusters // 2])
        rest = [c for c in clusters if id(c) not in keep_ids]
        rest.sort(key=lambda c: c["size"] / (c["dist_cells"] + 10.0), reverse=True)
        clusters = [c for c in by_dist[: max_clusters // 2]] + rest[: max_clusters - len(keep_ids)]
    return clusters


class UnifiedExploreEnv:
    def __init__(self, gt_map: np.ndarray, reachable_mask: np.ndarray, start_xy,
                 sensor_range_cells: int = SENSOR_RANGE_CELLS,
                 cell_size: float = CELL_SIZE,
                 n_rays: int = 720,
                 max_dist_m: float = 900.0,
                 max_steps: int = 260,
                 auc_dist_ref_m: float = 600.0):
        self.gt = gt_map.astype(np.uint8)
        self.reachable = reachable_mask.astype(bool)
        self.reachable_count = max(1, int(self.reachable.sum()))
        self.h, self.w = self.gt.shape
        self.cell_size = cell_size
        self.sensor_range = sensor_range_cells
        self.n_rays = n_rays
        self.max_dist_m = max_dist_m
        self.max_steps = max_steps
        self.auc_dist_ref_m = auc_dist_ref_m

        self.cx, self.cy = int(start_xy[0]), int(start_xy[1])
        self.belief = np.full((self.h, self.w), UNKNOWN, dtype=np.uint8)
        sensor_work_jit(self.cx, self.cy, self.sensor_range, self.belief, self.gt, self.n_rays, FREE, OCCUPIED, 10)
        self.belief[self.cy, self.cx] = FREE

        self.travel_dist = 0.0
        self.steps = 0
        self.explored_rate = self._calc_cov()
        self.curve = [(0.0, self.explored_rate)]
        self.milestones = {50: np.nan, 80: np.nan, 90: np.nan, 95: np.nan, 98: np.nan, 99: np.nan}
        self._update_milestones()
        self.visited_coarse = {(self.cx // 4, self.cy // 4)}
        self.revisit_steps = 0
        self.low_gain_steps = 0
        self.pose_history = [(self.cx, self.cy)]
        self.loop_count = 0

    def _calc_cov(self):
        return float(np.sum((self.belief == FREE) & self.reachable) / self.reachable_count)

    def _update_milestones(self):
        pct = self.explored_rate * 100.0
        for m in self.milestones:
            if np.isnan(self.milestones[m]) and pct >= m:
                self.milestones[m] = self.travel_dist

    def get_dist_map(self):
        return dijkstra_grid_jit((self.belief == FREE).astype(np.uint8), self.cx, self.cy)

    def move_along_path(self, path, max_step_cells: int = STEP_CELLS):
        """
        Execute along collision-free path up to max_step_cells Euclidean arc length.
        Returns (moved_dist_m, delta_cov, new_belief_diff_mask).
        """
        if not path or len(path) < 2:
            return 0.0, 0.0, np.zeros((self.h, self.w), dtype=bool)
        old_belief = self.belief.copy()
        old_cov = self.explored_rate

        acc = 0.0
        nx, ny = self.cx, self.cy
        for px, py in path[1:]:
            if self.gt[py, px] == OCCUPIED:
                break
            seg = float(np.hypot(px - nx, py - ny))
            if acc + seg > max_step_cells + 0.25 and acc > 0.0:
                break
            acc += seg
            nx, ny = px, py
            if acc >= max_step_cells:
                break

        moved_m = acc * self.cell_size
        self.cx, self.cy = int(nx), int(ny)
        self.travel_dist += moved_m
        self.steps += 1
        sensor_work_jit(self.cx, self.cy, self.sensor_range, self.belief, self.gt, self.n_rays, FREE, OCCUPIED, 10)
        self.explored_rate = self._calc_cov()
        self.curve.append((self.travel_dist, self.explored_rate))
        self._update_milestones()

        key = (self.cx // 4, self.cy // 4)
        if key in self.visited_coarse:
            self.revisit_steps += 1
        self.visited_coarse.add(key)

        delta_cov = self.explored_rate - old_cov
        if moved_m > 0 and delta_cov < 0.002:
            self.low_gain_steps += 1

        self.pose_history.append((self.cx, self.cy))
        if len(self.pose_history) >= 4:
            p1, p2, p3, p4 = self.pose_history[-1], self.pose_history[-2], self.pose_history[-3], self.pose_history[-4]
            if np.hypot(p1[0] - p3[0], p1[1] - p3[1]) <= 3 and np.hypot(p2[0] - p4[0], p2[1] - p4[1]) <= 3:
                self.loop_count += 1

        revealed = (old_belief == UNKNOWN) & (self.belief != UNKNOWN)
        return moved_m, delta_cov, revealed

    def move_to_exact(self, gx: int, gy: int):
        """Move directly to a neighboring collision-free waypoint (used by exact-grid CogniPlan baseline)."""
        gx = max(0, min(self.w - 1, int(gx)))
        gy = max(0, min(self.h - 1, int(gy)))
        if self.gt[gy, gx] == OCCUPIED:
            return 0.0, 0.0, np.zeros((self.h, self.w), dtype=bool)
        old_belief = self.belief.copy()
        old_cov = self.explored_rate
        moved_m = float(np.hypot(gx - self.cx, gy - self.cy)) * self.cell_size
        self.cx, self.cy = gx, gy
        self.travel_dist += moved_m
        self.steps += 1
        sensor_work_jit(self.cx, self.cy, self.sensor_range, self.belief, self.gt, self.n_rays, FREE, OCCUPIED, 10)
        self.explored_rate = self._calc_cov()
        self.curve.append((self.travel_dist, self.explored_rate))
        self._update_milestones()
        key = (self.cx // 4, self.cy // 4)
        if key in self.visited_coarse:
            self.revisit_steps += 1
        self.visited_coarse.add(key)
        delta_cov = self.explored_rate - old_cov
        if moved_m > 0 and delta_cov < 0.002:
            self.low_gain_steps += 1
        self.pose_history.append((self.cx, self.cy))
        if len(self.pose_history) >= 4:
            p1, p2, p3, p4 = self.pose_history[-1], self.pose_history[-2], self.pose_history[-3], self.pose_history[-4]
            if np.hypot(p1[0] - p3[0], p1[1] - p3[1]) <= 3 and np.hypot(p2[0] - p4[0], p2[1] - p4[1]) <= 3:
                self.loop_count += 1
        revealed = (old_belief == UNKNOWN) & (self.belief != UNKNOWN)
        return moved_m, delta_cov, revealed

    def compute_auc(self):
        ds = np.array([c[0] for c in self.curve], dtype=np.float64)
        rs = np.array([c[1] for c in self.curve], dtype=np.float64)
        ref = self.auc_dist_ref_m
        if ds[-1] < ref:
            ds = np.append(ds, ref)
            rs = np.append(rs, rs[-1])
        else:
            keep = ds <= ref
            ds = ds[keep]
            rs = rs[keep]
            if ds[-1] < ref:
                ds = np.append(ds, ref)
                rs = np.append(rs, np.interp(ref, [c[0] for c in self.curve], [c[1] for c in self.curve]))
        return float(trapezoid(rs, ds) / ref)

    def summary(self, done: bool, reason: str, timing_dict=None):
        n = max(1, self.steps)
        s = {
            "success": int(done),
            "termination_reason": reason,
            "travel_dist": float(self.travel_dist),
            "explored_rate": float(self.explored_rate),
            "cov_auc": self.compute_auc(),
            "steps": int(self.steps),
            "revisit_ratio": float(self.revisit_steps / n),
            "low_gain_ratio": float(self.low_gain_steps / n),
            "loop_count": int(self.loop_count),
            "dist_50": float(self.milestones[50]),
            "dist_80": float(self.milestones[80]),
            "dist_90": float(self.milestones[90]),
            "dist_95": float(self.milestones[95]),
            "dist_98": float(self.milestones[98]),
            "dist_99": float(self.milestones[99]),
        }
        if timing_dict:
            s.update(timing_dict)
        return s
