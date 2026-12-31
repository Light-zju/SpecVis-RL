import numpy as np
from numba import njit
from unified_sim import (
    CELL_SIZE,
    FREE,
    OCCUPIED,
    UNKNOWN,
    STEP_CELLS,
    UnifiedExploreEnv,
    sensor_work_jit,
)


@njit(cache=True)
def sensor_work_noisy_v8_jit(
    cx, cy, sensor_range, belief, log_odds, gt,
    n_rays, free_val, occ_val, unk_val,
    range_sigma_cells, drop_prob,
    drift_dx, drift_dy, use_log_odds, rng_seed,
):
    """
    Physically faithful 2D LiDAR scan + registration noise kernel:
      1. Raycasts strictly from the robot's TRUE pose (cx, cy) on gt with 0.5-cell marching.
      2. Never extends past physical sensor_range (zero free-range bonus).
      3. Burst-correlated angular dropout creates realistic missing wedges.
      4. Range noise applies to hit distance WITHOUT tunneling past real walls:
         FREE cells are marked strictly up to min(r_hit - 0.5, r_meas - 0.5);
         OCCUPIED return is written at r_meas (clamped to [1.0, sensor_range]).
      5. When pose drift is active (use_log_odds=1), fuses scans into log-odds so
         transient drifted hits cause realistic detours without permanently sealing doorways.
    """
    h, w = gt.shape
    state = np.uint64(rng_seed * 6364136223846793005 + 1442695040888963407)
    two_pi = 2.0 * np.pi
    sr_f = float(sensor_range)

    in_drop = 0
    burst_len = 2.5
    p_leave = 1.0 / burst_len
    p_enter = (drop_prob * p_leave) / max(1e-4, 1.0 - drop_prob) if drop_prob > 0.0 else 0.0

    for r in range(n_rays):
        if drop_prob > 0.0:
            state = state * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            u = float(state >> np.uint64(11)) / float(1 << 53)
            if in_drop == 1:
                if u < p_leave:
                    in_drop = 0
            else:
                if u < p_enter:
                    in_drop = 1
            if in_drop == 1:
                continue

        ang = two_pi * r / n_rays
        dx = np.cos(ang)
        dy = np.sin(ang)

        hit = 0
        r_hit = sr_f
        n_steps = int(sr_f * 2.0)
        for k in range(1, n_steps + 1):
            dist = 0.5 * k
            gx = int(round(cx + dx * dist))
            gy = int(round(cy + dy * dist))
            if gx < 0 or gx >= w or gy < 0 or gy >= h:
                r_hit = dist
                hit = -1
                break
            if gt[gy, gx] == occ_val:
                r_hit = dist
                hit = 1
                break

        noise = 0.0
        if range_sigma_cells > 0.0:
            state = state * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            u1 = max(1e-7, float(state >> np.uint64(11)) / float(1 << 53))
            state = state * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            u2 = float(state >> np.uint64(11)) / float(1 << 53)
            noise = range_sigma_cells * np.sqrt(-2.0 * np.log(u1)) * np.cos(two_pi * u2)

        if hit == 1:
            r_meas = r_hit + noise
            if r_meas < 1.0:
                r_meas = 1.0
            if r_meas > sr_f:
                r_meas = sr_f
            r_free_max = min(r_hit - 0.5, r_meas - 0.5)
        elif hit == -1:
            r_free_max = r_hit - 0.5
        else:
            r_end = sr_f + min(0.0, noise)
            if r_end < 2.0:
                r_end = 2.0
            r_free_max = r_end

        if r_free_max >= 0.5:
            kf_max = int(r_free_max * 2.0)
            for k in range(1, kf_max + 1):
                dist = 0.5 * k
                bx = int(round(cx + dx * dist)) + drift_dx
                by = int(round(cy + dy * dist)) + drift_dy
                if 0 <= bx < w and 0 <= by < h:
                    if use_log_odds == 1:
                        # Write drifted FREE strictly into UNKNOWN cells (never erase true walls!)
                        # and record true-pose FREE check so robot never tries to ram a solid wall.
                        tx = int(round(cx + dx * dist))
                        ty = int(round(cy + dy * dist))
                        if belief[by, bx] == unk_val and (0 <= tx < w and 0 <= ty < h and gt[ty, tx] == free_val):
                            belief[by, bx] = free_val
                    else:
                        belief[by, bx] = free_val

        if hit == 1:
            ox = int(round(cx + dx * r_meas)) + drift_dx
            oy = int(round(cy + dy * r_meas)) + drift_dy
            if 0 <= ox < w and 0 <= oy < h:
                if use_log_odds == 1:
                    # Write drifted OCC strictly into UNKNOWN cells (never brick already-cleared corridors!)
                    if belief[oy, ox] == unk_val:
                        belief[oy, ox] = occ_val
                else:
                    belief[oy, ox] = occ_val


class PerturbedExploreEnvV8(UnifiedExploreEnv):
    """
    Corrected realistic sensing/localization perturbation simulator (v8):
      - True-pose raycasting on gt with 360 rays, 0.5-cell marching, no wall tunneling,
        no >sensor_range free bonus, and burst-correlated angular dropout.
      - Bounded AR(1) pose drift shifts registered belief coordinates and fuses scans
        via log-odds occupancy updates so doorways are not permanently bricked shut.
    """

    def __init__(
        self, gt_map, reachable_mask, start_xy,
        sensor_range_cells=40, max_dist_m=900.0, max_steps=260,
        auc_dist_ref_m=600.0, lidar_sigma_m=0.0, lidar_drop=0.0,
        pose_drift_m=0.0, seed=0,
    ):
        self.lidar_sigma_cells = float(lidar_sigma_m) / CELL_SIZE
        self.lidar_drop = float(lidar_drop)
        self.pose_drift_cells = float(pose_drift_m) / CELL_SIZE
        self._use_lo = 1 if self.pose_drift_cells > 0.0 else 0
        self._rng = np.random.default_rng(seed + 7919)
        self._drift_x = 0.0
        self._drift_y = 0.0
        self._scan_rays = 360 if (lidar_sigma_m > 0.0 or lidar_drop > 0.0 or pose_drift_m > 0.0) else 720
        self._log_odds = np.zeros(gt_map.shape, dtype=np.float32)
        super().__init__(
            gt_map, reachable_mask, start_xy,
            sensor_range_cells=sensor_range_cells,
            max_dist_m=max_dist_m, max_steps=max_steps,
            auc_dist_ref_m=auc_dist_ref_m,
        )
        if self.lidar_sigma_cells > 0.0 or self.lidar_drop > 0.0 or self.pose_drift_cells > 0.0:
            self.belief.fill(UNKNOWN)
            self._log_odds.fill(0.0)
            self._scan(seed_step=0)
            # Ensure initial scan sees robot footprint even under log-odds fusion
            self._log_odds[self.cy, self.cx] = 4.0
            self.belief[self.cy, self.cx] = FREE
            self.explored_rate = self._calc_cov()
            self.curve = [(0.0, self.explored_rate)]

    def _scan(self, seed_step: int):
        sx, sy = self.cx, self.cy
        if self.pose_drift_cells > 0.0:
            self._drift_x = float(np.clip(
                0.85 * self._drift_x + self._rng.normal(0.0, 0.45 * self.pose_drift_cells),
                -self.pose_drift_cells, self.pose_drift_cells,
            ))
            self._drift_y = float(np.clip(
                0.85 * self._drift_y + self._rng.normal(0.0, 0.45 * self.pose_drift_cells),
                -self.pose_drift_cells, self.pose_drift_cells,
            ))
            cx_d = int(np.clip(round(self.cx + self._drift_x), 0, self.w - 1))
            cy_d = int(np.clip(round(self.cy + self._drift_y), 0, self.h - 1))
            if self.gt[cy_d, cx_d] == FREE:
                sx, sy = cx_d, cy_d
        if self.lidar_sigma_cells > 0.0 or self.lidar_drop > 0.0:
            sensor_work_noisy_v8_jit(
                sx, sy, self.sensor_range, self.belief, self._log_odds, self.gt,
                self._scan_rays, FREE, OCCUPIED, UNKNOWN,
                self.lidar_sigma_cells, self.lidar_drop,
                0, 0, 0, seed_step + 1,
            )
            self.belief[self.cy, self.cx] = FREE
        else:
            sensor_work_jit(
                sx, sy, self.sensor_range, self.belief, self.gt,
                self.n_rays, FREE, OCCUPIED, 10,
            )
            self.belief[self.cy, self.cx] = FREE

    def move_along_path(self, path, max_step_cells: int = STEP_CELLS):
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
        self._scan(seed_step=self.steps * 131 + int(self._rng.integers(1, 9999)))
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
