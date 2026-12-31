import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unified_sim import (
    CELL_SIZE,
    FREE,
    OCCUPIED,
    UNKNOWN,
    STEP_CELLS,
    extract_frontier_clusters,
    trace_path_from_dist,
    compute_raycast_gain_jit,
    compute_prob_raycast_gain_jit,
)
from car_flow_v2 import _is_near_visited, _would_reverse_recent
from car_flow_v5 import (
    _get_ray_dirs,
    _pairwise_dijkstra_coarse_jit,
    _extract_fp_sparse_list_jit,
    _select_standoff_viewpoint_fast,
    viewpoint_overlap_merge_sparse,
)
from car_flow_v7 import _count_free_jit, _build_cost_coarse_2x_jit
from probe_ray_calib_v8 import _corr_prob_raycast_jit, _corr_pipe_gain_jit
from specvis_planner_v8 import _denoise_2pass_jit, ConformalLocalCalibrator
from planners_baselines import select_goal_nearest

MAX_K = 20
NODE_FEAT_DIM = 18
GLOBAL_CTX_DIM = 5


class EdgeBiasedAttnBlock(nn.Module):
    """Pre-LN Multi-Head Graph Attention block with additive geodesic distance edge bias."""
    def __init__(self, d_model: int = 96, n_heads: int = 4, ffn_dim: int = 192):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.proj = nn.Linear(d_model, d_model)
        self.edge_mlp = nn.Sequential(
            nn.Linear(1, 16),
            nn.SiLU(inplace=True),
            nn.Linear(16, n_heads),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.SiLU(inplace=True),
            nn.Linear(ffn_dim, d_model),
        )

    def forward(self, x: torch.Tensor, pair_dist_norm: torch.Tensor, mask: torch.Tensor):
        # x: (B, K, D), pair_dist_norm: (B, K, K), mask: (B, K) bool (True=valid)
        B, K, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, K, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, K, dh)
        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        bias = self.edge_mlp(pair_dist_norm.unsqueeze(-1)).permute(0, 3, 1, 2)  # (B, H, K, K)
        attn = attn + bias
        key_invalid = ~mask[:, None, None, :]  # (B, 1, 1, K)
        attn = attn.masked_fill(key_invalid, -1e9)
        w = F.softmax(attn, dim=-1)
        out = torch.matmul(w, v).transpose(1, 2).reshape(B, K, D)
        x = x + self.proj(out)
        x = x + self.ffn(self.norm2(x))
        x = x * mask.unsqueeze(-1).to(x.dtype)
        return x


class FrontierAttnPolicy(nn.Module):
    """
    Lightweight Scale-Invariant Frontier-Graph Attention Actor-Critic (~0.18M params).
    Selects the next Standoff-Cover frontier viewpoint directly maximizing cumulative
    newly-explored map area, early coverage speed, and path efficiency.
    """
    def __init__(self, node_dim: int = NODE_FEAT_DIM, global_dim: int = GLOBAL_CTX_DIM,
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

    def forward(self, node_feats: torch.Tensor, pair_dist_norm: torch.Tensor,
                global_ctx: torch.Tensor, valid_mask: torch.Tensor):
        # node_feats: (B, K, 18), pair_dist_norm: (B, K, K), global_ctx: (B, 5), valid_mask: (B, K) bool
        B, K, _ = node_feats.shape
        g_exp = global_ctx.unsqueeze(1).expand(B, K, -1)
        x = self.node_enc(torch.cat([node_feats, g_exp], dim=-1))
        x = x * valid_mask.unsqueeze(-1).to(x.dtype)
        for blk in self.layers:
            x = blk(x, pair_dist_norm, valid_mask)
        # Masked attention pooling for global graph summary
        pw = self.pool_score(x).squeeze(-1).masked_fill(~valid_mask, -1e9)
        pw = F.softmax(pw, dim=-1).unsqueeze(-1)  # (B, K, 1)
        g_pool = (x * pw).sum(dim=1)  # (B, D)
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


class FrontierWorkspace:
    """Reusable per-episode scratch buffers for fast (<3ms) feature extraction."""
    def __init__(self, h: int, w: int, sensor_range: int, coarse_stride: int = 2):
        self.h, self.w = h, w
        self.cs = coarse_stride
        self.ch = (h + coarse_stride - 1) // coarse_stride
        self.cw = (w + coarse_stride - 1) // coarse_stride
        n_c = self.ch * self.cw
        self.base_buf = np.zeros(n_c, dtype=np.float32)
        self.cand_buf = np.zeros(n_c, dtype=np.float32)
        self.touched_b = np.empty(48 * sensor_range + 64, dtype=np.int32)
        self.touched_c = np.empty(48 * sensor_range + 64, dtype=np.int32)
        self.c_coarse = np.empty((self.ch, self.cw), dtype=np.float32)
        self.dist_buf = np.zeros((self.ch, self.cw), dtype=np.float32)
        self.stamp_buf = np.zeros((self.ch, self.cw), dtype=np.int32)
        heap_cap = n_c * 3 + 32
        self.heap_d = np.empty(heap_cap, dtype=np.float32)
        self.heap_y = np.empty(heap_cap, dtype=np.int32)
        self.heap_x = np.empty(heap_cap, dtype=np.int32)
        self.cos36, self.sin36 = _get_ray_dirs(36)
        self.seen_buf = np.zeros(h * w, dtype=np.uint8)
        self.touched_pipe = np.empty(h * w, dtype=np.int32)


def extract_frontier_graph_obs(
    env, dist_map, clusters, bel_plan, p_cal, tau_t, r_free_obs, n_free_obs,
    ws: FrontierWorkspace, prev_goal=None, heading_vec=(0.0, 0.0),
    use_prior: bool = True, use_viewpoint: bool = True,
    eta_capture: float = 0.65, theta_marg: float = 0.58, max_so_frac: float = 0.85,
    ray_pow: float = 0.22, occ_thr: float = 0.40, stagnation_steps: int = 0,
):
    """
    Extracts scale-invariant Standoff-Cover frontier candidates (K <= MAX_K) and their
    18D node features, normalized pairwise geodesic distance matrix, 5D global context,
    and validity mask. Zero GT leakage.
    Returns (obs_dict, vp_xy, clusters_kept, vp_dist).
    """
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
            vois[i] = max(0.5, eu_c + 3.0 * ev_c)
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
            vp_xy[i] = vxy
            vp_dist[i] = vd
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

    # Cap to MAX_K by combining nearest + highest VoI
    if m > MAX_K:
        idx_near = list(np.argsort(vp_dist)[:12])
        rem = [i for i in range(m) if i not in idx_near]
        idx_voi = sorted(rem, key=lambda i: -vois[i])[: (MAX_K - len(idx_near))]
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

    # Pairwise geodesic distances on fast 2x coarse grid (SENTINEL = -1.0!)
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
    # Replace any unreachable sentinel with fallback Euclidean proxy
    for i in range(m):
        for j in range(m):
            if pair_dist[i, j] < 0.0:
                pair_dist[i, j] = float(np.hypot(vp_xy[i][0] - vp_xy[j][0], vp_xy[i][1] - vp_xy[j][1])) * 1.25

    # Proximity ranks
    rank_d = np.empty(m, dtype=np.float64)
    order_d = np.argsort(vp_dist)
    for rk, idx in enumerate(order_d):
        rank_d[idx] = float(rk) / float(max(1, m - 1))

    hx, hy = heading_vec
    h_norm = math.hypot(hx, hy)

    node_feats = np.zeros((MAX_K, NODE_FEAT_DIM), dtype=np.float32)
    pair_norm = np.zeros((MAX_K, MAX_K), dtype=np.float32)
    valid_mask = np.zeros(MAX_K, dtype=bool)
    valid_mask[:m] = True

    pair_norm[:m, :m] = np.clip(pair_dist / (2.0 * sr), 0.0, 10.0).astype(np.float32)

    for i in range(m):
        vx, vy = vp_xy[i]
        d_rob = float(vp_dist[i])
        d_m = d_rob * CELL_SIZE
        d_euc = float(math.hypot(vx - env.cx, vy - env.cy))
        detour = float(np.clip(d_rob / max(1.0, d_euc), 1.0, 4.0))

        # Local patch uncertainty around viewpoint
        y0, y1 = max(0, vy - 10), min(env.h, vy + 11)
        x0, x1 = max(0, vx - 10), min(env.w, vx + 11)
        um = unk_mask[y0:y1, x0:x1] == 1
        loc_unc = float(var_map[y0:y1, x0:x1][um].sum()) if (use_prior and um.any()) else 0.0

        # Deduplicated pathwise visibility gain along path from robot to v_i
        if use_prior:
            path_i = trace_path_from_dist(dist_map, env.cx, env.cy, vx, vy)
            if len(path_i) >= 2:
                wps = path_i[::STEP_CELLS]
                if wps[-1] != path_i[-1]:
                    wps.append(path_i[-1])
                if len(wps) > 7:
                    idxs = np.linspace(0, len(wps) - 1, 7, dtype=int)
                    wps = [wps[j] for j in idxs]
                wx = np.array([p[0] for p in wps], dtype=np.int32)
                wy = np.array([p[1] for p in wps], dtype=np.int32)
            else:
                wx = np.array([vx], dtype=np.int32)
                wy = np.array([vy], dtype=np.int32)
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
        two_step = (d_rob + min_pd) / sr

        if h_norm > 1e-3 and d_euc > 1e-3:
            cos_h = float(((vx - env.cx) * hx + (vy - env.cy) * hy) / (d_euc * h_norm))
        else:
            cos_h = 0.0
        near_prev = float(math.exp(-math.hypot(vx - prev_goal[0], vy - prev_goal[1]) / 8.0)) if prev_goal is not None else 0.0

        node_feats[i] = np.array([
            np.clip(d_rob / sr, 0.0, 8.0),
            np.clip(d_euc / sr, 0.0, 8.0),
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
            np.clip(mean_pd / sr, 0.0, 8.0),
            np.clip(min_pd / sr, 0.0, 8.0),
            np.clip(two_step, 0.0, 12.0),
            cos_h,
            near_prev,
        ], dtype=np.float32)

    if use_prior:
        pu = p_cal[unk_mask == 1]
        rem_mass = float(pu[pu >= 0.40].sum()) if pu.size > 0 else 0.0
        rem_frac = rem_mass / (float(n_free_obs) + rem_mass + 1.0)
    else:
        rem_frac = 0.0

    global_ctx = np.array([
        float(r_free_obs),
        float(tau_t),
        float(m) / float(MAX_K),
        float(math.log1p(n_free_obs) / 10.0),
        float(np.clip(rem_frac, 0.0, 1.0)),
    ], dtype=np.float32)

    obs = {
        "node_feats": node_feats,
        "pair_dist_norm": pair_norm,
        "global_ctx": global_ctx,
        "valid_mask": valid_mask,
    }
    return obs, vp_xy, clusters, vp_dist, vois


def run_specvis_rl_episode(
    env, predictor, policy: FrontierAttnPolicy, cfg: dict,
    device="cpu", seed: int = 0, greedy: bool = True,
    record_curve: bool = False, record_trace: bool = False, snapshot_cov: float = None,
):
    """Unified closed-loop evaluation runner for SpecVis-RL (and all RL ablations)."""
    import time
    use_prior = bool(cfg.get("use_prior", True))
    use_calib = bool(cfg.get("use_calib", True))
    use_viewpoint = bool(cfg.get("use_viewpoint", True))
    use_rl = bool(cfg.get("use_rl", True))
    eta_loc = float(cfg.get("eta_loc", 0.50))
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
        bel_plan = env.belief
        if use_calib:
            bel_den, n_specks, n_free_obs = _denoise_2pass_jit(env.belief, FREE, OCCUPIED, UNKNOWN, 5, 6)
            if n_specks >= 10 and n_free_obs >= 300 and float(n_specks) >= 0.0014 * float(n_free_obs):
                bel_plan = bel_den; noisy_mode = True
        else:
            n_free_obs = _count_free_jit(env.belief, FREE)

        clusters = extract_frontier_clusters(
            bel_plan, dist_map, min_cluster_size=(4 if noisy_mode else 2),
            max_clusters=(18 if noisy_mode else 24),
        )
        if not clusters and bel_plan is not env.belief:
            clusters = extract_frontier_clusters(env.belief, dist_map, min_cluster_size=2, max_clusters=24)
            bel_plan = env.belief; noisy_mode = False
        if not clusters:
            done, reason = True, "no_frontier"; break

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
        r_anc = float(calib.history_r_free[-1])
        if snapshot_cov is not None and mid_snap is None and env.explored_rate >= snapshot_cov:
            mid_snap = {
                "step": int(step_idx), "belief": env.belief.copy(),
                "p_raw": p_raw.copy(), "p_cal": p_cal.copy(),
                "tau": float(tau_t), "bias": float(calib.bias),
                "r_free": r_anc, "cov": float(env.explored_rate),
            }

        obs, vp_xy, clusters, vp_dist, vois = extract_frontier_graph_obs(
            env, dist_map, clusters, bel_plan, p_cal, tau_t, r_anc, n_free_obs, ws,
            prev_goal=prev_goal, heading_vec=heading_vec,
            use_prior=use_prior, use_viewpoint=use_viewpoint,
            eta_capture=eta_capture, theta_marg=theta_marg, max_so_frac=max_so_frac,
            ray_pow=ray_pow, occ_thr=occ_thr, stagnation_steps=stagnation_steps,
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
                if greedy:
                    order = torch.argsort(logits[0, :m], descending=True).cpu().tolist()
                else:
                    a = Categorical(logits=logits[0, :m]).sample().item()
                    order = [a] + [i for i in range(m) if i != a]
        else:
            # Non-RL fallback ablation: greedy efficiency rate (VoI / (d + 4))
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
