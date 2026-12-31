"""
Faithful 2D occupancy-grid reproduction of GRATE:
  Ni, Liang, He, Cao & Sartoretti,
  "GRATE: A Graph Transformer-based Deep Reinforcement Learning Approach for
  Time-Efficient Autonomous Robot Exploration", ICRA 2026 (arXiv:2509.12863).

Key characteristics matching the paper:
  - Operates on observed collision-free informative frontier graph (NO learned map predictor)
  - Hybrid Graph Transformer: local k-NN message-passing GNN + global Multi-Head Self-Attention
  - Node features: rel coords, geodesic distance, detour ratio, geometric raycast IG, IG rate,
    cluster size, graph local connectivity (mean/min neighbor dist), heading alignment, coverage
  - Reward: r_o (newly observed area/frontiers) - r_c (travel cost) + r_f (terminal completion bonus)
  - NO SpecVisNet, NO conformal calibration, NO standoff-cover, NO combinatorial tour features
"""
import argparse
import glob
import json
import math
import os
import random
import sys
import time
import warnings

warnings.filterwarnings("ignore")

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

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
    load_cogniplan_map,
    load_kth_map,
)
from unified_sim_v8 import PerturbedExploreEnvV8
from planners_baselines import select_goal_nearest

GRATE_MAX_K = 18
GRATE_FEAT_DIM = 12


class GraphTransformerBlock(nn.Module):
    """Hybrid local k-NN message-passing GNN + global Multi-Head Self-Attention."""

    def __init__(self, d_model: int = 96, n_heads: int = 4, knn: int = 4):
        super().__init__()
        self.knn = knn
        self.gnn_norm = nn.LayerNorm(d_model)
        self.gnn_msg = nn.Sequential(
            nn.Linear(d_model * 2 + 1, d_model),
            nn.SiLU(inplace=True),
            nn.Linear(d_model, d_model),
        )
        self.attn_norm = nn.LayerNorm(d_model)
        self.mha = nn.MultiheadAttention(d_model, n_heads, dropout=0.0, batch_first=True)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(inplace=True),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, x, pair_dist, valid_mask):
        # 1) Local k-NN message passing over geodesic-nearest neighbors
        B, K, D = x.shape
        h = self.gnn_norm(x)
        inf_mask = (~valid_mask).unsqueeze(1).expand(B, K, K) | (~valid_mask).unsqueeze(2).expand(B, K, K)
        d_masked = pair_dist.masked_fill(inf_mask, 1e6)
        kk = min(self.knn, K)
        nn_d, nn_idx = torch.topk(d_masked, k=kk, dim=-1, largest=False)  # (B, K, kk)
        idx_exp = nn_idx.unsqueeze(-1).expand(B, K, kk, D)
        h_src = h.unsqueeze(1).expand(B, K, K, D).gather(2, idx_exp)
        h_dst = h.unsqueeze(2).expand(B, K, kk, D)
        e_in = torch.cat([h_dst, h_src - h_dst, nn_d.clamp(max=10.0).unsqueeze(-1)], dim=-1)
        m_valid = (nn_d < 1e5).unsqueeze(-1).to(h.dtype)
        msg = (self.gnn_msg(e_in) * m_valid).sum(dim=2) / torch.clamp(m_valid.sum(dim=2), min=1.0)
        x = x + msg

        # 2) Global multi-head self-attention across all valid graph nodes
        ha = self.attn_norm(x)
        attn_out, _ = self.mha(ha, ha, ha, key_padding_mask=~valid_mask, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x * valid_mask.unsqueeze(-1).to(x.dtype)


class GRATEPolicy(nn.Module):
    """Graph Transformer DRL exploration policy (arXiv:2509.12863, ~0.24M params)."""

    def __init__(self, feat_dim: int = GRATE_FEAT_DIM, d_model: int = 96, n_heads: int = 4, n_layers: int = 2):
        super().__init__()
        self.node_enc = nn.Sequential(
            nn.Linear(feat_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(inplace=True),
            nn.Linear(d_model, d_model),
        )
        self.blocks = nn.ModuleList([
            GraphTransformerBlock(d_model=d_model, n_heads=n_heads, knn=4)
            for _ in range(n_layers)
        ])
        self.pool_w = nn.Linear(d_model, 1)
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

    def forward(self, node_feats, pair_dist, valid_mask):
        x = self.node_enc(node_feats) * valid_mask.unsqueeze(-1).to(node_feats.dtype)
        for blk in self.blocks:
            x = blk(x, pair_dist, valid_mask)
        pw = self.pool_w(x).squeeze(-1).masked_fill(~valid_mask, -1e9)
        pw = F.softmax(pw, dim=-1).unsqueeze(-1)
        g = (x * pw).sum(dim=1)
        g_exp = g.unsqueeze(1).expand_as(x)
        logits = self.actor_head(torch.cat([x, g_exp], dim=-1)).squeeze(-1).masked_fill(~valid_mask, -1e9)
        value = self.critic_head(g).squeeze(-1)
        return logits, value

    def get_action_and_value(self, node_feats, pair_dist, valid_mask, action=None, greedy=False):
        logits, value = self.forward(node_feats, pair_dist, valid_mask)
        dist = Categorical(logits=logits)
        if action is None:
            action = logits.argmax(dim=-1) if greedy else dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value


def extract_grate_obs(env, clusters, heading_vec=(0.0, 0.0)):
    unk_mask = (env.belief == UNKNOWN).astype(np.uint8)
    occ_mask = (env.belief == OCCUPIED).astype(np.uint8)
    sr = float(env.sensor_range)
    m = len(clusters)
    d_cells = np.array([float(c["dist_cells"]) for c in clusters], dtype=np.float64)
    igs = np.zeros(m, dtype=np.float64)
    for i, c in enumerate(clusters):
        fx, fy = c["xy"]
        igs[i] = compute_raycast_gain_jit(
            fx, fy, occ_mask, unk_mask, env.sensor_range,
            n_rays=36, max_collision=1, stop_on_unknown=True,
        )

    if m > GRATE_MAX_K:
        idx_near = list(np.argsort(d_cells)[:12])
        rem = [i for i in range(m) if i not in idx_near]
        idx_ig = sorted(rem, key=lambda i: -igs[i])[: GRATE_MAX_K - 12]
        keep = sorted(set(idx_near + idx_ig))
        clusters = [clusters[i] for i in keep]
        d_cells = d_cells[keep]
        igs = igs[keep]
        m = len(clusters)

    pts = np.array([c["xy"] for c in clusters], dtype=np.float64)
    diff = pts[:, None, :] - pts[None, :, :]
    pd_raw = np.hypot(diff[:, :, 0], diff[:, :, 1])
    pd_norm = np.zeros((GRATE_MAX_K, GRATE_MAX_K), dtype=np.float32)
    pd_norm[:m, :m] = np.clip(np.log1p(pd_raw / (2.0 * sr)), 0.0, 5.0).astype(np.float32)

    hx, hy = heading_vec
    h_norm = math.hypot(hx, hy)
    obs_cov = float(np.clip(env.explored_rate, 0.0, 1.0))

    nf = np.zeros((GRATE_MAX_K, GRATE_FEAT_DIM), dtype=np.float32)
    vm = np.zeros(GRATE_MAX_K, dtype=bool)
    vm[:m] = True

    for i, c in enumerate(clusters):
        fx, fy = c["xy"]
        d_euc = math.hypot(fx - env.cx, fy - env.cy)
        detour = float(np.clip(d_cells[i] / max(1.0, d_euc), 1.0, 4.0))
        rel_x = np.clip((fx - env.cx) / max(1.0, float(env.w)), -1.0, 1.0)
        rel_y = np.clip((fy - env.cy) / max(1.0, float(env.h)), -1.0, 1.0)
        d_log = np.clip(math.log1p(d_cells[i] / sr), 0.0, 4.0)
        ig_n = np.clip(igs[i] / 120.0, 0.0, 5.0)
        rate_n = np.clip((igs[i] / (d_cells[i] * CELL_SIZE + 4.0)) / 15.0, 0.0, 5.0)
        sz_n = np.clip(math.log1p(float(c.get("size", 4))) / 4.0, 0.0, 2.0)
        if m > 1:
            row = pd_raw[i]
            mean_pd = float(row.sum()) / float(m - 1)
            min_pd = float(min(row[j] for j in range(m) if j != i))
        else:
            mean_pd, min_pd = 0.0, 0.0
        cos_h = float(((fx - env.cx) * hx + (fy - env.cy) * hy) / (d_euc * h_norm)) if (h_norm > 1e-3 and d_euc > 1e-3) else 0.0
        nf[i] = np.array([
            rel_x, rel_y, d_log, detour, ig_n, rate_n, sz_n,
            np.clip(math.log1p(mean_pd / sr), 0.0, 4.0),
            np.clip(math.log1p(min_pd / sr), 0.0, 4.0),
            cos_h, obs_cov, float(m) / float(GRATE_MAX_K),
        ], dtype=np.float32)

    return nf, pd_norm, vm, clusters


def run_grate_episode(
    env, policy: GRATEPolicy, device="cpu", seed: int = 0,
    greedy: bool = True, record_curve: bool = True, record_trace: bool = False,
):
    dev = torch.device(device)
    policy.eval()
    heading_vec = (0.0, 0.0)
    traj = [(env.cx, env.cy)] if record_trace else None
    t_plan_list, t_step_list = [], []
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

        tp0 = time.perf_counter()
        nf, pd, vm, clusters = extract_grate_obs(env, clusters, heading_vec=heading_vec)
        m = len(clusters)
        if m == 1:
            goal = clusters[0]["xy"]
        else:
            with torch.no_grad():
                nf_t = torch.from_numpy(nf).unsqueeze(0).to(dev)
                pd_t = torch.from_numpy(pd).unsqueeze(0).to(dev)
                vm_t = torch.from_numpy(vm).unsqueeze(0).to(dev)
                logits, _ = policy(nf_t, pd_t, vm_t)
                if greedy:
                    idx = int(logits[0, :m].argmax().item())
                else:
                    idx = int(Categorical(logits=logits[0, :m]).sample().item())
                goal = clusters[idx]["xy"]
        tp1 = time.perf_counter()

        ox, oy = env.cx, env.cy
        path = trace_path_from_dist(dist_map, env.cx, env.cy, goal[0], goal[1])
        if len(path) < 2:
            g2 = select_goal_nearest(env, dist_map, clusters)
            path = trace_path_from_dist(dist_map, env.cx, env.cy, g2[0], g2[1])
        if len(path) < 2:
            done, reason = False, "stuck"
            break

        env.move_along_path(path, max_step_cells=STEP_CELLS)
        heading_vec = (float(env.cx - ox), float(env.cy - oy))
        if record_trace:
            traj.append((env.cx, env.cy))
        t_plan_list.append((tp1 - tp0) * 1000.0)
        t_step_list.append((time.perf_counter() - ts0) * 1000.0)

        if env.explored_rate >= 0.99:
            done, reason = True, "explored_99"
            break

    extra = {
        "reason": reason,
        "ms_step_mean": float(np.mean(t_step_list)) if t_step_list else 0.0,
        "ms_prior_mean": 0.0,
        "ms_plan_mean": float(np.mean(t_plan_list)) if t_plan_list else 0.0,
    }
    res = env.summary(done, reason, extra)
    if record_curve:
        res["curve"] = env.curve
    if record_trace:
        res["traj"] = np.array(traj, dtype=np.int32)
    return res


def _build_disjoint_maps():
    sp = json.load(open("data/splits_v5.json"))
    excluded = set(sp["val_150"]) | set(sp["test_150"]) | set(sp["holdout_150"])
    base_dir = "repos/CogniPlan/dataset/maps_train"
    room_m = [m for m in sorted(glob.glob(os.path.join(base_dir, "room", "*.png"))) if m not in excluded]
    tun_m = [m for m in sorted(glob.glob(os.path.join(base_dir, "tunnel", "*.png"))) if m not in excluded]
    out_m = [m for m in sorted(glob.glob(os.path.join(base_dir, "outdoor", "*.png"))) if m not in excluded]
    assert len((set(room_m) | set(tun_m) | set(out_m)) & excluded) == 0, "LEAKAGE!"
    return room_m, tun_m, out_m, sp["val_150"], sp["kth_dev"]


def _compute_gae(rewards, values, dones, gamma=0.99, lam=0.95):
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    last = 0.0
    for t in range(T - 1, -1, -1):
        nv = 0.0 if (t == T - 1 or dones[t] > 0.5) else values[t + 1]
        nt = 0.0 if (t == T - 1 or dones[t] > 0.5) else 1.0
        delta = rewards[t] + gamma * nv * nt - values[t]
        last = delta + gamma * lam * nt * last
        adv[t] = last
    return adv, adv + values


def _make_worker():
    import ray

    @ray.remote(num_cpus=1)
    class GRATEWorker:
        def __init__(self, wid: int, seed: int = 42):
            import os as _os
            import cv2 as _cv2
            for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
                _os.environ[_k] = "1"
            _cv2.setNumThreads(1)
            torch.set_num_threads(1)
            self.rng = random.Random(seed + wid * 1013)
            self.policy = GRATEPolicy().cpu().eval()
            self.room_m, self.tun_m, self.out_m = [], [], []

        def set_maps(self, room_m, tun_m, out_m):
            self.room_m, self.tun_m, self.out_m = room_m, tun_m, out_m

        def set_weights(self, sd):
            self.policy.load_state_dict(sd, strict=True)
            self.policy.eval()

        def collect(self, n_steps_target: int):
            nf_l, pd_l, vm_l = [], [], []
            act_l, lp_l, val_l, rew_l, done_l = [], [], [], [], []
            ep_d, ep_a, ep_ok = [], [], []
            steps = 0
            while steps < n_steps_target:
                u = self.rng.random()
                if u < 0.55:
                    mp = self.rng.choice(self.room_m)
                elif u < 0.85:
                    mp = self.rng.choice(self.tun_m)
                else:
                    mp = self.rng.choice(self.out_m)
                gt, reach, st = load_cogniplan_map(mp)
                env = PerturbedExploreEnvV8(
                    gt, reach, st, sensor_range_cells=40,
                    max_dist_m=750.0, max_steps=200, auc_dist_ref_m=600.0,
                    seed=self.rng.randint(0, 999999),
                )
                heading_vec = (0.0, 0.0)
                ep_done = False
                for _ in range(env.max_steps):
                    if env.explored_rate >= 0.99:
                        ep_done = True
                        break
                    if env.travel_dist >= env.max_dist_m:
                        break
                    dist_map = env.get_dist_map()
                    clusters = extract_frontier_clusters(env.belief, dist_map, min_cluster_size=2, max_clusters=24)
                    if not clusters:
                        ep_done = True
                        break
                    nf, pd, vm, clusters = extract_grate_obs(env, clusters, heading_vec=heading_vec)
                    m = len(clusters)
                    with torch.no_grad():
                        nf_t = torch.from_numpy(nf).unsqueeze(0)
                        pd_t = torch.from_numpy(pd).unsqueeze(0)
                        vm_t = torch.from_numpy(vm).unsqueeze(0)
                        a_t, lp_t, _, v_t = self.policy.get_action_and_value(nf_t, pd_t, vm_t, greedy=False)
                    a_idx = int(a_t.item())
                    goal = clusters[min(a_idx, m - 1)]["xy"]
                    ox, oy = env.cx, env.cy
                    path = trace_path_from_dist(dist_map, env.cx, env.cy, goal[0], goal[1])
                    if len(path) < 2:
                        g2 = select_goal_nearest(env, dist_map, clusters)
                        path = trace_path_from_dist(dist_map, env.cx, env.cy, g2[0], g2[1])
                    if len(path) < 2:
                        break
                    old_lp = env.loop_count
                    moved_m, delta_cov, revealed = env.move_along_path(path, max_step_cells=STEP_CELLS)
                    heading_vec = (float(env.cx - ox), float(env.cy - oy))
                    is_done = env.explored_rate >= 0.99
                    # GRATE reward: r_o (observed area/frontiers) - r_c (travel cost) + r_f (terminal bonus)
                    rew = (
                        1.5 * (float(revealed.sum()) / 450.0)
                        + 10.0 * float(delta_cov)
                        - 0.72 * (float(moved_m) / 3.6)
                        - 0.5 * float(env.loop_count - old_lp)
                        + (5.0 if is_done else 0.0)
                    )
                    nf_l.append(nf); pd_l.append(pd); vm_l.append(vm)
                    act_l.append(a_idx); lp_l.append(float(lp_t.item()))
                    val_l.append(float(v_t.item())); rew_l.append(float(rew)); done_l.append(float(is_done))
                    steps += 1
                    if is_done:
                        ep_done = True
                        break
                ep_d.append(float(env.travel_dist)); ep_a.append(float(env.compute_auc())); ep_ok.append(int(ep_done))
            return {
                "nf": np.stack(nf_l), "pd": np.stack(pd_l), "vm": np.stack(vm_l),
                "act": np.array(act_l, dtype=np.int64), "lp": np.array(lp_l, dtype=np.float32),
                "val": np.array(val_l, dtype=np.float32), "rew": np.array(rew_l, dtype=np.float32),
                "done": np.array(done_l, dtype=np.float32),
                "ep_d": ep_d, "ep_a": ep_a, "ep_ok": ep_ok,
            }

        def eval_item(self, item, ds, idx):
            if ds == "synth":
                gt, reach, st = load_cogniplan_map(item)
                md, ms, ar = 900.0, 260, 600.0
            else:
                gt, reach, st = load_kth_map(item["map_dir"], item["start_xy"], ds=4)
                md, ms, ar = 1600.0, 460, 1000.0
            env = PerturbedExploreEnvV8(gt, reach, st, sensor_range_cells=40, max_dist_m=md, max_steps=ms, auc_dist_ref_m=ar, seed=idx)
            return run_grate_episode(env, self.policy, device="cpu", seed=idx, greedy=True, record_curve=False)

    return GRATEWorker


def main():
    import ray

    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="runs/baseline_grate")
    ap.add_argument("--n_workers", type=int, default=6)
    ap.add_argument("--iters", type=int, default=90)
    ap.add_argument("--steps_per_worker", type=int, default=200)
    ap.add_argument("--eval_every", type=int, default=15)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=88)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    room_m, tun_m, out_m, val_syn, val_kth = _build_disjoint_maps()
    print(f"[GRATE] disjoint maps: room={len(room_m)} tun={len(tun_m)} out={len(out_m)} | val={len(val_syn)} kth_dev={len(val_kth)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = GRATEPolicy().to(device)
    print(f"[GRATE] params = {sum(p.numel() for p in policy.parameters())/1e6:.3f}M", flush=True)
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-4)

    ray.init(ignore_reinit_error=True, log_to_driver=False)
    W = _make_worker()
    workers = [W.remote(i, args.seed) for i in range(args.n_workers)]
    rm_r, tm_r, om_r = ray.put(room_m), ray.put(tun_m), ray.put(out_m)
    ray.get([w.set_maps.remote(rm_r, tm_r, om_r) for w in workers])

    best_score = float("inf")
    for it in range(1, args.iters + 1):
        t0 = time.perf_counter()
        sd_ref = ray.put({k: v.cpu() for k, v in policy.state_dict().items()})
        ray.get([w.set_weights.remote(sd_ref) for w in workers])
        batches = ray.get([w.collect.remote(args.steps_per_worker) for w in workers])

        nfs, pds, vms, acts, lps, advs, rets = [], [], [], [], [], [], []
        ep_d, ep_a, ep_ok = [], [], []
        for b in batches:
            adv_b, ret_b = _compute_gae(b["rew"], b["val"], b["done"])
            nfs.append(b["nf"]); pds.append(b["pd"]); vms.append(b["vm"])
            acts.append(b["act"]); lps.append(b["lp"]); advs.append(adv_b); rets.append(ret_b)
            ep_d.extend(b["ep_d"]); ep_a.extend(b["ep_a"]); ep_ok.extend(b["ep_ok"])

        nf_t = torch.from_numpy(np.concatenate(nfs)).to(device)
        pd_t = torch.from_numpy(np.concatenate(pds)).to(device)
        vm_t = torch.from_numpy(np.concatenate(vms)).to(device)
        act_t = torch.from_numpy(np.concatenate(acts)).to(device)
        lp_old = torch.from_numpy(np.concatenate(lps)).to(device)
        adv_t = torch.from_numpy(np.concatenate(advs)).to(device)
        ret_t = torch.from_numpy(np.concatenate(rets)).to(device)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-6)

        N = nf_t.size(0)
        frac = 1.0 - (it - 1) / float(max(1, args.iters))
        for pg in opt.param_groups:
            pg["lr"] = args.lr * (0.25 + 0.75 * frac)
        ent_coef = 0.014 * frac + 0.002 * (1.0 - frac)

        policy.train()
        vls, ents = [], []
        for _ in range(4):
            perm = torch.randperm(N, device=device)
            for s in range(0, N, 128):
                idx = perm[s : s + 128]
                _, lp, ent, val = policy.get_action_and_value(nf_t[idx], pd_t[idx], vm_t[idx], action=act_t[idx])
                ratio = torch.exp(lp - lp_old[idx])
                pg1 = ratio * adv_t[idx]
                pg2 = torch.clamp(ratio, 0.8, 1.2) * adv_t[idx]
                p_loss = -torch.min(pg1, pg2).mean()
                v_loss = 0.5 * F.mse_loss(val, ret_t[idx])
                loss = p_loss + 0.5 * v_loss - ent_coef * ent.mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                opt.step()
                vls.append(float(v_loss.item())); ents.append(float(ent.mean().item()))

        dt = time.perf_counter() - t0
        if it == 1 or it % 5 == 0:
            print(f"[GRATE] it {it:03d}/{args.iters} ({dt:.1f}s) N={N} | OK={np.mean(ep_ok):.2f} D={np.mean(ep_d):.1f} AUC={np.mean(ep_a):.4f} | ent={np.mean(ents):.3f} vl={np.mean(vls):.2f}", flush=True)

        if it == 1 or it % args.eval_every == 0 or it == args.iters:
            sd_ref = ray.put({k: v.cpu() for k, v in policy.state_dict().items()})
            ray.get([w.set_weights.remote(sd_ref) for w in workers])
            res_v = ray.get([workers[i % args.n_workers].eval_item.remote(p, "synth", i) for i, p in enumerate(val_syn)])
            res_k = ray.get([workers[i % args.n_workers].eval_item.remote(p, "kth", i) for i, p in enumerate(val_kth)])
            v_ok = int(sum(r["success"] for r in res_v))
            v_d = float(np.mean([r["travel_dist"] for r in res_v]))
            v_d90 = float(np.mean([r["dist_90"] if r["dist_90"] > 0 else r["travel_dist"] for r in res_v]))
            v_auc = float(np.mean([r["cov_auc"] for r in res_v]))
            v_lp = int(sum(r["loop_count"] for r in res_v))
            k_ok = int(sum(r["success"] for r in res_k))
            k_d = float(np.mean([r["travel_dist"] for r in res_k]))
            k_cov = float(np.mean([r["explored_rate"] for r in res_k]))
            k_lp = int(sum(r["loop_count"] for r in res_k))
            score = v_d + (150 - v_ok) * 5.0 - v_auc * 150.0 + (15 - k_ok) * 15.0 + k_d * 0.05
            print(f"  >>> EVAL it {it:03d} | val_150: Ok={v_ok}/150 Mean={v_d:.2f} d90={v_d90:.1f} AUC={v_auc:.4f} Lp={v_lp} | kth_dev: Ok={k_ok}/15 Mean={k_d:.1f} Cov={k_cov:.3f} Lp={k_lp} | score={score:.2f}", flush=True)
            if score < best_score:
                best_score = score
                torch.save({"model": policy.state_dict(), "it": it, "score": score, "val_mean": v_d, "val_auc": v_auc, "kth_ok": k_ok}, os.path.join(args.out_dir, "best.pt"))
                print(f"  *** NEW BEST GRATE -> best.pt (score={score:.2f}) ***", flush=True)

    ray.shutdown()


if __name__ == "__main__":
    main()
