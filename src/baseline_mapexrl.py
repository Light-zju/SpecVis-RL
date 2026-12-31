"""
Faithful 2D occupancy-grid reproduction of MapExRL:
  Harutyunyan, Moon, Kim, Ho, Hung & Scherer,
  "MapExRL: Human-Inspired Indoor Exploration with Predicted Environment Context
  and Reinforcement Learning", ICAR 2025 / ICRA 2025 Workshop (arXiv:2503.01548).

Key characteristics matching the paper:
  - Uses WGAN global map predictions (mean occupancy + pixelwise variance)
  - 4-layer CNN visual encoder over downsampled [free, occ, p_mean, var, pos] -> 128-d
  - Frontier-based discrete action space (K=16 raw frontiers)
  - Features: rel coords, geodesic distance, remaining budget ratio, MapEx predicted
    visibility gain, prediction variance, multi-heuristic scores (nearest/IG/IG-rate)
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

import cv2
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
    compute_prob_raycast_gain_jit,
    load_cogniplan_map,
    load_kth_map,
)
from unified_sim_v8 import PerturbedExploreEnvV8
from planners_baselines import WGANPredictorWrapper, select_goal_nearest

MAPEXRL_MAX_K = 16
MAPEXRL_FEAT_DIM = 12
MAPEXRL_IMG_SZ = 64


class MapExRLPolicy(nn.Module):
    """CNN visual encoder + MLP frontier scorer (arXiv:2503.01548, ~0.22M params)."""

    def __init__(self, feat_dim: int = MAPEXRL_FEAT_DIM, ctx_dim: int = 128, hidden: int = 128):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(5, 16, kernel_size=4, stride=2, padding=1),  # 32x32
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1),  # 16x16
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # 8x8
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1),  # 4x4
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, ctx_dim),
            nn.LayerNorm(ctx_dim),
            nn.SiLU(inplace=True),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(feat_dim + ctx_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.SiLU(inplace=True),
        )
        self.actor_head = nn.Linear(hidden, 1)
        self.critic_head = nn.Sequential(
            nn.Linear(ctx_dim + hidden, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, img, node_feats, valid_mask):
        ctx = self.cnn(img)  # (B, ctx_dim)
        B, K, _ = node_feats.shape
        ctx_exp = ctx.unsqueeze(1).expand(B, K, -1)
        h = self.node_mlp(torch.cat([node_feats, ctx_exp], dim=-1))
        logits = self.actor_head(h).squeeze(-1).masked_fill(~valid_mask, -1e9)
        w = valid_mask.unsqueeze(-1).to(h.dtype)
        h_pool = (h * w).sum(dim=1) / torch.clamp(w.sum(dim=1), min=1.0)
        value = self.critic_head(torch.cat([ctx, h_pool], dim=-1)).squeeze(-1)
        return logits, value

    def get_action_and_value(self, img, node_feats, valid_mask, action=None, greedy=False):
        logits, value = self.forward(img, node_feats, valid_mask)
        dist = Categorical(logits=logits)
        if action is None:
            action = logits.argmax(dim=-1) if greedy else dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value


def _build_mapexrl_img(env, p_mean, var_map):
    h, w = env.h, env.w
    obs_free = (env.belief == FREE).astype(np.float32)
    obs_occ = (env.belief == OCCUPIED).astype(np.float32)
    pos = np.zeros((h, w), dtype=np.float32)
    y0, y1 = max(0, env.cy - 3), min(h, env.cy + 4)
    x0, x1 = max(0, env.cx - 3), min(w, env.cx + 4)
    pos[y0:y1, x0:x1] = 1.0

    sz = (MAPEXRL_IMG_SZ, MAPEXRL_IMG_SZ)
    ch0 = cv2.resize(obs_free, sz, interpolation=cv2.INTER_AREA)
    ch1 = cv2.resize(obs_occ, sz, interpolation=cv2.INTER_AREA)
    ch2 = cv2.resize(p_mean, sz, interpolation=cv2.INTER_AREA)
    ch3 = cv2.resize(np.clip(var_map * 4.0, 0.0, 1.0), sz, interpolation=cv2.INTER_AREA)
    ch4 = cv2.resize(pos, sz, interpolation=cv2.INTER_AREA)
    return np.stack([ch0, ch1, ch2, ch3, ch4], axis=0).astype(np.float32)


def extract_mapexrl_obs(env, clusters, p_mean, s_bin):
    unk_mask = (env.belief == UNKNOWN).astype(np.uint8)
    if s_bin is not None and s_bin.ndim == 3 and s_bin.shape[0] > 1:
        var_map = np.var(s_bin, axis=0).astype(np.float32)
    else:
        var_map = (p_mean * (1.0 - p_mean)).astype(np.float32)

    img = _build_mapexrl_img(env, p_mean, var_map)
    m = len(clusters)
    sr = float(env.sensor_range)
    d_cells = np.array([float(c["dist_cells"]) for c in clusters], dtype=np.float64)
    exp_unk = np.zeros(m, dtype=np.float64)
    exp_var = np.zeros(m, dtype=np.float64)
    for i, c in enumerate(clusters):
        fx, fy = c["xy"]
        eu, ev = compute_prob_raycast_gain_jit(fx, fy, p_mean, unk_mask, env.sensor_range, n_rays=36)
        exp_unk[i] = eu
        exp_var[i] = ev

    # MapExRL keeps top-K raw frontiers mixing nearest & highest-IG
    if m > MAPEXRL_MAX_K:
        idx_near = list(np.argsort(d_cells)[:10])
        rem = [i for i in range(m) if i not in idx_near]
        idx_ig = sorted(rem, key=lambda i: -(exp_unk[i] + 3.0 * exp_var[i]))[: MAPEXRL_MAX_K - 10]
        keep = sorted(set(idx_near + idx_ig))
        clusters = [clusters[i] for i in keep]
        d_cells = d_cells[keep]
        exp_unk = exp_unk[keep]
        exp_var = exp_var[keep]
        m = len(clusters)

    ig_total = exp_unk + 3.0 * exp_var
    ig_rate = ig_total / (d_cells * CELL_SIZE + 4.0)
    rk_near = np.empty(m, dtype=np.float32)
    rk_ig = np.empty(m, dtype=np.float32)
    rk_rate = np.empty(m, dtype=np.float32)
    denom = float(max(1, m - 1))
    for rk, idx in enumerate(np.argsort(d_cells)):
        rk_near[idx] = float(rk) / denom
    for rk, idx in enumerate(np.argsort(-ig_total)):
        rk_ig[idx] = float(rk) / denom
    for rk, idx in enumerate(np.argsort(-ig_rate)):
        rk_rate[idx] = float(rk) / denom

    budget_ratio = float(np.clip((env.max_dist_m - env.travel_dist) / max(1.0, env.max_dist_m), 0.0, 1.0))
    obs_cov = float(np.clip(env.explored_rate, 0.0, 1.0))

    node_feats = np.zeros((MAPEXRL_MAX_K, MAPEXRL_FEAT_DIM), dtype=np.float32)
    valid_mask = np.zeros(MAPEXRL_MAX_K, dtype=bool)
    valid_mask[:m] = True

    for i, c in enumerate(clusters):
        fx, fy = c["xy"]
        rel_x = np.clip((fx - env.cx) / max(1.0, float(env.w)), -1.0, 1.0)
        rel_y = np.clip((fy - env.cy) / max(1.0, float(env.h)), -1.0, 1.0)
        d_norm = np.clip(math.log1p(d_cells[i] / sr), 0.0, 4.0)
        ig_n = np.clip(exp_unk[i] / 250.0, 0.0, 5.0)
        var_n = np.clip(exp_var[i] / 50.0, 0.0, 5.0)
        rate_n = np.clip(ig_rate[i] / 30.0, 0.0, 5.0)
        sz_n = np.clip(math.log1p(float(c.get("size", 4))) / 4.0, 0.0, 2.0)
        node_feats[i] = np.array([
            rel_x, rel_y, d_norm, ig_n, var_n, rate_n, sz_n,
            rk_near[i], rk_ig[i], rk_rate[i], budget_ratio, obs_cov,
        ], dtype=np.float32)

    return img, node_feats, valid_mask, clusters


def run_mapexrl_episode(
    env, wgan_pred, policy: MapExRLPolicy, device="cpu", seed: int = 0,
    greedy: bool = True, record_curve: bool = True, record_trace: bool = False,
):
    dev = torch.device(device)
    policy.eval()
    traj = [(env.cx, env.cy)] if record_trace else None
    t_prior_list, t_plan_list, t_step_list = [], [], []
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
        p_mean, _, s_bin = wgan_pred.predict_arbitrary_map(
            env.belief, (env.cx, env.cy), n_samples=4, seed=seed + step_idx * 31
        )
        tp1 = time.perf_counter()

        img, nf, vm, clusters = extract_mapexrl_obs(env, clusters, p_mean, s_bin)
        m = len(clusters)
        if m == 1:
            goal = clusters[0]["xy"]
        else:
            with torch.no_grad():
                img_t = torch.from_numpy(img).unsqueeze(0).to(dev)
                nf_t = torch.from_numpy(nf).unsqueeze(0).to(dev)
                vm_t = torch.from_numpy(vm).unsqueeze(0).to(dev)
                logits, _ = policy(img_t, nf_t, vm_t)
                if greedy:
                    idx = int(logits[0, :m].argmax().item())
                else:
                    idx = int(Categorical(logits=logits[0, :m]).sample().item())
                goal = clusters[idx]["xy"]
        tp2 = time.perf_counter()

        path = trace_path_from_dist(dist_map, env.cx, env.cy, goal[0], goal[1])
        if len(path) < 2:
            g2 = select_goal_nearest(env, dist_map, clusters)
            path = trace_path_from_dist(dist_map, env.cx, env.cy, g2[0], g2[1])
        if len(path) < 2:
            done, reason = False, "stuck"
            break

        env.move_along_path(path, max_step_cells=STEP_CELLS)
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

    @ray.remote(num_cpus=1, num_gpus=0.25)
    class MapExRLWorker:
        def __init__(self, wid: int, seed: int = 42):
            import os as _os
            import cv2 as _cv2
            for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
                _os.environ[_k] = "1"
            _cv2.setNumThreads(1)
            torch.set_num_threads(1)
            self.rng = random.Random(seed + wid * 1009)
            self.pred = WGANPredictorWrapper(device="cuda")
            self.policy = MapExRLPolicy().cpu().eval()
            self.room_m, self.tun_m, self.out_m = [], [], []

        def set_maps(self, room_m, tun_m, out_m):
            self.room_m, self.tun_m, self.out_m = room_m, tun_m, out_m

        def set_weights(self, sd):
            self.policy.load_state_dict(sd, strict=True)
            self.policy.eval()

        def collect(self, n_steps_target: int):
            img_l, nf_l, vm_l = [], [], []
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
                ep_done = False
                for step_idx in range(env.max_steps):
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
                    p_mean, _, s_bin = self.pred.predict_arbitrary_map(
                        env.belief, (env.cx, env.cy), n_samples=4, seed=step_idx * 31
                    )
                    img, nf, vm, clusters = extract_mapexrl_obs(env, clusters, p_mean, s_bin)
                    m = len(clusters)
                    with torch.no_grad():
                        img_t = torch.from_numpy(img).unsqueeze(0)
                        nf_t = torch.from_numpy(nf).unsqueeze(0)
                        vm_t = torch.from_numpy(vm).unsqueeze(0)
                        a_t, lp_t, _, v_t = self.policy.get_action_and_value(img_t, nf_t, vm_t, greedy=False)
                    a_idx = int(a_t.item())
                    goal = clusters[min(a_idx, m - 1)]["xy"]
                    path = trace_path_from_dist(dist_map, env.cx, env.cy, goal[0], goal[1])
                    if len(path) < 2:
                        g2 = select_goal_nearest(env, dist_map, clusters)
                        path = trace_path_from_dist(dist_map, env.cx, env.cy, g2[0], g2[1])
                    if len(path) < 2:
                        break
                    old_cov = env.explored_rate
                    old_lp = env.loop_count
                    moved_m, delta_cov, revealed = env.move_along_path(path, max_step_cells=STEP_CELLS)
                    is_done = env.explored_rate >= 0.99
                    # MapExRL reward: coverage gain + distance efficiency + terminal bonus
                    rew = (
                        15.0 * float(delta_cov)
                        - 0.65 * (float(moved_m) / 3.6)
                        - 0.5 * float(env.loop_count - old_lp)
                        + (5.0 if is_done else 0.0)
                    )
                    img_l.append(img); nf_l.append(nf); vm_l.append(vm)
                    act_l.append(a_idx); lp_l.append(float(lp_t.item()))
                    val_l.append(float(v_t.item())); rew_l.append(float(rew)); done_l.append(float(is_done))
                    steps += 1
                    if is_done:
                        ep_done = True
                        break
                ep_d.append(float(env.travel_dist)); ep_a.append(float(env.compute_auc())); ep_ok.append(int(ep_done))
            return {
                "img": np.stack(img_l), "nf": np.stack(nf_l), "vm": np.stack(vm_l),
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
            return run_mapexrl_episode(env, self.pred, self.policy, device="cpu", seed=idx, greedy=True, record_curve=False)

    return MapExRLWorker


def main():
    import ray

    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="runs/baseline_mapexrl")
    ap.add_argument("--n_workers", type=int, default=6)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--steps_per_worker", type=int, default=160)
    ap.add_argument("--eval_every", type=int, default=15)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=77)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    room_m, tun_m, out_m, val_syn, val_kth = _build_disjoint_maps()
    print(f"[MapExRL] disjoint maps: room={len(room_m)} tun={len(tun_m)} out={len(out_m)} | val={len(val_syn)} kth_dev={len(val_kth)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = MapExRLPolicy().to(device)
    print(f"[MapExRL] params = {sum(p.numel() for p in policy.parameters())/1e6:.3f}M", flush=True)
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

        imgs, nfs, vms, acts, lps, advs, rets = [], [], [], [], [], [], []
        ep_d, ep_a, ep_ok = [], [], []
        for b in batches:
            adv_b, ret_b = _compute_gae(b["rew"], b["val"], b["done"])
            imgs.append(b["img"]); nfs.append(b["nf"]); vms.append(b["vm"])
            acts.append(b["act"]); lps.append(b["lp"]); advs.append(adv_b); rets.append(ret_b)
            ep_d.extend(b["ep_d"]); ep_a.extend(b["ep_a"]); ep_ok.extend(b["ep_ok"])

        img_t = torch.from_numpy(np.concatenate(imgs)).to(device)
        nf_t = torch.from_numpy(np.concatenate(nfs)).to(device)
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
        ent_coef = 0.015 * frac + 0.002 * (1.0 - frac)

        policy.train()
        vls, ents = [], []
        for _ in range(4):
            perm = torch.randperm(N, device=device)
            for s in range(0, N, 128):
                idx = perm[s : s + 128]
                _, lp, ent, val = policy.get_action_and_value(img_t[idx], nf_t[idx], vm_t[idx], action=act_t[idx])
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
            print(f"[MapExRL] it {it:03d}/{args.iters} ({dt:.1f}s) N={N} | OK={np.mean(ep_ok):.2f} D={np.mean(ep_d):.1f} AUC={np.mean(ep_a):.4f} | ent={np.mean(ents):.3f} vl={np.mean(vls):.2f}", flush=True)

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
                print(f"  *** NEW BEST MapExRL -> best.pt (score={score:.2f}) ***", flush=True)

    ray.shutdown()


if __name__ == "__main__":
    main()
