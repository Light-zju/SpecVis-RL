"""
Fair Multi-Domain PPO Fine-Tuning of MapExRL using the multi-domain fine-tuned Conditional WGAN
(runs/wgan_v10/best_gen.pt) on the EXACT SAME
Synthetic-Train (55%) + HouseExpo-Train (45%) mixture as SpecVis-RL and GRATE.
"""
import glob
import json
import os
import random
import sys
import time
import warnings
warnings.filterwarnings("ignore")

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import cv2
cv2.setNumThreads(1)
import numpy as np
import ray
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unified_sim import STEP_CELLS, load_cogniplan_map, extract_frontier_clusters, trace_path_from_dist
from unified_sim_v8 import PerturbedExploreEnvV8
from planners_baselines import WGANPredictorWrapper, select_goal_nearest
from baseline_mapexrl import MapExRLPolicy, extract_mapexrl_obs, run_mapexrl_episode
from finetune_rl_baselines_v10 import build_maps, load_he_map, _compute_gae

WGAN_CKPT = "weights/wgan_multidomain.pt"
INIT_CKPT = "runs/baseline_mapexrl/best.pt"
OUT_DIR = "runs/baseline_mapexrl_v10_fair"


@ray.remote(num_cpus=1, num_gpus=0.15)
class MapExRLFairWorker:
    def __init__(self, wid, seed, wgan_ckpt):
        for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
            os.environ[_k] = "1"
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        self.rng = random.Random(seed + wid * 997)
        self.pred = WGANPredictorWrapper(device="cuda", ckpt_path=wgan_ckpt)
        self.policy = MapExRLPolicy().cpu().eval()
        self.rm = self.tm = self.om = self.he = []

    def set_maps(self, rm, tm, om, he):
        self.rm, self.tm, self.om, self.he = rm, tm, om, he

    def set_weights(self, sd):
        self.policy.load_state_dict(sd, strict=True)
        self.policy.eval()

    def _sample(self):
        u = self.rng.random()
        if u < 0.45:
            it = self.rng.choice(self.he)
            return load_he_map(it["map_path"], it["start_xy"])
        if u < 0.65:
            return load_cogniplan_map(self.rng.choice(self.rm))
        if u < 0.83:
            return load_cogniplan_map(self.rng.choice(self.tm))
        return load_cogniplan_map(self.rng.choice(self.om))

    def collect(self, target_steps=180):
        img_l, nf_l, vm_l, act_l, lp_l, val_l, rew_l, done_l = [], [], [], [], [], [], [], []
        steps = 0
        while steps < target_steps:
            gt, reach, st = self._sample()
            env = PerturbedExploreEnvV8(gt, reach, st, sensor_range_cells=40, max_dist_m=900.0, max_steps=220, auc_dist_ref_m=600.0, seed=self.rng.randint(0, 99999))
            for si in range(180):
                if env.explored_rate >= 0.99 or env.travel_dist >= 900.0 or steps >= target_steps:
                    break
                dm = env.get_dist_map()
                cls = extract_frontier_clusters(env.belief, dm, min_cluster_size=2, max_clusters=24)
                if not cls:
                    break
                pm, _, sb = self.pred.predict_arbitrary_map(env.belief, (env.cx, env.cy), n_samples=4, seed=si * 31)
                img, nf, vm, cls = extract_mapexrl_obs(env, cls, pm, sb)
                with torch.no_grad():
                    a_t, lp_t, _, v_t = self.policy.get_action_and_value(
                        torch.from_numpy(img).unsqueeze(0), torch.from_numpy(nf).unsqueeze(0), torch.from_numpy(vm).unsqueeze(0), greedy=False
                    )
                ai = int(a_t.item()); g = cls[min(ai, len(cls) - 1)]["xy"]
                p = trace_path_from_dist(dm, env.cx, env.cy, g[0], g[1])
                if len(p) < 2:
                    g2 = select_goal_nearest(env, dm, cls); p = trace_path_from_dist(dm, env.cx, env.cy, g2[0], g2[1])
                if len(p) < 2:
                    break
                olp = env.loop_count
                mm, dcov, _ = env.move_along_path(p, max_step_cells=STEP_CELLS)
                is_done = env.explored_rate >= 0.99
                rew = 15.0 * float(dcov) - 0.65 * (float(mm) / 3.6) - 0.5 * float(env.loop_count - olp) + (5.0 if is_done else 0.0)
                img_l.append(img); nf_l.append(nf); vm_l.append(vm)
                act_l.append(ai); lp_l.append(float(lp_t.item())); val_l.append(float(v_t.item())); rew_l.append(float(rew)); done_l.append(float(is_done))
                steps += 1
                if is_done:
                    break
        return {"img": np.stack(img_l), "nf": np.stack(nf_l), "vm": np.stack(vm_l), "act": np.array(act_l, np.int64),
                "lp": np.array(lp_l, np.float32), "val": np.array(val_l, np.float32), "rew": np.array(rew_l, np.float32), "done": np.array(done_l, np.float32)}

    def eval_item(self, item, ds, idx):
        gt, reach, st = load_cogniplan_map(item) if ds == "synth" else load_he_map(item["map_path"], item["start_xy"])
        env = PerturbedExploreEnvV8(gt, reach, st, sensor_range_cells=40, max_dist_m=900.0, max_steps=260, auc_dist_ref_m=600.0, seed=idx)
        return run_mapexrl_episode(env, self.pred, self.policy, device="cpu", seed=idx, greedy=True, record_curve=False)


def main():
    sentinel = os.path.join(OUT_DIR, "MAPEXRL_FAIR_DONE")
    if os.path.exists(sentinel):
        print("[MapExRL Fair] Already DONE, skipping.", flush=True)
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    maps = build_maps()
    room_m, tun_m, out_m, he_tr, val_syn, val_he = maps
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck = torch.load(INIT_CKPT, map_location=device, weights_only=False)
    policy = MapExRLPolicy().to(device)
    policy.load_state_dict(ck["model"], strict=True)
    opt = torch.optim.AdamW(policy.parameters(), lr=1.5e-4, weight_decay=1e-4)

    n_workers = 6
    ray.init(ignore_reinit_error=True, num_cpus=n_workers, num_gpus=1, log_to_driver=False)
    workers = [MapExRLFairWorker.remote(i, 2026, WGAN_CKPT) for i in range(n_workers)]
    rm_r, tm_r, om_r, he_r = ray.put(room_m), ray.put(tun_m), ray.put(out_m), ray.put(he_tr)
    ray.get([w.set_maps.remote(rm_r, tm_r, om_r, he_r) for w in workers])

    def eval_now(it_l):
        csd = {k: v.cpu() for k, v in policy.state_dict().items()}
        sdr = ray.put(csd)
        ray.get([w.set_weights.remote(sdr) for w in workers])
        rs = ray.get([workers[i % n_workers].eval_item.remote(m, "synth", i) for i, m in enumerate(val_syn)])
        rh = ray.get([workers[i % n_workers].eval_item.remote(m, "he", i) for i, m in enumerate(val_he)])
        sd_m = float(np.mean([r["travel_dist"] for r in rs])); so = int(sum(r["success"] for r in rs))
        hd_m = float(np.mean([r["travel_dist"] for r in rh])); ho = int(sum(r["success"] for r in rh))
        sc = sd_m + hd_m + (150 - so) * 4.0 + (50 - ho) * 6.0
        print(f"  [mapexrl-fair] EVAL it {it_l:02d} | val_150: {so}/150 Mean={sd_m:.2f} | he_val50: {ho}/50 Mean={hd_m:.2f} | sc={sc:.2f}", flush=True)
        return sc, csd

    best_sc, best_sd = eval_now(0)
    torch.save({"model": best_sd, "score": best_sc, "iter": 0}, os.path.join(OUT_DIR, "best.pt"))

    iters = 28
    for it in range(1, iters + 1):
        t0 = time.perf_counter()
        csd = {k: v.cpu() for k, v in policy.state_dict().items()}
        sdr = ray.put(csd)
        ray.get([w.set_weights.remote(sdr) for w in workers])
        batches = ray.get([w.collect.remote(180) for w in workers])
        advs, rets = [], []
        for b in batches:
            a, r = _compute_gae(b["rew"], b["val"], b["done"])
            advs.append(a); rets.append(r)
        img = torch.from_numpy(np.concatenate([b["img"] for b in batches])).to(device)
        nf = torch.from_numpy(np.concatenate([b["nf"] for b in batches])).to(device)
        vm = torch.from_numpy(np.concatenate([b["vm"] for b in batches])).to(device)
        act = torch.from_numpy(np.concatenate([b["act"] for b in batches])).to(device)
        old_lp = torch.from_numpy(np.concatenate([b["lp"] for b in batches])).to(device)
        adv = torch.from_numpy(np.concatenate(advs)).to(device)
        ret = torch.from_numpy(np.concatenate(rets)).to(device)
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)

        N = nf.shape[0]
        policy.train()
        for _ in range(4):
            perm = torch.randperm(N, device=device)
            for s in range(0, N, 128):
                idx = perm[s : s + 128]
                _, nlp, ent, val = policy.get_action_and_value(img[idx], nf[idx], vm[idx], action=act[idx])
                ratio = torch.exp((nlp - old_lp[idx]).clamp(-10, 10))
                pg = -torch.min(ratio * adv[idx], torch.clamp(ratio, 0.8, 1.2) * adv[idx]).mean()
                vf = F.smooth_l1_loss(val, ret[idx])
                loss = pg + 0.5 * vf - 0.01 * ent.mean()
                opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step()

        if it % 7 == 0 or it == iters:
            sc, csd = eval_now(it)
            if sc < best_sc:
                best_sc = sc
                torch.save({"model": csd, "score": sc, "iter": it}, os.path.join(OUT_DIR, "best.pt"))
                print(f"  *** [mapexrl-fair] NEW BEST (sc={sc:.2f}) ***", flush=True)
        else:
            print(f"  [mapexrl-fair] it {it:02d}/{iters} ({time.perf_counter()-t0:.1f}s)", flush=True)

    with open(sentinel, "w") as f:
        f.write(f"OK best_score={best_sc:.4f}\n")
    print("MAPEXRL_FAIR_DONE", flush=True)
    ray.shutdown()


if __name__ == "__main__":
    main()
