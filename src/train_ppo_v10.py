"""
Multi-Domain PPO Fine-Tuning of SpecVis-RL v10 (TourFrontierAttnPolicyV3).
Warm-starts from locked runs/specvis_rl_v8_locked/best_rl.pt using SpecVisNet v10.
Samples 55% Synthetic-Train (5,700 disjoint maps) + 45% HouseExpo-Train (1,150 disjoint homes).
Evaluates STRICTLY on validation sets: val_150 + houseexpo_val50 + kth_dev15.
"""
import argparse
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
from scipy.ndimage import label

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unified_sim import FREE, OCCUPIED, UNKNOWN, load_cogniplan_map, load_kth_map, extract_frontier_clusters, trace_path_from_dist
from unified_sim_v8 import PerturbedExploreEnvV8
from specvis_net import SpecVisPredictorV8
from specvis_planner_v9 import ConformalLocalCalibratorV9
from specvis_planner_v8 import _denoise_2pass_jit
from planners_baselines import select_goal_nearest
from frontier_rl_policy import FrontierWorkspace
from frontier_rl_policy_v3 import TourFrontierAttnPolicyV3
from frontier_rl_policy_v4 import extract_tour_graph_obs_v4, run_specvis_rl_v4_episode
from train_frontier_ppo_v8_final import compute_gae


def load_he_map(map_path, start_xy):
    arr = cv2.imread(map_path, cv2.IMREAD_GRAYSCALE)
    gt = np.where(arr > 127, FREE, OCCUPIED).astype(np.uint8)
    sx, sy = int(start_xy[0]), int(start_xy[1])
    lab, _ = label(gt == FREE)
    lcc_id = lab[sy, sx]
    reach = (lab == lcc_id) if lcc_id > 0 else (gt == FREE)
    return gt, reach, (sx, sy)


def build_maps_v10():
    sp = json.load(open("data/splits_v5.json"))
    excluded = set(sp["val_150"]) | set(sp["test_150"]) | set(sp["holdout_150"])
    base_dir = "repos/CogniPlan/dataset/maps_train"
    room_m = [m for m in sorted(glob.glob(os.path.join(base_dir, "room", "*.png"))) if m not in excluded]
    tun_m = [m for m in sorted(glob.glob(os.path.join(base_dir, "tunnel", "*.png"))) if m not in excluded]
    out_m = [m for m in sorted(glob.glob(os.path.join(base_dir, "outdoor", "*.png"))) if m not in excluded]
    he_sp = json.load(open("data/houseexpo_v10/houseexpo_splits_v10.json"))
    return room_m, tun_m, out_m, he_sp["train"], sp["val_150"], he_sp["val"], sp["kth_dev"]


@ray.remote(num_cpus=1, num_gpus=0.15)
class TourPPOWorkerV10:
    def __init__(self, specvis_ckpt: str, wid: int, seed: int = 2026):
        import os as _os, cv2 as _cv2
        for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
            _os.environ[_k] = "1"
        _cv2.setNumThreads(1)
        torch.set_num_threads(1)
        self.rng = random.Random(seed + wid * 1009)
        self.pred = SpecVisPredictorV8(specvis_ckpt, device="cuda", use_bf16=True)
        self.policy = TourFrontierAttnPolicyV3().cpu().eval()
        self.room_m = []; self.tun_m = []; self.out_m = []; self.he_tr = []

    def set_maps(self, room_m, tun_m, out_m, he_tr):
        self.room_m = room_m; self.tun_m = tun_m; self.out_m = out_m; self.he_tr = he_tr

    def set_weights(self, sd):
        self.policy.load_state_dict(sd, strict=True)
        self.policy.eval()

    def collect_episodes(self, n_steps_target: int, cfg: dict):
        nf_l, pd_l, gc_l, vm_l = [], [], [], []
        act_l, lp_l, val_l, rew_l, done_l = [], [], [], [], []
        ep_d, ep_ok = [], []
        steps_done = 0

        while steps_done < n_steps_target:
            u = self.rng.random()
            if u < 0.45:
                it = self.rng.choice(self.he_tr)
                gt, reach, st = load_he_map(it["map_path"], it["start_xy"])
            elif u < 0.75:
                gt, reach, st = load_cogniplan_map(self.rng.choice(self.room_m))
            elif u < 0.91:
                gt, reach, st = load_cogniplan_map(self.rng.choice(self.tun_m))
            else:
                gt, reach, st = load_cogniplan_map(self.rng.choice(self.out_m))

            env = PerturbedExploreEnvV8(
                gt, reach, st, sensor_range_cells=40,
                max_dist_m=800.0, max_steps=210, auc_dist_ref_m=600.0,
                seed=self.rng.randint(0, 999999),
            )
            calib = ConformalLocalCalibratorV9(
                env.gt.shape,
                ewma_alpha=float(cfg.get("ewma_alpha", 0.14)),
                beta_e=float(cfg.get("beta_e", 5.0)),
                e_ref=float(cfg.get("e_ref", 0.18)),
                c_conf=float(cfg.get("c_conf", 0.18)),
                deadband_m=float(cfg.get("deadband_m", 0.07)),
                eta_loc_clean=float(cfg.get("eta_loc_clean", 0.0)),
                eta_loc_shift=float(cfg.get("eta_loc_shift", 0.85)),
                err_sig_thr=float(cfg.get("err_sig_thr", 0.35)),
                cusum_ref=float(cfg.get("cusum_ref", 0.25)),
                cusum_thr=float(cfg.get("cusum_thr", 0.30)),
                cusum_hard_thr=float(cfg.get("cusum_hard_thr", 0.55)),
                use_local_res=True, enabled=True,
            )
            ws = FrontierWorkspace(env.h, env.w, env.sensor_range, coarse_stride=2)
            prev_goal = None; heading_vec = (0.0, 0.0); stagnation = 0
            ep_done = False

            for _ in range(env.max_steps):
                if env.explored_rate >= 0.99:
                    ep_done = True; break
                if env.travel_dist >= env.max_dist_m:
                    break
                dist_map = env.get_dist_map()
                _, _, n_free_obs = _denoise_2pass_jit(env.belief, FREE, OCCUPIED, UNKNOWN, 5, 6)
                clusters = extract_frontier_clusters(env.belief, dist_map, min_cluster_size=2, max_clusters=24)
                if not clusters:
                    ep_done = True; break
                p_raw, _, _ = self.pred.predict_arbitrary_map(env.belief, (env.cx, env.cy))
                p_cal, tau_t = calib.calibrate(p_raw, env.belief, is_real_prior=True)
                r_anc = float(calib.history_r_free[-1])

                obs, vp_xy, clusters, _, _, _ = extract_tour_graph_obs_v4(
                    env, dist_map, clusters, env.belief, p_cal, tau_t, r_anc, n_free_obs, ws,
                    prev_goal=prev_goal, heading_vec=heading_vec,
                    use_prior=True, use_viewpoint=True,
                    eta_capture=cfg["eta_capture"], theta_marg=cfg["theta_marg"],
                    max_so_frac=cfg["max_so_frac"], ray_pow=cfg["ray_pow"], occ_thr=cfg["occ_thr"],
                    stagnation_steps=stagnation, use_scale_damp=False, w_pock=0.0,
                    geo_standoff=True, diam_thr=cfg["diam_thr"],
                    wing_zero_lat=False, theta_marg_wing=cfg["theta_marg"],
                    w_geo_wing=0.0, wing_var_damp=1.0, horizon_mult=0.0,
                )
                m = len(vp_xy)
                with torch.no_grad():
                    a_t, lp_t, _, v_t = self.policy.get_action_and_value(
                        torch.from_numpy(obs["node_feats"]).unsqueeze(0),
                        torch.from_numpy(obs["pair_dist_norm"]).unsqueeze(0),
                        torch.from_numpy(obs["global_ctx"]).unsqueeze(0),
                        torch.from_numpy(obs["valid_mask"]).unsqueeze(0),
                        greedy=False,
                    )
                a_idx = int(a_t.item())
                goal = vp_xy[min(a_idx, m - 1)]
                old_x, old_y = env.cx, env.cy
                old_cov = float(env.explored_rate)
                old_lp = env.loop_count
                path = trace_path_from_dist(dist_map, env.cx, env.cy, goal[0], goal[1])
                if len(path) < 2:
                    g2 = select_goal_nearest(env, dist_map, clusters)
                    path = trace_path_from_dist(dist_map, env.cx, env.cy, g2[0], g2[1])
                if len(path) < 2:
                    break
                moved_m, _, revealed = env.move_along_path(path)
                n_rev = int(revealed.sum())
                lp_inc = env.loop_count - old_lp
                heading_vec = (float(env.cx - old_x), float(env.cy - old_y))
                prev_goal = goal
                stagnation = stagnation + 1 if n_rev < 30 else 0
                calib.update(revealed, env.belief)

                is_done = (env.explored_rate >= 0.99)
                c_bar = 0.5 * (old_cov + float(env.explored_rate))
                rew = (
                    cfg["w_area"] * (float(n_rev) / 450.0)
                    - cfg["w_auc"] * (1.0 - c_bar) * (float(moved_m) / 3.6)
                    - cfg["w_dist"] * (float(moved_m) / 3.6)
                    - cfg["w_loop"] * float(lp_inc)
                    + (cfg["w_done"] if is_done else 0.0)
                )
                nf_l.append(obs["node_feats"]); pd_l.append(obs["pair_dist_norm"])
                gc_l.append(obs["global_ctx"]); vm_l.append(obs["valid_mask"])
                act_l.append(a_idx); lp_l.append(float(lp_t.item()))
                val_l.append(float(v_t.item())); rew_l.append(float(rew)); done_l.append(float(is_done))
                steps_done += 1
                if is_done:
                    ep_done = True; break

            ep_d.append(float(env.travel_dist)); ep_ok.append(int(ep_done))

        return {
            "nf": np.stack(nf_l), "pd": np.stack(pd_l), "gc": np.stack(gc_l), "vm": np.stack(vm_l),
            "act": np.array(act_l, dtype=np.int64), "lp": np.array(lp_l, dtype=np.float32),
            "val": np.array(val_l, dtype=np.float32), "rew": np.array(rew_l, dtype=np.float32),
            "done": np.array(done_l, dtype=np.float32),
        }

    def eval_item(self, item, ds, idx, cfg):
        if ds == "synth":
            gt, reach, st = load_cogniplan_map(item)
            md, ms, ar = 900.0, 260, 600.0
        elif ds == "he":
            gt, reach, st = load_he_map(item["map_path"], item["start_xy"])
            md, ms, ar = 900.0, 260, 600.0
        else:
            gt, reach, st = load_kth_map(item["map_dir"], item["start_xy"], ds=4)
            md, ms, ar = 1600.0, 460, 1000.0
        env = PerturbedExploreEnvV8(gt, reach, st, sensor_range_cells=40, max_dist_m=md, max_steps=ms, auc_dist_ref_m=ar, seed=idx)
        return run_specvis_rl_v4_episode(env, self.pred, self.policy, cfg, device="cpu", seed=idx, greedy=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specvis_ckpt", default="weights/specvisnet.pt")
    ap.add_argument("--init_rl", default="runs/specvis_rl_v8_locked/best_rl.pt")
    ap.add_argument("--out_dir", default="runs/specvis_rl_v10")
    ap.add_argument("--n_workers", type=int, default=6)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--steps_per_worker", type=int, default=180)
    ap.add_argument("--eval_every", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    lck9 = json.load(open("configs/locked_cfg.json"))
    cfg = dict(lck9["cfg"])

    room_m, tun_m, out_m, he_tr, val_syn, val_he, val_kth = build_maps_v10()
    print(f"[PPO v10] train: room={len(room_m)} tun={len(tun_m)} out={len(out_m)} he={len(he_tr)} | val: syn={len(val_syn)} he={len(val_he)} kth={len(val_kth)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = TourFrontierAttnPolicyV3().to(device)
    init_ck = torch.load(args.init_rl, map_location=device, weights_only=False)
    policy.load_state_dict(init_ck["state_dict"], strict=True)
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-4)

    ray.init(ignore_reinit_error=True, num_cpus=args.n_workers, num_gpus=1, log_to_driver=False)
    workers = [TourPPOWorkerV10.remote(args.specvis_ckpt, i, args.seed) for i in range(args.n_workers)]
    rm_r, tm_r, om_r, he_r = ray.put(room_m), ray.put(tun_m), ray.put(out_m), ray.put(he_tr)
    ray.get([w.set_maps.remote(rm_r, tm_r, om_r, he_r) for w in workers])

    def run_val(it_label):
        cpu_sd = {k: v.cpu() for k, v in policy.state_dict().items()}
        sd_r = ray.put(cpu_sd)
        ray.get([w.set_weights.remote(sd_r) for w in workers])
        f_s = [workers[i % args.n_workers].eval_item.remote(it_m, "synth", i, cfg) for i, it_m in enumerate(val_syn)]
        f_h = [workers[i % args.n_workers].eval_item.remote(it_m, "he", i, cfg) for i, it_m in enumerate(val_he)]
        f_k = [workers[i % args.n_workers].eval_item.remote(it_m, "kth", i, cfg) for i, it_m in enumerate(val_kth)]
        rs, rh, rk = ray.get(f_s), ray.get(f_h), ray.get(f_k)
        sd_m = float(np.mean([r["travel_dist"] for r in rs]))
        sa = float(np.mean([r["cov_auc"] for r in rs]))
        so = int(sum(r["success"] for r in rs))
        hd = float(np.mean([r["travel_dist"] for r in rh]))
        ha = float(np.mean([r["cov_auc"] for r in rh]))
        ho = int(sum(r["success"] for r in rh))
        kd = float(np.mean([r["travel_dist"] for r in rk]))
        ko = int(sum(r["success"] for r in rk))
        kc = float(np.mean([r["explored_rate"] for r in rk]))
        score = sd_m + hd + (150 - so) * 4.0 + (50 - ho) * 6.0 + (15 - ko) * 20.0 + kd * 0.05 - (sa + ha) * 200.0
        print(f"  >>> EVAL it {it_label} | val_150: {so}/150 Mean={sd_m:.2f} AUC={sa:.4f} | he_val50: {ho}/50 Mean={hd:.2f} AUC={ha:.4f} | kth_dev: {ko}/15 Mean={kd:.1f} Cov={kc:.3f} | sc={score:.2f}", flush=True)
        return score, cpu_sd, dict(it=it_label, val_ok=so, val_mean=sd_m, val_auc=sa, he_ok=ho, he_mean=hd, he_auc=ha, kth_ok=ko, kth_mean=kd, kth_cov=kc, score=score)

    best_score, best_sd, rec0 = run_val(0)
    torch.save({"iter": 0, "state_dict": best_sd, "cfg": cfg, "score": best_score, "metrics": rec0}, os.path.join(args.out_dir, "best_rl.pt"))
    history = [rec0]

    for it in range(1, args.iters + 1):
        t0 = time.perf_counter()
        cpu_sd = {k: v.cpu() for k, v in policy.state_dict().items()}
        sd_r = ray.put(cpu_sd)
        ray.get([w.set_weights.remote(sd_r) for w in workers])
        batches = ray.get([w.collect_episodes.remote(args.steps_per_worker, cfg) for w in workers])

        advs, rets = [], []
        for b in batches:
            a, r = compute_gae(b["rew"], b["val"], b["done"])
            advs.append(a); rets.append(r)
        nf = torch.from_numpy(np.concatenate([b["nf"] for b in batches])).to(device)
        pd_t = torch.from_numpy(np.concatenate([b["pd"] for b in batches])).to(device)
        gc = torch.from_numpy(np.concatenate([b["gc"] for b in batches])).to(device)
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
                _, nlp, ent, val = policy.get_action_and_value(nf[idx], pd_t[idx], gc[idx], vm[idx], action=act[idx])
                ratio = torch.exp((nlp - old_lp[idx]).clamp(-10, 10))
                pg = -torch.min(ratio * adv[idx], torch.clamp(ratio, 0.8, 1.2) * adv[idx]).mean()
                vf = F.smooth_l1_loss(val, ret[idx])
                loss = pg + 0.5 * vf - 0.01 * ent.mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()

        if it % args.eval_every == 0 or it == args.iters:
            sc, csd, rec = run_val(it)
            history.append(rec)
            if sc < best_score:
                best_score = sc
                torch.save({"iter": it, "state_dict": csd, "cfg": cfg, "score": sc, "metrics": rec}, os.path.join(args.out_dir, "best_rl.pt"))
                print(f"  *** NEW BEST RL v10 (sc={sc:.2f}) ***", flush=True)
            with open(os.path.join(args.out_dir, "history.json"), "w") as f:
                json.dump(history, f, indent=2)
        else:
            print(f"  it {it:02d}/{args.iters} ({time.perf_counter()-t0:.1f}s) N={N}", flush=True)

    with open(os.path.join(args.out_dir, "PPO_DONE"), "w") as f:
        f.write("OK\n")
    print("PPO_V10_DONE", flush=True)
    ray.shutdown()


if __name__ == "__main__":
    main()
