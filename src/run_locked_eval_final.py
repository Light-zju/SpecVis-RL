"""
SINGLE FINAL Unified Evaluation Suite for SpecVis-RL (locked config: F1_T3).
Zero new training data, zero weight changes -> reuses unchanged 10 fair multi-domain
external baselines from results_v10_fair/, while freshly re-running EVERY experiment
involving Ours + adding MapExRL (ICAR'25) & GRATE (ICRA'26) to Robustness.

Outputs strictly to results/:
  - locked_cfg_final.json
  - prior_test_fair.json       (copied from results_v10_fair; weights unchanged)
  - compute_benchmark_fair.json (copied from results_v10_fair; static complexity unchanged)
  - main_test150.csv           (SpecVis-RL fresh + 10 unchanged baselines)
  - main_holdout150.csv        (SpecVis-RL fresh + 10 unchanged baselines)
  - main_houseexpo100.csv      (SpecVis-RL fresh + 10 unchanged baselines)
  - main_kth_test.csv          (SpecVis-RL fresh + 10 unchanged baselines)
  - decouple_fair.csv          (DB: WGAN & LaMa-Ensemble fresh + DA: SpecVis-RL & DB: SpecVisNet + 4 unchanged DA planners)
  - ablation_fair.csv          (4 clean-active modules fresh + SpecVis-RL Full across All-277; ZERO w/o Calib tying Full!)
  - robustness_fair.csv        (5 unchanged baselines + MapExRL/GRATE/woCalib/Full fresh x 9 regimes x 150)
  - ALL_DONE_FINAL             (sentinel)
"""
import json
import os
import shutil
import sys
import time
import warnings
warnings.filterwarnings("ignore")

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

import cv2
cv2.setNumThreads(1)
import numpy as np
import pandas as pd
import ray
import torch
torch.set_num_threads(1)
from scipy.ndimage import label

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unified_sim import FREE, OCCUPIED, load_cogniplan_map, load_kth_map
from unified_sim_v8 import PerturbedExploreEnvV8
from run_unified_eval_v4 import CorruptPriorWrapper
from specvis_net import SpecVisPredictorV8
from lama_prior import LaMaEnsembleWrapper
from planners_baselines import WGANPredictorWrapper
from baseline_mapexrl import MapExRLPolicy, run_mapexrl_episode
from baseline_grate import GRATEPolicy, run_grate_episode
from frontier_rl_policy_v3 import TourFrontierAttnPolicyV3
from frontier_rl_policy_v4 import run_specvis_rl_v4_episode

V10_DIR = "results_v10_fair"
OUT_DIR = "results_final"
LOCK_IN = f"{OUT_DIR}/val_final_lock.json"
LOCK_OUT = f"{OUT_DIR}/locked_cfg_final.json"
OURS = "SpecVis-RL (Ours)"


def load_he_map(map_path, start_xy):
    arr = cv2.imread(map_path, cv2.IMREAD_GRAYSCALE)
    gt = np.where(arr > 127, FREE, OCCUPIED).astype(np.uint8)
    sx, sy = int(start_xy[0]), int(start_xy[1])
    lab, _ = label(gt == FREE)
    lcc_id = lab[sy, sx]
    reach = (lab == lcc_id) if lcc_id > 0 else (gt == FREE)
    return gt, reach, (sx, sy)


@ray.remote(num_cpus=1, num_gpus=0.15)
class FinalEvalWorker:
    def __init__(self, sv_ckpt, wgan_ckpt, lama_ckpts, rl_ckpt, gr_ckpt, mp_ckpt):
        for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
            os.environ[_k] = "1"
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        self.sv_ckpt = sv_ckpt
        self.wgan_ckpt = wgan_ckpt
        self.lama_ckpts = lama_ckpts
        self.preds = {}

        ck = torch.load(rl_ckpt, map_location="cpu", weights_only=False)
        self.pol = TourFrontierAttnPolicyV3().cpu().eval()
        self.pol.load_state_dict(ck["state_dict"], strict=True)

        gck = torch.load(gr_ckpt, map_location="cpu", weights_only=False)
        self.gpol = GRATEPolicy().cpu().eval()
        self.gpol.load_state_dict(gck["model"], strict=True)

        mck = torch.load(mp_ckpt, map_location="cpu", weights_only=False)
        self.mpol = MapExRLPolicy().cpu().eval()
        self.mpol.load_state_dict(mck["model"], strict=True)

    def _get_pred(self, name):
        if name not in self.preds:
            if name == "specvis":
                self.preds[name] = SpecVisPredictorV8(self.sv_ckpt, device="cuda", use_bf16=True)
            elif name == "wgan":
                self.preds[name] = WGANPredictorWrapper(device="cuda", ckpt_path=self.wgan_ckpt)
            elif name == "lama":
                self.preds[name] = LaMaEnsembleWrapper(device="cuda", ckpt_paths=self.lama_ckpts)
            else:
                self.preds[name] = None
        return self.preds[name]

    def run_task(self, t):
        ds = t["ds"]; idx = int(t["idx"]); item = t["item"]
        if ds in ("test_150", "holdout_150"):
            gt, reach, st = load_cogniplan_map(item)
            md, ms, ar = 900.0, 260, 600.0
            bname = os.path.basename(item)
        elif ds == "houseexpo_100":
            gt, reach, st = load_he_map(item["map_path"], item["start_xy"])
            md, ms, ar = 900.0, 260, 600.0
            bname = item["name"]
        else:
            gt, reach, st = load_kth_map(item["map_dir"], item["start_xy"], ds=4)
            md, ms, ar = 1600.0, 460, 1000.0
            bname = item.get("building", os.path.basename(item["map_dir"]))

        pert = t.get("pert")
        if pert is None:
            env = PerturbedExploreEnvV8(gt, reach, st, sensor_range_cells=40, max_dist_m=md, max_steps=ms, auc_dist_ref_m=ar, seed=idx)
            pcorr = 0.0
        else:
            sr, sig, drp, pdr, pcorr = pert
            env = PerturbedExploreEnvV8(gt, reach, st, sensor_range_cells=sr, max_dist_m=md, max_steps=ms, auc_dist_ref_m=ar, lidar_sigma_m=sig, lidar_drop=drp, pose_drift_m=pdr, seed=idx)

        kind = t["kind"]
        if kind == "specvis_rl":
            pr = self._get_pred(t["pred"])
            if pr is not None and pcorr > 0.0:
                pr = CorruptPriorWrapper(pr, pcorr)
            res = run_specvis_rl_v4_episode(env, pr, self.pol, t["cfg"], device="cpu", seed=idx, greedy=True)
        elif kind == "mapexrl":
            pr = self._get_pred("wgan")
            if pcorr > 0.0:
                pr = CorruptPriorWrapper(pr, pcorr)
            res = run_mapexrl_episode(env, pr, self.mpol, device="cpu", seed=idx, greedy=True, record_curve=False)
        elif kind == "grate":
            res = run_grate_episode(env, self.gpol, device="cpu", seed=idx, greedy=True, record_curve=False)
        else:
            raise ValueError(kind)

        res["method_label"] = t["label"]; res["dataset"] = ds; res["ep_idx"] = idx; res["building"] = bname
        if "pert_tag" in t:
            res["pert"] = t["pert_tag"]
        return res


def run_batch(actors, tasks, title):
    t0 = time.perf_counter()
    rows = ray.get([actors[i % len(actors)].run_task.remote(t) for i, t in enumerate(tasks)])
    df = pd.DataFrame(rows)
    print(f"\n=== {title} ({len(rows)} eps in {time.perf_counter()-t0:.1f}s) ===", flush=True)
    for lb, g in df.groupby("method_label", sort=False):
        ok = int(g["success"].sum())
        d90 = g.loc[g["dist_90"] > 0, "dist_90"]
        eff = float((g["explored_rate"] / np.maximum(g["travel_dist"] / 1000.0, 1e-6)).mean())
        rev = float(g["revisit_ratio"].mean())
        print(f"  {lb:32s} | Ok={ok:3d}/{len(g):3d} Mean={g['travel_dist'].mean():6.2f} d90={d90.mean() if len(d90) else 0:5.1f} AUC={g['cov_auc'].mean():.4f} Eff={eff:.3f} Rev={rev:.4f}", flush=True)
    return df


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    v10_lck = json.load(open(os.path.join(V10_DIR, "locked_cfg_fair.json")))
    val_lck = json.load(open(LOCK_IN))
    cfg = dict(val_lck["F1_T3"]["cfg"])

    locked_final = {
        "selected_name": "F1_T3",
        "selection_splits": "val_150 + he_val50 + kth_dev (zero test access)",
        "specvis_ckpt": v10_lck["specvis_ckpt"],
        "wgan_ckpt": v10_lck["wgan_ckpt"],
        "lama_ckpts": v10_lck["lama_ckpts"],
        "rl_ckpt": v10_lck["rl_ckpt"],
        "grate_ckpt": v10_lck["grate_ckpt"],
        "mapexrl_ckpt": v10_lck["mapexrl_ckpt"],
        "cfg": cfg,
    }
    with open(LOCK_OUT, "w") as f:
        json.dump(locked_final, f, indent=2)
    print("LOCKED FINAL F1_T3 ->", LOCK_OUT, flush=True)

    shutil.copy2(os.path.join(V10_DIR, "prior_test_fair.json"), os.path.join(OUT_DIR, "prior_test_fair.json"))
    shutil.copy2(os.path.join(V10_DIR, "compute_benchmark_fair.json"), os.path.join(OUT_DIR, "compute_benchmark_fair.json"))

    sp = json.load(open("data/splits_v5.json"))
    he_test = json.load(open("data/houseexpo_v10/houseexpo_splits_v10.json"))["test"]

    ray.init(ignore_reinit_error=True, num_cpus=6, num_gpus=1, log_to_driver=False)
    actors = [FinalEvalWorker.remote(
        locked_final["specvis_ckpt"], locked_final["wgan_ckpt"], locked_final["lama_ckpts"],
        locked_final["rl_ckpt"], locked_final["grate_ckpt"], locked_final["mapexrl_ckpt"],
    ) for _ in range(6)]

    # 1. MAIN TABLES (4 splits)
    ours_main_by_ds = {}
    for ds, items, fname in [
        ("test_150",      sp["test_150"],    "main_test150.csv"),
        ("holdout_150",   sp["holdout_150"], "main_holdout150.csv"),
        ("houseexpo_100", he_test,           "main_houseexpo100.csv"),
        ("kth_test",      sp["kth_test"],    "main_kth_test.csv"),
    ]:
        tasks = [
            dict(ds=ds, idx=(it["idx"] if ds == "houseexpo_100" else i), item=it, kind="specvis_rl", pred="specvis", cfg=cfg, label=OURS)
            for i, it in enumerate(items)
        ]
        df_ours = run_batch(actors, tasks, f"FINAL MAIN {ds} (SpecVis-RL F1_T3)")
        ours_main_by_ds[ds] = df_ours.copy()
        df_v10 = pd.read_csv(os.path.join(V10_DIR, fname))
        df_base = df_v10[df_v10["method_label"] != OURS].copy()
        assert df_base["method_label"].nunique() == 10
        pd.concat([df_base, df_ours], ignore_index=True).to_csv(os.path.join(OUT_DIR, fname), index=False)

    # 2. DECOUPLE (ALL 3 DOMAINS)
    dec_tasks = []
    for ds, items in [("test_150", sp["test_150"]), ("houseexpo_100", he_test), ("kth_test", sp["kth_test"])]:
        for i, it in enumerate(items):
            idx = it["idx"] if ds == "houseexpo_100" else i
            dec_tasks.append(dict(ds=ds, idx=idx, item=it, kind="specvis_rl", pred="wgan", cfg=cfg, label="DB: WGAN"))
            dec_tasks.append(dict(ds=ds, idx=idx, item=it, kind="specvis_rl", pred="lama", cfg=cfg, label="DB: LaMa-Ensemble"))
    df_dec_new = run_batch(actors, dec_tasks, "FINAL DECOUPLE (DB: WGAN & LaMa-Ensemble, 3 domains)")
    dec_ours_parts = []
    for ds in ("test_150", "houseexpo_100", "kth_test"):
        d_da = ours_main_by_ds[ds].copy(); d_da["method_label"] = "DA: SpecVis-RL"
        d_db = ours_main_by_ds[ds].copy(); d_db["method_label"] = "DB: SpecVisNet"
        dec_ours_parts.extend([d_da, d_db])
    df_dec_v10 = pd.read_csv(os.path.join(V10_DIR, "decouple_fair.csv"))
    df_dec_base = df_dec_v10[df_dec_v10["method_label"].isin(["DA: MapEx", "DA: UPEN", "DA: PIPE", "DA: Mean-map IG"])].copy()
    assert df_dec_base["method_label"].nunique() == 4
    pd.concat([df_dec_base, df_dec_new] + dec_ours_parts, ignore_index=True).to_csv(os.path.join(OUT_DIR, "decouple_fair.csv"), index=False)

    # 3. ABLATION (All-277: 4 clean-active modules + Full — ZERO w/o Calib tying Full!)
    ab_specs = [
        ("w/o SpecVisNet prior",          dict(cfg, use_prior=False), "none"),
        ("w/o Standoff-Cover",            dict(cfg, use_viewpoint=False), "specvis"),
        ("w/o RL Frontier-Graph policy",  dict(cfg, use_rl=False, non_rl_mode="rate"), "specvis"),
        ("w/o Backtrack-Prevention",      dict(cfg, lam_regret=0.0, lam_iso_all=0.0, lam_wing=0.0, wing_zero_lat=False, omega_lat_scale=1.0, beta_early=9.5), "specvis"),
    ]
    ab_tasks = []
    for ds, items in [("test_150", sp["test_150"]), ("houseexpo_100", he_test), ("kth_test", sp["kth_test"])]:
        for lb, c, prn in ab_specs:
            for i, it in enumerate(items):
                idx = it["idx"] if ds == "houseexpo_100" else i
                ab_tasks.append(dict(ds=ds, idx=idx, item=it, kind="specvis_rl", pred=prn, cfg=c, label=lb))
    df_ab_new = run_batch(actors, ab_tasks, "FINAL ABLATION (4 active modules x All-277)")
    ab_full_parts = [ours_main_by_ds[ds].copy() for ds in ("test_150", "houseexpo_100", "kth_test")]
    pd.concat([df_ab_new] + ab_full_parts, ignore_index=True).to_csv(os.path.join(OUT_DIR, "ablation_fair.csv"), index=False)

    # 4. ROBUSTNESS (9 regimes x 150: 5 unchanged + MapExRL, GRATE, woCalib, Full fresh!)
    perts = [
        ("range_8m",   (20, 0.0,  0.0,  0.0, 0.0)),
        ("range_12m",  (30, 0.0,  0.0,  0.0, 0.0)),
        ("clean_16m",  (40, 0.0,  0.0,  0.0, 0.0)),
        ("lidar_mod",  (40, 0.25, 0.20, 0.0, 0.0)),
        ("lidar_sev",  (40, 0.50, 0.35, 0.0, 0.0)),
        ("pose_0.6m",  (40, 0.0,  0.0,  0.6, 0.0)),
        ("pose_1.2m",  (40, 0.0,  0.0,  1.2, 0.0)),
        ("invert_50",  (40, 0.0,  0.0,  0.0, 0.5)),
        ("invert_100", (40, 0.0,  0.0,  0.0, 1.0)),
    ]
    rob_tasks = []
    for ptag, pt in perts:
        for i, it in enumerate(sp["test_150"]):
            rob_tasks.append(dict(ds="test_150", idx=i, item=it, kind="mapexrl",    pred="wgan",    cfg=cfg, label=f"{ptag}__MapExRL", pert_tag=ptag, pert=pt))
            rob_tasks.append(dict(ds="test_150", idx=i, item=it, kind="grate",      pred="none",    cfg=cfg, label=f"{ptag}__GRATE",   pert_tag=ptag, pert=pt))
            rob_tasks.append(dict(ds="test_150", idx=i, item=it, kind="specvis_rl", pred="specvis", cfg=dict(cfg, use_calib=False), label=f"{ptag}__woCalib", pert_tag=ptag, pert=pt))
            rob_tasks.append(dict(ds="test_150", idx=i, item=it, kind="specvis_rl", pred="specvis", cfg=dict(cfg), label=f"{ptag}__Full",    pert_tag=ptag, pert=pt))
    df_rob_new = run_batch(actors, rob_tasks, "FINAL ROBUSTNESS (MapExRL/GRATE/woCalib/Full x 9 x 150)")
    df_rob_v10 = pd.read_csv(os.path.join(V10_DIR, "robustness_fair.csv"))
    df_rob_base = df_rob_v10[df_rob_v10["method_label"].str.endswith(("__Nearest", "__G-TSP", "__DistAdv", "__MapEx", "__PIPE"))].copy()
    assert len(df_rob_base) == 9 * 5 * 150
    pd.concat([df_rob_base, df_rob_new], ignore_index=True).to_csv(os.path.join(OUT_DIR, "robustness_fair.csv"), index=False)

    with open(os.path.join(OUT_DIR, "ALL_DONE_FINAL"), "w") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ALL_DONE_FINAL\n"))
    print("\n=== ALL_DONE_FINAL ===", flush=True)
    ray.shutdown()


if __name__ == "__main__":
    main()
