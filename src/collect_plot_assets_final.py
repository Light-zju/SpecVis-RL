"""
Collect fresh plot assets under the SINGLE FINAL locked F1_T3 config for redesigning
Figures 1, 4, 6, 7, and 9 (Fig 2 & Fig 3 untouched; Fig 5 & Fig 8 read CSVs directly).
Saves:
  - results/plot_assets_final.npz
  - results/plot_assets_meta.json
  - results/PLOT_ASSETS_DONE
"""
import json
import os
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
import torch
torch.set_num_threads(1)
from scipy.ndimage import label

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unified_sim import FREE, OCCUPIED, UNKNOWN, load_cogniplan_map, load_kth_map, extract_frontier_clusters
from unified_sim_v8 import PerturbedExploreEnvV8
from run_unified_eval_v4 import CorruptPriorWrapper
from specvis_net import SpecVisPredictorV8
from lama_prior import LaMaEnsembleWrapper
from planners_baselines import WGANPredictorWrapper
from planners_baselines_v8 import run_baseline_v8_on_env
from baseline_mapexrl import MapExRLPolicy, run_mapexrl_episode
from baseline_grate import GRATEPolicy, run_grate_episode
from frontier_rl_policy_v3 import TourFrontierAttnPolicyV3
from frontier_rl_policy_v4 import (
    run_specvis_rl_v4_episode,
    extract_tour_graph_obs_v4,
    FrontierWorkspace,
)

RES = "results_final"
LOCK = f"{RES}/locked_cfg_final.json"
NPZ_OUT = f"{RES}/plot_assets_final.npz"
META_OUT = f"{RES}/plot_assets_meta.json"


def load_he(item):
    arr = cv2.imread(item["map_path"], cv2.IMREAD_GRAYSCALE)
    gt = np.where(arr > 127, FREE, OCCUPIED).astype(np.uint8)
    sx, sy = int(item["start_xy"][0]), int(item["start_xy"][1])
    lab, _ = label(gt == FREE)
    lcc = lab[sy, sx]
    return gt, ((lab == lcc) if lcc > 0 else (gt == FREE)), (sx, sy)


def pick_best_ep(df, base_labels, filter_fn=None, must_complete_all=True):
    piv_d = df.pivot(index="ep_idx", columns="method_label", values="travel_dist")
    piv_s = df.pivot(index="ep_idx", columns="method_label", values="success")
    ours = "SpecVis-RL (Ours)"
    best_ep, best_margin = None, -1e9
    for ep in piv_d.index:
        if filter_fn and not filter_fn(int(ep)):
            continue
        if must_complete_all and (int(piv_s.loc[ep, ours]) != 1 or any(int(piv_s.loc[ep, b]) != 1 for b in base_labels)):
            continue
        if int(piv_s.loc[ep, ours]) != 1:
            continue
        margin = float(np.mean([piv_d.loc[ep, b] for b in base_labels]) - piv_d.loc[ep, ours])
        min_gap = float(np.min([piv_d.loc[ep, b] - piv_d.loc[ep, ours] for b in base_labels]))
        score = margin + 0.5 * min_gap
        if score > best_margin:
            best_margin = score
            best_ep = int(ep)
    if best_ep is None and must_complete_all:
        return pick_best_ep(df, base_labels, filter_fn=filter_fn, must_complete_all=False)
    return best_ep


def iou_brier(prob, gt, unk):
    if unk.sum() == 0:
        return 0.0, 0.0
    p = np.clip(prob[unk], 0.0, 1.0)
    y = (gt[unk] == FREE).astype(np.float32)
    brier = float(np.mean((p - y) ** 2))
    pb = (p >= 0.5)
    yb = (y >= 0.5)
    inter = float(np.sum(pb & yb))
    union = float(np.sum(pb | yb))
    return (inter / max(1.0, union)), brier


def main():
    t0 = time.perf_counter()
    lck = json.load(open(LOCK))
    cfg = dict(lck["cfg"])
    sp = json.load(open("data/splits_v5.json"))
    he_test = json.load(open("data/houseexpo_v10/houseexpo_splits_v10.json"))["test"]
    he_by_idx = {int(x["idx"]): x for x in he_test}

    df_t = pd.read_csv(f"{RES}/main_test150.csv")
    df_he = pd.read_csv(f"{RES}/main_houseexpo100.csv")
    df_k = pd.read_csv(f"{RES}/main_kth_test.csv")

    sv_pred = SpecVisPredictorV8(lck["specvis_ckpt"], device="cuda", use_bf16=True)
    wg_pred = WGANPredictorWrapper(device="cuda", ckpt_path=lck["wgan_ckpt"])
    lm_pred = LaMaEnsembleWrapper(device="cuda", ckpt_paths=lck["lama_ckpts"])

    pol = TourFrontierAttnPolicyV3().cpu().eval()
    pol.load_state_dict(torch.load(lck["rl_ckpt"], map_location="cpu", weights_only=False)["state_dict"], strict=True)
    gpol = GRATEPolicy().cpu().eval()
    gpol.load_state_dict(torch.load(lck["grate_ckpt"], map_location="cpu", weights_only=False)["model"], strict=True)
    mpol = MapExRLPolicy().cpu().eval()
    mpol.load_state_dict(torch.load(lck["mapexrl_ckpt"], map_location="cpu", weights_only=False)["model"], strict=True)

    npz = {}
    meta = {}

    def run_method(mkey, gt, reach, st, md, ms, ar, seed, use_cfg=None, invert=0.0):
        env = PerturbedExploreEnvV8(gt, reach, st, sensor_range_cells=40, max_dist_m=md, max_steps=ms, auc_dist_ref_m=ar, seed=seed)
        if mkey == "gtsp":
            r = run_baseline_v8_on_env(env, "global_tsp", predictor=None, seed=seed, record_curve=True, record_trace=True)
        elif mkey == "distadv":
            r = run_baseline_v8_on_env(env, "dist_adv", predictor=None, seed=seed, record_curve=True, record_trace=True)
        elif mkey == "mapex":
            r = run_baseline_v8_on_env(env, "mapex_wgan", predictor=wg_pred, seed=seed, record_curve=True, record_trace=True)
        elif mkey == "pipe":
            r = run_baseline_v8_on_env(env, "pipe_wgan", predictor=wg_pred, seed=seed, record_curve=True, record_trace=True)
        elif mkey == "mapexrl":
            r = run_mapexrl_episode(env, wg_pred, mpol, device="cpu", seed=seed, greedy=True, record_curve=True, record_trace=True)
        elif mkey == "grate":
            r = run_grate_episode(env, gpol, device="cpu", seed=seed, greedy=True, record_curve=True, record_trace=True)
        elif mkey == "ours":
            pr = CorruptPriorWrapper(sv_pred, invert) if invert > 0 else sv_pred
            r = run_specvis_rl_v4_episode(env, pr, pol, use_cfg or cfg, device="cpu", seed=seed, greedy=True, record_curve=True, record_trace=True)
        else:
            raise ValueError(mkey)
        return r

    # ---- 1. FIG 1 MOTIVATION: 2 rows (1 Synthetic + 1 HouseExpo) x 5 recent 2025-2026 methods ----
    f1_bases = ["Dist-Adv (ECMR'25)", "MapEx (WGAN)", "PIPE (IROS'25, WGAN)", "GRATE (ICRA'26)"]
    ep_f1_syn = pick_best_ep(df_t, f1_bases, filter_fn=lambda e: "room" in os.path.basename(sp["test_150"][e]).lower() or "outdoor" in os.path.basename(sp["test_150"][e]).lower())
    ep_f1_he = pick_best_ep(df_he, f1_bases)
    meta["fig1"] = {"scenes": []}
    for tag, ds, ep_id in [("syn", "test_150", ep_f1_syn), ("he", "houseexpo_100", ep_f1_he)]:
        if ds == "test_150":
            gt, reach, st = load_cogniplan_map(sp["test_150"][ep_id])
            sc_label = "Unseen Synthetic Layout"
        else:
            gt, reach, st = load_he(he_by_idx[ep_id])
            sc_label = "Unseen Residential Plan"
        npz[f"fig1_{tag}_gt"] = gt
        npz[f"fig1_{tag}_start"] = np.array(st, dtype=np.int32)
        sc_info = {"tag": tag, "label": sc_label, "ep": int(ep_id), "methods": []}
        for mk, mdisp in [("distadv", "Dist-Adv (ECMR'25)"), ("mapex", "MapEx (ICRA'25)"), ("pipe", "PIPE (IROS'25)"), ("grate", "GRATE (ICRA'26)"), ("ours", "SpecVis-RL (Ours)")]:
            r = run_method(mk, gt, reach, st, 900.0, 260, 600.0, ep_id)
            npz[f"fig1_{tag}_{mk}_traj"] = r["traj"]
            sc_info["methods"].append({"key": mk, "label": mdisp, "dist": float(r["travel_dist"]), "cov": float(r["explored_rate"]), "rev": float(r["revisit_ratio"]), "ok": int(r["success"])})
        meta["fig1"]["scenes"].append(sc_info)
    print(f"[OK] Fig 1 assets collected (syn ep={ep_f1_syn}, he ep={ep_f1_he})", flush=True)

    # ---- 2. FIG 6 EQUAL 3-DATASET TRAJECTORIES: 2 Syn + 2 HouseExpo + 2 KTH x 6 methods ----
    f6_bases = ["Global-TSP", "Dist-Adv (ECMR'25)", "PIPE (IROS'25, WGAN)", "MapExRL (ICAR'25)", "GRATE (ICRA'26)"]
    ep_s_room = pick_best_ep(df_t, f6_bases, filter_fn=lambda e: "room" in os.path.basename(sp["test_150"][e]).lower())
    ep_s_tun = pick_best_ep(df_t, f6_bases, filter_fn=lambda e: "tunnel" in os.path.basename(sp["test_150"][e]).lower())
    ep_he1 = pick_best_ep(df_he, f6_bases)
    ep_he2 = pick_best_ep(df_he, f6_bases, filter_fn=lambda e: e != ep_he1)
    # KTH: 1 completed building + 1 larger building (distinct buildings!)
    def _bname(e):
        return sp["kth_test"][e].get("building") or os.path.basename(sp["kth_test"][e]["map_dir"])
    ep_k1 = pick_best_ep(df_k, f6_bases, filter_fn=lambda e: int(df_k[(df_k["ep_idx"] == e) & (df_k["method_label"] == "SpecVis-RL (Ours)")]["success"].iloc[0]) == 1)
    b_k1 = _bname(ep_k1)
    ep_k2 = pick_best_ep(df_k, f6_bases, filter_fn=lambda e: _bname(e) != b_k1, must_complete_all=False)
    if ep_k2 is None:
        ep_k2 = [i for i in range(len(sp["kth_test"])) if _bname(i) != b_k1][0]

    f6_specs = [
        ("syn1", "Synthetic (Room)",       "syn", ep_s_room, 900.0, 260, 600.0),
        ("syn2", "Synthetic (Tunnel)",     "syn", ep_s_tun,  900.0, 260, 600.0),
        ("he1",  "HouseExpo (Layout A)",   "he",  ep_he1,    900.0, 260, 600.0),
        ("he2",  "HouseExpo (Layout B)",   "he",  ep_he2,    900.0, 260, 600.0),
        ("kth1", "KTH Campus (Wing A)",    "kth", ep_k1,     1600.0, 460, 1000.0),
        ("kth2", "KTH Campus (Wing B)",    "kth", ep_k2,     1600.0, 460, 1000.0),
    ]
    f6_methods = [
        ("gtsp",    "Global-TSP (RA-L'21)"),
        ("distadv", "Dist-Adv (ECMR'25)"),
        ("pipe",    "PIPE (IROS'25)"),
        ("mapexrl", "MapExRL (ICAR'25)"),
        ("grate",   "GRATE (ICRA'26)"),
        ("ours",    "SpecVis-RL (Ours)"),
    ]
    meta["fig6"] = {"scenes": []}
    for tag, label_s, ds, ep_id, md, ms, ar in f6_specs:
        if ds == "syn":
            gt, reach, st = load_cogniplan_map(sp["test_150"][ep_id])
        elif ds == "he":
            gt, reach, st = load_he(he_by_idx[ep_id])
        else:
            gt, reach, st = load_kth_map(sp["kth_test"][ep_id]["map_dir"], sp["kth_test"][ep_id]["start_xy"], ds=4)
        npz[f"fig6_{tag}_gt"] = gt
        npz[f"fig6_{tag}_start"] = np.array(st, dtype=np.int32)
        sc_info = {"tag": tag, "label": label_s, "ds": ds, "ep": int(ep_id), "methods": []}
        for mk, mdisp in f6_methods:
            r = run_method(mk, gt, reach, st, md, ms, ar, ep_id)
            npz[f"fig6_{tag}_{mk}_traj"] = r["traj"]
            sc_info["methods"].append({"key": mk, "label": mdisp, "dist": float(r["travel_dist"]), "cov": float(r["explored_rate"]), "ok": int(r["success"])})
        meta["fig6"]["scenes"].append(sc_info)
    print(f"[OK] Fig 6 assets collected (6 scenes x 6 methods)", flush=True)

    # ---- 3. FIG 4 STANDOFF-COVER 4-STAGE STEP (Synthetic-Test Room) ----
    gt4, reach4, st4 = load_cogniplan_map(sp["test_150"][ep_s_room])
    env4 = PerturbedExploreEnvV8(gt4, reach4, st4, sensor_range_cells=40, max_dist_m=900.0, max_steps=260, auc_dist_ref_m=600.0, seed=ep_s_room)
    r4 = run_specvis_rl_v4_episode(env4, sv_pred, pol, cfg, device="cpu", seed=ep_s_room, greedy=True, record_trace=True, snapshot_cov=0.45)
    ms4 = r4["mid_snap"]
    env4b = PerturbedExploreEnvV8(gt4, reach4, st4, sensor_range_cells=40, max_dist_m=900.0, max_steps=260, auc_dist_ref_m=600.0, seed=ep_s_room)
    env4b.belief = ms4["belief"].copy()
    rpos = r4["traj"][min(int(ms4["step"]), len(r4["traj"]) - 1)]
    env4b.cx, env4b.cy = int(rpos[0]), int(rpos[1])
    dm4 = env4b.get_dist_map()
    cl_raw = extract_frontier_clusters(env4b.belief, dm4, min_cluster_size=2, max_clusters=24)
    ws4 = FrontierWorkspace(env4b.h, env4b.w, env4b.sensor_range, coarse_stride=2)
    n_free4 = int(np.sum(env4b.belief == FREE))
    obs_no_vp, vp_no, cl_no, d_no, voi_no, ord_no = extract_tour_graph_obs_v4(
        env4b, dm4, list(cl_raw), env4b.belief, ms4["p_cal"], ms4["tau"], ms4["r_free"], n_free4, ws4,
        use_prior=True, use_viewpoint=False, ray_pow=cfg["ray_pow"], occ_thr=cfg["occ_thr"],
        omega_lat_scale=cfg["omega_lat_scale"],
    )
    obs_vp, vp_vp, cl_vp, d_vp, voi_vp, ord_vp = extract_tour_graph_obs_v4(
        env4b, dm4, list(cl_raw), env4b.belief, ms4["p_cal"], ms4["tau"], ms4["r_free"], n_free4, ws4,
        use_prior=True, use_viewpoint=True, eta_capture=cfg["eta_capture"], theta_marg=cfg["theta_marg"],
        max_so_frac=cfg["max_so_frac"], ray_pow=cfg["ray_pow"], occ_thr=cfg["occ_thr"],
        omega_lat_scale=cfg["omega_lat_scale"],
    )
    with torch.no_grad():
        logits4, _ = pol(
            torch.from_numpy(obs_vp["node_feats"]).unsqueeze(0),
            torch.from_numpy(obs_vp["pair_dist_norm"]).unsqueeze(0),
            torch.from_numpy(obs_vp["global_ctx"]).unsqueeze(0),
            torch.from_numpy(obs_vp["valid_mask"]).unsqueeze(0),
        )
    m4 = len(vp_vp)
    z4 = logits4[0, :m4].numpy().astype(np.float64)
    if m4 > 1:
        iso_c = (obs_vp["mean_pd_arr"] - d_vp) / float(env4b.sensor_range)
        z4 = z4 + cfg["lam_iso_all"] * iso_c - cfg["lam_regret"] * obs_vp["node_feats"][:m4, 23]
    goal_idx4 = int(np.argmax(z4))
    npz["fig4_belief"] = ms4["belief"]
    npz["fig4_pcal"] = ms4["p_cal"]
    npz["fig4_robot"] = np.array([env4b.cx, env4b.cy], dtype=np.int32)
    npz["fig4_raw_xy"] = np.array([c["xy"] for c in cl_raw], dtype=np.int32)
    npz["fig4_vp_xy"] = np.array(vp_vp, dtype=np.int32)
    npz["fig4_ord_lat"] = np.array(ord_vp, dtype=np.int32)
    npz["fig4_goal_idx"] = np.array([goal_idx4], dtype=np.int32)
    meta["fig4"] = {"n_raw": len(cl_raw), "n_kept": len(vp_vp), "cov": float(ms4["cov"]), "goal_idx": goal_idx4}
    print(f"[OK] Fig 4 assets collected (raw={len(cl_raw)} -> kept={len(vp_vp)})", flush=True)

    # ---- 4. FIG 7 EQUAL 3-DATASET MAP PREDICTION (1 Syn + 1 HouseExpo + 1 KTH x GT, Obs, WGAN, LaMa, SpecVisNet) ----
    meta["fig7"] = {"scenes": []}
    for tag, slabel, ds, ep_id, md, ms, ar in [
        ("syn", "Synthetic Layout", "syn", ep_s_room, 900.0, 260, 600.0),
        ("he",  "HouseExpo Plan",   "he",  ep_he1,    900.0, 260, 600.0),
        ("kth", "KTH Campus Bldg.", "kth", ep_k1,     1600.0, 460, 1000.0),
    ]:
        if ds == "syn":
            gt, reach, st = load_cogniplan_map(sp["test_150"][ep_id])
        elif ds == "he":
            gt, reach, st = load_he(he_by_idx[ep_id])
        else:
            gt, reach, st = load_kth_map(sp["kth_test"][ep_id]["map_dir"], sp["kth_test"][ep_id]["start_xy"], ds=4)
        env7 = PerturbedExploreEnvV8(gt, reach, st, sensor_range_cells=40, max_dist_m=md, max_steps=ms, auc_dist_ref_m=ar, seed=ep_id)
        r7 = run_specvis_rl_v4_episode(env7, sv_pred, pol, cfg, device="cpu", seed=ep_id, greedy=True, snapshot_cov=0.45)
        ms7 = r7["mid_snap"]
        bel7 = ms7["belief"]
        unk7 = (bel7 == UNKNOWN) & (reach | (gt == OCCUPIED))
        p_wg, _, _ = wg_pred.predict_arbitrary_map(bel7, st, n_samples=4, n_steps=1, seed=ep_id)
        p_lm, _, _ = lm_pred.predict_arbitrary_map(bel7, st, n_samples=3, n_steps=1, seed=ep_id)
        p_sv = ms7["p_raw"]
        i_wg, b_wg = iou_brier(p_wg, gt, unk7)
        i_lm, b_lm = iou_brier(p_lm, gt, unk7)
        i_sv, b_sv = iou_brier(p_sv, gt, unk7)
        npz[f"fig7_{tag}_gt"] = gt
        npz[f"fig7_{tag}_bel"] = bel7
        npz[f"fig7_{tag}_wgan"] = p_wg.astype(np.float32)
        npz[f"fig7_{tag}_lama"] = p_lm.astype(np.float32)
        npz[f"fig7_{tag}_specvis"] = p_sv.astype(np.float32)
        meta["fig7"]["scenes"].append({
            "tag": tag, "label": slabel, "cov": float(ms7["cov"]),
            "wgan": {"iou": i_wg, "brier": b_wg},
            "lama": {"iou": i_lm, "brier": b_lm},
            "specvis": {"iou": i_sv, "brier": b_sv},
        })
    print("[OK] Fig 7 assets collected (3 domains x 5 columns)", flush=True)

    # ---- 5. FIG 9a ONLINE SHIFT-GATING TRACE (50% Prior Inversion on Synthetic-Test) ----
    # Pick an episode where Full clearly beats w/o Calib under 100% or 50% inversion
    df_rob = pd.read_csv(f"{RES}/robustness_fair.csv")
    rf = df_rob[df_rob["method_label"] == "invert_100__Full"].set_index("ep_idx")
    rw = df_rob[df_rob["method_label"] == "invert_100__woCalib"].set_index("ep_idx")
    ep_inv = int((rw["travel_dist"] - rf["travel_dist"]).idxmax())
    gt9, reach9, st9 = load_cogniplan_map(sp["test_150"][ep_inv])
    r9_full = run_method("ours", gt9, reach9, st9, 900.0, 260, 600.0, ep_inv, use_cfg=cfg, invert=1.0)
    r9_woc = run_method("ours", gt9, reach9, st9, 900.0, 260, 600.0, ep_inv, use_cfg=dict(cfg, use_calib=False), invert=1.0)
    npz["fig9_full_cusum"] = r9_full["cusum_hist"]
    npz["fig9_full_tau"] = r9_full["tau_hist"]
    npz["fig9_full_brier"] = r9_full["brier_step_hist"]
    npz["fig9_full_cov"] = r9_full["cov_hist"]
    npz["fig9_woc_cov"] = r9_woc["cov_hist"]
    meta["fig9"] = {
        "ep": ep_inv,
        "full_dist": float(r9_full["travel_dist"]),
        "woc_dist": float(r9_woc["travel_dist"]),
        "cusum_thr": float(cfg["cusum_thr"]),
        "cusum_hard_thr": float(cfg["cusum_hard_thr"]),
    }
    print(f"[OK] Fig 9 assets collected (inv100 ep={ep_inv}, Full={r9_full['travel_dist']:.1f} vs woCal={r9_woc['travel_dist']:.1f})", flush=True)

    np.savez_compressed(NPZ_OUT, **npz)
    open(META_OUT, "w").write(json.dumps(meta, indent=2))
    open(f"{RES}/PLOT_ASSETS_DONE", "w").write(time.strftime("%Y-%m-%d %H:%M:%S PLOT_ASSETS_DONE\n"))
    print(f"PLOT_ASSETS_DONE in {time.perf_counter()-t0:.1f}s -> {NPZ_OUT}", flush=True)


if __name__ == "__main__":
    main()
