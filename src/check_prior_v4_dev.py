import argparse
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch
from PIL import Image
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flow_prior_v4 import FlowLayoutPredictorV4, UNK_VAL
from planners_baselines import WGANPredictorWrapper
from lama_prior import LaMaEnsembleWrapper
from unified_sim import load_kth_map, sensor_work_jit, FREE, OCCUPIED, UNKNOWN


def compute_ece(probs, labels, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (probs >= lo) & (probs < hi + (1e-6 if i == n_bins - 1 else 0.0))
        if m.any():
            ece += m.mean() * abs(probs[m].mean() - labels[m].mean())
    return float(ece)


def eval_set(name, predictor, pairs, kind="flow_v4", marginal_only=True, n_samples=4, n_steps=4):
    ious, f1s, briers, nlls, divs, rhos, ms_list = [], [], [], [], [], [], []
    all_p, all_y = [], []
    for i, (part, gt_free) in enumerate(pairs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if kind == "flow_v4":
            pm, pe, sb = predictor.predict_arbitrary_map(
                part, (part.shape[1] // 2, part.shape[0] // 2),
                n_samples=n_samples, n_steps=n_steps, seed=1000 + i, marginal_only=marginal_only,
            )
        elif kind == "wgan":
            pm, pe, sb = predictor.predict_arbitrary_map(part, (part.shape[1] // 2, part.shape[0] // 2), n_samples=n_samples)
        else:
            pm, pe, sb = predictor.predict_arbitrary_map(part, (part.shape[1] // 2, part.shape[0] // 2))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ms_list.append((time.perf_counter() - t0) * 1000.0)

        unk = (part == UNKNOWN)
        if unk.sum() < 20:
            continue
        p = np.clip(pm[unk], 1e-5, 1.0 - 1e-5)
        y = gt_free[unk].astype(np.float32)
        pred = (p > 0.5).astype(np.float32)
        inter = (pred * y).sum()
        union = ((pred + y) > 0).sum()
        ious.append(float(inter / max(1.0, union)))
        f1s.append(float(2 * inter / max(1.0, pred.sum() + y.sum())))
        err2 = (p - y) ** 2
        briers.append(float(err2.mean()))
        nlls.append(float(-(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)).mean()))
        if not marginal_only or kind != "flow_v4":
            pemp = np.clip(pe[unk], 0.0, 1.0)
            divs.append(float((2.0 * pemp * (1.0 - pemp)).mean()))
        else:
            divs.append(0.0)
        unc = p * (1.0 - p)
        if np.std(unc) > 1e-6 and np.std(err2) > 1e-6:
            c = spearmanr(unc, err2).statistic
            if np.isfinite(c):
                rhos.append(float(c))
        st = max(1, len(p) // 512)
        all_p.append(p[::st]); all_y.append(y[::st])

    all_p = np.concatenate(all_p); all_y = np.concatenate(all_y)
    res = {
        "name": name, "n": len(ious),
        "iou": float(np.mean(ious)), "f1": float(np.mean(f1s)),
        "brier": float(np.mean(briers)), "nll": float(np.mean(nlls)),
        "ece": compute_ece(all_p, all_y), "div": float(np.mean(divs)),
        "rho_ue": float(np.mean(rhos)) if rhos else 0.0,
        "ms": float(np.mean(ms_list)),
    }
    print(f"  {name:24s} | IoU={res['iou']:.4f} F1={res['f1']:.4f} Brier={res['brier']:.4f} NLL={res['nll']:.4f} ECE={res['ece']:.4f} Div={res['div']:.4f} rho={res['rho_ue']:.3f} ms={res['ms']:.1f}", flush=True)
    return res


def load_synth_pairs(split_key="flow_val_parts", limit=240):
    splits = json.load(open("data/splits.json"))
    d = "repos/CogniPlan/dataset/maps_train_inpaint"
    pairs = []
    if split_key == "test_inpaint":
        d = "repos/CogniPlan/dataset/maps_eval_inpaint"
        fns = sorted([f for f in os.listdir(os.path.join(d, "part")) if f.endswith(".png")])
    else:
        fns = list(splits[split_key])[:limit]
    for fn in fns:
        base = "_".join(fn.split("_")[:-1])
        part = np.array(Image.open(os.path.join(d, "part", fn)).convert("L"), dtype=np.uint8)
        full = np.array(Image.open(os.path.join(d, "full", f"{base}.png")).convert("L"), dtype=np.uint8)
        gt_free = ((full == 255) | (full == 208)).astype(np.float32)
        # Note: CogniPlan PNGs already use 255/1/127
        pairs.append((part, gt_free))
    return pairs


def load_kth_pairs(split_key="kth_dev"):
    splits = json.load(open("data/splits.json"))
    pairs = []
    for item in splits[split_key]:
        gt, reach, st = load_kth_map(item["map_dir"], item["start_xy"])
        belief = np.full(gt.shape, UNKNOWN, dtype=np.uint8)
        sensor_work_jit(st[0], st[1], 40, belief, gt, 720, FREE, OCCUPIED, 10)
        # Second scan offset into observed free space for richer partial map
        fys, fxs = np.where((belief == FREE) & reach)
        if len(fxs) > 30:
            d2 = (fxs - st[0]) ** 2 + (fys - st[1]) ** 2
            pick = int(np.argsort(d2)[int(0.85 * len(d2))])
            sensor_work_jit(int(fxs[pick]), int(fys[pick]), 40, belief, gt, 720, FREE, OCCUPIED, 10)
        pairs.append((belief, (gt == FREE).astype(np.float32)))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unified_ckpt", required=True)
    ap.add_argument("--synth_ckpt", required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()

    if args.split == "dev":
        s_pairs = load_synth_pairs("flow_val_parts", limit=240)
        k_pairs = load_kth_pairs("kth_dev")
        print(f"=== DEV CALIBRATION: flow_val ({len(s_pairs)}) & kth_dev ({len(k_pairs)}) ===")
    else:
        s_pairs = load_synth_pairs("test_inpaint", limit=9999)
        k_pairs = load_kth_pairs("kth_test")
        print(f"=== LOCKED TEST CALIBRATION: maps_eval_inpaint ({len(s_pairs)}) & kth_test ({len(k_pairs)}) ===")

    out = {"split": args.split, "synth": [], "kth": []}
    fu = FlowLayoutPredictorV4(args.unified_ckpt, device="cuda", use_bf16=True)
    fs = FlowLayoutPredictorV4(args.synth_ckpt, device="cuda", use_bf16=True)
    wg = WGANPredictorWrapper(device="cuda")
    lm = LaMaEnsembleWrapper(device="cuda", use_ensemble=True)

    # Warmup all predictors
    dummy = s_pairs[0][0]
    for _ in range(3):
        fu.predict_arbitrary_map(dummy, (64, 64), marginal_only=True)
        fs.predict_arbitrary_map(dummy, (64, 64), marginal_only=True)
        wg.predict_arbitrary_map(dummy, (64, 64), n_samples=4)
        lm.predict_arbitrary_map(dummy, (64, 64))

    for dom, pairs in [("synth", s_pairs), ("kth", k_pairs)]:
        print(f"\n--- {dom.upper()} (n={len(pairs)}) ---")
        out[dom].append(eval_set("Cond. WGAN (K=4)", wg, pairs, kind="wgan", n_samples=4))
        out[dom].append(eval_set("LaMa-Ensemble (K=3)", lm, pairs, kind="lama", n_samples=3))
        out[dom].append(eval_set("FlowV4-Synth (t=0)", fs, pairs, kind="flow_v4", marginal_only=True))
        out[dom].append(eval_set("FlowV4-Unified (t=0)", fu, pairs, kind="flow_v4", marginal_only=True))
        if dom == "synth":
            out[dom].append(eval_set("FlowV4-Unified (K=4,S=4)", fu, pairs, kind="flow_v4", marginal_only=False, n_samples=4, n_steps=4))

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSAVED -> {args.out_json}")


if __name__ == "__main__":
    main()
