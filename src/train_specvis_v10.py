"""
Multi-Domain Fine-Tuning of SpecVisNet v10 (Synthetic + HouseExpo + KTH-Train).
Warm-starts from locked runs/specvis_v8_d50/best.pt (identical 1.45M / 7.65 GFLOPs architecture).
Zero leakage: strictly disjoint from Synthetic Test/Holdout, HouseExpo Test, and KTH 9 test buildings.
"""
import argparse
import copy
import glob
import json
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import cv2
cv2.setNumThreads(1)
torch.set_num_threads(1)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from specvis_net import SpecVisNet
from train_specvis_v8 import MixedVisDatasetV8, evaluate_v8, fit_obs_temperature, soft_dice_loss_unk


class TriDomainVisDatasetV10(MixedVisDatasetV8):
    def __init__(self, synth_parts, he_pairs, kth_pairs, augment=True):
        self.items = [("synth", p) for p in synth_parts]
        self.n_synth = len(synth_parts)
        self.items.extend([("he", p) for p in he_pairs])
        self.n_he = len(he_pairs)
        self.items.extend([("kth", p) for p in kth_pairs])
        self.n_kth = len(kth_pairs)
        self.augment = augment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init_ckpt", default="runs/specvis_v8_d50/best.pt")
    ap.add_argument("--out_dir", default="runs/specvis_v10")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_samples", type=int, default=12000)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--w_he", type=float, default=0.32)
    ap.add_argument("--w_kth", type=float, default=0.28)
    ap.add_argument("--lambda_dice", type=float, default=0.30)
    ap.add_argument("--lambda_bnd", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sp = json.load(open("data/splits.json"))
    synth_tr = sp["flow_train_parts"]
    synth_va = sp["flow_val_parts"][:400]

    he_sp = json.load(open("data/houseexpo_v10/houseexpo_splits_v10.json"))
    he_tr = he_sp["pairs_train"]
    he_va = he_sp["pairs_val"]

    kth_tr = sorted(glob.glob("data/kth_xml_pairs/train/*.npz"))
    kth_va = sorted(glob.glob("data/kth_xml_pairs/val/*.npz"))[:400]

    print(f"[v10] train: synth={len(synth_tr)} he={len(he_tr)} kth={len(kth_tr)} | val: synth={len(synth_va)} he={len(he_va)} kth={len(kth_va)}", flush=True)

    tr_ds = TriDomainVisDatasetV10(synth_tr, he_tr, kth_tr, augment=True)
    w_syn = 1.0 - args.w_he - args.w_kth
    sw = (
        [w_syn / max(1, tr_ds.n_synth)] * tr_ds.n_synth
        + [args.w_he / max(1, tr_ds.n_he)] * tr_ds.n_he
        + [args.w_kth / max(1, tr_ds.n_kth)] * tr_ds.n_kth
    )
    sampler = WeightedRandomSampler(sw, num_samples=args.num_samples, replacement=True)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, sampler=sampler, num_workers=6, pin_memory=True, drop_last=True)

    vs_loader = DataLoader(MixedVisDatasetV8(synth_va, None, augment=False), batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
    vh_loader = DataLoader(MixedVisDatasetV8([], he_va, augment=False), batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
    vk_loader = DataLoader(MixedVisDatasetV8([], kth_va, augment=False), batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

    init_ck = torch.load(args.init_ckpt, map_location=device, weights_only=False)
    model = SpecVisNet(
        cond_ch=init_ck.get("cond_ch", 6),
        base=init_ck.get("base", 32),
        hi_ch=init_ck.get("hi_ch", 16),
        mults=tuple(init_ck.get("mults", [1, 2, 3, 4])),
        ctx_dim=init_ck.get("ctx_dim", 48),
    ).to(device)
    model.load_state_dict(init_ck["ema_state_dict"], strict=True)
    ema = copy.deepcopy(model).eval()

    # Check initial baseline scores before fine-tuning!
    ms0 = evaluate_v8(ema, vs_loader, device)
    mh0 = evaluate_v8(ema, vh_loader, device)
    mk0 = evaluate_v8(ema, vk_loader, device)
    print(f"ep 00 (init) | synth IoU={ms0['iou']:.4f} B={ms0['brier']:.4f} ECE={ms0['ece']:.4f} | "
          f"he_val IoU={mh0['iou']:.4f} B={mh0['brier']:.4f} ECE={mh0['ece']:.4f} | "
          f"kth_val IoU={mk0['iou']:.4f} B={mk0['brier']:.4f} ECE={mk0['ece']:.4f}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    best_score = float("inf")
    history = []
    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        loss_acc, steps = 0.0, 0
        for cond, ctx, w_bce, w_bnd, unk_valid, g_pad in tr_loader:
            cond = cond.to(device, non_blocking=True)
            ctx = ctx.to(device, non_blocking=True)
            w_bce = w_bce.to(device, non_blocking=True)
            w_bnd = w_bnd.to(device, non_blocking=True)
            unk_valid = unk_valid.to(device, non_blocking=True)
            g_pad = g_pad.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(cond, ctx)
                bce_map = F.binary_cross_entropy_with_logits(logits, g_pad, reduction="none")
                l_bce = (bce_map * w_bce).sum() / w_bce.sum().clamp(min=1.0)
                l_bnd = (bce_map * w_bnd).sum() / w_bnd.sum().clamp(min=1.0)
                l_dice = soft_dice_loss_unk(logits.float(), g_pad.float(), unk_valid.float())
                loss = l_bce + args.lambda_bnd * l_bnd + args.lambda_dice * l_dice
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.992).add_(pm, alpha=0.008)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
            loss_acc += float(loss.item())
            steps += 1
        sched.step()

        ms = evaluate_v8(ema, vs_loader, device)
        mh = evaluate_v8(ema, vh_loader, device)
        mk = evaluate_v8(ema, vk_loader, device)
        # Balanced 3-domain score (equal emphasis on keeping Synth & KTH strong while mastering HouseExpo!)
        score = (
            0.35 * (ms["brier"] - 0.12 * ms["iou"])
            + 0.35 * (mh["brier"] - 0.12 * mh["iou"])
            + 0.30 * (mk["brier"] - 0.12 * mk["iou"])
        )
        dt = time.perf_counter() - t0
        print(
            f"ep {ep:02d}/{args.epochs} ({dt:.1f}s) loss={loss_acc/max(1,steps):.4f} | "
            f"synth IoU={ms['iou']:.4f} B={ms['brier']:.4f} ECE={ms['ece']:.4f} | "
            f"he_val IoU={mh['iou']:.4f} B={mh['brier']:.4f} ECE={mh['ece']:.4f} | "
            f"kth_val IoU={mk['iou']:.4f} B={mk['brier']:.4f} ECE={mk['ece']:.4f} | sc={score:.4f}",
            flush=True,
        )
        history.append({"ep": ep, "loss": loss_acc / max(1, steps), "synth": ms, "he_val": mh, "kth_val": mk, "score": score})

        if score < best_score:
            best_score = score
            torch.save({
                "cond_ch": init_ck.get("cond_ch", 6),
                "base": init_ck.get("base", 32),
                "hi_ch": init_ck.get("hi_ch", 16),
                "mults": init_ck.get("mults", [1, 2, 3, 4]),
                "ctx_dim": init_ck.get("ctx_dim", 48),
                "mode": "tridomain_v10",
                "epoch": ep,
                "score": best_score,
                "temp_a": 1.0,
                "temp_b": 0.0,
                "ema_state_dict": ema.state_dict(),
                "state_dict": model.state_dict(),
            }, os.path.join(args.out_dir, "best.pt"))

    ckpt = torch.load(os.path.join(args.out_dir, "best.pt"), map_location=device, weights_only=False)
    ema.load_state_dict(ckpt["ema_state_dict"])
    ta, tb, nll_after = fit_obs_temperature(ema, [vs_loader, vh_loader, vk_loader], device)
    ckpt["temp_a"] = ta; ckpt["temp_b"] = tb; ckpt["temperature"] = ta; ckpt["val_nll_after_temp"] = nll_after
    torch.save(ckpt, os.path.join(args.out_dir, "best.pt"))
    with open(os.path.join(args.out_dir, "history.json"), "w") as f:
        json.dump({"best_epoch": ckpt["epoch"], "best_score": best_score, "temp_a": ta, "temp_b": tb, "history": history}, f, indent=2)
    with open(os.path.join(args.out_dir, "TRAIN_DONE"), "w") as f:
        f.write("OK\n")
    print(f"DONE SpecVisNet v10 best_ep={ckpt['epoch']} T=({ta:.3f},{tb:.3f}) -> {args.out_dir}/best.pt", flush=True)


if __name__ == "__main__":
    main()
