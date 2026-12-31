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
from PIL import Image
from scipy.ndimage import distance_transform_edt
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flow_prior_v4 import CondFlowUNetV4, sample_correlated_noise, FREE_VAL, OCC_VAL, UNK_VAL

COG_INPAINT = "repos/CogniPlan/dataset/maps_train_inpaint"


def make_tensors_v4(part: np.ndarray, gt_free: np.ndarray, target_size: int = 256,
                    jitter: bool = False, rng=None):
    h, w = part.shape
    # Random crop if larger than target_size (for large KTH floorplans)
    if h > target_size:
        y0 = rng.randint(0, h - target_size) if (jitter and rng is not None) else (h - target_size) // 2
        part = part[y0 : y0 + target_size, :]
        gt_free = gt_free[y0 : y0 + target_size, :]
        h = target_size
    if w > target_size:
        x0 = rng.randint(0, w - target_size) if (jitter and rng is not None) else (w - target_size) // 2
        part = part[:, x0 : x0 + target_size]
        gt_free = gt_free[:, x0 : x0 + target_size]
        w = target_size

    if jitter and rng is not None:
        pad_top = rng.randint(0, max(0, target_size - h))
        pad_left = rng.randint(0, max(0, target_size - w))
    else:
        pad_top = (target_size - h) // 2
        pad_left = (target_size - w) // 2
    pad_bottom = target_size - h - pad_top
    pad_right = target_size - w - pad_left

    p_pad = np.pad(part, ((pad_top, pad_bottom), (pad_left, pad_right)), mode="constant", constant_values=UNK_VAL)
    g_pad = np.pad(gt_free, ((pad_top, pad_bottom), (pad_left, pad_right)), mode="constant", constant_values=0.0)
    valid_pad = np.pad(np.ones((h, w), dtype=np.float32), ((pad_top, pad_bottom), (pad_left, pad_right)), mode="constant", constant_values=0.0)

    obs_free = (p_pad == FREE_VAL).astype(np.float32)
    obs_occ = (p_pad == OCC_VAL).astype(np.float32)
    known = ((p_pad == FREE_VAL) | (p_pad == OCC_VAL)).astype(np.float32)
    unknown = (1.0 - known).astype(np.uint8)
    if unknown.any() and known.any():
        dist = distance_transform_edt(unknown).astype(np.float32)
        fband = np.exp(-dist / 8.0).astype(np.float32) * (1.0 - known)
    else:
        dist = np.zeros_like(known, dtype=np.float32)
        fband = np.zeros_like(known, dtype=np.float32)

    n_known = float(known.sum())
    free_ratio = float(obs_free.sum() / n_known) if n_known >= 1.0 else 0.5
    fr_ch = np.full_like(known, free_ratio, dtype=np.float32)

    # Strictly proper weighted BCE mask (zero SoftDice bias!)
    # Uniformly weighted across unknown valid cells (light near-frontier emphasis preserves proper scoring!)
    weight = (1.0 - known) * valid_pad * (0.65 + 0.35 * np.exp(-dist / 16.0)) + 0.02 * known * valid_pad

    cond = np.stack([obs_free, obs_occ, known, fband, fr_ch], axis=0)
    x1 = (g_pad * 2.0 - 1.0)[None, :, :]
    return cond, x1, weight[None, :, :], ((1.0 - known) * valid_pad)[None, :, :], g_pad[None, :, :]


class MixedFlowDatasetV4(Dataset):
    """Supports synthetic CogniPlan PNG pairs + disjoint KTH NPZ pairs."""

    def __init__(self, synth_parts, kth_pairs=None, augment=True):
        self.items = [("synth", p) for p in synth_parts]
        self.n_synth = len(self.items)
        self.n_kth = 0
        if kth_pairs:
            self.items.extend([("kth", p) for p in kth_pairs])
            self.n_kth = len(kth_pairs)
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def _load(self, src, path):
        if src == "synth":
            part_path = os.path.join(COG_INPAINT, "part", path)
            base = "_".join(path.split("_")[:-1])
            full_path = os.path.join(COG_INPAINT, "full", f"{base}.png")
            part = np.array(Image.open(part_path).convert("L"), dtype=np.uint8)
            full = np.array(Image.open(full_path).convert("L"), dtype=np.uint8)
            gt_free = ((full == 255) | (full == 208)).astype(np.float32)
            return part, gt_free
        else:
            z = np.load(path)
            part = z["part"].astype(np.uint8)
            gt_free = z["gt_free"].astype(np.float32)
            return part, gt_free

    def __getitem__(self, idx):
        src, path = self.items[idx]
        part, gt_free = self._load(src, path)
        if self.augment:
            rng = random
            k = rng.randint(0, 3)
            if k:
                part = np.rot90(part, k).copy()
                gt_free = np.rot90(gt_free, k).copy()
            if rng.random() < 0.5:
                part = np.fliplr(part).copy()
                gt_free = np.fliplr(gt_free).copy()
            if rng.random() < 0.5:
                part = np.flipud(part).copy()
                gt_free = np.flipud(gt_free).copy()
            cond, x1, w_map, unk_valid, g_pad = make_tensors_v4(part, gt_free, jitter=True, rng=rng)
        else:
            cond, x1, w_map, unk_valid, g_pad = make_tensors_v4(part, gt_free, jitter=False)
        return (
            torch.from_numpy(cond),
            torch.from_numpy(x1),
            torch.from_numpy(w_map),
            torch.from_numpy(unk_valid),
            torch.from_numpy(g_pad),
        )


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (probs >= lo) & (probs < hi + (1e-6 if i == n_bins - 1 else 0.0))
        if m.any():
            ece += m.mean() * abs(probs[m].mean() - labels[m].mean())
    return float(ece)


@torch.no_grad()
def evaluate_marginal(model, loader, device, max_batches=40):
    model.eval()
    ious, f1s, briers, nlls = [], [], [], []
    all_p, all_y = [], []
    for bi, (cond, x1, w_map, unk_valid, g_pad) in enumerate(loader):
        if bi >= max_batches:
            break
        cond = cond.to(device)
        unk_valid = unk_valid.to(device)
        g_pad = g_pad.to(device)
        obs_free, obs_occ, known = cond[:, 0:1], cond[:, 1:2], cond[:, 2:3]
        x_marg = known * (obs_free - obs_occ)
        t0 = torch.zeros((cond.size(0),), device=device, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x_marg, t0, cond)
            probs = torch.sigmoid(logits.float()).clamp(1e-5, 1.0 - 1e-5)
        p_np = probs.cpu().numpy()
        y_np = g_pad.cpu().numpy()
        u_np = unk_valid.cpu().numpy() > 0.5
        for i in range(p_np.shape[0]):
            m = u_np[i, 0]
            if m.sum() < 20:
                continue
            p = p_np[i, 0][m]
            y = y_np[i, 0][m]
            pred = (p > 0.5).astype(np.float32)
            inter = (pred * y).sum()
            union = ((pred + y) > 0).sum()
            ious.append(float(inter / max(1.0, union)))
            f1s.append(float(2 * inter / max(1.0, pred.sum() + y.sum())))
            briers.append(float(np.mean((p - y) ** 2)))
            nlls.append(float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))))
            st = max(1, len(p) // 256)
            all_p.append(p[::st])
            all_y.append(y[::st])
    all_p = np.concatenate(all_p)
    all_y = np.concatenate(all_y)
    return {
        "iou": float(np.mean(ious)),
        "f1": float(np.mean(f1s)),
        "brier": float(np.mean(briers)),
        "nll": float(np.mean(nlls)),
        "ece": compute_ece(all_p, all_y),
    }


@torch.no_grad()
def fit_temperature(model, loaders, device):
    """Post-hoc temperature scaling minimizing NLL strictly on held-out validation splits."""
    logits_all, y_all = [], []
    model.eval()
    for loader in loaders:
        if loader is None:
            continue
        for bi, (cond, x1, w_map, unk_valid, g_pad) in enumerate(loader):
            if bi >= 30:
                break
            cond = cond.to(device)
            u = unk_valid.to(device) > 0.5
            g = g_pad.to(device)
            known = cond[:, 2:3]
            x_marg = known * (cond[:, 0:1] - cond[:, 1:2])
            t0 = torch.zeros((cond.size(0),), device=device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model(x_marg, t0, cond).float()
            l_np = lg.cpu().numpy()
            y_np = g.cpu().numpy()
            u_np = u.cpu().numpy()
            for i in range(l_np.shape[0]):
                m = u_np[i, 0]
                if m.sum() < 20:
                    continue
                lv = l_np[i, 0][m]
                yv = y_np[i, 0][m]
                st = max(1, len(lv) // 256)
                logits_all.append(lv[::st])
                y_all.append(yv[::st])
    lv = torch.from_numpy(np.concatenate(logits_all)).float()
    yv = torch.from_numpy(np.concatenate(y_all)).float()
    best_t, best_nll = 1.0, float("inf")
    for temp in np.linspace(0.65, 1.60, 39):
        nll = float(F.binary_cross_entropy_with_logits(lv / float(temp), yv).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(temp)
    return best_t, best_nll


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["unified", "synth"], required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--kth_pairs_dir", default="data/kth_train_pairs")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--base", type=int, default=48)
    ap.add_argument("--kth_weight_frac", type=float, default=0.45)
    ap.add_argument("--init_ckpt", default="")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits = json.load(open("data/splits.json"))
    synth_train = splits["flow_train_parts"]
    synth_val = splits["flow_val_parts"]

    kth_train_paths, kth_val_paths = [], []
    if args.mode == "unified":
        kth_train_paths = sorted(glob.glob(os.path.join(args.kth_pairs_dir, "train", "*.npz")))
        kth_val_paths = sorted(glob.glob(os.path.join(args.kth_pairs_dir, "val", "*.npz")))
        assert len(kth_train_paths) > 100, f"Too few KTH train pairs: {len(kth_train_paths)}"
        print(f"[unified] synth_train={len(synth_train)}, kth_train={len(kth_train_paths)}, synth_val={len(synth_val)}, kth_val={len(kth_val_paths)}", flush=True)
    else:
        print(f"[synth] synth_train={len(synth_train)}, synth_val={len(synth_val)}", flush=True)

    train_ds = MixedFlowDatasetV4(synth_train, kth_train_paths if args.mode == "unified" else None, augment=True)
    if args.mode == "unified":
        ws_s = (1.0 - args.kth_weight_frac) / max(1, train_ds.n_synth)
        ws_k = args.kth_weight_frac / max(1, train_ds.n_kth)
        sample_w = [ws_s] * train_ds.n_synth + [ws_k] * train_ds.n_kth
        # Cap epoch length at ~len(synth_train) so training converges cleanly and fast
        num_samples = min(14000, max(len(synth_train), 8000))
        sampler = WeightedRandomSampler(sample_w, num_samples=num_samples, replacement=True)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=6, pin_memory=True, drop_last=True)
    else:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=6, pin_memory=True, drop_last=True)

    val_s_ds = MixedFlowDatasetV4(synth_val[:400], None, augment=False)
    val_s_loader = DataLoader(val_s_ds, batch_size=16, shuffle=False, num_workers=4, pin_memory=True)
    val_k_loader = None
    if args.mode == "unified" and kth_val_paths:
        val_k_ds = MixedFlowDatasetV4([], kth_val_paths[:400], augment=False)
        val_k_loader = DataLoader(val_k_ds, batch_size=16, shuffle=False, num_workers=4, pin_memory=True)

    model = CondFlowUNetV4(cond_ch=5, base=args.base).to(device)
    if args.init_ckpt and os.path.exists(args.init_ckpt):
        ck0 = torch.load(args.init_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck0.get("ema_state_dict", ck0.get("state_dict", ck0)), strict=True)
        print(f"Initialized weights from {args.init_ckpt}", flush=True)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model CondFlowUNetV4 params={n_params:.2f}M | device={device}", flush=True)

    best_score = float("inf")
    history = []
    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        loss_acc, steps = 0.0, 0
        for cond, x1, w_map, unk_valid, g_pad in train_loader:
            cond = cond.to(device, non_blocking=True)
            x1 = x1.to(device, non_blocking=True)
            w_map = w_map.to(device, non_blocking=True)
            g_pad = g_pad.to(device, non_blocking=True)
            obs_free, obs_occ, known = cond[:, 0:1], cond[:, 1:2], cond[:, 2:3]
            known_x = obs_free - obs_occ
            B = cond.size(0)

            # 45% exact t=0 marginal input (x_t=0 on unknown), 55% correlated-noise rectified flow
            is_marg = (torch.rand(B, device=device) < 0.45)
            t = torch.rand(B, device=device)
            t[is_marg] = 0.0
            z = sample_correlated_noise(x1.shape, device)
            t4 = t[:, None, None, None]
            x_unk = (1.0 - t4) * z + t4 * x1
            x_unk[is_marg] = 0.0
            x_t = known * known_x + (1.0 - known) * x_unk

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x_t, t, cond)
                # Strictly proper weighted BCE loss (NO SoftDice!)
                bce_map = F.binary_cross_entropy_with_logits(logits.float(), g_pad, reduction="none")
                loss = (bce_map * w_map).sum() / w_map.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            # EMA update
            decay = 0.995 if ep > 2 else 0.97
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(decay).add_(pm, alpha=1.0 - decay)

            loss_acc += float(loss.item())
            steps += 1
        sched.step()

        ms = evaluate_marginal(ema, val_s_loader, device)
        mk = evaluate_marginal(ema, val_k_loader, device) if val_k_loader is not None else None
        # Combined selection strictly on validation Brier (proper scoring rule!)
        score = 0.5 * (ms["brier"] + mk["brier"]) if mk is not None else ms["brier"]
        dt = time.perf_counter() - t0
        msg = f"ep {ep:02d}/{args.epochs} ({dt:.1f}s) loss={loss_acc/max(1,steps):.4f} | synth IoU={ms['iou']:.4f} Brier={ms['brier']:.4f} ECE={ms['ece']:.4f}"
        if mk is not None:
            msg += f" | kth_val IoU={mk['iou']:.4f} Brier={mk['brier']:.4f} ECE={mk['ece']:.4f}"
        print(msg, flush=True)
        history.append({"epoch": ep, "loss": loss_acc / max(1, steps), "synth": ms, "kth_val": mk, "score": score})

        if score < best_score:
            best_score = score
            torch.save({
                "base": args.base,
                "mode": args.mode,
                "epoch": ep,
                "score_brier": best_score,
                "temperature": 1.0,
                "ema_state_dict": ema.state_dict(),
                "state_dict": model.state_dict(),
            }, os.path.join(args.out_dir, "best.pt"))

    # Post-hoc temperature scaling strictly on validation splits
    ckpt = torch.load(os.path.join(args.out_dir, "best.pt"), map_location=device, weights_only=False)
    ema.load_state_dict(ckpt["ema_state_dict"])
    temp, temp_nll = fit_temperature(ema, [val_s_loader, val_k_loader], device)
    ckpt["temperature"] = temp
    ckpt["val_nll_after_temp"] = temp_nll
    torch.save(ckpt, os.path.join(args.out_dir, "best.pt"))
    with open(os.path.join(args.out_dir, "history.json"), "w") as f:
        json.dump({"args": vars(args), "best_epoch": ckpt["epoch"], "best_score_brier": best_score,
                   "temperature": temp, "val_nll_after_temp": temp_nll, "history": history}, f, indent=2)
    print(f"DONE [{args.mode}] best_ep={ckpt['epoch']} brier={best_score:.4f} temp={temp:.3f} -> {args.out_dir}/best.pt", flush=True)


if __name__ == "__main__":
    main()
