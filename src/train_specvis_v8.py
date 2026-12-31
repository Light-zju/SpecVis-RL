import argparse, copy, glob, json, os, random, sys, time, warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import distance_transform_edt, uniform_filter, binary_dilation, binary_erosion
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from specvis_net import SpecVisNet, FREE_VAL, OCC_VAL, UNK_VAL
from train_flow_prior_v4 import compute_ece

COG_INPAINT = "repos/CogniPlan/dataset/maps_train_inpaint"


def make_tensors_v8(part: np.ndarray, gt_free: np.ndarray, target_size: int = 256,
                    jitter: bool = False, rng=None):
    h, w = part.shape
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
        n_front = float(((dist <= 1.5) & (unknown == 1)).sum())
    else:
        dist = np.zeros_like(known, dtype=np.float32)
        fband = np.zeros_like(known, dtype=np.float32)
        n_front = 0.0

    n_free = float(obs_free.sum())
    n_occ = float(obs_occ.sum())
    n_known = max(1.0, n_free + n_occ)
    r_free = n_free / n_known
    r_occ = n_occ / n_known
    frac_known = (n_free + n_occ) / float(max(1, h * w))
    front_per_free = min(1.0, n_front / max(20.0, n_free) * 4.0)

    fr_ch = np.full_like(known, r_free, dtype=np.float32)
    wall_sum = uniform_filter(obs_occ, size=9, mode="constant")
    kn_sum = uniform_filter(known, size=9, mode="constant")
    wall_dens = np.where(kn_sum > 0.02, wall_sum / np.maximum(kn_sum, 0.02), r_occ).astype(np.float32)

    cond = np.stack([obs_free, obs_occ, known, fband, fr_ch, wall_dens], axis=0)
    ctx = np.array([r_free, r_occ, min(1.0, frac_known), front_per_free], dtype=np.float32)

    # Structural boundary mask (unknown cells within 2 px of GT free/occ transition)
    gb = g_pad > 0.5
    bnd = (binary_dilation(gb, iterations=2) ^ binary_erosion(gb, iterations=2)).astype(np.float32)
    unk_valid = (1.0 - known) * valid_pad
    w_bce = unk_valid * (0.60 + 0.40 * np.exp(-dist / 16.0)) + 0.02 * known * valid_pad
    w_bnd = unk_valid * bnd

    return cond, ctx, w_bce[None, :, :], w_bnd[None, :, :], unk_valid[None, :, :], g_pad[None, :, :]


class MixedVisDatasetV8(Dataset):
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
            return z["part"].astype(np.uint8), z["gt_free"].astype(np.float32)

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
            cond, ctx, w_bce, w_bnd, unk_valid, g_pad = make_tensors_v8(part, gt_free, jitter=True, rng=rng)
        else:
            cond, ctx, w_bce, w_bnd, unk_valid, g_pad = make_tensors_v8(part, gt_free, jitter=False)
        return (
            torch.from_numpy(cond),
            torch.from_numpy(ctx),
            torch.from_numpy(w_bce),
            torch.from_numpy(w_bnd),
            torch.from_numpy(unk_valid),
            torch.from_numpy(g_pad),
        )


@torch.no_grad()
def evaluate_v8(model, loader, device, max_batches=40):
    model.eval()
    ious, f1s, briers, nlls = [], [], [], []
    all_p, all_y = [], []
    for bi, (cond, ctx, w_bce, w_bnd, unk_valid, g_pad) in enumerate(loader):
        if bi >= max_batches:
            break
        cond = cond.to(device)
        ctx = ctx.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(cond, ctx)
            probs = torch.sigmoid(logits.float()).clamp(1e-5, 1.0 - 1e-5)
        p_np = probs.cpu().numpy()
        y_np = g_pad.numpy()
        u_np = unk_valid.numpy() > 0.5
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
def fit_obs_temperature(model, loaders, device):
    """
    Fits both scalar T and observable density-conditioned T(r_free) = a + b*r_free
    strictly on validation splits (zero domain IDs). Picks the lower-NLL parameterization.
    """
    logits_all, y_all, rf_all = [], [], []
    model.eval()
    for loader in loaders:
        if loader is None:
            continue
        for bi, (cond, ctx, w_bce, w_bnd, unk_valid, g_pad) in enumerate(loader):
            if bi >= 30:
                break
            cond = cond.to(device)
            ctx_gpu = ctx.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model(cond, ctx_gpu).float().cpu().numpy()
            y_np = g_pad.numpy()
            u_np = unk_valid.numpy() > 0.5
            rf_np = ctx.numpy()[:, 0]
            for i in range(lg.shape[0]):
                m = u_np[i, 0]
                if m.sum() < 20:
                    continue
                lv = lg[i, 0][m]
                yv = y_np[i, 0][m]
                st = max(1, len(lv) // 256)
                logits_all.append(lv[::st])
                y_all.append(yv[::st])
                rf_all.append(np.full(len(lv[::st]), rf_np[i], dtype=np.float32))
    lv = torch.from_numpy(np.concatenate(logits_all)).float()
    yv = torch.from_numpy(np.concatenate(y_all)).float()
    rf = torch.from_numpy(np.concatenate(rf_all)).float()

    # 1. Scalar grid search
    best_a, best_b, best_nll = 1.0, 0.0, float("inf")
    for temp in np.linspace(0.65, 2.20, 63):
        nll = float(F.binary_cross_entropy_with_logits(lv / float(temp), yv).item())
        if nll < best_nll:
            best_nll = nll
            best_a, best_b = float(temp), 0.0

    # 2. Observable 2-param T(r_free) optimization (only kept if clearly improves NLL)
    ta = torch.tensor(best_a, requires_grad=True)
    tb = torch.tensor(0.0, requires_grad=True)
    opt = torch.optim.Adam([ta, tb], lr=0.03)
    for _ in range(120):
        opt.zero_grad()
        temp_v = (ta + tb * rf).clamp(0.55, 2.5)
        loss = F.binary_cross_entropy_with_logits(lv / temp_v, yv)
        loss.backward()
        opt.step()
    nll_2p = float(F.binary_cross_entropy_with_logits(lv / (ta + tb * rf).clamp(0.55, 2.5), yv).item())
    if nll_2p < best_nll - 0.002:
        return float(ta.item()), float(tb.item()), nll_2p
    return best_a, 0.0, best_nll


def soft_dice_loss_unk(logits: torch.Tensor, target: torch.Tensor, unk_mask: torch.Tensor, eps: float = 1.0):
    probs = torch.sigmoid(logits)
    pm = probs * unk_mask
    tm = target * unk_mask
    inter = (pm * tm).sum(dim=(1, 2, 3))
    denom = pm.sum(dim=(1, 2, 3)) + tm.sum(dim=(1, 2, 3))
    has_unk = (unk_mask.sum(dim=(1, 2, 3)) > 20).float()
    dice = (2.0 * inter + eps) / (denom + eps)
    return ((1.0 - dice) * has_unk).sum() / has_unk.sum().clamp(min=1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["unified", "synth"], required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--kth_pairs_dir", default="data/kth_xml_pairs")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--hi_ch", type=int, default=16)
    ap.add_argument("--mults", type=str, default="1,2,3,4")
    ap.add_argument("--kth_weight_frac", type=float, default=0.38)
    ap.add_argument("--lambda_dice", type=float, default=0.30)
    ap.add_argument("--lambda_bnd", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mults = [int(x) for x in args.mults.split(",")]

    splits = json.load(open("data/splits.json"))
    synth_train = splits["flow_train_parts"]
    synth_val = splits["flow_val_parts"]

    kth_train_paths, kth_val_paths = [], []
    if args.mode == "unified":
        kth_train_paths = sorted(glob.glob(os.path.join(args.kth_pairs_dir, "train", "*.npz")))
        kth_val_paths = sorted(glob.glob(os.path.join(args.kth_pairs_dir, "val", "*.npz")))
        print(f"[unified] synth_train={len(synth_train)}, kth_train={len(kth_train_paths)}, synth_val={len(synth_val)}, kth_val={len(kth_val_paths)}", flush=True)
    else:
        print(f"[synth] synth_train={len(synth_train)}, synth_val={len(synth_val)}", flush=True)

    train_ds = MixedVisDatasetV8(synth_train, kth_train_paths if args.mode == "unified" else None, augment=True)
    if args.mode == "unified":
        ws_s = (1.0 - args.kth_weight_frac) / max(1, train_ds.n_synth)
        ws_k = args.kth_weight_frac / max(1, train_ds.n_kth)
        sample_w = [ws_s] * train_ds.n_synth + [ws_k] * train_ds.n_kth
        num_samples = 16000
        sampler = WeightedRandomSampler(sample_w, num_samples=num_samples, replacement=True)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=6, pin_memory=True, drop_last=True)
    else:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=6, pin_memory=True, drop_last=True)

    val_s_ds = MixedVisDatasetV8(synth_val[:400], None, augment=False)
    val_s_loader = DataLoader(val_s_ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
    val_k_loader = None
    if kth_val_paths:
        val_k_ds = MixedVisDatasetV8([], kth_val_paths[:400], augment=False)
        val_k_loader = DataLoader(val_k_ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

    model = SpecVisNet(cond_ch=6, base=args.base, hi_ch=args.hi_ch, mults=tuple(mults), ctx_dim=48).to(device)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.03)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"SpecVisNet(base={args.base}, hi_ch={args.hi_ch}, mults={mults}) params={n_params:.2f}M | dice={args.lambda_dice} bnd={args.lambda_bnd} kth_w={args.kth_weight_frac}", flush=True)

    # Combined validation selection criterion: lower Brier - 0.15 * IoU (balances calibration + sharp IoU)
    best_score = float("inf")
    history = []
    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        loss_acc, steps = 0.0, 0
        for cond, ctx, w_bce, w_bnd, unk_valid, g_pad in train_loader:
            cond = cond.to(device, non_blocking=True)
            ctx = ctx.to(device, non_blocking=True)
            w_bce = w_bce.to(device, non_blocking=True)
            w_bnd = w_bnd.to(device, non_blocking=True)
            unk_valid = unk_valid.to(device, non_blocking=True)
            g_pad = g_pad.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(cond, ctx).float()
                bce_map = F.binary_cross_entropy_with_logits(logits, g_pad, reduction="none")
                l_wbce = (bce_map * w_bce).sum() / w_bce.sum().clamp(min=1.0)
                l_dice = soft_dice_loss_unk(logits, g_pad, unk_valid)
                l_bnd = (bce_map * w_bnd).sum() / w_bnd.sum().clamp(min=1.0)
                loss = l_wbce + args.lambda_dice * l_dice + args.lambda_bnd * l_bnd
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            decay = 0.996 if ep > 3 else 0.97
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(decay).add_(pm, alpha=1.0 - decay)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)

            loss_acc += float(loss.item())
            steps += 1
        sched.step()

        ms = evaluate_v8(ema, val_s_loader, device)
        mk = evaluate_v8(ema, val_k_loader, device) if val_k_loader is not None else None
        if mk is not None:
            score = 0.5 * ((ms["brier"] - 0.12 * ms["iou"]) + (mk["brier"] - 0.12 * mk["iou"]))
        else:
            score = ms["brier"] - 0.12 * ms["iou"]
        dt = time.perf_counter() - t0
        msg = f"ep {ep:02d}/{args.epochs} ({dt:.1f}s) loss={loss_acc/max(1,steps):.4f} | synth IoU={ms['iou']:.4f} Brier={ms['brier']:.4f} ECE={ms['ece']:.4f}"
        if mk is not None:
            msg += f" | kth_val IoU={mk['iou']:.4f} Brier={mk['brier']:.4f} ECE={mk['ece']:.4f}"
        print(msg, flush=True)
        history.append({"epoch": ep, "loss": loss_acc / max(1, steps), "synth": ms, "kth_val": mk, "score": score})

        if score < best_score:
            best_score = score
            torch.save({
                "cond_ch": 6,
                "base": args.base,
                "hi_ch": args.hi_ch,
                "mults": mults,
                "ctx_dim": 48,
                "mode": args.mode,
                "epoch": ep,
                "score": best_score,
                "temp_a": 1.0,
                "temp_b": 0.0,
                "ema_state_dict": ema.state_dict(),
                "state_dict": model.state_dict(),
            }, os.path.join(args.out_dir, "best.pt"))

    ckpt = torch.load(os.path.join(args.out_dir, "best.pt"), map_location=device, weights_only=False)
    ema.load_state_dict(ckpt["ema_state_dict"])
    ta, tb, nll_after = fit_obs_temperature(ema, [val_s_loader, val_k_loader], device)
    ckpt["temp_a"] = ta
    ckpt["temp_b"] = tb
    ckpt["temperature"] = ta
    ckpt["val_nll_after_temp"] = nll_after
    torch.save(ckpt, os.path.join(args.out_dir, "best.pt"))
    with open(os.path.join(args.out_dir, "history.json"), "w") as f:
        json.dump({
            "args": vars(args), "best_epoch": ckpt["epoch"], "best_score": best_score,
            "temp_a": ta, "temp_b": tb, "val_nll_after_temp": nll_after, "history": history
        }, f, indent=2)
    print(f"DONE [{args.mode}] best_ep={ckpt['epoch']} score={best_score:.4f} T=({ta:.3f}, {tb:.3f}) -> {args.out_dir}/best.pt", flush=True)


if __name__ == "__main__":
    main()
