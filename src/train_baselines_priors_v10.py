"""
Fair Multi-Domain Fine-Tuning of Baseline Map Priors on the EXACT SAME TriDomainVisDatasetV10
as SpecVisNet (Synthetic-Train + HouseExpo-Train + KTH-Train; w_he=0.32, w_kth=0.28):
  - Part A: Conditional WGAN Generator -> runs/wgan_v10/best_gen.pt
  - Part B: LaMa-Ensemble (3 members)  -> runs/lama_v10/train_{1,2,3}.pt
Zero leakage: strictly disjoint from Synthetic Test/Holdout, HouseExpo Test, and KTH 9 test buildings.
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
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

torch.set_num_threads(1)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_specvis_v8 import MixedVisDatasetV8
from train_specvis_v10 import TriDomainVisDatasetV10
from lama_prior import _load_pl_state_dict, FFCResNetGenerator

COG_DIR = "repos/CogniPlan"
LAMA_BASE = "repos/MapEx/pretrained_models/weights/lama_ensemble"


def load_splits():
    sp = json.load(open("data/splits.json"))
    synth_tr = sp["flow_train_parts"]
    synth_va = sp["flow_val_parts"][:400]

    he_sp = json.load(open("data/houseexpo_v10/houseexpo_splits_v10.json"))
    he_tr = he_sp["pairs_train"]
    he_va = he_sp["pairs_val"]

    kth_tr = sorted(glob.glob("data/kth_xml_pairs/train/*.npz"))
    kth_va = sorted(glob.glob("data/kth_xml_pairs/val/*.npz"))[:400]
    return synth_tr, synth_va, he_tr, he_va, kth_tr, kth_va


def make_loader(tr_ds, batch_size, num_samples, w_he=0.32, w_kth=0.28, seed=2026):
    w_syn = 1.0 - w_he - w_kth
    sw = (
        [w_syn / max(1, tr_ds.n_synth)] * tr_ds.n_synth
        + [w_he / max(1, tr_ds.n_he)] * tr_ds.n_he
        + [w_kth / max(1, tr_ds.n_kth)] * tr_ds.n_kth
    )
    gen = torch.Generator()
    gen.manual_seed(seed)
    sampler = WeightedRandomSampler(sw, num_samples=num_samples, replacement=True, generator=gen)
    return DataLoader(tr_ds, batch_size=batch_size, sampler=sampler, num_workers=6, pin_memory=True, drop_last=True)


def _metrics_from_prob(p, g, unk_valid):
    m = unk_valid > 0.5
    if m.sum() == 0:
        return 0.0, 0.0, 0.0
    pm = p[m].float().clamp(1e-5, 1.0 - 1e-5)
    gm = g[m].float()
    brier = float(((pm - gm) ** 2).mean().item())
    pred = (pm > 0.5).float()
    inter = (pred * gm).sum().item()
    union = ((pred + gm) > 0).sum().item()
    iou = inter / max(1.0, union)
    return iou, brier, float(m.sum().item())


def _wgan_input(cond):
    # Match WGANPredictorWrapper._sample_256: free->+1, occ->-1, unk->(127/255*2-1)
    obs_free = cond[:, 0:1]
    obs_occ = cond[:, 1:2]
    known = cond[:, 2:3]
    unk_val = 127.0 / 255.0 * 2.0 - 1.0
    xb = obs_free * 1.0 + obs_occ * (-1.0) + (1.0 - known) * unk_val
    mask = 1.0 - known
    return xb, mask


@torch.no_grad()
def eval_wgan(netG, loader, device, oh_eval):
    netG.eval()
    i_sum, b_sum, w_sum = 0.0, 0.0, 0.0
    for cond, _ctx, _wb, _wbnd, unk_valid, g_pad in loader:
        cond = cond.to(device, non_blocking=True)
        unk_valid = unk_valid.to(device, non_blocking=True)
        g_pad = g_pad.to(device, non_blocking=True)
        xb, mask = _wgan_input(cond)
        B = xb.shape[0]
        oh = oh_eval.expand(B, -1)
        out = netG(xb, mask, oh)
        inp = out * mask + xb * (1.0 - mask)
        p = torch.sigmoid(2.5 * (inp + 0.3))
        iou, br, n = _metrics_from_prob(p, g_pad, unk_valid)
        i_sum += iou * n; b_sum += br * n; w_sum += n
    return i_sum / max(1.0, w_sum), b_sum / max(1.0, w_sum)


def train_wgan(splits, device):
    out_dir = "runs/wgan_v10"
    sentinel = os.path.join(out_dir, "WGAN_V10_DONE")
    if os.path.exists(sentinel):
        print("[WGAN v10] Already DONE, skipping.", flush=True)
        return
    os.makedirs(out_dir, exist_ok=True)
    if COG_DIR not in sys.path:
        sys.path.insert(0, COG_DIR)
    from mapinpaint.networks import Generator

    synth_tr, synth_va, he_tr, he_va, kth_tr, kth_va = splits
    random.seed(2026); np.random.seed(2026); torch.manual_seed(2026)

    gen_dir = os.path.join(COG_DIR, "checkpoints/wgan_inpainting")
    with open(os.path.join(gen_dir, "config.yaml"), "r") as f:
        cfg = yaml.load(f, Loader=yaml.SafeLoader)
    gen_ckpt = [f for f in os.listdir(gen_dir) if f.startswith("gen") and f.endswith(".pt")][0]
    netG = Generator(cfg["netG"], str(device).startswith("cuda")).to(device)
    netG.load_state_dict(torch.load(os.path.join(gen_dir, gen_ckpt), map_location=device, weights_only=False))

    onehots = torch.tensor(
        [[0.333, 0.333, 0.333], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        dtype=torch.float32, device=device,
    )
    oh_eval = onehots[0:1]

    tr_ds = TriDomainVisDatasetV10(synth_tr, he_tr, kth_tr, augment=True)
    vs_loader = DataLoader(MixedVisDatasetV8(synth_va, None, augment=False), batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
    vh_loader = DataLoader(MixedVisDatasetV8([], he_va, augment=False), batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
    vk_loader = DataLoader(MixedVisDatasetV8([], kth_va, augment=False), batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

    si, sb = eval_wgan(netG, vs_loader, device, oh_eval)
    hi, hb = eval_wgan(netG, vh_loader, device, oh_eval)
    ki, kb = eval_wgan(netG, vk_loader, device, oh_eval)
    print(f"[WGAN] ep 00 (init) | synth IoU={si:.4f} B={sb:.4f} | he IoU={hi:.4f} B={hb:.4f} | kth IoU={ki:.4f} B={kb:.4f}", flush=True)

    epochs = 12
    opt = torch.optim.AdamW(netG.parameters(), lr=2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    best_brier = float("inf")

    for ep in range(1, epochs + 1):
        tr_loader = make_loader(tr_ds, batch_size=32, num_samples=12000, seed=2026 + ep)
        netG.train()
        t0 = time.perf_counter()
        loss_acc, steps = 0.0, 0
        for cond, _ctx, w_bce, _wbnd, unk_valid, g_pad in tr_loader:
            cond = cond.to(device, non_blocking=True)
            unk_valid = unk_valid.to(device, non_blocking=True)
            g_pad = g_pad.to(device, non_blocking=True)
            xb, mask = _wgan_input(cond)
            B = xb.shape[0]
            oh_idx = torch.randint(0, 4, (B,), device=device)
            oh = onehots[oh_idx]
            tgt_val = g_pad * 2.0 - 1.0  # free->+1, occ->-1

            opt.zero_grad(set_to_none=True)
            out = netG(xb, mask, oh)
            logits = 2.5 * (out + 0.3)
            bce = F.binary_cross_entropy_with_logits(logits, g_pad, reduction="none")
            l1 = (out - tgt_val).abs()
            loss_u = ((bce + 0.35 * l1) * unk_valid).sum() / unk_valid.sum().clamp_min(1.0)
            known = 1.0 - mask
            loss_k = (l1 * known).sum() / known.sum().clamp_min(1.0)
            loss = loss_u + 0.05 * loss_k
            loss.backward()
            torch.nn.utils.clip_grad_norm_(netG.parameters(), 2.0)
            opt.step()
            loss_acc += float(loss.item()); steps += 1
        sched.step()

        si, sb = eval_wgan(netG, vs_loader, device, oh_eval)
        hi, hb = eval_wgan(netG, vh_loader, device, oh_eval)
        ki, kb = eval_wgan(netG, vk_loader, device, oh_eval)
        avg_b = (0.40 * sb + 0.32 * hb + 0.28 * kb)
        tag = ""
        if avg_b < best_brier:
            best_brier = avg_b
            torch.save(netG.state_dict(), os.path.join(out_dir, "best_gen.pt"))
            tag = " *BEST*"
        print(f"[WGAN] ep {ep:02d}/{epochs} ({time.perf_counter()-t0:.1f}s) loss={loss_acc/max(1,steps):.4f} | "
              f"synth IoU={si:.4f} B={sb:.4f} | he IoU={hi:.4f} B={hb:.4f} | kth IoU={ki:.4f} B={kb:.4f} | avgB={avg_b:.4f}{tag}", flush=True)

    with open(sentinel, "w") as f:
        f.write(f"OK best_avg_brier={best_brier:.6f}\n")
    print("[WGAN v10] DONE!", flush=True)


def _lama_input(cond):
    # Match LaMaEnsembleWrapper: 0=free, 1=occ, masked out where unknown; channel 3 is unk mask
    obs_free = cond[:, 0:1]
    obs_occ = cond[:, 1:2]
    known = cond[:, 2:3]
    mask = 1.0 - known
    img = obs_occ * 1.0 + obs_free * 0.0  # unknown already 0 when multiplied by known
    img3 = img.expand(-1, 3, -1, -1) * known
    return torch.cat([img3, mask], dim=1), mask


@torch.no_grad()
def eval_lama(net, loader, device):
    net.eval()
    i_sum, b_sum, w_sum = 0.0, 0.0, 0.0
    for cond, _ctx, _wb, _wbnd, unk_valid, g_pad in loader:
        cond = cond.to(device, non_blocking=True)
        unk_valid = unk_valid.to(device, non_blocking=True)
        g_pad = g_pad.to(device, non_blocking=True)
        inp, _mask = _lama_input(cond)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=False):
            out = net(inp)
        p_free = 1.0 - out[:, 0:1].float()
        iou, br, n = _metrics_from_prob(p_free, g_pad, unk_valid)
        i_sum += iou * n; b_sum += br * n; w_sum += n
    return i_sum / max(1.0, w_sum), b_sum / max(1.0, w_sum)


def train_lama_member(m_idx, splits, device):
    out_dir = "runs/lama_v10"
    os.makedirs(out_dir, exist_ok=True)
    out_pt = os.path.join(out_dir, f"train_{m_idx}.pt")
    done_m = os.path.join(out_dir, f"M{m_idx}_DONE")
    if os.path.exists(done_m) and os.path.exists(out_pt):
        print(f"[LaMa m={m_idx}] Already DONE, skipping.", flush=True)
        return

    synth_tr, synth_va, he_tr, he_va, kth_tr, kth_va = splits
    seed = 2026 + 100 * m_idx
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    cfg = dict(
        input_nc=4, output_nc=3, ngf=64, n_downsampling=3, n_blocks=18,
        add_out_act="sigmoid",
        init_conv_kwargs={"ratio_gin": 0, "ratio_gout": 0, "enable_lfu": False},
        downsample_conv_kwargs={"ratio_gin": 0, "ratio_gout": 0, "enable_lfu": False},
        resnet_conv_kwargs={"ratio_gin": 0.75, "ratio_gout": 0.75, "enable_lfu": False},
    )
    net = FFCResNetGenerator(**cfg).to(device)
    init_path = os.path.join(LAMA_BASE, f"train_{m_idx}", "models", "best.ckpt")
    sd = _load_pl_state_dict(init_path)
    net.load_state_dict(sd, strict=False)

    tr_ds = TriDomainVisDatasetV10(synth_tr, he_tr, kth_tr, augment=True)
    vs_loader = DataLoader(MixedVisDatasetV8(synth_va, None, augment=False), batch_size=16, shuffle=False, num_workers=2, pin_memory=True)
    vh_loader = DataLoader(MixedVisDatasetV8([], he_va, augment=False), batch_size=16, shuffle=False, num_workers=2, pin_memory=True)
    vk_loader = DataLoader(MixedVisDatasetV8([], kth_va, augment=False), batch_size=16, shuffle=False, num_workers=2, pin_memory=True)

    si, sb = eval_lama(net, vs_loader, device)
    hi, hb = eval_lama(net, vh_loader, device)
    ki, kb = eval_lama(net, vk_loader, device)
    print(f"[LaMa m={m_idx}] ep 00 (init) | synth IoU={si:.4f} B={sb:.4f} | he IoU={hi:.4f} B={hb:.4f} | kth IoU={ki:.4f} B={kb:.4f}", flush=True)

    epochs = 5
    opt = torch.optim.AdamW(net.parameters(), lr=5e-5, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-6)
    best_brier = float("inf")

    for ep in range(1, epochs + 1):
        tr_loader = make_loader(tr_ds, batch_size=16, num_samples=6000, seed=seed + ep)
        net.train()
        t0 = time.perf_counter()
        loss_acc, steps = 0.0, 0
        for cond, _ctx, _wb, _wbnd, unk_valid, g_pad in tr_loader:
            cond = cond.to(device, non_blocking=True)
            unk_valid = unk_valid.to(device, non_blocking=True)
            g_pad = g_pad.to(device, non_blocking=True)
            inp, mask = _lama_input(cond)
            known = 1.0 - mask
            tgt_occ = 1.0 - g_pad

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=False):
                out = net(inp)
                p_occ = out[:, 0:1].float().clamp(1e-5, 1.0 - 1e-5)
                bce = -(tgt_occ * torch.log(p_occ) + (1.0 - tgt_occ) * torch.log(1.0 - p_occ))
                l1 = (p_occ - tgt_occ).abs()
                loss_u = ((bce + 0.35 * l1) * unk_valid).sum() / unk_valid.sum().clamp_min(1.0)
                loss_k = (l1 * known).sum() / known.sum().clamp_min(1.0)
                loss = loss_u + 0.05 * loss_k
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            loss_acc += float(loss.item()); steps += 1
        sched.step()

        si, sb = eval_lama(net, vs_loader, device)
        hi, hb = eval_lama(net, vh_loader, device)
        ki, kb = eval_lama(net, vk_loader, device)
        avg_b = (0.40 * sb + 0.32 * hb + 0.28 * kb)
        tag = ""
        if avg_b < best_brier:
            best_brier = avg_b
            torch.save(net.state_dict(), out_pt)
            tag = " *BEST*"
        print(f"[LaMa m={m_idx}] ep {ep:02d}/{epochs} ({time.perf_counter()-t0:.1f}s) loss={loss_acc/max(1,steps):.4f} | "
              f"synth IoU={si:.4f} B={sb:.4f} | he IoU={hi:.4f} B={hb:.4f} | kth IoU={ki:.4f} B={kb:.4f} | avgB={avg_b:.4f}{tag}", flush=True)

    with open(done_m, "w") as f:
        f.write(f"OK best_avg_brier={best_brier:.6f}\n")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = load_splits()
    print(f"[FAIR PRIORS] train: synth={len(splits[0])} he={len(splits[2])} kth={len(splits[4])} | "
          f"val: synth={len(splits[1])} he={len(splits[3])} kth={len(splits[5])}", flush=True)
    train_wgan(splits, device)
    for m_idx in (1, 2, 3):
        train_lama_member(m_idx, splits, device)
    with open("runs/lama_v10/LAMA_V10_DONE", "w") as f:
        f.write("OK\n")
    print("[FAIR PRIORS] ALL DONE (WGAN + LaMa-Ensemble 3 members)!", flush=True)


if __name__ == "__main__":
    main()
