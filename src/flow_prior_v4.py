import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

FREE_VAL = 255
OCC_VAL = 1
UNK_VAL = 127


def sample_correlated_noise(shape, device, generator=None):
    """Unit-variance multi-scale correlated Gaussian noise for binary layout sampling."""
    b, c, h, w = shape
    z_fine = torch.randn(shape, device=device, generator=generator)
    z_raw = torch.randn((b, c, max(4, h // 8), max(4, w // 8)), device=device, generator=generator)
    z_coarse = F.interpolate(z_raw, size=(h, w), mode="bilinear", align_corners=False)
    z_mid_raw = torch.randn((b, c, max(4, h // 4), max(4, w // 4)), device=device, generator=generator)
    z_mid = F.interpolate(z_mid_raw, size=(h, w), mode="bilinear", align_corners=False)
    z = 0.65 * z_coarse + 0.30 * z_mid + 0.15 * z_fine
    std = z.std(dim=(1, 2, 3), keepdim=True).clamp(min=1e-4)
    return z / std


def build_conditioning_v4(belief_map: np.ndarray, target_size: int = 256):
    """
    Domain-normalized 5-channel conditioning (removes scale-leaking edt/40):
      ch0: obs_free (0/1)
      ch1: obs_occ (0/1)
      ch2: known (0/1)
      ch3: local_frontier_band = exp(-edt(unknown)/8.0) * (1 - known)
      ch4: obs_free_ratio (scalar broadcast of observed free fraction)
    """
    h, w = belief_map.shape
    pad_top = max(0, (target_size - h) // 2)
    pad_bottom = max(0, target_size - h - pad_top)
    pad_left = max(0, (target_size - w) // 2)
    pad_right = max(0, target_size - w - pad_left)
    if pad_top > 0 or pad_bottom > 0 or pad_left > 0 or pad_right > 0:
        padded = np.pad(
            belief_map,
            ((pad_top, pad_bottom), (pad_left, pad_right)),
            mode="constant",
            constant_values=UNK_VAL,
        )
    else:
        padded = belief_map
    obs_free = (padded == FREE_VAL).astype(np.float32)
    obs_occ = (padded == OCC_VAL).astype(np.float32)
    known = ((padded == FREE_VAL) | (padded == OCC_VAL)).astype(np.float32)
    unknown = (1.0 - known).astype(np.uint8)
    if unknown.any() and known.any():
        dist = distance_transform_edt(unknown).astype(np.float32)
        fband = np.exp(-dist / 8.0).astype(np.float32) * (1.0 - known)
    else:
        fband = np.zeros_like(known, dtype=np.float32)
    n_known = float(known.sum())
    free_ratio = float(obs_free.sum() / n_known) if n_known >= 1.0 else 0.5
    fr_ch = np.full_like(known, free_ratio, dtype=np.float32)
    cond = np.stack([obs_free, obs_occ, known, fband, fr_ch], axis=0)
    meta = (pad_top, pad_bottom, pad_left, pad_right, h, w)
    return cond, meta


def unpad_array(arr: np.ndarray, meta):
    pad_top, pad_bottom, pad_left, pad_right, h, w = meta
    return arr[..., pad_top : pad_top + h, pad_left : pad_left + w]


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor):
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1)
        )
        args = t.float()[:, None] * freqs[None, :] * 1000.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, t_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(8, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_proj = nn.Linear(t_dim, out_ch * 2)
        self.norm2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.time_proj(F.silu(t_emb)).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(self.drop(F.silu(h)))
        return h + self.skip(x)


class SelfAttn2d(nn.Module):
    def __init__(self, ch: int, num_heads: int = 4):
        super().__init__()
        self.norm = nn.GroupNorm(min(8, ch), ch)
        self.attn = nn.MultiheadAttention(ch, num_heads, batch_first=True)

    def forward(self, x: torch.Tensor):
        b, c, h, w = x.shape
        qkv = self.norm(x).view(b, c, h * w).transpose(1, 2)
        out, _ = self.attn(qkv, qkv, qkv, need_weights=False)
        return x + out.transpose(1, 2).view(b, c, h, w)


class CondFlowUNetV4(nn.Module):
    """
    Domain-normalized Conditional Rectified-Flow U-Net (x1-logit parameterization).
    Input: concat([x_t (1ch), cond_v4 (5ch)]) -> 6 channels.
    """

    def __init__(self, cond_ch: int = 5, base: int = 48):
        super().__init__()
        t_dim = base * 4
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmb(base),
            nn.Linear(base, t_dim),
            nn.SiLU(),
            nn.Linear(t_dim, t_dim),
        )
        self.in_conv = nn.Conv2d(1 + cond_ch, base, 3, padding=1)

        # Encoder: 256 -> 128 -> 64 -> 32 -> 16
        self.enc1 = ResBlock(base, base, t_dim)
        self.down1 = nn.Conv2d(base, base, 4, stride=2, padding=1)

        self.enc2 = ResBlock(base, base * 2, t_dim)
        self.down2 = nn.Conv2d(base * 2, base * 2, 4, stride=2, padding=1)

        self.enc3 = ResBlock(base * 2, base * 4, t_dim)
        self.down3 = nn.Conv2d(base * 4, base * 4, 4, stride=2, padding=1)

        self.enc4 = ResBlock(base * 4, base * 4, t_dim)
        self.attn4 = SelfAttn2d(base * 4, num_heads=4)
        self.down4 = nn.Conv2d(base * 4, base * 4, 4, stride=2, padding=1)

        # Bottleneck: 16x16
        self.mid1 = ResBlock(base * 4, base * 4, t_dim)
        self.mid_attn = SelfAttn2d(base * 4, num_heads=4)
        self.mid2 = ResBlock(base * 4, base * 4, t_dim)

        # Decoder: 16 -> 32 -> 64 -> 128 -> 256
        self.up4 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec4 = ResBlock(base * 8, base * 4, t_dim)
        self.dattn4 = SelfAttn2d(base * 4, num_heads=4)

        self.up3 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec3 = ResBlock(base * 8, base * 2, t_dim)

        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec2 = ResBlock(base * 4, base, t_dim)

        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec1 = ResBlock(base * 2, base, t_dim)

        self.out_norm = nn.GroupNorm(min(8, base), base)
        self.out_conv = nn.Conv2d(base, 1, 3, padding=1)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor):
        t_emb = self.time_mlp(t)
        h0 = self.in_conv(torch.cat([x_t, cond], dim=1))
        e1 = self.enc1(h0, t_emb)
        e2 = self.enc2(self.down1(e1), t_emb)
        e3 = self.enc3(self.down2(e2), t_emb)
        e4 = self.attn4(self.enc4(self.down3(e3), t_emb))
        m = self.mid2(self.mid_attn(self.mid1(self.down4(e4), t_emb)), t_emb)
        d4 = self.dattn4(self.dec4(torch.cat([self.up4(m), e4], dim=1), t_emb))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1), t_emb)
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1), t_emb)
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1), t_emb)
        return self.out_conv(F.silu(self.out_norm(d1)))


def _make_blend_window(size: int = 256):
    y = np.hanning(size + 2)[1:-1].astype(np.float32)
    w = np.outer(y, y)
    return np.maximum(w, 0.05).astype(np.float32)


def _tile_starts(length: int, win: int = 256, stride: int = 160):
    if length <= win:
        return [0]
    starts = list(range(0, length - win, stride))
    if not starts or starts[-1] != length - win:
        starts.append(length - win)
    return starts


class FlowLayoutPredictorV4:
    """
    Inference wrapper supporting:
      - Fast single-pass marginal probability at t=0 (marginal_only=True)
      - Correlated-noise ODE rollout for multi-sample diversity analysis
      - Seamless Hann-weighted overlapping tiling for large maps (>256 px)
    """

    def __init__(self, ckpt_path: str, device: str = "cuda", use_bf16: bool = True):
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.use_bf16 = bool(use_bf16 and self.device.type == "cuda")
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model = CondFlowUNetV4(cond_ch=5, base=int(ckpt.get("base", 48))).to(self.device)
        state = ckpt.get("ema_state_dict", ckpt.get("state_dict", ckpt))
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        self.temp = float(ckpt.get("temperature", 1.0))
        self._blend_win = _make_blend_window(256)

    @torch.no_grad()
    def _predict_256(self, belief_256: np.ndarray, n_samples: int = 4, n_steps: int = 4,
                     seed: int = 0, marginal_only: bool = True):
        cond_np, meta = build_conditioning_v4(belief_256, target_size=256)
        cond1 = torch.from_numpy(cond_np).unsqueeze(0).to(self.device)
        obs_free1 = cond1[:, 0:1]
        obs_occ1 = cond1[:, 1:2]
        known1 = cond1[:, 2:3]
        known_x1 = obs_free1 - obs_occ1

        amp_dtype = torch.bfloat16 if self.use_bf16 else torch.float32
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=self.use_bf16):
            x_marg = known1 * known_x1
            t0 = torch.zeros((1,), device=self.device, dtype=torch.float32)
            logit_marg = self.model(x_marg, t0, cond1)
            p_marg = torch.sigmoid(logit_marg.float() / max(0.1, self.temp))
            if marginal_only:
                p_ens = known1 * obs_free1 + (1.0 - known1) * p_marg
                p_mean = unpad_array(p_ens.squeeze(0).squeeze(0).cpu().numpy(), meta).astype(np.float32)
                return p_mean, p_mean, None

            cond = cond1.expand(n_samples, -1, -1, -1)
            known = known1.expand(n_samples, -1, -1, -1)
            obs_free = obs_free1.expand(n_samples, -1, -1, -1)
            known_x = known_x1.expand(n_samples, -1, -1, -1)
            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(seed) & 0x7FFFFFFF)
            z = sample_correlated_noise((n_samples, 1, 256, 256), self.device, generator=gen)
            x = known * known_x + (1.0 - known) * z
            dt = 1.0 / max(1, n_steps)
            for s in range(n_steps):
                tv = s * dt
                t = torch.full((n_samples,), tv, device=self.device, dtype=torch.float32)
                logits = self.model(x, t, cond)
                probs = torch.sigmoid(logits.float() / max(0.1, self.temp))
                x1_hat = 2.0 * probs - 1.0
                v = (x1_hat - x) / max(0.15, 1.0 - tv)
                x = known * known_x + (1.0 - known) * (x + dt * v)
            s_bin = (x > 0.0).float() * (1.0 - known) + obs_free * known
            p_emp = s_bin.mean(dim=0, keepdim=True)
            p_ens = known1 * obs_free1 + (1.0 - known1) * p_marg
            p_mean = unpad_array(p_ens.squeeze(0).squeeze(0).cpu().numpy(), meta).astype(np.float32)
            p_emp_u = unpad_array(p_emp.squeeze(0).squeeze(0).cpu().numpy(), meta).astype(np.float32)
            s_bin_u = unpad_array(s_bin.squeeze(1).cpu().numpy(), meta).astype(np.float32)
            return p_mean, p_emp_u, s_bin_u

    @torch.no_grad()
    def predict_arbitrary_map(self, belief_map: np.ndarray, robot_xy, n_samples: int = 4, n_steps: int = 4,
                              seed: int = 0, marginal_only: bool = True, stride: int = 160):
        h, w = belief_map.shape
        if h <= 256 and w <= 256:
            return self._predict_256(belief_map, n_samples=n_samples, n_steps=n_steps,
                                     seed=seed, marginal_only=marginal_only)

        # Seamless Hann-weighted tiled inference covering the full map (no harsh cropping!)
        # For batch speed in marginal_only mode, run all tiles in a single GPU batch.
        ys = _tile_starts(h, 256, stride)
        xs = _tile_starts(w, 256, stride)
        win = self._blend_win
        out_sum = np.zeros((h, w), dtype=np.float32)
        wt_sum = np.zeros((h, w), dtype=np.float32)

        if marginal_only:
            cond_list, boxes = [], []
            for y0 in ys:
                for x0 in xs:
                    crop = belief_map[y0 : min(h, y0 + 256), x0 : min(w, x0 + 256)]
                    cond_np, meta = build_conditioning_v4(crop, target_size=256)
                    cond_list.append(cond_np)
                    boxes.append((y0, x0, meta))
            cond_b = torch.from_numpy(np.stack(cond_list, axis=0)).to(self.device)
            obs_free = cond_b[:, 0:1]
            obs_occ = cond_b[:, 1:2]
            known = cond_b[:, 2:3]
            x_marg = known * (obs_free - obs_occ)
            t0 = torch.zeros((cond_b.size(0),), device=self.device, dtype=torch.float32)
            amp_dtype = torch.bfloat16 if self.use_bf16 else torch.float32
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=self.use_bf16):
                logits = self.model(x_marg, t0, cond_b)
                p_marg = torch.sigmoid(logits.float() / max(0.1, self.temp))
                p_ens = (known * obs_free + (1.0 - known) * p_marg).squeeze(1).cpu().numpy()
            for idx, (y0, x0, meta) in enumerate(boxes):
                tile = unpad_array(p_ens[idx], meta).astype(np.float32)
                th, tw = tile.shape
                w_loc = win[:th, :tw]
                out_sum[y0 : y0 + th, x0 : x0 + tw] += tile * w_loc
                wt_sum[y0 : y0 + th, x0 : x0 + tw] += w_loc
            p_full = out_sum / np.maximum(wt_sum, 1e-6)
            p_full[belief_map == FREE_VAL] = 1.0
            p_full[belief_map == OCC_VAL] = 0.0
            return p_full.astype(np.float32), p_full.astype(np.float32), None

        # Multi-sample tiled rollout (used only for sample-diversity / UPEN / MapEx baselines)
        emp_sum = np.zeros((h, w), dtype=np.float32)
        s_sum = np.zeros((n_samples, h, w), dtype=np.float32)
        for ti, y0 in enumerate(ys):
            for tj, x0 in enumerate(xs):
                crop = belief_map[y0 : min(h, y0 + 256), x0 : min(w, x0 + 256)]
                pm, pe, sb = self._predict_256(crop, n_samples=n_samples, n_steps=n_steps,
                                               seed=seed + ti * 31 + tj * 7, marginal_only=False)
                th, tw = pm.shape
                w_loc = win[:th, :tw]
                out_sum[y0 : y0 + th, x0 : x0 + tw] += pm * w_loc
                emp_sum[y0 : y0 + th, x0 : x0 + tw] += pe * w_loc
                s_sum[:, y0 : y0 + th, x0 : x0 + tw] += sb * w_loc[None, :, :]
                wt_sum[y0 : y0 + th, x0 : x0 + tw] += w_loc
        wt = np.maximum(wt_sum, 1e-6)
        p_full = out_sum / wt
        p_emp = emp_sum / wt
        s_bin = (s_sum / wt[None, :, :] > 0.5).astype(np.float32)
        p_full[belief_map == FREE_VAL] = 1.0
        p_full[belief_map == OCC_VAL] = 0.0
        p_emp[belief_map == FREE_VAL] = 1.0
        p_emp[belief_map == OCC_VAL] = 0.0
        return p_full.astype(np.float32), p_emp.astype(np.float32), s_bin

    @torch.no_grad()
    def sample_window(self, belief_256: np.ndarray, n_samples: int = 4, n_steps: int = 4,
                      seed: int = 0, marginal_only: bool = False):
        return self._predict_256(belief_256, n_samples=n_samples, n_steps=n_steps,
                                 seed=seed, marginal_only=marginal_only)
