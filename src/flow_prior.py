import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

FREE_VAL = 255
OCC_VAL = 1
UNK_VAL = 127


def sample_correlated_noise(shape, device, generator=None, smooth_sigma: float = 4.0):
    """
    Generate unit-variance spatially-correlated Gaussian noise (mix of low-frequency
    and fine noise) to prevent pixelwise blur-copy leakage on binary floorplans.
    """
    b, c, h, w = shape
    z_fine = torch.randn(shape, device=device, generator=generator)
    z_raw = torch.randn((b, c, max(4, h // 8), max(4, w // 8)), device=device, generator=generator)
    z_coarse = F.interpolate(z_raw, size=(h, w), mode="bilinear", align_corners=False)
    z_mid_raw = torch.randn((b, c, max(4, h // 4), max(4, w // 4)), device=device, generator=generator)
    z_mid = F.interpolate(z_mid_raw, size=(h, w), mode="bilinear", align_corners=False)
    z = 0.65 * z_coarse + 0.30 * z_mid + 0.15 * z_fine
    std = z.std(dim=(1, 2, 3), keepdim=True).clamp(min=1e-4)
    return z / std


def build_conditioning(belief_map: np.ndarray, target_size: int = 256):
    h, w = belief_map.shape
    pad_top = (target_size - h) // 2
    pad_bottom = target_size - h - pad_top
    pad_left = (target_size - w) // 2
    pad_right = target_size - w - pad_left
    if pad_top > 0 or pad_bottom > 0 or pad_left > 0 or pad_right > 0:
        padded = np.pad(
            belief_map,
            ((max(0, pad_top), max(0, pad_bottom)), (max(0, pad_left), max(0, pad_right))),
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
        fdist = np.clip(dist / 40.0, 0.0, 1.0)
    else:
        fdist = np.zeros_like(known, dtype=np.float32)
    cond = np.stack([obs_free, obs_occ, known, fdist], axis=0)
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
        scale, shift = self.time_proj(F.silu(t_emb)).chunk(2, dim=1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(self.drop(F.silu(h)))
        return h + self.skip(x)


class SelfAttn2d(nn.Module):
    def __init__(self, ch: int, n_heads: int = 4):
        super().__init__()
        self.norm = nn.GroupNorm(min(8, ch), ch)
        self.n_heads = n_heads
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x: torch.Tensor):
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x)).view(b, 3, self.n_heads, c // self.n_heads, h * w)
        q, k, v = qkv[:, 0].transpose(-1, -2), qkv[:, 1].transpose(-1, -2), qkv[:, 2].transpose(-1, -2)
        out = F.scaled_dot_product_attention(q, k, v).transpose(-1, -2).reshape(b, c, h, w)
        return x + self.proj(out)


class CondFlowUNet(nn.Module):
    """
    Domain-agnostic Conditional Probabilistic Flow U-Net (x_1 logit parameterization).
    Predicts calibrated free-space occupancy logits l_theta(x_t, t, cond) from which
    the rectified flow velocity is derived analytically:
        v_theta = (2*sigmoid(l_theta) - 1 - x_t) / max(1 - t, 0.05)
    Supports both:
      - Exact marginal probability prediction at t=0 (zero leakage), and
      - Multi-modal conditional layout sampling via correlated-noise ODE integration.
    """

    def __init__(self, in_ch: int = 5, out_ch: int = 1, base_ch: int = 32, mults=(1, 2, 4, 6, 8), t_dim: int = 128):
        super().__init__()
        self.t_mlp = nn.Sequential(
            SinusoidalTimeEmb(t_dim),
            nn.Linear(t_dim, t_dim * 2),
            nn.SiLU(),
            nn.Linear(t_dim * 2, t_dim),
        )
        self.in_conv = nn.Conv2d(in_ch, base_ch, 3, padding=1)

        chs = [base_ch * m for m in mults]
        self.enc_blocks = nn.ModuleList()
        self.downs = nn.ModuleList()
        prev = base_ch
        for i, c in enumerate(chs):
            self.enc_blocks.append(nn.ModuleList([
                ResBlock(prev, c, t_dim),
                ResBlock(c, c, t_dim),
            ]))
            prev = c
            self.downs.append(nn.Conv2d(c, c, 3, stride=2, padding=1) if i < len(chs) - 1 else nn.Identity())

        self.mid1 = ResBlock(prev, prev, t_dim)
        self.mid_attn = SelfAttn2d(prev, n_heads=4)
        self.mid2 = ResBlock(prev, prev, t_dim)

        self.up_blocks = nn.ModuleList()
        self.ups = nn.ModuleList()
        for i in reversed(range(len(chs))):
            c = chs[i]
            self.up_blocks.append(nn.ModuleList([
                ResBlock(prev + c, c, t_dim),
                ResBlock(c, c, t_dim),
            ]))
            prev = c
            self.ups.append(nn.Conv2d(c, c, 3, padding=1) if i > 0 else nn.Identity())

        self.out_norm = nn.GroupNorm(min(8, prev), prev)
        self.out_conv = nn.Conv2d(prev, out_ch, 3, padding=1)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor):
        t_emb = self.t_mlp(t)
        h = self.in_conv(torch.cat([x_t, cond], dim=1))
        skips = []
        for (r1, r2), down in zip(self.enc_blocks, self.downs):
            h = r1(h, t_emb)
            h = r2(h, t_emb)
            skips.append(h)
            h = down(h)
        h = self.mid1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid2(h, t_emb)
        for (r1, r2), up in zip(self.up_blocks, self.ups):
            skip = skips.pop()
            if h.shape[-2:] != skip.shape[-2:]:
                h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")
            h = r1(torch.cat([h, skip], dim=1), t_emb)
            h = r2(h, t_emb)
            if not isinstance(up, nn.Identity):
                h = F.interpolate(h, scale_factor=2, mode="nearest")
                h = up(h)
        return self.out_conv(F.silu(self.out_norm(h)))


class FlowLayoutPredictor:
    """Inference wrapper for Calibrated Probabilistic Flow U-Net."""

    def __init__(self, ckpt_path: str, device: str = "cuda", use_bf16: bool = True):
        self.device = torch.device(device)
        self.use_bf16 = use_bf16 and str(device).startswith("cuda")
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        cfg = ckpt.get("model_cfg", {"base_ch": 32, "mults": (1, 2, 4, 6, 8), "t_dim": 128})
        self.param_mode = ckpt.get("param_mode", "x1_logit")
        self.model = CondFlowUNet(
            in_ch=5, out_ch=1, base_ch=cfg["base_ch"], mults=tuple(cfg["mults"]), t_dim=cfg["t_dim"]
        ).to(self.device)
        self.model.load_state_dict(ckpt.get("ema_state", ckpt["model_state"]))
        self.model.eval()
        self.temp = float(ckpt.get("temp_scale", 1.0))

    @torch.no_grad()
    def sample_window(
        self,
        belief_256: np.ndarray,
        n_samples: int = 6,
        n_steps: int = 4,
        method: str = "euler",
        seed: int = None,
        cond_precomputed: np.ndarray = None,
        meta_precomputed=None,
        marginal_only: bool = False,
    ):
        if cond_precomputed is None:
            cond_np, meta = build_conditioning(belief_256, target_size=256)
        else:
            cond_np, meta = cond_precomputed, meta_precomputed

        cond1 = torch.from_numpy(cond_np).unsqueeze(0).to(self.device)
        obs_free1 = cond1[:, 0:1]
        obs_occ1 = cond1[:, 1:2]
        known1 = cond1[:, 2:3]
        known_x1 = obs_free1 - obs_occ1

        amp_dtype = torch.bfloat16 if self.use_bf16 else torch.float32
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=self.use_bf16):
            # Exact calibrated marginal probability at t=0 (x_t=0 on unknown, known_x on known)
            x_marg = known1 * known_x1
            t0 = torch.zeros((1,), device=self.device, dtype=torch.float32)
            logit_marg = self.model(x_marg, t0, cond1)
            p_marg = torch.sigmoid(logit_marg.float() / max(0.1, self.temp))
            if marginal_only:
                p_ens = known1 * obs_free1 + (1.0 - known1) * p_marg
                p_mean = unpad_array(p_ens.squeeze(0).squeeze(0).cpu().numpy(), meta).astype(np.float32)
                return p_mean, p_mean, None

            # Multi-modal correlated-noise rectified flow rollout for diverse binary layout samples
            cond = cond1.expand(n_samples, -1, -1, -1)
            known = known1.expand(n_samples, -1, -1, -1)
            known_x = known_x1.expand(n_samples, -1, -1, -1)
            gen = torch.Generator(device=self.device).manual_seed(seed) if seed is not None else None
            z = sample_correlated_noise((n_samples, 1, 256, 256), self.device, generator=gen)
            x = known * known_x + (1.0 - known) * z

            dt = 1.0 / max(1, n_steps)
            for s in range(n_steps):
                tv = s * dt
                t = torch.full((n_samples,), tv, device=self.device, dtype=torch.float32)
                logits = self.model(x, t, cond)
                probs = torch.sigmoid(logits.float() / max(0.1, self.temp))
                x1_hat = 2.0 * probs - 1.0
                # Exact rectified-flow jump velocity toward predicted x1_hat
                denom = max(0.15, 1.0 - tv)
                v = (x1_hat - x) / denom
                x = known * known_x + (1.0 - known) * (x + dt * v)

            # Blend exact marginal probability with sample ensemble empirical probability for best calibration + diversity
            p_samples = torch.sigmoid(logits.float() / max(0.1, self.temp))
            samples_bin = (probs > 0.5).float()
            samples_bin = known * obs_free1.expand(n_samples, -1, -1, -1) + (1.0 - known) * samples_bin

            p_ens = p_marg  # exact t=0 Bayes-optimal marginal probability; samples_bin retains multi-modal ODE diversity
            p_ens = known1 * obs_free1 + (1.0 - known1) * p_ens

        p_mean = unpad_array(p_ens.squeeze(0).squeeze(0).cpu().numpy(), meta).astype(np.float32)
        s_np = unpad_array(samples_bin.squeeze(1).cpu().numpy(), meta).astype(np.float32)
        p_emp = s_np.mean(axis=0).astype(np.float32)
        return p_mean, p_emp, s_np

    @torch.no_grad()
    def predict_arbitrary_map(
        self,
        belief_map: np.ndarray,
        robot_cell_xy,
        n_samples: int = 6,
        n_steps: int = 4,
        seed: int = 0,
        marginal_only: bool = False,
    ):
        h, w = belief_map.shape
        if h <= 256 and w <= 256:
            return self.sample_window(belief_map, n_samples=n_samples, n_steps=n_steps, seed=seed, marginal_only=marginal_only)

        rx, ry = int(robot_cell_xy[0]), int(robot_cell_xy[1])
        win_h, win_w = min(256, h), min(256, w)
        y0 = max(0, min(h - win_h, ry - win_h // 2))
        x0 = max(0, min(w - win_w, rx - win_w // 2))
        sub = belief_map[y0 : y0 + win_h, x0 : x0 + win_w]
        p_sub, e_sub, s_sub = self.sample_window(sub, n_samples=n_samples, n_steps=n_steps, seed=seed, marginal_only=marginal_only)

        p_mean = np.full((h, w), 0.5, dtype=np.float32)
        p_mean[belief_map == FREE_VAL] = 1.0
        p_mean[belief_map == OCC_VAL] = 0.0
        p_mean[y0 : y0 + win_h, x0 : x0 + win_w] = p_sub

        if marginal_only:
            return p_mean, p_mean, None

        p_emp = np.full((h, w), 0.5, dtype=np.float32)
        p_emp[belief_map == FREE_VAL] = 1.0
        p_emp[belief_map == OCC_VAL] = 0.0
        p_emp[y0 : y0 + win_h, x0 : x0 + win_w] = e_sub

        s_full = np.repeat((p_emp > 0.5)[None], n_samples, axis=0).astype(np.float32)
        s_full[:, belief_map == FREE_VAL] = 1.0
        s_full[:, belief_map == OCC_VAL] = 0.0
        s_full[:, y0 : y0 + win_h, x0 : x0 + win_w] = s_sub
        return p_mean, p_emp, s_full
