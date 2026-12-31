import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval
import cv2
from scipy.ndimage import distance_transform_edt, uniform_filter

FREE_VAL = 255
OCC_VAL = 1
UNK_VAL = 127


def _make_blend_window(size: int = 256, margin: int = 32):
    w1 = np.ones(size, dtype=np.float32)
    ramp = np.linspace(0.05, 1.0, margin, dtype=np.float32)
    w1[:margin] = ramp
    w1[-margin:] = ramp[::-1]
    return np.outer(w1, w1).astype(np.float32)


def _tile_starts(length: int, tile: int = 256, stride: int = 160):
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile, stride))
    if not starts or starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def build_conditioning_v8(belief_map: np.ndarray, target_size: int = 256):
    """
    Domain-invariant 6-channel observable conditioning + 4D layout-density context:
      ch0: obs_free
      ch1: obs_occ
      ch2: known
      ch3: frontier_band = exp(-edt(unknown)/8.0) * unknown
      ch4: obs_free_ratio (broadcast)
      ch5: local_wall_density (9x9 observed wall fraction)
    ctx4: [r_free, r_occ_per_known, frac_known, frontier_per_free]
    Zero GT access; zero domain labels.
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
    unknown_u8 = (known == 0).astype(np.uint8)
    has_unk = bool(unknown_u8.any())
    has_kn = bool((unknown_u8 == 0).any())
    if has_unk and has_kn:
        dist = cv2.distanceTransform(unknown_u8, cv2.DIST_L2, 5)
        fband = np.exp(-dist * (1.0 / 8.0)).astype(np.float32) * unknown_u8
        n_front = float(((dist <= 1.5) & (unknown_u8 == 1)).sum())
    else:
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
    # Fast OpenCV box filter (constant border matching scipy uniform_filter mode="constant")
    wall_sum = cv2.boxFilter(obs_occ, -1, (9, 9), normalize=True, borderType=cv2.BORDER_CONSTANT)
    kn_sum = cv2.boxFilter(known, -1, (9, 9), normalize=True, borderType=cv2.BORDER_CONSTANT)
    wall_dens = np.where(kn_sum > 0.02, wall_sum / np.maximum(kn_sum, 0.02), r_occ).astype(np.float32)

    cond = np.stack([obs_free, obs_occ, known, fband, fr_ch, wall_dens], axis=0)
    ctx = np.array([r_free, r_occ, min(1.0, frac_known), front_per_free], dtype=np.float32)
    meta = (pad_top, pad_bottom, pad_left, pad_right, h, w)
    return cond, ctx, meta


def unpad_array(arr: np.ndarray, meta):
    pad_top, pad_bottom, pad_left, pad_right, h, w = meta
    return arr[..., pad_top : pad_top + h, pad_left : pad_left + w]


class ConvBNSiLU(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 3, s: int = 1, p: int = 1, g: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, stride=s, padding=p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.SiLU(inplace=True)
        self.fused = False

    def fuse(self):
        if self.fused:
            return
        self.conv = fuse_conv_bn_eval(self.conv, self.bn)
        self.bn = nn.Identity()
        self.fused = True

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class ConvBN(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 3, s: int = 1, p: int = 1, g: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, stride=s, padding=p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.fused = False

    def fuse(self):
        if self.fused:
            return
        self.conv = fuse_conv_bn_eval(self.conv, self.bn)
        self.bn = nn.Identity()
        self.fused = True

    def forward(self, x):
        return self.bn(self.conv(x))


class DomainDensityFiLM(nn.Module):
    """Scale-invariant context encoder mapping observable 4D density vector to shared latent."""
    def __init__(self, in_dim: int = 4, emb_dim: int = 48):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, emb_dim),
            nn.SiLU(inplace=True),
            nn.Linear(emb_dim, emb_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, ctx: torch.Tensor):
        return self.mlp(ctx)


class SpectralMix2d(nn.Module):
    """
    Lightweight Fast Fourier Convolution (FFC) global spectral mixing branch.
    Provides exact image-wide receptive field over floorplan symmetries & corridors
    at <1% of LaMa's parameter and FLOP cost.
    """
    def __init__(self, ch: int):
        super().__init__()
        self.pre = ConvBNSiLU(ch, ch, k=1, s=1, p=0)
        # Complex 1x1 transform via concatenated real & imaginary channels
        self.spec_conv = nn.Conv2d(ch * 2, ch * 2, kernel_size=1, bias=False)
        self.spec_bn = nn.BatchNorm2d(ch * 2)
        self.post = ConvBN(ch, ch, k=1, s=1, p=0)
        self.act = nn.SiLU(inplace=True)
        self.fused = False

    def fuse(self):
        if self.fused:
            return
        self.pre.fuse()
        self.spec_conv = fuse_conv_bn_eval(self.spec_conv, self.spec_bn)
        self.spec_bn = nn.Identity()
        self.post.fuse()
        self.fused = True

    def forward(self, x: torch.Tensor):
        dtype = x.dtype
        h = self.pre(x)
        # Run FFT strictly in float32 for AMP bf16 stability & exact orthogonality
        hf = h.float()
        B, C, H, W = hf.shape
        ffted = torch.fft.rfft2(hf, norm="ortho")  # (B, C, H, W//2+1) complex64
        cat = torch.cat([ffted.real, ffted.imag], dim=1)
        cat = F.silu(self.spec_bn(self.spec_conv(cat.to(dtype))).float(), inplace=False)
        r_out, i_out = torch.chunk(cat, 2, dim=1)
        c_out = torch.complex(r_out, i_out)
        spatial = torch.fft.irfft2(c_out, s=(H, W), norm="ortho").to(dtype)
        return self.act(x + self.post(spatial))


class SpectralSpatialBlock(nn.Module):
    """
    Dual-branch Spectral-Spatial Visibility block with observable Layout-Density FiLM:
      - Local branch: BN-fusible 3x3 residual conv preserving crisp walls & doorways.
      - Spectral branch: SpectralMix2d (FFC) propagating global corridor/hall symmetry.
      - Fusion: 1x1 projection modulated by DomainDensityFiLM + residual skip.
    """
    def __init__(self, c_in: int, c_out: int, ctx_dim: int = 48, use_fft: bool = True):
        super().__init__()
        self.use_fft = bool(use_fft)
        self.in_proj = ConvBNSiLU(c_in, c_out, k=3, s=1, p=1)
        self.film = nn.Linear(ctx_dim, c_out * 2)
        if self.use_fft:
            c_loc = c_out // 2
            c_glb = c_out - c_loc
            self.c_loc = c_loc
            self.local_branch = nn.Sequential(
                ConvBNSiLU(c_loc, c_loc, k=3, s=1, p=1),
                ConvBN(c_loc, c_loc, k=3, s=1, p=1),
            )
            self.global_branch = SpectralMix2d(c_glb)
            self.fuse_proj = ConvBN(c_out, c_out, k=1, s=1, p=0)
        else:
            self.local_branch = nn.Sequential(
                ConvBNSiLU(c_out, c_out, k=3, s=1, p=1),
                ConvBN(c_out, c_out, k=3, s=1, p=1),
            )
            self.global_branch = None
            self.fuse_proj = None
        self.act = nn.SiLU(inplace=True)
        self.skip = nn.Conv2d(c_in, c_out, 1, bias=True) if c_in != c_out else nn.Identity()
        self.fused = False

    def fuse(self):
        if self.fused:
            return
        self.in_proj.fuse()
        for m in self.local_branch.modules():
            if m is not self.local_branch and hasattr(m, "fuse"):
                m.fuse()
        if self.global_branch is not None:
            self.global_branch.fuse()
        if self.fuse_proj is not None:
            self.fuse_proj.fuse()
        self.fused = True

    def forward(self, x: torch.Tensor, ctx_emb: torch.Tensor):
        h = self.in_proj(x)
        gamma, beta = self.film(ctx_emb).chunk(2, dim=-1)
        h = h * (1.0 + 0.25 * torch.tanh(gamma[:, :, None, None])) + 0.25 * beta[:, :, None, None]
        if self.use_fft:
            hl = h[:, : self.c_loc]
            hg = h[:, self.c_loc :]
            hl = hl + self.local_branch(hl)
            hg = self.global_branch(hg)
            h_out = self.fuse_proj(torch.cat([hl, hg], dim=1))
        else:
            h_out = self.local_branch(h)
        return self.act(h_out + self.skip(x))


class DoorwayGateSkip(nn.Module):
    """Full-resolution doorway-gated bypass preserving 1-cell apertures & wall edges."""
    def __init__(self, in_ch: int = 6, hi_ch: int = 16):
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNSiLU(in_ch, hi_ch, k=3, s=1, p=1),
            ConvBNSiLU(hi_ch, hi_ch, k=3, s=1, p=1),
        )
        # Gate emphasizes observed walls & near-frontier band where 1-cell doorways live
        self.gate = nn.Sequential(
            nn.Conv2d(in_ch, hi_ch, kernel_size=3, padding=1, bias=True),
            nn.Sigmoid(),
        )

    def fuse(self):
        for m in self.stem.modules():
            if hasattr(m, "fuse"):
                m.fuse()

    def forward(self, inp: torch.Tensor):
        return self.stem(inp) * self.gate(inp)


class LiteSelfAttn2d(nn.Module):
    """4-head SDPA spatial self-attention on 16x16 bottleneck."""
    def __init__(self, ch: int, num_heads: int = 4):
        super().__init__()
        self.norm = nn.LayerNorm(ch)
        self.qkv = nn.Linear(ch, ch * 3, bias=False)
        self.proj = nn.Linear(ch, ch)
        self.num_heads = num_heads
        self.head_dim = ch // num_heads

    def forward(self, x):
        b, c, h, w = x.shape
        seq = x.flatten(2).transpose(1, 2)
        s = self.norm(seq)
        qkv = self.qkv(s).reshape(b, h * w, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(b, h * w, c)
        seq = seq + self.proj(out)
        return seq.transpose(1, 2).reshape(b, c, h, w)


class SpecVisNet(nn.Module):
    """
    SpecVisNet: Dual-Branch Spectral-Spatial Visibility Network.
    Combines:
      1. Full-resolution DoorwayGateSkip (1-cell doorway preservation).
      2. Dual-branch SpectralSpatialBlocks (local 3x3 conv + global Fast Fourier Conv)
         at 64^2, 32^2, and 16^2 resolutions.
      3. Observable Layout-Density FiLM conditioning (eliminates Synth/KTH negative transfer
         without domain IDs).
      4. Single-pass BN-fusible direct calibrated log-odds prediction.
    """
    def __init__(self, cond_ch: int = 6, base: int = 32, hi_ch: int = 16,
                 mults=(1, 2, 3, 4), ctx_dim: int = 48):
        super().__init__()
        c1, c2, c3, cb = [base * m for m in mults]
        self.ctx_enc = DomainDensityFiLM(in_dim=4, emb_dim=ctx_dim)

        self.hi_gate = DoorwayGateSkip(in_ch=cond_ch, hi_ch=hi_ch)
        self.stem_down = ConvBNSiLU(cond_ch, c1, k=3, s=2, p=1)  # 256 -> 128

        self.enc1 = SpectralSpatialBlock(c1, c1, ctx_dim, use_fft=False)
        self.down1 = ConvBNSiLU(c1, c1, k=3, s=2, p=1)  # 128 -> 64

        self.enc2 = SpectralSpatialBlock(c1, c2, ctx_dim, use_fft=True)
        self.down2 = ConvBNSiLU(c2, c2, k=3, s=2, p=1)  # 64 -> 32

        self.enc3 = SpectralSpatialBlock(c2, c3, ctx_dim, use_fft=True)
        self.down3 = ConvBNSiLU(c3, c3, k=3, s=2, p=1)  # 32 -> 16

        self.mid1 = SpectralSpatialBlock(c3, cb, ctx_dim, use_fft=True)
        self.mid_attn = LiteSelfAttn2d(cb, num_heads=4)
        self.mid2 = SpectralSpatialBlock(cb, cb, ctx_dim, use_fft=True)

        self.up3 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec3 = SpectralSpatialBlock(cb + c3, c3, ctx_dim, use_fft=True)

        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec2 = SpectralSpatialBlock(c3 + c2, c2, ctx_dim, use_fft=True)

        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec1 = SpectralSpatialBlock(c2 + c1, c1, ctx_dim, use_fft=False)

        self.up_out = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.out_fuse = ConvBNSiLU(c1 + hi_ch, c1, k=3, s=1, p=1)
        self.out_head = nn.Conv2d(c1, 1, kernel_size=1)
        self._fused = False

    def fuse_for_inference(self):
        self.eval()
        if self._fused:
            return self
        for m in self.modules():
            if m is not self and hasattr(m, "fuse"):
                m.fuse()
        self._fused = True
        return self

    def forward(self, cond: torch.Tensor, ctx: torch.Tensor):
        ce = self.ctx_enc(ctx)
        h_hi = self.hi_gate(cond)
        e1 = self.enc1(self.stem_down(cond), ce)
        e2 = self.enc2(self.down1(e1), ce)
        e3 = self.enc3(self.down2(e2), ce)
        m = self.mid2(self.mid_attn(self.mid1(self.down3(e3), ce)), ce)
        d3 = self.dec3(torch.cat([self.up3(m), e3], dim=1), ce)
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1), ce)
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1), ce)
        return self.out_head(self.out_fuse(torch.cat([self.up_out(d1), h_hi], dim=1)))


class SpecVisPredictorV8:
    """Inference wrapper compatible with unified_sim / planners / evaluators."""
    def __init__(self, ckpt_path: str, device: str = "cuda", use_bf16: bool = True, use_cuda_graph: bool = False):
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.use_bf16 = bool(use_bf16 and self.device.type == "cuda")
        self.use_cuda_graph = bool(use_cuda_graph and self.device.type == "cuda")
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model = SpecVisNet(
            cond_ch=int(ckpt.get("cond_ch", 6)),
            base=int(ckpt.get("base", 32)),
            hi_ch=int(ckpt.get("hi_ch", 16)),
            mults=tuple(ckpt.get("mults", [1, 2, 3, 4])),
            ctx_dim=int(ckpt.get("ctx_dim", 48)),
        ).to(self.device)
        state = ckpt.get("ema_state_dict", ckpt.get("state_dict", ckpt))
        self.model.load_state_dict(state, strict=True)
        self.model.fuse_for_inference()
        # Observable temperature scaling: T(r_free) = clamp(a + b * r_free, 0.5, 2.5)
        self.temp_a = float(ckpt.get("temp_a", ckpt.get("temperature", 1.0)))
        self.temp_b = float(ckpt.get("temp_b", 0.0))
        self._blend_win = _make_blend_window(256)
        self._cg = None
        self._cg_x = None
        self._cg_c = None
        self._cg_y = None
        if self.use_cuda_graph:
            self._init_cuda_graph(int(ckpt.get("cond_ch", 6)))

    def _init_cuda_graph(self, cond_ch: int = 6):
        self._cg_x = torch.zeros((1, cond_ch, 256, 256), dtype=torch.float32, device=self.device)
        self._cg_c = torch.zeros((1, 4), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            if self.use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    for _ in range(3):
                        _ = self.model(self._cg_x, self._cg_c)
            else:
                for _ in range(3):
                    _ = self.model(self._cg_x, self._cg_c)
        torch.cuda.synchronize(self.device)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            with torch.no_grad():
                if self.use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        self._cg_y = self.model(self._cg_x, self._cg_c).float()
                else:
                    self._cg_y = self.model(self._cg_x, self._cg_c).float()
        torch.cuda.synchronize(self.device)
        self._cg = g

    @torch.no_grad()
    def _predict_256(self, belief_256: np.ndarray):
        cond_np, ctx_np, meta = build_conditioning_v8(belief_256, target_size=256)
        if self._cg is not None:
            self._cg_x.copy_(torch.from_numpy(cond_np).unsqueeze(0))
            self._cg_c.copy_(torch.from_numpy(ctx_np).unsqueeze(0))
            self._cg.replay()
            logits = self._cg_y
        else:
            cond = torch.from_numpy(cond_np).unsqueeze(0).to(self.device)
            ctx = torch.from_numpy(ctx_np).unsqueeze(0).to(self.device)
            if self.use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = self.model(cond, ctx).float()
            else:
                logits = self.model(cond, ctx).float()
        temp = float(np.clip(self.temp_a + self.temp_b * float(ctx_np[0]), 0.55, 2.5))
        p_marg = torch.sigmoid(logits / temp)[0, 0].cpu().numpy()
        p_marg = unpad_array(p_marg, meta)
        p_marg[belief_256 == FREE_VAL] = 1.0
        p_marg[belief_256 == OCC_VAL] = 0.0
        std_map = np.zeros_like(p_marg, dtype=np.float32)
        return p_marg.astype(np.float32), std_map, p_marg[None, ...].astype(np.float32)

    def predict_arbitrary_map(
        self, belief_map: np.ndarray, robot_xy=None,
        n_samples: int = 1, n_steps: int = 1, seed: int = 0,
        marginal_only: bool = True, stride: int = 160,
    ):
        h, w = belief_map.shape
        if h <= 256 and w <= 256:
            return self._predict_256(belief_map)
        ys = _tile_starts(h, 256, stride)
        xs = _tile_starts(w, 256, stride)
        p_acc = np.zeros((h, w), dtype=np.float32)
        w_acc = np.zeros((h, w), dtype=np.float32)
        bw = self._blend_win
        for y0 in ys:
            y1 = min(h, y0 + 256)
            for x0 in xs:
                x1 = min(w, x0 + 256)
                pm, _, _ = self._predict_256(belief_map[y0:y1, x0:x1])
                wt = bw[: y1 - y0, : x1 - x0]
                p_acc[y0:y1, x0:x1] += pm * wt
                w_acc[y0:y1, x0:x1] += wt
        p_out = p_acc / np.maximum(w_acc, 1e-6)
        p_out[belief_map == FREE_VAL] = 1.0
        p_out[belief_map == OCC_VAL] = 0.0
        std_out = np.zeros_like(p_out, dtype=np.float32)
        return p_out.astype(np.float32), std_out, p_out[None, ...].astype(np.float32)
