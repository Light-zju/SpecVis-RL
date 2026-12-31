import os
import sys
import types
import numpy as np
import torch
import yaml

LAMA_ROOT = "repos/MapEx/lama"
if LAMA_ROOT not in sys.path:
    sys.path.insert(0, LAMA_ROOT)

for _mn in ["kornia", "kornia.geometry", "kornia.geometry.transform"]:
    if _mn not in sys.modules:
        _m = types.ModuleType(_mn)
        _m.__path__ = []
        sys.modules[_mn] = _m
sys.modules["kornia.geometry.transform"].rotate = lambda x, *a, **kw: x
for _mn in ["pytorch_lightning", "pytorch_lightning.callbacks", "pytorch_lightning.callbacks.model_checkpoint"]:
    if _mn not in sys.modules:
        _m = types.ModuleType(_mn)
        _m.__path__ = []
        sys.modules[_mn] = _m
sys.modules["pytorch_lightning"].seed_everything = lambda *a, **kw: None
from saicinpainting.training.modules.ffc import FFCResNetGenerator

FREE_VAL = 255
OCC_VAL = 1
UNK_VAL = 127


def _load_pl_state_dict(ckpt_path: str):
    for mod_name in ["pytorch_lightning", "pytorch_lightning.callbacks", "pytorch_lightning.callbacks.model_checkpoint"]:
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            m.__path__ = []
            sys.modules[mod_name] = m

    class _Dummy:
        def __init__(self, *a, **kw):
            pass
        def __setstate__(self, st):
            self.__dict__.update(st if isinstance(st, dict) else {})

    sys.modules["pytorch_lightning.callbacks.model_checkpoint"].ModelCheckpoint = _Dummy
    sys.modules["pytorch_lightning.callbacks"].ModelCheckpoint = _Dummy
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    return {k[len("generator."):]: v for k, v in sd.items() if k.startswith("generator.")}


class LaMaEnsembleWrapper:
    """
    Pure-PyTorch wrapper around MapEx's official KTH-trained LaMa ensemble
    (train_1, train_2, train_3; Ho et al., ICRA 2025).
    Note: MapEx's LaMa input convention is: 0.0 = free, 0.5 = unknown, 1.0 = occupied.
    """

    def __init__(self, device: str = "cuda", use_ensemble: bool = True, ckpt_paths=None):
        self.device = torch.device(device)
        base = "repos/MapEx/pretrained_models/weights"
        if ckpt_paths is not None:
            sources = list(ckpt_paths)
            is_raw = True
        elif use_ensemble:
            sources = [os.path.join(base, "lama_ensemble", f"train_{i}", "models", "best.ckpt") for i in (1, 2, 3)]
            is_raw = False
        else:
            sources = [os.path.join(base, "big_lama", "models", "best.ckpt")]
            is_raw = False
        self.models = []
        for spath in sources:
            cfg = dict(
                input_nc=4,
                output_nc=3,
                ngf=64,
                n_downsampling=3,
                n_blocks=18,
                add_out_act="sigmoid",
                init_conv_kwargs={"ratio_gin": 0, "ratio_gout": 0, "enable_lfu": False},
                downsample_conv_kwargs={"ratio_gin": 0, "ratio_gout": 0, "enable_lfu": False},
                resnet_conv_kwargs={"ratio_gin": 0.75, "ratio_gout": 0.75, "enable_lfu": False},
            )
            net = FFCResNetGenerator(**cfg).to(self.device)
            if is_raw:
                sd = torch.load(spath, map_location="cpu", weights_only=False)
                if isinstance(sd, dict) and "state_dict" in sd:
                    sd = sd["state_dict"]
                missing, unexpected = net.load_state_dict(sd, strict=True)
            else:
                sd = _load_pl_state_dict(spath)
                missing, unexpected = net.load_state_dict(sd, strict=False)
            if len(missing) > 0:
                print(f"[LaMa] warning missing={len(missing)} unexpected={len(unexpected)} for {spath}", flush=True)
            net.eval()
            self.models.append(net)

    @torch.no_grad()
    def _infer_sub(self, belief_sub: np.ndarray):
        h, w = belief_sub.shape
        # Pad to divisor of 16 (min 256)
        th = max(256, int(np.ceil(h / 16) * 16))
        tw = max(256, int(np.ceil(w / 16) * 16))
        pt = (th - h) // 2
        pb = th - h - pt
        pl = (tw - w) // 2
        pr = tw - w - pl
        padded = np.pad(belief_sub, ((pt, pb), (pl, pr)), mode="constant", constant_values=UNK_VAL)
        # Convert to MapEx LaMa convention: 0=free, 0.5=unknown, 1=occupied
        img = np.full((th, tw), 0.5, dtype=np.float32)
        img[padded == FREE_VAL] = 0.0
        img[padded == OCC_VAL] = 1.0
        mask = (padded == UNK_VAL).astype(np.float32)
        img3 = np.repeat(img[None, :, :], 3, axis=0)
        masked_img = img3 * (1.0 - mask[None, :, :])
        inp = torch.from_numpy(np.concatenate([masked_img, mask[None, :, :]], axis=0)).unsqueeze(0).to(self.device)

        preds = []
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=False):
            for net in self.models:
                out = net(inp).float()  # (1, 3, th, tw) in [0,1], 0=free, 1=occ
                p_occ = out[:, 0, pt : pt + h, pl : pl + w]
                p_free = 1.0 - p_occ
                preds.append(p_free.squeeze(0).cpu().numpy())
        preds = np.stack(preds, axis=0)  # (M, h, w)
        known = belief_sub != UNK_VAL
        is_free = (belief_sub == FREE_VAL).astype(np.float32)
        p_mean = np.where(known, is_free, preds.mean(axis=0)).astype(np.float32)
        s_bin = np.where(known[None], is_free[None], (preds > 0.5).astype(np.float32)).astype(np.float32)
        return p_mean, s_bin.mean(axis=0), s_bin

    @torch.no_grad()
    def predict_arbitrary_map(self, belief_map: np.ndarray, robot_cell_xy, **kwargs):
        h, w = belief_map.shape
        if h <= 512 and w <= 512:
            return self._infer_sub(belief_map)
        rx, ry = int(robot_cell_xy[0]), int(robot_cell_xy[1])
        win_h, win_w = min(512, h), min(512, w)
        y0 = max(0, min(h - win_h, ry - win_h // 2))
        x0 = max(0, min(w - win_w, rx - win_w // 2))
        sub = belief_map[y0 : y0 + win_h, x0 : x0 + win_w]
        p_sub, e_sub, s_sub = self._infer_sub(sub)
        p_mean = np.full((h, w), 0.5, dtype=np.float32)
        p_mean[belief_map == FREE_VAL] = 1.0
        p_mean[belief_map == OCC_VAL] = 0.0
        p_mean[y0 : y0 + win_h, x0 : x0 + win_w] = p_sub
        p_emp = np.full((h, w), 0.5, dtype=np.float32)
        p_emp[belief_map == FREE_VAL] = 1.0
        p_emp[belief_map == OCC_VAL] = 0.0
        p_emp[y0 : y0 + win_h, x0 : x0 + win_w] = e_sub
        s_full = np.repeat((p_emp > 0.5)[None], len(self.models), axis=0).astype(np.float32)
        s_full[:, belief_map == FREE_VAL] = 1.0
        s_full[:, belief_map == OCC_VAL] = 0.0
        s_full[:, y0 : y0 + win_h, x0 : x0 + win_w] = s_sub
        return p_mean, p_emp, s_full
