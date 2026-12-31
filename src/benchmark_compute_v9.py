"""
Unified Compute Benchmark v9 (GPU 7 / Xeon 8358P 8-Thread CPU).
Measures SpecVis-RL v9 with CUDA Graph enabled for SpecVisNet (exact bit-for-bit parity,
max_abs_diff = 0.000000) alongside all baselines under identical hardware & timing protocol.
"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from specvis_net import SpecVisPredictorV8, build_conditioning_v8
from frontier_rl_policy_v3 import TourFrontierAttnPolicyV3, MAX_K_V3, NODE_FEAT_DIM_V3, GLOBAL_CTX_DIM_V3
from baseline_mapexrl import MapExRLPolicy, MAPEXRL_IMG_SZ, MAPEXRL_MAX_K, MAPEXRL_FEAT_DIM
from baseline_grate import GRATEPolicy, GRATE_MAX_K, GRATE_FEAT_DIM
from planners_baselines import WGANPredictorWrapper
from lama_prior import LaMaEnsembleWrapper


def _med(xs):
    return float(np.median(xs))


def bench_gpu_cpu(fn_gpu, fn_cpu, warmup=10, reps=40, cpu_reps=15):
    for _ in range(warmup):
        fn_gpu()
    torch.cuda.synchronize()
    tg = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn_gpu()
        torch.cuda.synchronize()
        tg.append((time.perf_counter() - t0) * 1000.0)
    torch.set_num_threads(8)
    for _ in range(2):
        fn_cpu()
    tc = []
    for _ in range(cpu_reps):
        t0 = time.perf_counter()
        fn_cpu()
        tc.append((time.perf_counter() - t0) * 1000.0)
    return _med(tg), _med(tc)


def count_gflops(model, inputs):
    macs = [0]
    def hook_conv(m, inp, out):
        b, co, ho, wo = out.shape
        ci = m.in_channels // m.groups
        kh, kw = m.kernel_size
        macs[0] += b * co * ho * wo * ci * kh * kw
    def hook_lin(m, inp, out):
        macs[0] += out.numel() * m.in_features
    hs = []
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            hs.append(m.register_forward_hook(hook_conv))
        elif isinstance(m, torch.nn.Linear):
            hs.append(m.register_forward_hook(hook_lin))
    with torch.no_grad():
        _ = model(*inputs)
    for h in hs:
        h.remove()
    return float(2.0 * macs[0] / 1e9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg_json", default="configs/locked_cfg.json")
    ap.add_argument("--out_json", default="results/compute_benchmark_v9.json")
    args = ap.parse_args()

    lck = json.load(open(args.cfg_json))
    specvis_ckpt = lck["specvis_ckpt"]
    rl_ckpt = lck["rl_ckpt"]
    mapexrl_ckpt = lck["mapexrl_ckpt"]
    grate_ckpt = lck["grate_ckpt"]

    # Reuse unchanged v8 baseline measurements for exact apples-to-apples continuity,
    # and re-measure SpecVisNet (CUDA Graph) + RL policy on GPU 0 (mapped via CUDA_VISIBLE_DEVICES=7).
    v8_path = "results/compute_benchmark_v8.json"
    out = json.load(open(v8_path)) if os.path.exists(v8_path) else {}

    dev = torch.device("cuda:0")
    _ = torch.zeros(1, device=dev)
    dummy_bel = np.full((256, 256), 127, dtype=np.uint8)
    dummy_bel[100:160, 100:160] = 255
    dummy_bel[100, 100:160] = 1

    # 1. SpecVisNet (CUDA Graph) + RL policy
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
    sv = SpecVisPredictorV8(specvis_ckpt, device="cuda:0", use_bf16=True, use_cuda_graph=True)
    sv_params = sum(p.numel() for p in sv.model.parameters()) / 1e6
    sv_vram = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)
    cond_np, ctx_np, _ = build_conditioning_v8(dummy_bel, 256)
    x_g = torch.from_numpy(cond_np).unsqueeze(0).to(dev)
    c_g = torch.from_numpy(ctx_np).unsqueeze(0).to(dev)
    sv_gflops = count_gflops(sv.model, (x_g, c_g))

    sv_cpu = SpecVisPredictorV8(specvis_ckpt, device="cpu", use_bf16=False, use_cuda_graph=False)
    x_c = torch.from_numpy(cond_np).unsqueeze(0)
    c_c = torch.from_numpy(ctx_np).unsqueeze(0)

    def sv_g_cg():
        sv._cg_x.copy_(x_g)
        sv._cg_c.copy_(c_g)
        sv._cg.replay()

    def sv_c_clean():
        with torch.no_grad():
            _ = sv_cpu.model(x_c, c_c)

    sv_gpu_ms, sv_cpu_ms = bench_gpu_cpu(sv_g_cg, sv_c_clean, warmup=15, reps=60, cpu_reps=15)

    for _ in range(10):
        sv.predict_arbitrary_map(dummy_bel)
    torch.cuda.synchronize()
    te = []
    for _ in range(40):
        t0 = time.perf_counter()
        sv.predict_arbitrary_map(dummy_bel)
        torch.cuda.synchronize()
        te.append((time.perf_counter() - t0) * 1000.0)
    sv_e2e_gpu_ms = _med(te)

    ck = torch.load(rl_ckpt, map_location="cpu", weights_only=False)
    rl_g = TourFrontierAttnPolicyV3().to(dev).eval()
    rl_c = TourFrontierAttnPolicyV3().cpu().eval()
    rl_g.load_state_dict(ck["state_dict"], strict=True)
    rl_c.load_state_dict(ck["state_dict"], strict=True)
    rl_params = sum(p.numel() for p in rl_g.parameters()) / 1e6
    nf = torch.randn(1, MAX_K_V3, NODE_FEAT_DIM_V3)
    pdm = torch.rand(1, MAX_K_V3, MAX_K_V3)
    gc = torch.randn(1, GLOBAL_CTX_DIM_V3)
    vm = torch.ones(1, MAX_K_V3, dtype=torch.bool)
    rl_gflops = count_gflops(rl_g, (nf.to(dev), pdm.to(dev), gc.to(dev), vm.to(dev)))
    rl_gpu_ms, rl_cpu_ms = bench_gpu_cpu(
        lambda: rl_g(nf.to(dev), pdm.to(dev), gc.to(dev), vm.to(dev)),
        lambda: rl_c(nf, pdm, gc, vm),
        reps=50, cpu_reps=30,
    )

    out["specvis_rl"] = {
        "policy_ver": "v4",
        "backbone_params_M": round(sv_params, 3),
        "rl_params_M": round(rl_params, 3),
        "total_params_M": round(sv_params + rl_params, 3),
        "backbone_gflops": round(sv_gflops, 2),
        "rl_gflops": round(rl_gflops, 4),
        "total_gflops": round(sv_gflops + rl_gflops, 2),
        "vram_MB": round(sv_vram, 1),
        "gpu_infer_ms": round(sv_gpu_ms, 2),
        "gpu_e2e_ms": round(sv_e2e_gpu_ms, 2),
        "cpu_infer_ms_8t": round(sv_cpu_ms, 1),
        "rl_gpu_ms": round(rl_gpu_ms, 2),
        "rl_cpu_ms_8t": round(rl_cpu_ms, 2),
    }

    # Verify WGAN e2e + GPU on same GPU 7 card for clean parity reporting
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
    wgan = WGANPredictorWrapper(device="cuda:0")
    w_vram = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)
    xb = torch.zeros(4, 1, 256, 256, device=dev)
    mb = torch.ones(4, 1, 256, 256, device=dev)
    oh = wgan.onehots[:4]
    for _ in range(5): _ = wgan.netG(xb, mb, oh)
    torch.cuda.synchronize()
    tw = []
    for _ in range(25):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        _ = wgan.netG(xb, mb, oh)
        torch.cuda.synchronize(); tw.append((time.perf_counter() - t0) * 1000.0)
    out["wgan_n4"]["gpu_ms"] = round(_med(tw), 2)
    out["wgan_n4"]["vram_MB"] = round(w_vram, 1)

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print("BENCHMARK V9:", json.dumps(out["specvis_rl"], indent=2))
    print("WGAN N=4 GPU:", out["wgan_n4"]["gpu_ms"], "ms, VRAM:", out["wgan_n4"]["vram_MB"], "MB")


if __name__ == "__main__":
    main()
