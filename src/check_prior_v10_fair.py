"""
Held-out 3-domain perception evaluation using ALL multi-domain fine-tuned priors
(Conditional WGAN, LaMa-Ensemble, SpecVisNet) trained on the EXACT SAME TriDomainVisDatasetV10.
"""
import json, os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from specvis_net import SpecVisPredictorV8
from planners_baselines import WGANPredictorWrapper
from lama_prior import LaMaEnsembleWrapper
from check_prior_v4_dev import eval_set, load_synth_pairs, load_kth_pairs

WGAN_CKPT = "weights/wgan_multidomain.pt"
LAMA_CKPTS = [f"runs/lama_v10/train_{i}.pt" for i in (1, 2, 3)]
SV_CKPT = "weights/specvisnet.pt"
OUT_JSON = "results/prior_test_fair.json"


def load_he_pairs():
    sp = json.load(open("data/houseexpo_v10/houseexpo_splits_v10.json"))
    out = []
    for p in sp["pairs_test"]:
        z = np.load(p)
        out.append((z["part"].astype(np.uint8), z["gt_free"].astype(np.float32)))
    return out


def main():
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    synth = load_synth_pairs("test_inpaint", limit=9999)
    he = load_he_pairs()
    kth = load_kth_pairs("kth_test")
    print(f"[FAIR PRIOR EVAL] synth={len(synth)} he={len(he)} kth={len(kth)}", flush=True)

    wgan = WGANPredictorWrapper(device="cuda", ckpt_path=WGAN_CKPT)
    lama = LaMaEnsembleWrapper(device="cuda", ckpt_paths=LAMA_CKPTS)
    sv = SpecVisPredictorV8(SV_CKPT, device="cuda", use_bf16=True)

    d = synth[0][0]
    for _ in range(3):
        wgan.predict_arbitrary_map(d, (64, 64), n_samples=4)
        lama.predict_arbitrary_map(d, (64, 64))
        sv.predict_arbitrary_map(d)

    out = {"split": "test", "synth": [], "houseexpo": [], "kth": []}
    for dom, pairs in [("synth", synth), ("houseexpo", he), ("kth", kth)]:
        print(f"\n=== [FAIR TEST] {dom.upper()} (n={len(pairs)}) ===", flush=True)
        out[dom].append(eval_set("Conditional WGAN", wgan, pairs, kind="wgan", n_samples=4))
        out[dom].append(eval_set("LaMa-Ensemble", lama, pairs, kind="lama", n_samples=3))
        out[dom].append(eval_set("SpecVisNet", sv, pairs, kind="flow_v4", marginal_only=True))

    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"SAVED -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
