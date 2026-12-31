"""
Paired Wilcoxon signed-rank + Holm-Bonferroni + Cliff's delta statistical audit
for SpecVis-RL (Ours) across all 4 fair main benchmarks + per-domain summary of ablation & decouple.
Supports --res_dir (defaults to results_v10_fair for backward compatibility).
"""
import argparse
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

OURS = "SpecVis-RL (Ours)"


def cliffs_delta(x, y):
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / max(1, diff.size))


def holm_bonferroni(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def audit_split(res_dir, fname, title, metric="travel_dist", min_sr=0.40):
    df = pd.read_csv(os.path.join(res_dir, fname))
    g_o = df[df["method_label"] == OURS].sort_values("ep_idx")
    xo = g_o[metric].to_numpy(dtype=float)
    print(f"\n=== {title} (n={len(xo)}, Ours mean={xo.mean():.2f}) ===")
    rows = []
    for m, g in df.groupby("method_label", sort=False):
        if m == OURS:
            continue
        sr = float(g["success"].mean())
        if sr < min_sr:
            print(f"  [SKIP <{min_sr:.0%} SR] {m:24s} (SR={sr:.1%}, mean={g[metric].mean():.2f})")
            continue
        gb = g.sort_values("ep_idx")
        assert np.array_equal(g_o["ep_idx"].to_numpy(), gb["ep_idx"].to_numpy()), f"ep_idx mismatch for {m}"
        xb = gb[metric].to_numpy(dtype=float)
        diff = xo - xb
        stat, p = wilcoxon(diff, alternative="two-sided") if np.any(diff != 0) else (0.0, 1.0)
        d = cliffs_delta(xo, xb)
        rows.append((m, float(xb.mean()), float(diff.mean()), float(p), d, sr))
    adjs = holm_bonferroni([r[3] for r in rows])
    for (m, bm, dm, p, d, sr), pa in zip(rows, adjs):
        print(f"  {m:24s} | SR={sr:5.1%} | base={bm:7.2f} | delta={dm:+7.2f} | p_raw={p:.2e} | p_Holm={pa:.2e} | Cliff_d={d:+.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res_dir", default="results_v10_fair")
    args = ap.parse_args()
    res_dir = args.res_dir
    print(f"=== AUDIT_STATS_FAIR: {res_dir} ===")

    audit_split(res_dir, "main_test150.csv", "Synthetic-Test (N=150)", min_sr=0.90)
    audit_split(res_dir, "main_holdout150.csv", "Synthetic-Holdout (N=150)", min_sr=0.90)
    audit_split(res_dir, "main_houseexpo100.csv", "HouseExpo-Test (N=100)", min_sr=0.90)
    audit_split(res_dir, "main_kth_test.csv", "KTH Campus (N=27)", min_sr=0.40)

    print("\n=== PER-DOMAIN ABLATION BREAKDOWN ===")
    ab = pd.read_csv(os.path.join(res_dir, "ablation_fair.csv"))
    for ds in ("test_150", "houseexpo_100", "kth_test"):
        print(f"-- {ds}")
        for m, g in ab[ab["dataset"] == ds].groupby("method_label", sort=False):
            eff = float((g["explored_rate"] / np.maximum(g["travel_dist"] / 1000.0, 1e-6)).mean())
            d90 = g.loc[g["dist_90"] > 0, "dist_90"].mean()
            print(f"  {m:30s} | Ok={int(g['success'].sum()):3d}/{len(g):3d} Mean={g['travel_dist'].mean():7.2f} d90={d90:5.1f} AUC={g['cov_auc'].mean():.4f} Eff={eff:.3f}")


if __name__ == "__main__":
    main()
