"""
Single chained end-to-end Server 106 FINAL pipeline (F1_T3):
  Stage 1: run_locked_eval_final.py
  Stage 2: collect_plot_assets_final.py
  Stage 3: generate_tables_final.py
  Stage 4: audit_stats_fair.py --res_dir results_final > results_final/audit_stats_final.log
Writes sentinel: results/PIPELINE_FINAL_ALL_DONE
"""
import os
import subprocess
import sys
import time

PY = ".venv/bin/python"
SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = ""
RES = f"{ROOT}/results_final"
TBL = f"{ROOT}/tables_final"


def ts():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def run_stage(label, cmd, sentinel=None, stdout_path=None):
    if sentinel and os.path.exists(sentinel):
        print(f"[{ts()}] [SKIP] {label} (found {sentinel})", flush=True)
        return
    t0 = time.perf_counter()
    print(f"\n[{ts()}] >>> START {label}", flush=True)
    print(f"[{ts()}]     CMD: {' '.join(cmd)}", flush=True)
    if stdout_path:
        with open(stdout_path, "w", encoding="utf-8") as outf:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=outf, stderr=subprocess.STDOUT, check=False)
    else:
        proc = subprocess.run(cmd, cwd=ROOT, check=False)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        print(f"[{ts()}] !!! FAILED {label} (rc={proc.returncode}, elapsed={elapsed:.1f}s) !!!", flush=True)
        sys.exit(proc.returncode)
    if sentinel and not os.path.exists(sentinel):
        print(f"[{ts()}] !!! MISSING SENTINEL {sentinel} after {label} !!!", flush=True)
        sys.exit(2)
    print(f"[{ts()}] <<< DONE {label} ({elapsed:.1f}s)", flush=True)


def main():
    os.makedirs(RES, exist_ok=True)
    os.makedirs(TBL, exist_ok=True)
    t_all = time.perf_counter()
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "unset")
    print(f"[{ts()}] === PIPELINE_FINAL_MASTER START (CUDA_VISIBLE_DEVICES={gpu}) ===", flush=True)

    run_stage(
        "STAGE 1/4: run_locked_eval_final.py (all F1_T3 tables + MapExRL/GRATE robustness)",
        [PY, f"{SRC}/run_locked_eval_final.py"],
        sentinel=f"{RES}/ALL_DONE_FINAL",
    )
    run_stage(
        "STAGE 2/4: collect_plot_assets_final.py (traces/snapshots for redesigned Figs 1 & 4-9)",
        [PY, f"{SRC}/collect_plot_assets_final.py"],
        sentinel=f"{RES}/PLOT_ASSETS_DONE",
    )
    run_stage(
        "STAGE 3/4: generate_tables_final.py (10 restructured tables + equality/suffix audits)",
        [PY, f"{SRC}/generate_tables_final.py"],
        sentinel=f"{TBL}/all_tables_final.md",
    )
    run_stage(
        "STAGE 4/4: audit_stats_fair.py (Wilcoxon + Holm-Bonferroni + Cliff's delta)",
        [PY, f"{SRC}/audit_stats_fair.py", "--res_dir", RES],
        sentinel=f"{RES}/audit_stats_final.log",
        stdout_path=f"{RES}/audit_stats_final.log",
    )

    total = time.perf_counter() - t_all
    with open(f"{RES}/PIPELINE_FINAL_ALL_DONE", "w") as f:
        f.write(f"{ts()} PIPELINE_FINAL_ALL_DONE total_s={total:.1f}\n")
    print(f"\n[{ts()}] === PIPELINE_FINAL_ALL_DONE ({total:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
