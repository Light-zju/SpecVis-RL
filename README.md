<h1 align="center">SpecVis-RL: Spectral-Spatial Visibility Prediction and Tour-Guided Reinforcement Learning for Autonomous Exploration</h1>

<p align="center">
<a href="#abstract">Abstract</a> · <a href="#method-overview">Method</a> ·
<a href="#results">Results</a> · <a href="#installation">Installation</a> ·
<a href="#running-on-maps">Run</a> · <a href="#training-and-evaluation">Training &amp; evaluation</a> ·
<a href="#checkpoints-and-licence">Licence</a>
</p>

**SpecVis-RL** plans where a robot should move next as it explores an unknown 2D floor plan. The [CPU demo](#installation) runs on a generated map with the two pretrained models included in this repository.

## Abstract

In a building with long corridors and many side rooms, multiple frontiers can lead to the same view. Visiting each one adds distance, while postponing a side room can force a long return trip. SpecVis-RL predicts which unseen cells are likely to be free, merges viewpoints with overlapping visibility, and uses a graph policy to choose the next stop in a tentative tour. As new LiDAR scans reveal the map, the planner checks earlier predictions and can switch to geometric planning when those predictions become unreliable.

Across 150 synthetic test layouts, 100 HouseExpo floor plans and 27 starts in nine held-out KTH Campus buildings, SpecVis-RL achieved the shortest mean travel distance and highest coverage efficiency among eligible methods on each benchmark. On KTH, it completed 13 of 27 runs. The best completion count was 16 of 27. [Table 1](#results) reports all three metrics.

## Method overview

**Closed-loop exploration.** At each decision, SpecVisNet takes a six-channel map and a four-dimensional layout vector. The planner calibrates the predicted free-space probabilities, selects candidate viewpoints and chooses a goal. After the robot moves, it scores its cached predictions on newly observed cells using the Brier score. This feedback updates the calibrator for the next decision.

![SpecVis-RL closed-loop autonomous exploration framework](assets/fig1-framework.png)

*Fig. 1. Closed-loop architecture of SpecVis-RL at decision step t, illustrated on an unseen Synthetic-Test layout.*

**Visibility prediction and calibration.** SpecVisNet combines local convolutions with Fourier mixing to capture long corridors while preserving narrow doorways through a full-resolution skip connection. A two-pass filter removes isolated LiDAR returns. A cumulative sum (CUSUM) of prediction errors controls when to reduce trust in the map prior and when to bypass it.

![SpecVisNet architecture and online conformal CUSUM calibration](assets/fig2-architecture-calib.png)

*Fig. 2. (a) SpecVisNet dual-branch architecture with doorway-gated skip and FiLM conditioning. (b) Two-pass LiDAR speckle gate, local residual memory, empirical CDF calibration, and trust-slope recovery under shift.*

**Viewpoint selection and routing.** The planner casts 36 rays per candidate and retains up to 18 viewpoints in observed free space. A graph attention policy uses pairwise travel costs, an open tour and the estimated cost of deferring a visit to choose the next goal.

## Results

These are the paper's benchmark results. The released models use [the locked F1_T3 configuration](configs/locked_cfg.json). The nine KTH test buildings were held out during training. **Done** counts completed episodes, **Mean** is travel distance in metres, and **Eff.** measures coverage efficiency.

**Table 1. Cross-dataset performance** across Synthetic-Test (N = 150), HouseExpo-Test (N = 100), and KTH Campus (N = 27). Bold marks the best eligible result per metric.

| Method | Syn. Done ↑ | Syn. Mean (m) ↓ | Syn. Eff. ↑ | House Done ↑ | House Mean (m) ↓ | House Eff. ↑ | KTH Done ↑ | KTH Mean (m) ↓ | KTH Eff. ↑ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Nearest (Yamauchi'97) | 150/150 | 327.29 | 3.223 | 100/100 | 304.32 | 3.611 | 15/27 (55.6%) | 1099.6 | 1.260 |
| Global-TSP (RA-L'21) | 150/150 | 310.13 | 3.387 | 100/100 | 289.22 | 3.741 | 13/27 (48.1%) | 1101.1 | 1.285 |
| Dist-Adv (ECMR'25) | 150/150 | 308.93 | 3.385 | 100/100 | 295.80 | 3.674 | **16/27 (59.3%)** | 1084.8 | 1.315 |
| UPEN (ICRA'22) | 150/150 | 333.68 | 3.150 | 100/100 | 394.68 | 2.777 | 12/27 (44.4%) | 1261.3 | 0.891 |
| MapEx (ICRA'25, WGAN) | 150/150 | 328.09 | 3.210 | 99/100 | 382.82 | 2.988 | 12/27 (44.4%) | 1193.5 | 1.055 |
| MapEx (ICRA'25, LaMa) | 150/150 | 333.09 | 3.143 | 100/100 | 354.69 | 3.149 | 12/27 (44.4%) | 1189.6 | 1.055 |
| PIPE (IROS'25, WGAN) | 150/150 | 313.19 | 3.379 | 100/100 | 372.26 | 3.061 | 12/27 (44.4%) | 1193.6 | 1.059 |
| CogniPlan (CoRL'25)† | 52/150 | 181.13† | 6.523† | 2/100 | 156.29† | 6.506† | 0/27 (0.0%) | 1037.4† | 152.899† |
| MapExRL (ICAR'25) | 150/150 | 316.90 | 3.309 | 100/100 | 334.27 | 3.282 | 12/27 (44.4%) | 1156.8 | 1.139 |
| GRATE (ICRA'26) | 150/150 | 303.16 | 3.510 | 100/100 | 315.03 | 3.463 | 12/27 (44.4%) | 1182.2 | 1.066 |
| **SpecVis-RL (Ours)** | 150/150 | **293.44** | **3.549** | 100/100 | **285.59** | **3.784** | 13/27 (48.1%) | **1065.3** | **1.386** |

<sub>† Premature termination (SR &lt; 90% on Synthetic/HouseExpo; &lt; 40% on KTH), excluded from distance and efficiency ranking. On the untouched Synthetic-Holdout split (N = 150), SpecVis-RL likewise ranks first on mean distance and efficiency (p<sub>adj</sub> ≤ 0.037 against all nine eligible baselines across all four benchmarks).</sub>

**Table 2. Compute complexity and latency** on an NVIDIA A100 GPU and an Intel Xeon 8358P CPU with eight threads. GPU and CPU-8T report separate inference benchmarks. Step reports the full rollout step time. For CPU decision latency in Fig. 3a, add CPU-8T and Plan CPU (43.4 + 7.8 = 51.2 ms for SpecVis-RL).

| Method | Params (M) | GFLOPs | VRAM (MB) | GPU (ms) | CPU-8T (ms) | Plan CPU (ms) | Step (ms) |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Nearest (Yamauchi'97) | 0.00 | 0.00 | 0.0 | 0.00 | 0.0 | 0.0 | 3.5 |
| Global-TSP (RA-L'21) | 0.00 | 0.00 | 0.0 | 0.00 | 0.0 | 16.6 | 20.0 |
| Dist-Adv (ECMR'25) | 0.00 | 0.00 | 0.0 | 0.00 | 0.0 | 0.1 | 3.5 |
| UPEN (ICRA'22) | 0.36 | 19.81 | 28.5 | 1.87 | 75.9 | 0.8 | 11.3 |
| MapEx (ICRA'25, WGAN) | 0.36 | 19.81 | 28.5 | 1.87 | 75.9 | 0.6 | 10.8 |
| MapEx (ICRA'25, LaMa) | 152.93 | 330.40 | 613.7 | 90.21 | 739.6 | 0.6 | 197.4 |
| PIPE (IROS'25, WGAN) | 0.36 | 19.81 | 28.5 | 1.87 | 75.9 | 17.4 | 27.1 |
| CogniPlan (CoRL'25) | 1.81 | 19.81 | 28.5 | 1.87 | 75.9 | 4.6 | 249.4 |
| MapExRL (ICAR'25) | 0.53 | 19.82 | 28.5 | 2.94 | 77.0 | 2.7 | 10.5 |
| GRATE (ICRA'26) | 0.23 | 0.01 | 10.2 | 2.90 | 2.4 | 2.3 | 6.0 |
| **SpecVis-RL (Ours)** | 1.63 | **7.66** | 74.9 | 5.96 | **43.4** | 7.8 | 27.5 |

<sub>SpecVis-RL combines SpecVisNet (1.45M, 7.65 GFLOPs) and TourFrontierAttnPolicy (0.18M, 0.01 GFLOPs). CUDA-Graph workspace reserves 74.9 MB VRAM (eager: 18.3 MB). Bold marks the lowest GFLOPs and CPU-8T inference time among map-prior planners.</sub>

![CPU decision time and robustness across perturbations](assets/fig3-efficiency-robustness.png)

*Fig. 3. (a) CPU decision latency (neural inference + planning) versus mean travel distance. (b) Travel distance under clean sensing, reduced LiDAR range, severe LiDAR noise with 35% dropout, pose jitter, and prior inversion on Synthetic-Test.*

**Table 3. Consolidated four-module ablation** across Synthetic-Test (150), HouseExpo-Test (100), KTH Campus (27), and All-277.

| Variant | Syn. Mean ↓ | Syn. Eff. ↑ | House Mean ↓ | House Eff. ↑ | KTH Mean ↓ | KTH Eff. ↑ | All-277 Mean ↓ | All-277 Eff. ↑ | All-277 Rev. ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| w/o SpecVisNet Prior | 302.30 | 3.459 | 293.69 | 3.715 | 1072.5 | **1.404** | 374.3 | 3.351 | 0.0433 |
| w/o Standoff-Cover Viewpoints | 306.86 | 3.399 | 293.96 | 3.711 | 1106.9 | 1.256 | 380.2 | 3.303 | 0.0460 |
| w/o Tour-Attn RL Policy | 318.01 | 3.310 | 353.56 | 3.205 | 1162.1 | 1.100 | 413.1 | 3.057 | 0.0858 |
| w/o Regret &amp; Wing-Iso. Coupling | **283.68** | **3.715** | 313.44 | 3.562 | 1120.1 | 1.188 | 376.0 | 3.413 | 0.0560 |
| **SpecVis-RL (Full)** | 293.44 | 3.549 | **285.59** | **3.784** | **1065.3** | 1.386 | **365.8** | **3.423** | **0.0424** |

## Installation

Use a fresh Python 3.11 environment. The demo runs on CPU without any dataset downloads. The first run may take longer while Numba compiles the planning kernels.

```bash
git clone https://github.com/Light-zju/SpecVis-RL.git
cd SpecVis-RL
python -m pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests -v
```

The demo loads `weights/specvisnet.pt` and `weights/specvis_rl.pt`, then reports coverage, travel distance, revisit ratio and minimum trust. Run `python demo.py --invert-prior 1.0` to see how the planner reacts to deliberately inverted predictions. Use `--device cuda` with a CUDA-enabled PyTorch installation to run the predictor on GPU. The policy runs on CPU.

## Running on maps

Place one or more grayscale PNG files in a directory. The [CogniPlan map loader](src/unified_sim.py) treats pixel values 50–80 and values above 150 as free space. Use 255 for free space, 0 for walls and a single pixel of value 208 for the robot's starting position. The simulator uses 0.4 m per pixel.

```bash
python evaluate.py --maps-dir path/to/maps --device cuda --out-csv results.csv
python evaluate.py --maps-dir path/to/maps --lidar-sigma-m 0.50 --lidar-drop 0.35 --out-csv noisy.csv
python evaluate.py --maps-dir path/to/maps --invert-prior 1.0 --out-csv inverted.csv
```

For programmatic integration:

```python
from demo import load_specvis_rl
from unified_sim import UnifiedExploreEnv, load_cogniplan_map
from frontier_rl_policy_v4 import run_specvis_rl_v4_episode

predictor, policy, cfg = load_specvis_rl(
    "configs/locked_cfg.json", "weights/specvisnet.pt", "weights/specvis_rl.pt", device="cpu"
)
gt, reach, start_xy = load_cogniplan_map("path/to/map.png")
env = UnifiedExploreEnv(gt, reach, start_xy, max_dist_m=900.0, max_steps=260)
result = run_specvis_rl_v4_episode(env, predictor, policy, cfg, device="cpu", seed=0, greedy=True)
print(result["explored_rate"], result["travel_dist"], result["termination_reason"])
```

## Training and evaluation

All training, baseline fine-tuning, perception benchmarking, compute profiling, and statistical audit scripts live under `src/`:

- **Data splits & builders**: `src/build_splits.py`, `src/build_houseexpo_v10.py`, `src/build_kth_xml_pairs.py` (using public synthetic maps from CogniPlan, residential floor plans from HouseExpo, and real floor plans from KTH Campus).
- **SpecVisNet & PPO training**: `src/train_specvis_v10.py` (tri-domain visibility predictor) and `src/train_ppo_v10.py` (multi-domain `TourFrontierAttnPolicy`).
- **Matched baseline fine-tuning**: `src/train_baselines_priors_v10.py`, `src/finetune_rl_baselines_v10.py`, `src/finetune_mapexrl_v10_fair.py`.
- **Full locked evaluation & audit**: `src/run_locked_eval_final.py`, `src/check_prior_v10_fair.py`, `src/benchmark_compute_v9.py`, `src/audit_stats_fair.py`.

The research scripts depend on the original data layout and intermediate experiment files. For a standalone evaluation on your own maps, use `evaluate.py` above.

- **Data.** The builders expect CogniPlan maps under `repos/CogniPlan/dataset/`, KTH XML and HouseExpo source files under `data/kth_train_raw/` and the KTH test maps under `repos/MapEx/kth_test_maps/`. Check the path constants in each builder before training.
- **External baselines.** Native CogniPlan and LaMa evaluations require the respective upstream code and dependencies. The raw datasets, external repositories and three LaMa ensemble checkpoints (about 200 MB each) are excluded. The two SpecVis-RL models run independently of these files.
- **Paper tables.** The locked evaluation script combines fresh runs with prior baseline outputs from `results_v10_fair/` and reads `results_final/val_final_lock.json`. These intermediate files and the warm-start training checkpoints are outside this release.

## Checkpoints and licence

The first two checkpoints are sufficient for the demo and PNG evaluation. The remaining three support baseline experiments. Only load checkpoints you trust.

| File | Role | Size | SHA-256 |
|:--|:--|--:|:--|
| `weights/specvisnet.pt` | SpecVisNet (1.45M, tri-domain) | 11.3 MB | `f18dcb348f335ad9679cb2ff16ab7ff39d64c5b93b2835bded2f329ab7b4c15a` |
| `weights/specvis_rl.pt` | TourFrontierAttnPolicy (0.18M, multi-domain) | 719 KB | `bfd3fa5441838ac59d411f1525b73f970bb357b0341a83de4953901b0f478c42` |
| `weights/wgan_multidomain.pt` | Conditional WGAN baseline (tri-domain) | 1.4 MB | `08685f5c86f29d23770c1ce6897b6b41f02baf7a6902b699d4a50682a31bbefd` |
| `weights/grate_multidomain.pt` | GRATE RL baseline (multi-domain) | 932 KB | `f3a908c0829a415336a1a8356294045ec0aa5f7d99228a95c5b8ac5197468e47` |
| `weights/mapexrl_multidomain.pt` | MapExRL baseline (multi-domain) | 662 KB | `20dbf5e6a8aa14bf703357a9b86ddb2086a46c1fe0755807067284ff53075486` |

[MIT licence](LICENSE) · SpecVis-RL contributors
