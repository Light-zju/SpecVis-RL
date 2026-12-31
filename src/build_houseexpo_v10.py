"""
Build disjoint HouseExpo v10 splits (Train 1,200 / Val 50 / Test 100) with crisp
2-cell residential walls + realistic multi-step LiDAR partial-observation (.npz) pairs.
Format matches kth_xml_pairs/*.npz: part (uint8: 255=FREE, 1=OCC, 127=UNK), gt_free (uint8: 1=FREE, 0=OCC).
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from scipy.ndimage import label

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"
cv2.setNumThreads(1)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unified_sim import UnifiedExploreEnv, FREE, OCCUPIED, UNKNOWN, extract_frontier_clusters, trace_path_from_dist
from planners_baselines import select_goal_nearest

JSON_DIR = "data/kth_train_raw/HouseExpo/HouseExpo/json_extracted/json"
OUT_ROOT = "data/houseexpo_v10"
MAP_DIR = os.path.join(OUT_ROOT, "maps")
PAIR_DIR = os.path.join(OUT_ROOT, "pairs")
SPLIT_JSON = os.path.join(OUT_ROOT, "houseexpo_splits_v10.json")

for sub in ("train", "val", "test"):
    os.makedirs(os.path.join(MAP_DIR, sub), exist_ok=True)
    os.makedirs(os.path.join(PAIR_DIR, sub), exist_ok=True)


def rasterize_houseexpo_v10(verts_m, m2p=7.5, pad=8, max_dim=250):
    v = np.array(verts_m, dtype=np.float64)
    xmin, ymin = v[:, 0].min(), v[:, 1].min()
    xmax, ymax = v[:, 0].max(), v[:, 1].max()
    w_m = xmax - xmin
    h_m = ymax - ymin
    if w_m <= 1.0 or h_m <= 1.0:
        return None
    eff_m2p = min(m2p, (max_dim - 2 * pad) / max(w_m, h_m))
    px = np.round((v[:, 0] - xmin) * eff_m2p).astype(np.int32) + pad
    py = np.round((v[:, 1] - ymin) * eff_m2p).astype(np.int32) + pad
    cw = int(px.max()) + pad + 1
    ch = int(py.max()) + pad + 1
    if cw > max_dim or ch > max_dim or cw < 32 or ch < 32:
        return None

    canvas = np.zeros((ch, cw), dtype=np.uint8)
    pts = np.stack([px, py], axis=1)
    cv2.drawContours(canvas, [pts], 0, 255, thickness=-1)
    # Crisp 2-cell residential walls prevent 1-px coarse-grid leaks & corner pinholes
    cv2.drawContours(canvas, [pts], 0, 0, thickness=2)

    out = np.zeros((max_dim, max_dim), dtype=np.uint8)
    y0 = (max_dim - ch) // 2
    x0 = (max_dim - cw) // 2
    out[y0 : y0 + ch, x0 : x0 + cw] = canvas
    return out, eff_m2p, (w_m, h_m)


def _gen_pairs_for_item(args):
    split_name, item, seed = args
    arr = cv2.imread(item["map_path"], cv2.IMREAD_GRAYSCALE)
    gt = np.where(arr > 127, FREE, OCCUPIED).astype(np.uint8)
    sx, sy = int(item["start_xy"][0]), int(item["start_xy"][1])
    lab, _ = label(gt == FREE)
    lcc_id = lab[sy, sx]
    reach = (lab == lcc_id) if lcc_id > 0 else (gt == FREE)
    gt_free = reach.astype(np.uint8)

    rng = np.random.default_rng(seed)
    env = UnifiedExploreEnv(gt, reach, (sx, sy), sensor_range_cells=40, max_dist_m=900.0, max_steps=160)
    targets = [float(rng.uniform(0.22, 0.45)), float(rng.uniform(0.50, 0.78))] if split_name != "test" else [float(rng.uniform(0.35, 0.58))]
    targets.sort()
    t_idx = 0
    saved = []

    for step in range(120):
        while t_idx < len(targets) and env.explored_rate >= targets[t_idx]:
            p_out = os.path.join(PAIR_DIR, split_name, f"{item['name']}_p{t_idx}.npz")
            np.savez_compressed(p_out, part=env.belief.astype(np.uint8), gt_free=gt_free)
            saved.append(p_out)
            t_idx += 1
        if t_idx >= len(targets) or env.explored_rate >= 0.96:
            break
        dm = env.get_dist_map()
        cls = extract_frontier_clusters(env.belief, dm, min_cluster_size=2, max_clusters=24)
        if not cls:
            break
        if rng.random() < 0.35 and len(cls) > 1:
            g = cls[int(rng.integers(0, len(cls)))]["xy"]
        else:
            g = select_goal_nearest(env, dm, cls)
        path = trace_path_from_dist(dm, env.cx, env.cy, g[0], g[1])
        if len(path) < 2:
            break
        env.move_along_path(path)

    if not saved:
        p_out = os.path.join(PAIR_DIR, split_name, f"{item['name']}_p0.npz")
        np.savez_compressed(p_out, part=env.belief.astype(np.uint8), gt_free=gt_free)
        saved.append(p_out)
    return split_name, saved


def main():
    t0 = time.perf_counter()
    files = sorted(f for f in os.listdir(JSON_DIR) if f.endswith(".json"))
    rng = np.random.default_rng(2026)
    order = rng.permutation(len(files))

    NEED = 1300  # 1150 train + 50 val + 100 test (100% disjoint JSON IDs!)
    valid = []
    scanned = 0
    for idx in order:
        scanned += 1
        fn = files[idx]
        try:
            j = json.load(open(os.path.join(JSON_DIR, fn)))
        except Exception:
            continue
        rn = int(j.get("room_num", 0))
        verts = j.get("verts", [])
        if rn < 10 or len(verts) < 60:
            continue
        v = np.array(verts, dtype=np.float64)
        w_m = float(v[:, 0].max() - v[:, 0].min())
        h_m = float(v[:, 1].max() - v[:, 1].min())
        if max(w_m, h_m) < 22.0 or min(w_m, h_m) < 14.0 or max(w_m, h_m) > 55.0:
            continue
        if max(w_m, h_m) / max(1e-6, min(w_m, h_m)) > 2.2:
            continue
        res = rasterize_houseexpo_v10(verts, m2p=7.5, pad=8, max_dim=250)
        if res is None:
            continue
        grid, eff_m2p, (wm, hm) = res
        free_bool = (grid == 255)
        n_free = int(free_bool.sum())
        if n_free < 7000 or n_free > 38000:
            continue
        lbl, n_cc = label(free_bool, structure=np.ones((3, 3), dtype=np.int8))
        if n_cc == 0:
            continue
        sizes = np.bincount(lbl.ravel())[1:]
        best_cc = int(np.argmax(sizes)) + 1
        cc_frac = float(sizes[best_cc - 1]) / float(n_free)
        if cc_frac < 0.94:
            continue
        reach = (lbl == best_cc)
        dt = cv2.distanceTransform(reach.astype(np.uint8), cv2.DIST_L2, 5)
        if float(dt.max()) < 3.5:
            continue
        er = cv2.erode(reach.astype(np.uint8), np.ones((3, 3), np.uint8))
        perim = float(((reach.astype(np.uint8) - er) > 0).sum())
        comp = perim / np.sqrt(float(reach.sum()))
        if comp < 5.8:
            continue

        ys, xs = np.nonzero(dt >= min(5.0, float(dt.max()) - 0.5))
        pick = int(len(xs) // 2)
        sx, sy = int(xs[pick]), int(ys[pick])
        valid.append((fn, rn, wm, hm, eff_m2p, int(reach.sum()), cc_frac, comp, [sx, sy], grid))
        if len(valid) >= NEED:
            break

    print(f"Scanned {scanned} JSONs -> collected {len(valid)} valid 2px-wall layouts in {time.perf_counter()-t0:.1f}s", flush=True)
    assert len(valid) == NEED, f"Only got {len(valid)} < {NEED}"

    splits = {"train": [], "val": [], "test": []}
    for i, (fn, rn, wm, hm, eff, nf, ccf, comp, sxy, grid) in enumerate(valid):
        sp_name = "test" if i < 100 else ("val" if i < 150 else "train")
        local_i = i if i < 100 else (i - 100 if i < 150 else i - 150)
        mid = os.path.splitext(fn)[0]
        name = f"he_{sp_name}_{local_i:04d}_{mid[:8]}"
        out_png = os.path.join(MAP_DIR, sp_name, f"{name}.png")
        cv2.imwrite(out_png, grid)
        splits[sp_name].append({
            "idx": local_i,
            "name": name,
            "json_file": fn,
            "map_path": out_png,
            "start_xy": sxy,
            "room_num": rn,
            "w_m": round(wm, 2),
            "h_m": round(hm, 2),
            "eff_m2p": round(eff, 3),
            "n_free": nf,
            "cc_frac": round(ccf, 4),
            "complexity": round(comp, 2),
        })

    # Verify strict disjointness of JSON IDs
    s_tr = {x["json_file"] for x in splits["train"]}
    s_va = {x["json_file"] for x in splits["val"]}
    s_te = {x["json_file"] for x in splits["test"]}
    assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te), "LEAKAGE!"

    print("Generating partial-observation LiDAR pairs with 6 CPU workers...", flush=True)
    jobs = []
    for sp_name in ("train", "val", "test"):
        for k, it in enumerate(splits[sp_name]):
            jobs.append((sp_name, it, 10000 + len(jobs)))

    pair_lists = {"train": [], "val": [], "test": []}
    with ProcessPoolExecutor(max_workers=6) as ex:
        for sp_name, saved in ex.map(_gen_pairs_for_item, jobs, chunksize=8):
            pair_lists[sp_name].extend(saved)

    out_obj = {
        "train": splits["train"],
        "val": splits["val"],
        "test": splits["test"],
        "pairs_train": sorted(pair_lists["train"]),
        "pairs_val": sorted(pair_lists["val"]),
        "pairs_test": sorted(pair_lists["test"]),
    }
    with open(SPLIT_JSON, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)

    with open(os.path.join(OUT_ROOT, "BUILD_DONE"), "w") as f:
        f.write("OK\n")
    print(
        f"BUILD_DONE in {time.perf_counter()-t0:.1f}s | "
        f"maps: train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])} | "
        f"pairs: train={len(pair_lists['train'])} val={len(pair_lists['val'])} test={len(pair_lists['test'])}",
        flush=True,
    )


if __name__ == "__main__":
    main()
