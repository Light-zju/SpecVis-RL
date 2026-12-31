import glob, json, os, random
import numpy as np
from skimage.measure import block_reduce
from skimage.morphology import label

SEED = 42
rng = random.Random(SEED)
COG_DATA = "repos/CogniPlan/dataset"
KTH_DIR = "repos/MapEx/kth_test_maps"

def group_by_layout(paths):
    out = {"room": [], "tunnel": [], "outdoor": []}
    for p in sorted(paths):
        bn = os.path.basename(p)
        for k in out:
            if k in bn:
                out[k].append(p)
                break
    return out

# 1. val_150 from maps_train (strictly disjoint from maps_eval & maps_train_inpaint)
mt_all = []
for root, _, files in os.walk(f"{COG_DATA}/maps_train"):
    for f in files:
        if f.endswith(".png"):
            mt_all.append(os.path.join(root, f))
mt_by = group_by_layout(mt_all)
val_150 = []
for k in ["room", "tunnel", "outdoor"]:
    items = list(mt_by[k])
    rng.shuffle(items)
    val_150.extend(sorted(items[:50]))

# 2. test_150 from maps_eval (LOCKED)
me_all = []
for root, _, files in os.walk(f"{COG_DATA}/maps_eval"):
    for f in files:
        if f.endswith(".png"):
            me_all.append(os.path.join(root, f))
test_150 = sorted(me_all)

# 3. flow_train / flow_val split by BASE MAP from maps_train_inpaint
mti_full = [os.path.join(f"{COG_DATA}/maps_train_inpaint/full", f)
            for f in sorted(os.listdir(f"{COG_DATA}/maps_train_inpaint/full")) if f.endswith(".png")]
mti_by = group_by_layout(mti_full)
flow_train_bases, flow_val_bases = [], []
for k in ["room", "tunnel", "outdoor"]:
    items = [os.path.splitext(os.path.basename(p))[0] for p in mti_by[k]]
    rng.shuffle(items)
    flow_val_bases.extend(sorted(items[:50]))
    flow_train_bases.extend(sorted(items[50:]))

flow_val_set = set(flow_val_bases)
flow_train_set = set(flow_train_bases)
flow_train_parts, flow_val_parts = [], []
for fn in sorted(os.listdir(f"{COG_DATA}/maps_train_inpaint/part")):
    if not fn.endswith(".png"):
        continue
    base = "_".join(fn.split("_")[:-1])
    if base in flow_val_set:
        flow_val_parts.append(fn)
    elif base in flow_train_set:
        flow_train_parts.append(fn)

# 4. KTH real floorplans: 3 deterministic well-separated start poses per building
def get_kth_starts(kth_subdir, ds=4, n_starts=3):
    occ = np.load(os.path.join(kth_subdir, "occ_map.npy"))
    val = np.load(os.path.join(kth_subdir, "valid_space.npy"))
    H, W = (occ.shape[0] // ds) * ds, (occ.shape[1] // ds) * ds
    occ_ds = block_reduce(occ[:H, :W], (ds, ds), np.min)
    val_ds = block_reduce((val[:H, :W] > 0).astype(np.uint8), (ds, ds), np.max)
    free_mask = (occ_ds == 254)
    lab = label(free_mask, connectivity=1)
    valid_labs = lab[free_mask & (val_ds > 0)]
    vals, cnts = np.unique(valid_labs, return_counts=True)
    lcc_id = vals[np.argmax(cnts)]
    lcc = (lab == lcc_id)
    ys, xs = np.where(lcc)
    # Start 1: near median centroid; Start 2 & 3: farthest-point sampling inside lcc
    # Stay >= 2 cells from obstacle when possible
    from scipy.ndimage import binary_erosion
    safe = binary_erosion(lcc, iterations=2)
    if safe.sum() >= 50:
        ys, xs = np.where(safe)
    pts = np.stack([xs, ys], axis=1)
    cy, cx = np.median(ys), np.median(xs)
    i0 = int(np.argmin((xs - cx)**2 + (ys - cy)**2))
    chosen = [i0]
    for _ in range(n_starts - 1):
        dmin = np.full(len(pts), 1e18)
        for ci in chosen:
            d = (pts[:, 0] - pts[ci, 0])**2 + (pts[:, 1] - pts[ci, 1])**2
            dmin = np.minimum(dmin, d)
        chosen.append(int(np.argmax(dmin)))
    starts = [[int(pts[i, 0]), int(pts[i, 1])] for i in chosen]
    return {"shape_ds4": [int(occ_ds.shape[0]), int(occ_ds.shape[1])],
            "lcc_cells": int(lcc.sum()),
            "starts_xy": starts}

kth_dev_names = ["50052748", "50052749", "50052751", "50052752", "50010535_PLAN1"]
kth_dev, kth_test = [], []
for d in sorted(glob.glob(f"{KTH_DIR}/*")):
    if not os.path.isdir(d):
        continue
    name = os.path.basename(d)
    info = get_kth_starts(d, ds=4, n_starts=3)
    for si, xy in enumerate(info["starts_xy"]):
        entry = {"map_name": name, "map_dir": d, "start_id": si, "start_xy": xy,
                 "shape_ds4": info["shape_ds4"], "lcc_cells": info["lcc_cells"]}
        if name in kth_dev_names:
            kth_dev.append(entry)
        else:
            kth_test.append(entry)

splits = {
    "seed": SEED,
    "val_150": val_150,
    "test_150": test_150,
    "flow_train_bases": flow_train_bases,
    "flow_val_bases": flow_val_bases,
    "flow_train_parts": flow_train_parts,
    "flow_val_parts": flow_val_parts,
    "kth_dev": kth_dev,
    "kth_test": kth_test,
}
os.makedirs("data", exist_ok=True)
with open("data/splits.json", "w") as f:
    json.dump(splits, f, indent=2)

print(f"Saved splits.json:")
print(f"  val_150: {len(val_150)} | test_150 (LOCKED): {len(test_150)}")
print(f"  flow_train_bases: {len(flow_train_bases)} ({len(flow_train_parts)} pairs)")
print(f"  flow_val_bases:   {len(flow_val_bases)} ({len(flow_val_parts)} pairs)")
print(f"  kth_dev:  {len(kth_dev)} episodes ({len(kth_dev_names)} buildings)")
print(f"  kth_test (LOCKED): {len(kth_test)} episodes ({len(kth_test)//3} buildings)")
assert len(set(flow_train_bases) & set(flow_val_bases)) == 0
print("ALL DISJOINTNESS ASSERTIONS PASSED.")
