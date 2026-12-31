import glob
import json
import os
import random
import re
import sys
import xml.etree.ElementTree as ET
import cv2
import numpy as np
from scipy.ndimage import label

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unified_sim import sensor_work_jit, FREE, OCCUPIED, UNKNOWN, CELL_SIZE

RAW_DIR = "data/kth_train_raw"
OUT_DIR = "data/kth_xml_pairs"
TEST_MAPS_DIR = "repos/MapEx/kth_test_maps"


def get_forbidden_prefixes():
    """Extract all 14 building IDs and 8-digit numeric prefixes from MapEx kth_test_maps."""
    names = sorted([os.path.basename(d) for d in glob.glob(f"{TEST_MAPS_DIR}/*") if os.path.isdir(d)])
    prefixes = set()
    for n in names:
        prefixes.add(n.lower())
        m = re.match(r"^(\d+)", n)
        if m:
            prefixes.add(m.group(1))
    return names, prefixes


def parse_kth_xml_to_grid(xml_path: str, cell_size: float = CELL_SIZE, max_dim: int = 800):
    """
    Parse KTH Campus Valhallavagen XML floorplan into binary occupancy grid matching load_kth_map():
      - FREE = 255 canvas (white interior/open plan matching MapEx occ_map==254)
      - Non-portal wall segments drawn as 1-2px OCCUPIED=1
      - Portal/doorway segments left OPEN (FREE)
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    bname = str(root.get("BuildingName") or "")
    fname = str(root.get("FloorName") or "")
    scale_el = root.find("Scale")
    if scale_el is None:
        return None, bname, fname
    px_d = float(scale_el.attrib["PixelDistance"])
    m_d = float(scale_el.attrib["RealDistance"])
    if px_d <= 0 or m_d <= 0:
        return None, bname, fname
    m_per_px = m_d / px_d  # meters per XML pixel

    walls = []
    xs_all, ys_all = [], []
    for sp in root.findall("space"):
        for ls in sp.findall("contour/linesegment"):
            a = ls.attrib
            tp = (a.get("type") or "").lower()
            tgt = (a.get("target") or "").strip()
            x1, y1 = float(a["x1"]) * m_per_px, float(a["y1"]) * m_per_px
            x2, y2 = float(a["x2"]) * m_per_px, float(a["y2"]) * m_per_px
            xs_all.extend([x1, x2]); ys_all.extend([y1, y2])
            # Draw walls; skip explicit doors/portals
            if tp in ("portal", "door") or (tgt != "" and tp != "wall"):
                continue
            walls.append((x1, y1, x2, y2))

    if len(walls) < 12 or not xs_all:
        return None, bname, fname

    xmin, xmax = min(xs_all), max(xs_all)
    ymin, ymax = min(ys_all), max(ys_all)
    pad_m = 2.0
    W = int(np.ceil((xmax - xmin + 2 * pad_m) / cell_size)) + 1
    H = int(np.ceil((ymax - ymin + 2 * pad_m) / cell_size)) + 1
    if W < 40 or H < 40 or W > max_dim or H > max_dim:
        return None, bname, fname

    # White FREE canvas matching MapEx kth_test_maps (free_ratio ~ 0.78 - 0.90!)
    gt = np.full((H, W), FREE, dtype=np.uint8)
    for x1, y1, x2, y2 in walls:
        p1 = (int(round((x1 - xmin + pad_m) / cell_size)), int(round((y1 - ymin + pad_m) / cell_size)))
        p2 = (int(round((x2 - xmin + pad_m) / cell_size)), int(round((y2 - ymin + pad_m) / cell_size)))
        cv2.line(gt, p1, p2, int(OCCUPIED), thickness=1)

    return gt, bname, fname


def crop_and_scan_pairs(gt, rng, n_crops=4, sensor_range=40):
    """Generate realistic multi-step LiDAR partial_belief -> gt_free pairs from 256x256 crops (or full map)."""
    H, W = gt.shape
    out = []
    for ci in range(n_crops):
        if H > 256:
            y0 = rng.randint(0, H - 256)
            ch = 256
        else:
            y0, ch = 0, H
        if W > 256:
            x0 = rng.randint(0, W - 256)
            cw = 256
        else:
            x0, cw = 0, W
        sub = gt[y0 : y0 + ch, x0 : x0 + cw].copy()
        fr = float((sub == FREE).mean())
        if fr < 0.62 or fr > 0.96:
            continue
        free_mask = (sub == FREE)
        lab, nlab = label(free_mask)
        if nlab == 0:
            continue
        vals, cnts = np.unique(lab[free_mask], return_counts=True)
        lcc = (lab == vals[np.argmax(cnts)])
        if lcc.sum() < 600:
            continue
        ys, xs = np.where(lcc)
        bel = np.full(sub.shape, UNKNOWN, dtype=np.uint8)
        idx0 = rng.randint(0, len(xs) - 1)
        sensor_work_jit(int(xs[idx0]), int(ys[idx0]), sensor_range, bel, sub, 720, FREE, OCCUPIED, 10)
        targets = sorted([rng.randint(1, 4), rng.randint(5, 14)])
        for s in range(1, targets[-1] + 1):
            fys, fxs = np.where((bel == FREE) & lcc)
            if len(fxs) > 15:
                p = rng.randint(0, len(fxs) - 1)
                sensor_work_jit(int(fxs[p]), int(fys[p]), sensor_range, bel, sub, 720, FREE, OCCUPIED, 10)
            if s in targets:
                unk = (bel == UNKNOWN)
                if unk.sum() >= 400 and (bel == FREE).sum() >= 150:
                    # Target: true free map (sub == FREE) matching MapEx/kth_dev eval convention!
                    out.append((bel.copy(), (sub == FREE).astype(np.uint8)))
    return out


def main():
    rng = random.Random(42)
    excl_names, excl_prefixes = get_forbidden_prefixes()
    print(f"Forbidden KTH dev/test building IDs ({len(excl_names)}): {excl_names}")
    print(f"Forbidden prefixes: {sorted(excl_prefixes)}")

    xmls = sorted(glob.glob(f"{RAW_DIR}/**/*.xml", recursive=True))
    print(f"Found {len(xmls)} total XML files under {RAW_DIR}")
    if not xmls:
        raise RuntimeError("No XML files found — wait for KTH archive extraction!")

    valid_maps = []
    excluded = []
    for xp in xmls:
        bn = os.path.basename(xp)
        low_path = xp.lower()
        # Check path/filename first
        hit = next((p for p in excl_prefixes if p in low_path), None)
        if hit is not None:
            excluded.append((bn, f"path:{hit}"))
            continue
        try:
            gt, bname, fname = parse_kth_xml_to_grid(xp)
        except Exception as e:
            continue
        # Also check XML BuildingName attribute!
        low_b = (bname + " " + fname).lower()
        hit2 = next((p for p in excl_prefixes if p in low_b), None)
        if hit2 is not None:
            excluded.append((bn, f"xml:{hit2}"))
            continue
        if gt is None:
            continue
        fr = float((gt == FREE).mean())
        if fr < 0.62 or fr > 0.96:
            continue
        # Building grouping key
        bkey = re.sub(r"_PLAN\d+.*", "", os.path.splitext(bn)[0])
        if bname.strip():
            bkey = bname.strip()
        valid_maps.append((bkey, bn, gt, fr))

    print(f"Excluded {len(excluded)} overlapping/dev/test XMLs (sample): {excluded[:10]}")
    print(f"Kept {len(valid_maps)} valid disjoint KTH XML floorplans | mean free_ratio={np.mean([m[3] for m in valid_maps]):.3f}")

    # Strict building-level assertion
    for bkey, bn, _, _ in valid_maps:
        s = (bkey + " " + bn).lower()
        for p in excl_prefixes:
            assert p not in s, f"LEAK DETECTED: {p} in {s}"
    print("ZERO-OVERLAP ASSERTION PASSED (0 dev/test buildings included)!")

    # Split unique buildings 90% train / 10% val
    bkeys = sorted(set(m[0] for m in valid_maps))
    rng.shuffle(bkeys)
    n_val = max(3, int(0.12 * len(bkeys)))
    val_b = set(bkeys[:n_val])
    train_maps = [m for m in valid_maps if m[0] not in val_b]
    val_maps = [m for m in valid_maps if m[0] in val_b]
    print(f"Disjoint split: {len(bkeys)-n_val} train bldgs ({len(train_maps)} plans) | {n_val} val bldgs ({len(val_maps)} plans)")

    # Clean old dir and save
    for sn, mlist, nc in [("train", train_maps, 24), ("val", val_maps, 18)]:
        sd = os.path.join(OUT_DIR, sn)
        os.makedirs(sd, exist_ok=True)
        for old in glob.glob(f"{sd}/*.npz"):
            os.remove(old)
        saved = 0
        frs = []
        for bkey, bn, gt, fr in mlist:
            pairs = crop_and_scan_pairs(gt, rng, n_crops=nc, sensor_range=40)
            for bel, gtf in pairs:
                slug = re.sub(r"[^a-zA-Z0-9_]", "", os.path.splitext(bn)[0])[:16]
                np.savez_compressed(os.path.join(sd, f"kth_{slug}_{saved:05d}.npz"), part=bel, gt_free=gtf)
                frs.append(float(gtf.mean()))
                saved += 1
        print(f"  [{sn}] saved {saved} pairs | mean gt_free={np.mean(frs):.3f}", flush=True)


if __name__ == "__main__":
    main()
