import argparse
import csv
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

COGNIPLAN_DIR = "repos/CogniPlan"
sys.path.insert(0, COGNIPLAN_DIR)
os.chdir(COGNIPLAN_DIR)

import numpy as np
from scipy.integrate import trapezoid
import torch
import yaml

import planner.parameter as param
from planner.model import PolicyNet
from planner.agent import Agent
from planner.ground_truth_node_manager import GroundTruthNodeManager
from planner.sensor import sensor_work
from planner.utils import MapInfo
from mapinpaint.networks import Generator
from mapinpaint.evaluator import Evaluator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unified_sim import load_kth_map, FREE, OCCUPIED, UNKNOWN


def compute_auc(curve, ref=1000.0):
    ds = np.array([c[0] for c in curve], dtype=np.float64)
    rs = np.array([c[1] for c in curve], dtype=np.float64)
    if ds[-1] < ref:
        ds = np.append(ds, ref)
        rs = np.append(rs, rs[-1])
    else:
        keep = ds <= ref
        ds, rs = ds[keep], rs[keep]
        if ds[-1] < ref:
            ds = np.append(ds, ref)
            rs = np.append(rs, np.interp(ref, [c[0] for c in curve], [c[1] for c in curve]))
    return float(trapezoid(rs, ds) / ref)


def run_kth_native_one(idx, entry, net, pred, device_str, n_sample, max_steps=460, max_dist_m=1600.0, auc_ref=1000.0):
    gt_raw, reach_raw, start_raw = load_kth_map(entry["map_dir"], entry["start_xy"], ds=4)
    h, w = gt_raw.shape
    # Pad small maps to 250x250 so CogniPlan's fixed WGAN/graph pipeline runs natively;
    # For maps > 250 (e.g. 50010535_PLAN1 149x514), crop a 250x250 window centered on start (exact fair ceiling noted).
    th, tw = 250, 250
    if h <= th and w <= tw:
        pt = (th - h) // 2
        pl = (tw - w) // 2
        gt = np.pad(gt_raw, ((pt, th - h - pt), (pl, tw - w - pl)), mode="constant", constant_values=OCCUPIED)
        reach = np.pad(reach_raw, ((pt, th - h - pt), (pl, tw - w - pl)), mode="constant", constant_values=False)
        rc = np.array([start_raw[0] + pl, start_raw[1] + pt])
        cropped = False
    else:
        y0 = max(0, min(h - min(th, h), start_raw[1] - th // 2))
        x0 = max(0, min(w - min(tw, w), start_raw[0] - tw // 2))
        ch, cw = min(th, h), min(tw, w)
        sub_gt = gt_raw[y0:y0 + ch, x0:x0 + cw]
        sub_r = reach_raw[y0:y0 + ch, x0:x0 + cw]
        pt = (th - ch) // 2
        pl = (tw - cw) // 2
        gt = np.pad(sub_gt, ((pt, th - ch - pt), (pl, tw - cw - pl)), mode="constant", constant_values=OCCUPIED)
        reach = np.pad(sub_r, ((pt, th - ch - pt), (pl, tw - cw - pl)), mode="constant", constant_values=False)
        rc = np.array([start_raw[0] - x0 + pl, start_raw[1] - y0 + pt])
        cropped = True

    total_reach = max(1, int(reach_raw.sum()))
    ox = -np.round(rc[0] * param.CELL_SIZE, 1)
    oy = -np.round(rc[1] * param.CELL_SIZE, 1)
    belief = np.ones((th, tw)) * 127
    belief = sensor_work(rc, round(param.SENSOR_RANGE / param.CELL_SIZE), belief, gt.astype(int))
    loc = np.array([0.0, 0.0])

    class _NA(Agent):
        def get_observation(self):
            return [t.to(self.device) for t in super().get_observation()]
        def update_predict_map(self):
            if n_sample == 0:
                self.pred_mean_map_info = MapInfo(self.map_info.map.copy(), self.map_info.map_origin_x, self.map_info.map_origin_y, self.cell_size)
                self.pred_max_map_info = MapInfo(self.map_info.map.copy(), self.map_info.map_origin_x, self.map_info.map_origin_y, self.cell_size)
                self.pred_node_manager = GroundTruthNodeManager(self.node_manager, self.pred_max_map_info, device=self.device, plot=False)
                return
            xb, m, xr = self.pre_process_input()
            ohs = torch.tensor([[0.333,0.333,0.333],[1,0,0],[0,1,0],[0,0,1],[0.6,0.2,0.2],[0.2,0.6,0.2],[0.2,0.2,0.6]]).unsqueeze(1).float().to(xb.device)
            preds = []
            for i in range(n_sample):
                _, xi = self.predictor.eval_step(xb, m, ohs[i], self.map_info.map.shape)
                xp = self.predictor.post_process(xi, xr, kernel_size=5)
                preds.append(np.where(xp > 0, param.FREE, param.OCCUPIED))
            self.pred_mean_map_info = MapInfo(np.mean(preds, axis=0), self.map_info.map_origin_x, self.map_info.map_origin_y, self.cell_size)
            self.pred_max_map_info = MapInfo(np.max(preds, axis=0), self.map_info.map_origin_x, self.map_info.map_origin_y, self.cell_size)
            self.pred_node_manager = GroundTruthNodeManager(self.node_manager, self.pred_max_map_info, device=self.device, plot=False)

    robot = _NA(net, pred, device=device_str, plot=False)
    robot.update_planning_state(MapInfo(belief, ox, oy, param.CELL_SIZE), loc)
    obs = robot.get_observation()

    travel_dist = 0.0
    cov = float(np.sum((belief == FREE) & reach) / total_reach)
    curve = [(0.0, cov)]
    loc_hist = []
    visited = {(int(rc[0] // 4), int(rc[1] // 4))}
    revisit, low_gain, loops = 0, 0, 0
    loop_det, path_nf = False, []
    done, reason = False, "max_steps"
    prev_cov = cov
    step_ms = []
    ep_t0 = time.perf_counter()
    for _ in range(max_steps):
        if cov >= 0.99:
            done, reason = True, "explored_99"; break
        if travel_dist >= max_dist_m:
            reason = "max_dist"; break
        t0 = time.perf_counter()
        if t0 - ep_t0 > 120.0:
            done = False; reason = 'wall_timeout'; break
        loc_hist.append(loc.copy())
        if len(loc_hist) >= 4 and np.array_equal(loc_hist[-1], loc_hist[-3]) and np.array_equal(loc_hist[-2], loc_hist[-4]):
            loop_det = True
            loops += 1
            path_nf = robot.pred_node_manager.path_to_nearest_frontier.copy()
        if loop_det and len(path_nf) > 0:
            nxt = np.array(path_nf.pop(0))
            if not path_nf:
                loop_det = False
            if robot.node_manager.nodes_dict.find((nxt[0], nxt[1])) is None:
                nxt, _ = robot.select_next_waypoint(obs, greedy=True)
                loop_det = False
        else:
            loop_det = False
            nxt, _ = robot.select_next_waypoint(obs, greedy=True)
        d = float(np.linalg.norm(loc - nxt))
        loc = nxt
        rc = np.array([round((loc[0] - ox) / param.CELL_SIZE), round((loc[1] - oy) / param.CELL_SIZE)])
        belief = sensor_work(rc, round(param.SENSOR_RANGE / param.CELL_SIZE), belief, gt.astype(int))
        travel_dist += d
        cov = float(np.sum((belief == FREE) & reach) / total_reach)
        curve.append((travel_dist, cov))
        key = (int(rc[0] // 4), int(rc[1] // 4))
        if key in visited:
            revisit += 1
        visited.add(key)
        if cov - prev_cov < 0.002:
            low_gain += 1
        prev_cov = cov
        robot.update_planning_state(MapInfo(belief, ox, oy, param.CELL_SIZE), loc)
        try:
            obs = robot.get_observation()
        except Exception:
            done = False; reason = 'node_overflow'; break
        step_ms.append((time.perf_counter() - t0) * 1000.0)
        if not (robot.utility > 0).any():
            done = (not cropped) and (cov >= 0.90)
            reason = "no_utility_cropped" if cropped else "no_utility"
            break

    n = max(1, len(step_ms))
    return {
        "method": f"cogniplan_native_n{n_sample}",
        "idx": idx,
        "layout": "kth",
        "map_name": f"{entry['map_name']}_s{entry['start_id']}",
        "cropped": int(cropped),
        "success": int(done),
        "termination_reason": reason,
        "travel_dist": float(travel_dist),
        "explored_rate": float(cov),
        "cov_auc": compute_auc(curve, ref=auc_ref),
        "steps": len(step_ms),
        "revisit_ratio": revisit / n,
        "low_gain_ratio": low_gain / n,
        "loop_count": loops,
        "ms_step_mean": float(np.mean(step_ms)) if step_ms else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["kth_dev", "kth_test"], required=True)
    parser.add_argument("--n_samples", default="0,4,7")
    parser.add_argument("--out_csv", required=True)
    args = parser.parse_args()

    sp = json.load(open("data/splits.json"))
    entries = sp[args.split]
    dev = torch.device("cuda")
    net = PolicyNet(param.NODE_INPUT_DIM, param.EMBEDDING_DIM).to(dev)
    ck = torch.load("checkpoints/cogniplan_exp_pred7/checkpoint.pth", weights_only=True, map_location=dev)
    net.load_state_dict(ck["policy_model"]); net.eval()
    gd = param.generator_path
    cfg = yaml.load(open(f"{gd}/config.yaml"), Loader=yaml.SafeLoader)
    gc = [f for f in os.listdir(gd) if f.startswith("gen") and f.endswith(".pt")][0]
    g = Generator(cfg["netG"], True)
    g.load_state_dict(torch.load(os.path.join(gd, gc), map_location=dev)); g.eval()

    rows = []
    for ns in [int(x) for x in args.n_samples.split(",")]:
        pred = Evaluator(cfg, g, True, max(1, ns))
        t0 = time.perf_counter()
        sub = []
        for i, e in enumerate(entries):
            try:
                r = run_kth_native_one(i, e, net, pred, "cuda", ns)
            except Exception as ex:
                r = {
                    "method": f"cogniplan_native_n{ns}", "idx": i, "layout": "kth",
                    "map_name": f"{e['map_name']}_s{e['start_id']}", "cropped": int(max(e.get("shape_ds4", [0, 0])) > 250),
                    "success": 0, "termination_reason": f"crash_{type(ex).__name__}",
                    "travel_dist": 0.0, "explored_rate": 0.0, "cov_auc": 0.0,
                    "steps": 0, "revisit_ratio": 0.0, "low_gain_ratio": 0.0, "loop_count": 0, "ms_step_mean": 0.0,
                }
            sub.append(r)
            rows.append(r)
            print(f'  [n{ns} {i+1:2d}/{len(entries)}] {r["map_name"]:20s} SR={r["success"]} Dist={r["travel_dist"]:6.1f} Cov={r["explored_rate"]:.3f} Loops={r["loop_count"]:4d} {r["termination_reason"]}', flush=True)
        print(f"DONE cogniplan_native_n{ns} on {args.split}: SR={np.mean([r['success'] for r in sub]):.3f} Dist={np.mean([r['travel_dist'] for r in sub]):.2f} Cov={np.mean([r['explored_rate'] for r in sub]):.4f} AUC={np.mean([r['cov_auc'] for r in sub]):.4f} Loops={sum(r['loop_count'] for r in sub)} wall={time.perf_counter()-t0:.1f}s", flush=True)

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"Saved {len(rows)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()
