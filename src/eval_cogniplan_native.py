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
import ray
import torch
import yaml
from skimage import io

import planner.parameter as param
from planner.model import PolicyNet
from planner.agent import Agent
from planner.ground_truth_node_manager import GroundTruthNodeManager
from planner.sensor import sensor_work
from planner.utils import MapInfo, get_frontier_in_map
from mapinpaint.networks import Generator
from mapinpaint.evaluator import Evaluator


class NativeSplitEnv:
    """Exact copy of CogniPlan/planner/env.py reading an explicit map_path from splits.json."""

    def __init__(self, map_path: str):
        self.map_path = map_path
        gt = io.imread(map_path, 1).astype(int)
        rc = np.nonzero(gt == 208)
        idx = min(10, len(rc[0]) - 1)
        self.robot_cell = np.array([rc[1][idx], rc[0][idx]])
        gt_bin = (gt > 150) | ((gt <= 80) & (gt >= 50))
        self.ground_truth = gt_bin * 254 + 1
        self.ground_truth_size = np.shape(self.ground_truth)
        self.cell_size = param.CELL_SIZE
        self.robot_location = np.array([0.0, 0.0])
        self.robot_belief = np.ones(self.ground_truth_size) * 127
        self.belief_origin_x = -np.round(self.robot_cell[0] * self.cell_size, 1)
        self.belief_origin_y = -np.round(self.robot_cell[1] * self.cell_size, 1)
        self.sensor_range = param.SENSOR_RANGE
        self.travel_dist = 0.0
        self.explored_rate = 0.0
        self.robot_belief = sensor_work(self.robot_cell, self.sensor_range / self.cell_size, self.robot_belief, self.ground_truth)
        self.belief_info = MapInfo(self.robot_belief, self.belief_origin_x, self.belief_origin_y, self.cell_size)
        self.ground_truth_info = MapInfo(self.ground_truth, self.belief_origin_x, self.belief_origin_y, self.cell_size)
        self.evaluate_exploration_rate()

    def evaluate_exploration_rate(self):
        self.explored_rate = float(np.sum(self.robot_belief == 255) / max(1, np.sum(self.ground_truth == 255)))

    def step(self, next_waypoint):
        dist = float(np.linalg.norm(self.robot_location - next_waypoint))
        self.robot_location = next_waypoint
        self.robot_cell = np.array([
            round((next_waypoint[0] - self.belief_origin_x) / self.cell_size),
            round((next_waypoint[1] - self.belief_origin_y) / self.cell_size),
        ])
        self.robot_belief = sensor_work(self.robot_cell, round(self.sensor_range / self.cell_size), self.robot_belief, self.ground_truth)
        self.travel_dist += dist
        self.evaluate_exploration_rate()


class NativeDiagAgent(Agent):
    def __init__(self, policy_net, predictor, device="cuda", n_sample=4):
        super().__init__(policy_net, predictor, device=device, plot=False)
        self.n_sample = n_sample
        self.prior_ms = 0.0

    def get_observation(self):
        obs = super().get_observation()
        return [t.to(self.device) for t in obs]

    def update_predict_map(self):
        if self.n_sample == 0:
            self.prior_ms = 0.0
            self.pred_mean_map_info = MapInfo(self.map_info.map.copy(), self.map_info.map_origin_x, self.map_info.map_origin_y, self.cell_size)
            self.pred_max_map_info = MapInfo(self.map_info.map.copy(), self.map_info.map_origin_x, self.map_info.map_origin_y, self.cell_size)
            self.pred_node_manager = GroundTruthNodeManager(self.node_manager, self.pred_max_map_info, device=self.device, plot=False)
            return
        t0 = time.perf_counter()
        x_belief, mask, x_raw = self.pre_process_input()
        onehots = torch.tensor(
            [[0.333, 0.333, 0.333], [1, 0, 0], [0, 1, 0], [0, 0, 1],
             [0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6]]
        ).unsqueeze(1).float().to(x_belief.device)
        preds = []
        for i in range(self.n_sample):
            _, x_inp = self.predictor.eval_step(x_belief, mask, onehots[i], self.map_info.map.shape)
            xp = self.predictor.post_process(x_inp, x_raw, kernel_size=5)
            preds.append(np.where(xp > 0, param.FREE, param.OCCUPIED))
        self.prior_ms = (time.perf_counter() - t0) * 1000.0
        self.pred_mean_map_info = MapInfo(np.mean(preds, axis=0), self.map_info.map_origin_x, self.map_info.map_origin_y, self.cell_size)
        self.pred_max_map_info = MapInfo(np.max(preds, axis=0), self.map_info.map_origin_x, self.map_info.map_origin_y, self.cell_size)
        self.pred_node_manager = GroundTruthNodeManager(self.node_manager, self.pred_max_map_info, device=self.device, plot=False)


def compute_auc(curve, ref=600.0):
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


def run_one(idx, map_path, policy_net, predictor, device_str, n_sample, auc_ref=600.0):
    env = NativeSplitEnv(map_path)
    robot = NativeDiagAgent(policy_net, predictor, device=device_str, n_sample=n_sample)
    robot.update_planning_state(env.belief_info, env.robot_location)
    obs = robot.get_observation()

    loc_hist = []
    visited = {(int(env.robot_cell[0] // 4), int(env.robot_cell[1] // 4))}
    revisit_steps, low_gain_steps, loop_count = 0, 0, 0
    loop_det = False
    path_nf = []
    done = False
    reason = "max_steps"
    curve = [(0.0, env.explored_rate)]
    milestones = {50: np.nan, 80: np.nan, 90: np.nan, 95: np.nan, 98: np.nan, 99: np.nan}
    for m in milestones:
        if env.explored_rate * 100.0 >= m:
            milestones[m] = 0.0
    prev_cov = env.explored_rate
    step_ms, prior_ms = [], []

    for step_idx in range(param.MAX_EPISODE_STEP):
        ts0 = time.perf_counter()
        loc_hist.append(env.robot_location.copy())
        if len(loc_hist) >= 4 and np.array_equal(loc_hist[-1], loc_hist[-3]) and np.array_equal(loc_hist[-2], loc_hist[-4]):
            loop_det = True
            loop_count += 1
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

        env.step(nxt)
        robot.update_planning_state(env.belief_info, env.robot_location)
        obs = robot.get_observation()
        step_ms.append((time.perf_counter() - ts0) * 1000.0)
        prior_ms.append(robot.prior_ms)

        curve.append((env.travel_dist, env.explored_rate))
        for m in milestones:
            if np.isnan(milestones[m]) and env.explored_rate * 100.0 >= m:
                milestones[m] = env.travel_dist
        key = (int(env.robot_cell[0] // 4), int(env.robot_cell[1] // 4))
        if key in visited:
            revisit_steps += 1
        visited.add(key)
        if env.explored_rate - prev_cov < 0.002:
            low_gain_steps += 1
        prev_cov = env.explored_rate

        if not (robot.utility > 0).any() or env.explored_rate > 0.9999:
            done = True
            reason = "explored_9999" if env.explored_rate > 0.9999 else "no_utility"
            break

    n = max(1, len(step_ms))
    bn = os.path.basename(map_path)
    lay = "room" if "room" in bn else ("tunnel" if "tunnel" in bn else "outdoor")
    return {
        "method": f"cogniplan_native_n{n_sample}",
        "idx": idx,
        "layout": lay,
        "map_name": bn,
        "success": int(done),
        "termination_reason": reason,
        "travel_dist": float(env.travel_dist),
        "explored_rate": float(env.explored_rate),
        "cov_auc": compute_auc(curve, ref=auc_ref),
        "steps": len(step_ms),
        "revisit_ratio": revisit_steps / n,
        "low_gain_ratio": low_gain_steps / n,
        "loop_count": loop_count,
        "dist_50": float(milestones[50]),
        "dist_80": float(milestones[80]),
        "dist_90": float(milestones[90]),
        "dist_95": float(milestones[95]),
        "dist_98": float(milestones[98]),
        "dist_99": float(milestones[99]),
        "ms_step_mean": float(np.mean(step_ms)) if step_ms else 0.0,
        "ms_prior_mean": float(np.mean(prior_ms)) if prior_ms else 0.0,
        "ms_plan_mean": float(np.mean(step_ms) - np.mean(prior_ms)) if step_ms else 0.0,
    }


@ray.remote(num_cpus=1)
class NativeWorker:
    def __init__(self, device_str, n_sample):
        torch.set_num_threads(1)
        self.device_str = device_str
        self.n_sample = n_sample
        dev = torch.device(device_str)
        self.net = PolicyNet(param.NODE_INPUT_DIM, param.EMBEDDING_DIM).to(dev)
        ck = torch.load("checkpoints/cogniplan_exp_pred7/checkpoint.pth", weights_only=True, map_location=dev)
        self.net.load_state_dict(ck["policy_model"])
        self.net.eval()
        self.pred = None
        if n_sample > 0:
            gd = param.generator_path
            cfg = yaml.load(open(f"{gd}/config.yaml"), Loader=yaml.SafeLoader)
            gc = [f for f in os.listdir(gd) if f.startswith("gen") and f.endswith(".pt")][0]
            g = Generator(cfg["netG"], device_str == "cuda")
            g.load_state_dict(torch.load(os.path.join(gd, gc), map_location=dev))
            g.eval()
            self.pred = Evaluator(cfg, g, device_str == "cuda", n_sample)

    def run(self, idx, path):
        return run_one(idx, path, self.net, self.pred, self.device_str, self.n_sample)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val_150", "test_150"], required=True)
    parser.add_argument("--n_samples", default="0,4,7")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num_workers", type=int, default=18)
    parser.add_argument("--out_csv", required=True)
    args = parser.parse_args()

    sp = json.load(open("data/splits.json"))
    paths = sp[args.split]
    ns_list = [int(x) for x in args.n_samples.split(",")]
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)

    ray.init(ignore_reinit_error=True)
    all_rows = []
    for ns in ns_list:
        t0 = time.perf_counter()
        nw = min(args.num_workers, len(paths))
        gpu_frac = min(0.05, 0.9 / max(1, nw)) if args.device == "cuda" else 0.0
        WCls = NativeWorker.options(num_gpus=gpu_frac)
        workers = [WCls.remote(args.device, ns) for _ in range(nw)]
        pending, nxt, rows = {}, 0, []
        for wid, w in enumerate(workers):
            if nxt < len(paths):
                pending[w.run.remote(nxt, paths[nxt])] = wid
                nxt += 1
        while pending:
            done_f, _ = ray.wait(list(pending.keys()), num_returns=1)
            for f in done_f:
                wid = pending.pop(f)
                rows.append(ray.get(f))
                if nxt < len(paths):
                    pending[workers[wid].run.remote(nxt, paths[nxt])] = wid
                    nxt += 1
        for w in workers:
            ray.kill(w)
        rows.sort(key=lambda r: r["idx"])
        all_rows.extend(rows)
        sr = np.mean([r["success"] for r in rows])
        td = np.mean([r["travel_dist"] for r in rows])
        auc = np.mean([r["cov_auc"] for r in rows])
        loops = sum(r["loop_count"] for r in rows)
        print(f"DONE cogniplan_native_n{ns} on {args.split}: SR={sr:.3f} Dist={td:.2f} AUC={auc:.4f} Loops={loops} wall={time.perf_counter()-t0:.1f}s", flush=True)
    ray.shutdown()
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"Saved {len(all_rows)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()
