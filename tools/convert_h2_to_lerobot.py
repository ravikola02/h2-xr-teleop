#!/usr/bin/env python3
"""Convert H2 xr_teleoperate recordings (Unitree JSON episodes) to a LeRobot v3 dataset for review/training.
Same layout as unitree_IL_lerobot's Unitree_G1_Dex1 config (7+7 arm joints + 2 Dex1 grippers; 4 cameras),
but with each camera's real image size (H2 head eyes are 544x448, wrists 640x480).

  ~/anaconda3/envs/unitree_lerobot/bin/python convert_h2_to_lerobot.py --raw-dir raw --out lerobot/h2_dex1 --task "pick up cube"
"""
import argparse, glob, json, os, shutil, sys, time
import cv2, numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from unitree_lerobot.utils.constants import ROBOT_CONFIGS

ap = argparse.ArgumentParser()
ap.add_argument("--raw-dir", default=os.path.expanduser("~/dev/h2_teleop_data/raw"))
ap.add_argument("--out", default=os.path.expanduser("~/dev/h2_teleop_data/lerobot/h2_dex1"))
ap.add_argument("--repo-id", default="local/h2_dex1")
ap.add_argument("--task", default="", help="task text (used when an episode's goal is empty)")
ap.add_argument("--fps", type=int, default=30)
a = ap.parse_args()
cfg = ROBOT_CONFIGS["Unitree_G1_Dex1"]           # same joints/grippers/camera keys as the H2 + Dex1 recordings

eps = sorted(e for e in glob.glob(os.path.join(a.raw_dir, "*", "episode_*")) if os.path.isfile(os.path.join(e, "data.json")))
if not eps: sys.exit(f"no episodes under {a.raw_dir}")
first = json.load(open(os.path.join(eps[0], "data.json")))
shapes = {}
for ck, key in cfg.camera_to_image_key.items():
    p = first["data"][0]["colors"].get(ck)
    if p:
        h, w = cv2.imread(os.path.join(eps[0], p)).shape[:2]; shapes[key] = (h, w, 3)
names = cfg.motors
features = {"observation.state": {"dtype": "float32", "shape": (len(names),), "names": [names]},
            "action": {"dtype": "float32", "shape": (len(names),), "names": [names]}}
for key, shp in shapes.items():
    features[f"observation.images.{key}"] = {"dtype": "video", "shape": shp, "names": ["height", "width", "channel"]}
print("cameras:", shapes)
if os.path.exists(a.out): shutil.rmtree(a.out)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
ds = LeRobotDataset.create(repo_id=a.repo_id, fps=a.fps, features=features, root=a.out, robot_type="Unitree_H2_Dex1",
                           use_videos=True, image_writer_threads=8)

def vec(item, which):
    out = []
    for part in (cfg.json_state_data_name if which == "states" else cfg.json_action_data_name):
        k, sub = part.split(".")
        v = item[which][k][sub]; out.extend(v if isinstance(v, list) else [v])
    return np.asarray(out, dtype=np.float32)

t0 = time.time()
for n, ep in enumerate(eps):
    d = json.load(open(os.path.join(ep, "data.json"))); items = d["data"]
    task = (d.get("text", {}) or {}).get("goal") or a.task or os.path.basename(os.path.dirname(ep))
    skipped = 0
    for it in items:
        frame = {"observation.state": vec(it, "states"), "action": vec(it, "actions"), "task": task}
        ok = True
        for ck, key in cfg.camera_to_image_key.items():
            if key not in shapes: continue
            p = it["colors"].get(ck); img = cv2.imread(os.path.join(ep, p)) if p else None
            if img is None or img.shape != shapes[key]: ok = False; break
            frame[f"observation.images.{key}"] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if not ok: skipped += 1; continue
        ds.add_frame(frame)
    ds.save_episode()
    print(f"[{n + 1}/{len(eps)}] {os.path.relpath(ep, a.raw_dir)}: {len(items) - skipped} frames (skipped {skipped}) task='{task}'  {time.time() - t0:.0f}s", flush=True)
if hasattr(ds, "finalize"): ds.finalize()
print(f"done: {a.out}  ({len(eps)} episodes, {time.time() - t0:.0f}s)")
