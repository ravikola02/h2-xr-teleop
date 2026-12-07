#!/usr/bin/env python3
"""Does the client build the SAME observation the policy was trained on?  (host; no server, no robot)

For every robot episode of kitting_h2_30 it rebuilds observation.state from the raw teleop recording with the client's
own code (contract.H2Contract.state14 + GripperBinarizer per raw frame), resamples it exactly like convert_robot.py did
(t_out = 0, w, 2w, ... raw frames with w = TIME_WARP; positions lerp, rotations slerp, gripper nearest) and compares
with the dataset. It also checks the client's image crop (contract.prepare_image, wire '720p') against the dataset
video frames (PSNR; the dataset went through libx264 crf 18, so ~35-45 dB is a match, a wrong crop is < 20 dB).

    python tests/test_contract_vs_dataset.py [--raw ~/dev/h2_teleop_data/raw/task] [--images 3]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as Rot, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contract import TIME_WARP, GripperBinarizer, H2Contract, prepare_image  # noqa: E402

DS = Path("/mnt/shared_data/h2r_il/datasets/kitting_h2_30")
EPISODES = [1, 2, 3, 7, 8, 9, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 33, 38, 39, 40, 41, 42, 43]


def client_states(c, F):
    gb, out = GripperBinarizer(), []
    for f in F:
        s = f["states"]
        b = np.array(s["body"]["qpos"], float)
        out.append(c.state14(b, gb(s["left_ee"]["qpos"][0]), 1.0, s["left_arm"]["qpos"], s["right_arm"]["qpos"]))
    return np.array(out, float)


def resample(S, w):
    n = len(S); t_src = np.arange(n, dtype=float); t_out = np.arange(0.0, n - 1 + 1e-9, w)
    near = np.clip(np.round(t_out).astype(int), 0, n - 1)
    out = np.zeros((len(t_out), 14))
    for i in (0, 1, 2, 6, 7, 8):
        out[:, i] = np.interp(t_out, t_src, S[:, i])
    for sl in (slice(3, 6), slice(9, 12)):
        out[:, sl] = Slerp(t_src, Rot.from_euler("XYZ", S[:, sl]))(t_out).as_euler("XYZ")
    out[:, 12:14] = S[near, 12:14]
    return out, near


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(Path.home() / "dev/h2_teleop_data/raw/task"))
    ap.add_argument("--images", type=int, default=3, help="frames per camera checked for the crop (0 = skip)")
    a = ap.parse_args()
    c = H2Contract()
    df = pd.concat(pd.read_parquet(f) for f in sorted((DS / "data").glob("*/*.parquet"))).sort_values("index")
    worst = {"pos_mm": 0.0, "rot_deg": 0.0, "grip_mismatch": 0, "frames": 0}
    nears = {}
    for ei, e in enumerate(EPISODES):
        F = json.loads((Path(a.raw) / f"episode_{e:04d}" / "data.json").read_text())["data"]
        mine, near = resample(client_states(c, F), TIME_WARP)
        ds = np.stack(df[df.episode_index == ei]["observation.state"]).astype(float)
        assert len(ds) == len(mine), f"episode {e}: {len(ds)} dataset frames vs {len(mine)} rebuilt"
        dp = np.abs(ds[:, [0, 1, 2, 6, 7, 8]] - mine[:, [0, 1, 2, 6, 7, 8]]).max() * 1000
        dr = 0.0
        for sl in (slice(3, 6), slice(9, 12)):
            dr = max(dr, np.degrees((Rot.from_euler("XYZ", ds[:, sl]) * Rot.from_euler("XYZ", mine[:, sl]).inv()).magnitude().max()))
        gm = int((ds[:, 12:14] != mine[:, 12:14]).sum())
        worst["pos_mm"] = max(worst["pos_mm"], dp); worst["rot_deg"] = max(worst["rot_deg"], dr)
        worst["grip_mismatch"] += gm; worst["frames"] += len(ds)
        nears[ei] = (e, F, near)
    print(f"STATE  {len(EPISODES)} episodes, {worst['frames']} frames: max position diff {worst['pos_mm']:.4f} mm, "
          f"max rotation diff {worst['rot_deg']:.4f} deg, gripper mismatches {worst['grip_mismatch']}")
    ok = worst["pos_mm"] < 1.0 and worst["rot_deg"] < 0.1 and worst["grip_mismatch"] == 0

    if a.images:
        import cv2
        raw_cam = {"head": "color_0", "wrist_left": "color_2", "wrist_right": "color_3"}
        rng = np.random.default_rng(0)
        picks = sorted(rng.choice(len(df), a.images, replace=False))
        for cam in raw_cam:
            cap = cv2.VideoCapture(str(next((DS / "videos" / f"observation.images.{cam}").glob("*/*.mp4"))))
            psnr, k = [], 0
            for gidx in picks:
                while k <= gidx:
                    good, frame = cap.read(); k += 1
                row = df.iloc[gidx]; e, F, near = nears[int(row.episode_index)]
                src = cv2.imread(str(Path(a.raw) / f"episode_{e:04d}" / F[near[int(row.frame_index)]]["colors"][raw_cam[cam]]))
                mine = prepare_image(src, cam, "720p")[:, :, ::-1]           # back to BGR like cv2's decode
                mse = np.mean((mine.astype(float) - frame.astype(float)) ** 2)
                psnr.append(10 * np.log10(255 ** 2 / max(mse, 1e-9)))
            print(f"IMAGE  {cam:11s} crop vs dataset video: PSNR {np.round(psnr, 1).tolist()} dB")
            ok = ok and min(psnr) > 30
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
