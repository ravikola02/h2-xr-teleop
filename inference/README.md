# H2R policy inference on the H2

Runs a policy trained by `h2r_il` on the H2 + Dex1. The policy runs on the GPU host, behind the `h2r_il` policy server,
the same server the G1 and Dobot clients use. This client runs on the robot computer (PC2), in `~/remote_teleop/env`.
That environment only needs `grpcio` added to the teleop install; lerobot is not needed on the robot.

```
GPU host (192.168.100.137)                   H2 PC2 (~/remote_teleop/inference)
  h2r_il.policy_server :8080   <-- gRPC/WiFi -->   inference_h2r_lerobot.py
  (GR00T / pi0.5 checkpoint)                       -> DDS rt/arm_sdk + Dex1, teleimager cameras
```

## Run

```bash
# 1. GPU host: the policy server, unchanged from G1/Dobot
cd ~/dev/h2r_il && .venv/bin/python -m h2r_il.policy_server --host=0.0.0.0 --port=8080

# 2. Robot: camera + Dex1 services (portal "Start services", or h2cam / h2dex), then
cd ~/remote_teleop/inference
../env/bin/python inference_h2r_lerobot.py --debug   # dry run: reads everything, commands NOTHING
../env/bin/python inference_h2r_lerobot.py           # real: 's' = home + start, space = pause, h = home, q = quit
```

The default policy is the GR00T checkpoint `train-kitting_h2_30_cotrain/015000`; `--policy-path` takes a path on the
server. Useful flags:

- `--speed 0.5`: half of the recorded teleop speed.
- `--execute-steps 20`: re-query after half a chunk.
- `--fix-wrist-rotation`: hold the hand orientation.
- `--record DIR`: save every query and the control log.
- `--wire 720p`: resize the images on the robot instead of on the server (8.3 MB per query instead of 1.9 MB).

## Files

| file | what |
|---|---|
| `contract.py` | The data contract of `kitting_h2_30` / `kitting_grasp_ema164_bingrip_h2_30`. It mirrors the dataset build's `convert_robot.py` (see below). |
| `h2_fk.py`, `assets/h2_dex1_v2.urdf` | The dataset's own FK, a byte-identical copy apart from the URDF path. |
| `h2_ik.py` | Dual-arm IK on the same URDF, solved for the grasp point. About 2 ms per solve, single-threaded BLAS. |
| `policy_client.py` | The LeRobot async-inference gRPC protocol. The protobuf is hand-encoded, and stand-in pickle types are used when lerobot is absent. |
| `robot_h2.py` | Robot backends: `H2Robot` (real, or `--debug` dry run) and `ReplayRobot` (a recorded episode on a virtual clock). |
| `inference_h2r_lerobot.py` | The client. It has the same stages as the G1 client: record setup, server, robot, wait for 's' and home, control loop. |
| `tests/test_contract_vs_dataset.py` | Rebuilds every training observation from the raw recordings with the client's code and compares it with the dataset. |
| `tests/replay_all.py` | Open-loop replay of recorded episodes through the client and a live server, scored against what the operator did. |

What `contract.py` covers:

- **Frame:** Dex1 jaw midpoint in the head left-eye optical frame, with the live head joints.
- **Rotation:** hand-role axes, Euler XYZ.
- **Gripper:** 1 = open; measured position through hysteresis 4.3/4.8.
- **Right arm:** pinned at home.
- **Crops:** 16:9, sent as RGB.
- **Time warp:** 2.266, so one policy step = 75.5 ms of robot time.

## How it differs from the G1 client

- **Frame and gripper:** the eef is the Dex1 jaw midpoint in the H2 head optical frame, built from the URDF with live
  head joints, instead of the G1 wrist offset in the d435 frame. The gripper uses 1 = open from the measured Dex1
  position, instead of the Inspire hand heuristic.
- **IK model:** IK runs on `h2_dex1_v2.urdf`, not upstream `H2.urdf`. The two place the wrist-pitch pivot 4.1 cm apart,
  and the round trip must match the FK the data was built with.
- **Timing:** chunks execute at the recorded robot speed, 13.2 policy steps/s, because the robot data was time-warped
  by 2.266 to match human speed.
- **Arm control:** through the teleop's safe controller:
  - it holds the current pose at start;
  - joint speed is limited on the commanded trajectory;
  - it never leads the measured joints by more than 0.3 rad;
  - it uses the box-safe home path from `portal/home_pose.py`;
  - at the end it fades arm_sdk out.
- **Dry run:** `--debug` publishes nothing at all. The G1 client still set up its arm interface in debug mode.
- **Stateless IK:** there is no hidden IK filter (the G1 review found stale solutions after pause/home), and a NaN
  never reaches a motor.

## Test results (2026-12-01)

- **`test_contract_vs_dataset.py`: PASS.** 30 episodes and 5,235 frames: state within 0.15 mm / 0.025°, gripper
  identical, image crops at 37-39 dB PSNR against the dataset videos.
- **`replay_all.py` with GR00T `kitting_h2_30/015000`:**

  | episodes | position error, mean | at chunk end | gripper agreement |
  |---|---|---|---|
  | 30 training (in-sample) | 1.9 cm | 2.7 cm | 97% |
  | 12 held-out (mostly failed or other-scene takes) | 4.8 cm | 8.4 cm | 82% |

- **Robot dry run (`--debug`, cameras and grippers unplugged):** DDS state, live head pose, and IK on PC2 all worked.
  Over WiFi a query took about 0.43 s to send plus about 0.19 s of inference, against 3 s of chunk execution.

## Known issue: the yaw seam in kitting_h2_30

The H2 left-hand yaw sits on the ±π Euler seam:

- 91% of the robot frames have |yaw| > 2.8.
- 22.5% of 40-step robot chunks cross the seam.

The actions are relative, and GR00T N1.7's training targets are not angle-wrapped, so the model learned spurious yaw
jumps there. In replay it predicts 90-110° orientation jumps late in some chunks. `--max-rot-step-deg 20` (the default)
cuts a chunk at the first such jump, which happened in about a third of the replay queries.

The real fix is in the data or the training:

- wrap the relative angle targets in h2r_il, or
- choose the robot hand frame so its yaw sits away from ±π.
