#!/usr/bin/env python3
"""H2R policy inference on the Unitree H2 + Dex1 (client side), served by the h2r_il policy server on the GPU host.

Same design as the G1 client (unitree_IL_lerobot/unitree_lerobot/eval_robot/inference_h2r_lerobot.py):
  STAGE 0  recording set-up (--record)                         nothing moves
  STAGE 1  connect to the policy server, load the policy       nothing moves
  STAGE 2  robot set-up: real (arms HOLD their pose), --debug dry run (publishes nothing), or --replay EPISODE
  STAGE 3  wait for 's'; then box-safe move to the teleop home pose
  STAGE 4  control loop: per chunk read cameras + joints + grippers -> 14-D state in the dataset contract -> server ->
           (T, 14) absolute targets -> IK per waypoint (h2_dex1_v2 grasp frame, chained seeds) -> joint-space
           interpolation at --frequency, executed at the recorded robot speed (one policy step = TIME_WARP / 30 s),
           guarded (NaN, joint limits, per-step jump clamp, IK error, stale camera) -> arm_sdk + Dex1.
Keys (terminal): s start | space pause/resume | h home (while paused) | q quit (home + release).
Portal: the same commands arrive through --control-file (start / pause / resume / home / quit); progress goes to
--status-file and errors to the portal pop-up (portal/arm_check.report_error).

H2-specific (see contract.py): eef = Dex1 jaw midpoint in the head LEFT-eye optical frame (URDF FK, live head joints);
gripper 1 = OPEN, state = measured position through the dataset hysteresis; right arm pinned at home, right gripper
reported open; images = left eye / wrists in the dataset's 16:9 crops, RGB; execution slowed by the 2.266 time warp.

Examples
  # host, no hardware: replay a recorded episode through the real policy server (open loop) and score the chunks
  python inference_h2r_lerobot.py --replay ~/dev/h2_teleop_data/raw/task/episode_0008 --server-host 127.0.0.1 --auto-start
  # robot, dry run (reads everything, commands nothing)
  python inference_h2r_lerobot.py --debug
  # robot, real
  python inference_h2r_lerobot.py --server-host 192.168.100.137
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # IK: 2 ms single-threaded vs 190 ms contended
    os.environ.setdefault(_v, "1")

import argparse
import json
import select
import sys
import termios
import threading
import time
import tty
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from contract import (DATA_FPS, TASK, TIME_WARP, GripperBinarizer, H2Contract,  # noqa: E402
                      gripper_to_dex1_input, prepare_image)
from h2_ik import H2Dex1ArmIK  # noqa: E402

DEFAULT_POLICY = "/mnt/shared_data/h2r_il/outputs/train-kitting_h2_30_cotrain/checkpoints/015000/pretrained_model"


def log(msg: str):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


# ------------------------------------------------------------------------------------------------- portal status/errors
STATUS = {"stage": "starting", "paused": False, "pause_reason": "", "queries": 0, "last": None, "error": None}
_STATUS_FILE = {"path": None, "t": 0.0}


def status(force: bool = False, **kw):
    STATUS.update(kw)
    p = _STATUS_FILE["path"]
    if p is None or (not force and time.time() - _STATUS_FILE["t"] < 0.4):
        return
    _STATUS_FILE["t"] = time.time()
    try:
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps({"t": time.time(), "pid": os.getpid(), **STATUS}, default=str))
        os.replace(tmp, p)
    except Exception:
        pass


def report(title: str, detail: str = ""):
    """Error for the operator: log + portal pop-up (arm_check) + status."""
    try:
        sys.path.insert(0, str(HERE.parent / "portal"))
        import arm_check
        arm_check.report_error("inference", title, detail)
    except Exception:
        log(f"[ERROR] {title} | {detail}")
    status(force=True, error=f"{title}: {detail}"[:400])


# ------------------------------------------------------------------------------------------------------------ config
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("policy server")
    g.add_argument("--server-host", default="192.168.100.137", help="GPU host (DHCP: check its current address)")
    g.add_argument("--server-port", type=int, default=8080)
    g.add_argument("--policy-path", default=DEFAULT_POLICY, help="checkpoint path ON THE SERVER")
    g.add_argument("--policy-type", default="groot", choices=["groot", "pi0", "pi05"])
    g.add_argument("--policy-device", default="cuda")
    g.add_argument("--actions-per-chunk", type=int, default=40, help="GR00T kitting_h2_30 horizon is 40")
    g.add_argument("--task", default=TASK)
    g.add_argument("--wire", default="native", choices=["native", "720p"],
                   help="native: send camera-resolution crops, the server resizes (1.9 MB/query); 720p: resize here (8.3 MB)")
    g = p.add_argument_group("execution")
    g.add_argument("--execute-steps", type=int, default=0, help="policy steps executed per chunk before re-querying (0 = all)")
    g.add_argument("--time-warp", type=float, default=TIME_WARP, help="recorded frames per policy step (dataset build)")
    g.add_argument("--speed", type=float, default=1.0, help="1.0 = recorded teleop speed; 0.5 = half speed")
    g.add_argument("--frequency", type=float, default=50.0, help="control loop Hz (joint interpolation between waypoints)")
    g.add_argument("--interp-steps", type=int, default=0,
                   help="control sub-steps per policy step (overrides --frequency: Hz = policy steps/s x N); 0 = use --frequency")
    g.add_argument("--ema-alpha", type=float, default=1.0,
                   help="EMA on the commanded arm joints, new = a*target + (1-a)*previous; 1 = off (training data was unfiltered)")
    g.add_argument("--freeze-left", type=int, default=0, help="1: left arm holds its pose (policy commands for it ignored)")
    g.add_argument("--freeze-right", "--fix-right-arm", dest="freeze_right", type=int, default=1,
                   help="1: right arm holds its pose (default: the data is left-arm only). Both toggle live: keys 1 / 2, "
                        "or the portal (freeze_left / unfreeze_left / freeze_right / unfreeze_right)")
    g.add_argument("--home-speed", type=float, default=0.3, help="rad/s peak for the box-safe home move")
    g.add_argument("--no-home", action="store_true", help="start from the current pose instead of moving home after 's'")
    g.add_argument("--max-queries", type=int, default=0, help="stop after N policy queries (0 = until 'q')")
    g.add_argument("--auto-start", action="store_true", help="no 's' prompt (replay / tests)")
    g = p.add_argument_group("safety")
    g.add_argument("--max-joint-vel", type=float, default=1.0, help="rad/s, enforced in the arm controller AND per step")
    g.add_argument("--max-rot-step-deg", type=float, default=20.0,
                   help="cut the chunk at the first policy step whose hand orientation jumps more than this (0 = off). "
                        "kitting_h2_30's robot yaw sits on the +-pi Euler seam and the model predicts spurious jumps there")
    g.add_argument("--fix-wrist-rotation", action="store_true",
                   help="hold the observed hand orientation for the whole chunk; positions still follow the policy")
    g.add_argument("--open-horizon", type=int, default=6,
                   help="while HOLDING, execute a gripper OPEN only if predicted within this many steps; further ahead "
                        "the gripper stays closed, the arm runs up to that step and the policy is asked again (0 = off)")
    g.add_argument("--close-horizon", type=int, default=10,
                   help="execute a gripper CLOSE only if the policy predicts it within this many steps of the chunk; "
                        "a close predicted further ahead is not executed: the arm runs up to that step with the gripper "
                        "open and the policy is asked again (0 = off)")
    g.add_argument("--empty-grip-q", type=float, default=1.0,
                   help="measured Dex1 q below this while 'closed' = closed on nothing (on the part it reads ~3.4): "
                        "reopen and report open so the policy retries (0 = off)")
    g.add_argument("--depth-offset-cm", type=float, default=0.0,
                   help="translate the observation frame along the optical DEPTH axis (z): state z += offset before the "
                        "policy, action z -= offset before IK (both arms). 2026-12-07 runs grasped at ~42.0 cm depth vs "
                        "37.5 cm in kitting_h2_30 -> -4.5 brings the robot into the trained range")
    g.add_argument("--ik-max-pos-err", type=float, default=0.03, help="m; a waypoint IK worse than this pauses the run")
    g.add_argument("--ik-max-rot-err", type=float, default=0.35, help="rad")
    g.add_argument("--max-image-age", type=float, default=1.0, help="s; older camera content pauses the run")
    g.add_argument("--allow-missing-grippers", action="store_true")
    g.add_argument("--allow-missing-cams", action="store_true", help="black images for missing cameras (testing only)")
    g = p.add_argument_group("robot / mode")
    g.add_argument("--debug", action="store_true", help="dry run on the robot: read sensors, query, solve IK, command NOTHING")
    g.add_argument("--hold-only", action="store_true",
                   help="dry run AT HOME: the arms really go home and are held there, the policy is queried and every chunk "
                        "is solved, but no chunk is executed (tests the policy from its training start pose)")
    g.add_argument("--replay", default="", help="recorded episode dir: run with no hardware, open loop (implies no motion)")
    g.add_argument("--replay-start", type=int, default=0, help="first frame of the replay")
    g.add_argument("--network-interface", default="eth0")
    g.add_argument("--img-server-ip", default="192.168.123.162")
    g.add_argument("--record", default="", help="directory: save every query (state, images, chunk, IK) + control log")
    g = p.add_argument_group("portal")
    g.add_argument("--control-file", default="", help="JSON {seq, cmd} written by the portal: start|pause|resume|home|quit")
    g.add_argument("--status-file", default="", help="JSON status for the portal (stage, queries, last query, errors)")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------------------------------------- keyboard
class Keys:
    """Operator input: single keys from a terminal (works over ssh) AND/OR commands from the portal's control file.
    Portal commands map onto keys: start -> s, pause -> P, resume -> R, home -> h, quit -> q (space toggles pause)."""
    CMD = {"start": "s", "pause": "P", "resume": "R", "home": "h", "quit": "q",
           "freeze_left": "FL", "unfreeze_left": "UL", "freeze_right": "FR", "unfreeze_right": "UR"}

    def __init__(self, control_file: str = ""):
        self.q: list[str] = []
        self.ok = sys.stdin.isatty()
        self.cf, self.seq = (Path(control_file) if control_file else None), None
        if self.cf is not None:
            try:   # ignore whatever was in the file before this run started
                self.seq = json.loads(self.cf.read_text()).get("seq")
            except Exception:
                self.seq = None
        if self.ok:
            self.old = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
            threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            if select.select([sys.stdin], [], [], 0.1)[0]:
                self.q.append(sys.stdin.read(1))

    def _poll_file(self):
        if self.cf is None:
            return
        try:
            d = json.loads(self.cf.read_text())
        except Exception:
            return
        if d.get("seq") != self.seq:
            self.seq = d.get("seq")
            k = self.CMD.get(d.get("cmd"))
            if k:
                log(f"[PORTAL] command: {d.get('cmd')}")
                self.q.append(k)

    def get(self) -> str | None:
        self._poll_file()
        return self.q.pop(0) if self.q else None

    def peek(self) -> str | None:
        self._poll_file()
        return self.q[0] if self.q else None

    def restore(self):
        if self.ok:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.old)


# ---------------------------------------------------------------------------------------------------------- recorder
class Recorder:
    """Plain files, readable anywhere: queries/qNNNN.npz (+ jpg of what the policy saw) and control.jsonl."""

    def __init__(self, root: str, args):
        self.dir = Path(root).expanduser() / time.strftime("h2r_%Y%m%d_%H%M%S")
        (self.dir / "queries").mkdir(parents=True)
        (self.dir / "run.json").write_text(json.dumps(vars(args), indent=1))
        self.ctl = open(self.dir / "control.jsonl", "w")
        log(f"[RECORD] {self.dir}")

    def query(self, i, ex, q_now, q_wps, ik_info, extra):
        import cv2
        np.savez_compressed(self.dir / "queries" / f"q{i:04d}.npz", state14=ex["state14"], actions=ex["actions"],
                            q_now=q_now, q_wps=q_wps, ik_pos_err=[x["pos_err"] for x in ik_info],
                            ik_rot_err=[x["rot_err"] for x in ik_info], **extra)
        for cam, img in ex["images"].items():
            cv2.imwrite(str(self.dir / "queries" / f"q{i:04d}_{cam}.jpg"), np.ascontiguousarray(img[:, :, ::-1]))

    def step(self, rec: dict):
        self.ctl.write(json.dumps(rec) + "\n")

    def close(self):
        self.ctl.close()


# ------------------------------------------------------------------------------------------------------------- main
def main(argv=None):
    args = parse_args(argv)
    replay = bool(args.replay)
    moving = not (args.debug or replay)          # arm_sdk control (home, hold, exit home)
    _STATUS_FILE["path"] = Path(args.status_file) if args.status_file else None
    status(force=True, stage="connecting", mode="replay" if replay else "dry run" if args.debug else "dry run at home" if args.hold_only else "real",
           policy=args.policy_path, server=f"{args.server_host}:{args.server_port}", speed=args.speed)
    try:
        return _main(args, replay, moving)
    except Exception as e:
        if not STATUS.get("reported"):
            import traceback
            report(f"Inference stopped: {type(e).__name__}", f"{e}\n\n" + "".join(traceback.format_exc().splitlines(True)[-8:]))
        status(force=True, stage="error")
        raise


def _main(args, replay, moving):
    keys = Keys(args.control_file)
    log(f"[MODE] {'REPLAY (no hardware, open loop)' if replay else 'DRY RUN (commands nothing)' if args.debug else 'DRY RUN AT HOME (homes + holds, executes no chunk)' if args.hold_only else 'REAL ROBOT'}")

    # ===================================================================== STAGE 0 - recording (nothing moves)
    rec = Recorder(args.record, args) if args.record else None

    # ===================================================================== STAGE 1 - policy server (nothing moves)
    from policy_client import H2RPolicyClient
    contract, ik = H2Contract(), H2Dex1ArmIK()
    policy = H2RPolicyClient(args.server_host, args.server_port, args.policy_path, args.policy_type, args.policy_device,
                             args.actions_per_chunk, log=log,
                             image_shapes=None if args.wire == "native" else {c: (720, 1280, 3) for c in ("head", "wrist_left", "wrist_right")})
    status(force=True, stage="loading policy on the server")
    policy.connect()
    _check_gripper_sense(args.policy_path)
    status(force=True, stage="robot setup")

    # ===================================================================== STAGE 2 - robot
    from robot_h2 import H2Robot, ReplayRobot
    if replay:
        robot = ReplayRobot(args.replay, args.replay_start, log=log)
    else:
        robot = H2Robot(dry_run=args.debug, network_interface=args.network_interface, img_server_ip=args.img_server_ip,
                        max_joint_vel=args.max_joint_vel, allow_missing_grippers=args.allow_missing_grippers,
                        allow_missing_cams=args.allow_missing_cams, log=log)
    stats = {"queries": 0, "ade_cm": [], "fde_cm": [], "grip_agree": [], "ik_pos_mm": [], "clamps": 0}
    crashed = None
    try:
        _run(args, keys, robot, policy, contract, ik, rec, moving, replay, stats)
    except Exception as e:
        crashed = e
        import traceback
        report(f"Inference stopped: {type(e).__name__}" + (" - arms held at home, press Stop to release" if moving else ""),
               f"{e}\n\n" + "".join(traceback.format_exc().splitlines(True)[-8:]))
        STATUS["reported"] = True
        raise
    finally:
        if moving:
            log("[EXIT] holding, then home" + (" and HOLD there until Stop (something failed)" if crashed else " + release"))
            status(force=True, stage="stopping: arms going home")
            try:
                robot.hold()
                robot.go_home(args.home_speed)        # no motion if already home, straight in if near
                if crashed is not None:              # leave the arms at home, held, until the operator presses Stop
                    status(force=True, stage="ERROR: arms held at home - press Stop to release", paused=True,
                           pause_reason=type(crashed).__name__)
                    while keys.get() != "q":
                        time.sleep(0.1)
                    log("[EXIT] Stop pressed: releasing the arms")
                robot.release()
            except Exception as e:
                report("Homing at exit failed", str(e))
        keys.restore()
        robot.close()
        policy.close()
        if rec:
            rec.close()
        status(force=True, stage="done" if STATUS["stage"] != "error" else "error", summary=_summary(stats, replay))
    return stats


def _run(args, keys, robot, policy, contract, ik, rec, moving, replay, stats):
    # ===================================================================== STAGE 3 - operator
    if not args.auto_start:
        log("[READY] press 's' to move home and start the policy (q = quit)")
        status(force=True, stage="ready: press Start")
        while True:
            k = keys.get()
            if k == "s":
                break
            if k == "q":
                return
            time.sleep(0.05)
    if moving and not args.no_home:
        status(force=True, stage="homing")
        if not robot.go_home(args.home_speed):
            raise RuntimeError("home pose not reached; not starting the policy (see the arms error)")
    q_home = robot.arm_q()
    SL = {"left": slice(0, 7), "right": slice(7, 14)}
    frozen = {"left": bool(args.freeze_left), "right": bool(args.freeze_right)}
    hold = q_home.copy()                                      # pose a frozen arm keeps (updated when it gets frozen)

    def freeze_cmd(k, q_ref):
        """'FL'/'UL'/'FR'/'UR' (portal) or '1'/'2' (keys, toggle) -> update frozen/hold. True if k was one."""
        side = {"FL": "left", "UL": "left", "1": "left", "FR": "right", "UR": "right", "2": "right"}.get(k)
        if side is None:
            return False
        new = (not frozen[side]) if k in ("1", "2") else k.startswith("F")
        if new and not frozen[side]:
            hold[SL[side]] = q_ref[SL[side]]                  # freeze where the arm is being commanded right now
        frozen[side] = new
        log(f"[FREEZE] {side} arm {'FROZEN' if new else 'released (follows the policy)'}")
        status(force=True, frozen=dict(frozen))
        return True

    status(force=True, frozen=dict(frozen))
    log(f"[START] reference arm q = {np.round(q_home, 3).tolist()}")

    # ===================================================================== STAGE 4 - control loop
    wp_rate = DATA_FPS / args.time_warp * args.speed          # policy steps per second of robot time
    if args.interp_steps > 0:
        args.frequency = wp_rate * args.interp_steps
    dt = 1.0 / args.frequency
    alpha = float(np.clip(args.ema_alpha, 0.01, 1.0))
    grip_bin = GripperBinarizer()
    q_cmd = robot.arm_q()                                     # last commanded (or, initially, measured) arm q
    paused = False
    log(f"[LOOP] {args.frequency:.0f} Hz control ({args.frequency / wp_rate:.1f} interp steps), {wp_rate:.2f} policy steps/s "
        f"({1 / wp_rate * 1000:.0f} ms each, time warp {args.time_warp}, speed {args.speed}), EMA alpha {alpha:g}, "
        f"chunk {args.execute_steps or args.actions_per_chunk} of {args.actions_per_chunk} steps")
    status(force=True, settings={"chunk": args.execute_steps or args.actions_per_chunk, "interp": round(args.frequency / wp_rate, 1),
                                 "hz": round(args.frequency), "ema": alpha, "speed": args.speed})
    q_f = q_cmd.copy()                                        # EMA state of the commanded joints
    execute = moving and not args.hold_only                   # chunks are really sent to the arms
    dz = args.depth_offset_cm / 100.0                         # --depth-offset-cm (optical z, m)

    while True:
        if args.max_queries and stats["queries"] >= args.max_queries:
            log("[LOOP] --max-queries reached")
            return
        if replay and robot.finished():
            log("[LOOP] end of the replayed episode")
            return
        k = keys.get()
        if k == "q":
            return
        if freeze_cmd(k, q_cmd):
            k = None
        if k in (" ", "P", "R"):
            new = (not paused) if k == " " else (k == "P")
            if new != paused:
                paused = new
                log("[PAUSE] paused (space/Resume resumes, h/Home homes, q/Stop quits)" if paused else "[PAUSE] resumed")
                robot.hold()
                status(force=True, paused=paused, pause_reason="operator" if paused else "", stage="paused" if paused else "running")
        if paused:
            if k == "h" and moving:
                status(force=True, stage="homing (paused)")
                robot.go_home(args.home_speed)
                q_cmd = robot.arm_q()
                status(force=True, stage="paused")
            time.sleep(0.05)
            continue
        status(stage="running", paused=False, pause_reason="")

        # ---- (a) observation -> server (sensors only, nothing moves) ----
        body = robot.body35()
        q_now = body[15:29].copy()
        imgs, ages = robot.images()
        stale = {c: round(a, 2) for c, a in ages.items() if a > args.max_image_age}
        if stale:
            log(f"[CAMERA] stale frames {stale} (limit {args.max_image_age}s) -> pausing")
            report("Inference paused: camera feed stale", f"No new frames for {stale} s (limit {args.max_image_age} s). "
                   "Check the camera service, then press Resume.")
            paused = True; robot.hold(); status(force=True, paused=True, pause_reason="stale camera", stage="paused"); continue
        gq = robot.gripper_q()
        g_left = grip_bin(gq[0])
        if args.empty_grip_q > 0 and g_left == 0.0 and np.isfinite(gq[0]) and gq[0] < args.empty_grip_q:
            stats["empty_grasps"] = stats.get("empty_grasps", 0) + 1
            log(f"[GRIP] empty grasp (left q {gq[0]:.2f} < {args.empty_grip_q}): reopening, policy told 'open'")
            report("Empty grasp: gripper reopened",
                   f"The left gripper closed on nothing (q {gq[0]:.2f}; on the part it reads ~3.4). It was reopened and "
                   "the policy is told the gripper is open, so it can try the grasp again.")
            if execute:
                robot.command(q_cmd, np.array([gripper_to_dex1_input(1.0), gripper_to_dex1_input(1.0)]))
                robot.sleep(1.2)                             # let the jaws open before the next observation
            grip_bin.reset(1.0); g_left = 1.0
            status(force=True, empty_grasps=stats["empty_grasps"])
        state = contract.state14(body, g_left, 1.0)
        if dz:
            state[2] += dz; state[8] += dz                     # into the policy's (trained) depth range
        wire = {c: prepare_image(imgs[c], c, args.wire) for c in ("head", "wrist_left", "wrist_right")}
        t_q = robot.now()
        acts = policy.get_action(state, wire, args.task)
        if dz:
            acts = acts.copy(); acts[:, 2] -= dz; acts[:, 8] -= dz      # back to the robot's real frame
            state = state.copy(); state[2] -= dz; state[8] -= dz       # guards / logs below use the real frame
        stats["queries"] += 1
        n = len(acts) if args.execute_steps <= 0 else min(args.execute_steps, len(acts))
        if args.close_horizon > 0 and g_left == 1.0:
            closing = np.nonzero(acts[:n, 12] < 0.5)[0]
            if len(closing) and closing[0] > args.close_horizon:
                kc = int(closing[0])
                stats["close_deferred"] = stats.get("close_deferred", 0) + 1
                log(f"[GRIP] close predicted at step {kc} (> {args.close_horizon}): not executed; arm runs {kc} steps "
                    "with the gripper open, then the policy is asked again")
                acts = acts.copy(); acts[:, 12] = 1.0
                n = kc
        if args.open_horizon > 0 and g_left == 0.0:
            opening = np.nonzero(acts[:n, 12] > 0.5)[0]
            if len(opening) and opening[0] > args.open_horizon:
                ko = int(opening[0])
                stats["open_deferred"] = stats.get("open_deferred", 0) + 1
                log(f"[GRIP] release predicted at step {ko} (> {args.open_horizon}) while holding: not executed; arm runs "
                    f"{ko} steps with the gripper closed, then the policy is asked again")
                acts = acts.copy(); acts[:, 12] = 0.0
                n = ko
        if args.fix_wrist_rotation:
            acts = acts.copy(); acts[:, 3:6] = state[3:6]; acts[:, 9:12] = state[9:12]
        elif args.max_rot_step_deg > 0:
            jump = _first_rot_jump(state, acts[:n], np.radians(args.max_rot_step_deg))
            if jump is not None:
                stats["rot_cuts"] = stats.get("rot_cuts", 0) + 1
                log(f"[ROT-GUARD] orientation jumps {jump[1]:.0f} deg at policy step {jump[0]} -> executing {jump[0]} of {n} steps")
                n = jump[0]
                if n == 0:
                    if replay:
                        robot.sleep(1.0 / wp_rate); continue
                    report("Inference paused: policy predicted an orientation jump",
                           f"The first step of the chunk turns the hand {jump[1]:.0f} deg (limit {args.max_rot_step_deg:.0f} deg; "
                           "kitting_h2_30's yaw sits on the +-180 deg seam). Press Resume to query again, or relaunch with "
                           "'fix wrist rotation'.")
                    paused = True; robot.hold(); status(force=True, paused=True, pause_reason="rotation jump", stage="paused"); continue

        # ---- (b) IK for every waypoint, chained seeds, BEFORE anything moves ----
        q_wps, info, seed = [], [], q_now.copy()
        for a in acts[:n]:
            Tl, Tr = contract.targets_torso(a, body)            # head pose of THIS observation
            q, inf = ik.solve(Tl, Tr, seed)
            q_wps.append(q); info.append(inf); seed = q        # frozen arms are held in the control loop below
        q_wps = np.array(q_wps)
        worst_p = max(x["pos_err"] for x in info); worst_r = max(x["rot_err"] for x in info)
        stats["ik_pos_mm"].append(worst_p * 1000)
        log(f"[QUERY {stats['queries']}] {policy.stats['bytes'] / 1e6:.2f} MB send {policy.stats['send_s'] * 1e3:.0f} ms "
            f"infer {policy.stats['infer_s'] * 1e3:.0f} ms | grip state {g_left:.0f} (q {gq[0]:.2f}) | "
            f"left reach {np.linalg.norm(acts[n - 1, :3] - state[:3]) * 100:.1f} cm, grip cmd "
            f"{acts[0, 12]:.2f}->{acts[n - 1, 12]:.2f} | IK worst {worst_p * 1000:.1f} mm {np.degrees(worst_r):.1f} deg")
        status(force=True, queries=stats["queries"], last={
            "i": stats["queries"], "send_ms": round(policy.stats["send_s"] * 1e3), "infer_ms": round(policy.stats["infer_s"] * 1e3),
            "steps": n, "reach_cm": round(float(np.linalg.norm(acts[n - 1, :3] - state[:3])) * 100, 1),
            "grip_state": g_left, "grip_cmd": [round(float(acts[0, 12]), 2), round(float(acts[n - 1, 12]), 2)],
            "ik_mm": round(worst_p * 1000, 1), "ik_deg": round(float(np.degrees(worst_r)), 1), "time": time.strftime("%H:%M:%S")})
        if replay:
            _score_replay(robot, contract, acts[:n], t_q, args.time_warp / args.speed, stats)
        if rec:
            rec.query(stats["queries"], policy.last_exchange, q_now, q_wps, info,
                      {"gripper_q": gq, "body35": body, "t": t_q, "replay_frame": getattr(robot, "frame", lambda: -1)()})
        if worst_p > args.ik_max_pos_err or worst_r > args.ik_max_rot_err or any(x.get("nan") for x in info):
            if replay:   # no operator to un-pause: skip this chunk's time and go on
                log(f"[IK] chunk rejected (limit {args.ik_max_pos_err * 1000:.0f} mm / {np.degrees(args.ik_max_rot_err):.0f} deg) -> skipped")
                stats["ik_rejected"] = stats.get("ik_rejected", 0) + 1
                robot.sleep(n / wp_rate); continue
            log(f"[IK] chunk rejected (limit {args.ik_max_pos_err * 1000:.0f} mm / {np.degrees(args.ik_max_rot_err):.0f} deg) -> pausing")
            stats["ik_rejected"] = stats.get("ik_rejected", 0) + 1
            report("Inference paused: target out of reach",
                   f"IK could not follow the policy's chunk: worst position error {worst_p * 1000:.0f} mm, rotation "
                   f"{np.degrees(worst_r):.0f} deg (limits {args.ik_max_pos_err * 1000:.0f} mm / {np.degrees(args.ik_max_rot_err):.0f} deg). "
                   "Nothing was sent. Press Resume to query again, or Home.")
            paused = True; robot.hold(); status(force=True, paused=True, pause_reason="IK", stage="paused"); continue
        if not execute:
            q_cmd = q_now.copy()       # dry runs / replay: the arm is wherever the sensors say, not where we "sent" it
            q_f = q_now.copy()

        # ---- (c) execute: knots [q_now, wp0, wp1, ...] at x = 0, 1, 2, ... policy steps ----
        knots = np.vstack([q_now[None], q_wps])
        g_knots = np.concatenate([[acts[0, 12]], acts[:n, 12]])
        t0, x_end = robot.now(), float(n)
        while True:
            t_loop = time.time()
            x = (robot.now() - t0) * wp_rate
            pk = keys.peek()
            if pk is not None and freeze_cmd(pk, q_cmd):   # freeze / release takes effect mid-chunk
                keys.get(); pk = keys.peek()
            if x >= x_end or pk in (" ", "q", "P"):
                break
            i = int(x); f = x - i
            q_t = (1 - f) * knots[i] + f * knots[min(i + 1, n)]
            g_t = (1 - f) * g_knots[i] + f * g_knots[min(i + 1, n)]
            q_t = ik.clip(q_t)
            for side in ("left", "right"):                    # frozen arms hold, even if frozen after the IK pass
                if frozen[side]:
                    q_t[SL[side]] = hold[SL[side]]
            if alpha < 1.0:            # --ema-alpha: smooth the commanded joints (before the speed limit)
                q_f = alpha * q_t + (1.0 - alpha) * q_f
                q_t = q_f.copy()
            step = args.max_joint_vel * dt
            d = q_t - q_cmd
            if np.max(np.abs(d)) > step * 1.0001:
                stats["clamps"] += 1
                q_t = q_cmd + np.clip(d, -step, step)
            grip_in = np.array([gripper_to_dex1_input(g_t), gripper_to_dex1_input(1.0)])
            if execute or replay:
                robot.command(q_t, grip_in)
            if rec:
                rec.step({"t": round(robot.now(), 4), "x": round(x, 3), "q_cmd": np.round(q_t, 5).tolist(),
                          "grip_in": np.round(grip_in, 3).tolist(), "q_meas": np.round(robot.arm_q(), 5).tolist()})
            q_cmd = q_t
            if replay:
                robot.sleep(dt)
            else:
                time.sleep(max(0.0, dt - (time.time() - t_loop)))


def _first_rot_jump(state, acts, max_rad):
    """First policy step whose orientation (either hand) differs from the previous one (state for step 0) by more
    than max_rad -> (step, degrees), else None."""
    from scipy.spatial.transform import Rotation as Rot
    for sl in (slice(3, 6), slice(9, 12)):
        R = Rot.from_euler("XYZ", np.vstack([state[sl][None], acts[:, sl]]))
        ang = (R[1:] * R[:-1].inv()).magnitude()
        bad = np.nonzero(ang > max_rad)[0]
        if len(bad):
            return int(bad[0]), float(np.degrees(ang[bad[0]]))
    return None


def _score_replay(robot, contract, acts, t_q, frames_per_step, stats):
    """Predicted chunk vs what the teleoperator actually did next (recorded grasp point at the same robot time)."""
    k0 = robot.frame(t_q)
    errs, agree = [], []
    gb = GripperBinarizer(); [gb(robot.F[j]["states"]["left_ee"]["qpos"][0]) for j in range(max(0, k0 - 60), k0 + 1)]
    for i, a in enumerate(acts):
        j = int(round(k0 + (i + 1) * frames_per_step))
        if j >= robot.n:
            break
        st = robot.F[j]["states"]
        b = np.array(st["body"]["qpos"], float); b[15:22], b[22:29] = st["left_arm"]["qpos"], st["right_arm"]["qpos"]
        true = contract.state14(b, gb(st["left_ee"]["qpos"][0]))
        errs.append(np.linalg.norm(a[:3] - true[:3]) * 100)
        agree.append(float((a[12] > 0.5) == (true[12] > 0.5)))
    if errs:
        stats["ade_cm"].append(float(np.mean(errs))); stats["fde_cm"].append(errs[-1]); stats["grip_agree"].append(float(np.mean(agree)))
        log(f"   [SCORE] vs recording: left position error mean {np.mean(errs):.1f} cm, end {errs[-1]:.1f} cm, "
            f"gripper agreement {np.mean(agree) * 100:.0f}% (frame {k0}, {len(errs)} steps)")


def _check_gripper_sense(policy_path: str):
    """Warn when the checkpoint's training data does not use 1 = OPEN (only possible where the path is readable)."""
    try:
        t = json.loads((Path(policy_path) / "train_config.json").read_text())
        info = json.loads((Path(t["dataset"]["root"]) / "meta" / "info.json").read_text())
        sense = info.get("h2r", {}).get("gripper_values", "")
        ok = sense.startswith("1 = open")
        log(f"[GRIPPER] training data: '{sense[:40]}' -> {'MATCH (client sends 1 = open)' if ok else 'MISMATCH: client sends 1 = OPEN'}")
    except Exception:
        log("[GRIPPER] checkpoint not readable here; assuming its data uses 1 = open (kitting_*_h2_* sets do)")


def _summary(stats, replay):
    s = f"[SUMMARY] {stats['queries']} queries, {stats['clamps']} speed clamps, {stats.get('ik_rejected', 0)} chunks rejected by IK, {stats.get('rot_cuts', 0)} cut by the rotation guard"
    s += f", {stats.get('close_deferred', 0)} early closes deferred, {stats.get('open_deferred', 0)} early releases deferred, {stats.get('empty_grasps', 0)} empty grasps reopened"
    if stats["ik_pos_mm"]:
        s += f", IK worst {max(stats['ik_pos_mm']):.1f} mm"
    if replay and stats["ade_cm"]:
        s += (f" | vs recording: mean pos error {np.mean(stats['ade_cm']):.1f} cm, end-of-chunk {np.mean(stats['fde_cm']):.1f} cm, "
              f"gripper agreement {np.mean(stats['grip_agree']) * 100:.0f}%")
    log(s)
    return s


if __name__ == "__main__":
    main()
