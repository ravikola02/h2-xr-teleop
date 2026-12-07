"""Robot backends for the H2 inference client. All share one small interface (see RobotBase).

  H2Robot      the real robot over DDS on PC2: arms through upstream H2_ArmController (motion mode = rt/arm_sdk, the
               balance controller stays on) with the teleop wrapper's safety (hold the current pose at start, joint
               speed limit on the commanded trajectory, never lead the measured joints by > 0.3 rad, box-safe homing
               via portal/home_pose.py, fade arm_sdk out at the end), Dex1 grippers through upstream
               Dex1_1_Gripper_Controller (never hangs on a missing gripper), cameras through teleimager.
               dry_run=True subscribes to rt/lowstate only and publishes NOTHING (no arm_sdk, no gripper commands).
  ReplayRobot  a recorded teleop episode (~/remote_teleop/data/<task>/episode_XXXX: data.json + colors/) played back on
               a virtual clock: joints, gripper and images come from the recording, commands are only logged. Lets the
               whole client run against the real policy server with no hardware (open loop: the robot does not follow).
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REMOTE = HERE.parent                                   # ~/remote_teleop (robot) or the repo root (host)
TELEOP = REMOTE / "xr_teleoperate"
sys.path.insert(0, str(REMOTE / "portal"))
import home_pose  # noqa: E402  (shared with the teleop wrapper: same home pose, same box-safe path)
from gravity import gravity_torques  # noqa: E402  (teleop's sol_tauff: rnea(q, 0, 0) on H2.urdf, sent with every command)

CAMS = ("head", "wrist_left", "wrist_right")


class RobotBase:
    dry_run = True

    def now(self) -> float: return time.time()
    def sleep(self, dt: float): time.sleep(max(0.0, dt))
    def body35(self) -> np.ndarray: raise NotImplementedError          # all 35 motor q (lowstate order)
    def arm_q(self) -> np.ndarray: return self.body35()[15:29].copy()  # [left 7, right 7]
    def gripper_q(self) -> np.ndarray: raise NotImplementedError       # measured Dex1 motor q [left, right]
    def images(self) -> tuple[dict, dict]: raise NotImplementedError   # ({cam: BGR}, {cam: age_s})
    def command(self, q14: np.ndarray, grip_in: np.ndarray): raise NotImplementedError
    def hold(self): pass                                               # keep the current pose
    def go_home(self, speed: float) -> bool: return True
    def release(self): pass
    def close(self): pass


# ====================================================================================================== real robot
class H2Robot(RobotBase):
    def __init__(self, dry_run: bool = True, network_interface: str = "eth0", img_server_ip: str = "192.168.123.162",
                 max_joint_vel: float = 1.0, allow_missing_grippers: bool = False, allow_missing_cams: bool = False,
                 log=print):
        self.dry_run, self.log = dry_run, log
        self.allow_missing_cams = allow_missing_cams
        import logging_mp
        logging_mp.basicConfig(level=logging_mp.INFO)
        sys.path.insert(0, str(TELEOP))
        sys.path.insert(0, str(TELEOP / "teleop" / "teleimager" / "src"))
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize
        ChannelFactoryInitialize(0, networkInterface=network_interface)
        import teleop.robot_control.robot_arm as rarm

        if dry_run:
            self._low = _LowStateReader(rarm)
            self.arm = None
            log("[ROBOT] DRY RUN: listening to rt/lowstate only; no arm_sdk / gripper commands are published")
        else:
            self.arm = _make_safe_controller(rarm, max_joint_vel, log)(motion_mode=True)
            self._low = None
            log("[ROBOT] arm_sdk control active (motion mode, balance on); arms HOLD their current pose")

        self._cams = _Cameras(img_server_ip, log)
        self._grip = _Grippers(dry_run, allow_missing_grippers, log)

    def body35(self):
        if self._low is not None:
            return self._low.body35()
        d = self.arm.lowstate_buffer.GetData()
        return np.array([d.motor_state[i].q for i in range(35)], float)

    def gripper_q(self):
        return self._grip.state()

    def images(self):
        imgs, ages = self._cams.read()
        for c in CAMS:
            if imgs.get(c) is None:
                if not self.allow_missing_cams:
                    raise RuntimeError(f"camera '{c}' has no frame (start the camera service, or --allow-missing-cams)")
                imgs[c] = np.zeros((448, 1088, 3) if c == "head" else (480, 640, 3), np.uint8); ages[c] = 0.0
        return imgs, ages

    def command(self, q14, grip_in):
        q14 = np.asarray(q14, float)
        if not np.all(np.isfinite(q14)):
            raise RuntimeError(f"refusing a non-finite arm command: {q14}")
        if self.arm is not None:
            self.arm.ctrl_dual_arm(q14, gravity_torques(q14))
        self._grip.command(grip_in)

    def hold(self):
        if self.arm is not None:
            q = self.arm.get_current_dual_arm_q()
            self.arm.ctrl_dual_arm(q, gravity_torques(q))

    def go_home(self, speed):
        if self.arm is None:
            self.log("[ROBOT] DRY RUN: go_home not sent")
            return True
        return self.arm.move_home(speed)

    def release(self):
        if self.arm is not None:
            self.arm.release()

    def close(self):
        self._cams.close()


class _LowStateReader:
    def __init__(self, rarm):
        from unitree_sdk2py.core.channel import ChannelSubscriber
        self.sub = ChannelSubscriber(rarm.kTopicLowState, rarm.hg_LowState)
        self.sub.Init(self._cb, 10)
        self.q = None
        t0 = time.time()
        while self.q is None:
            if time.time() - t0 > 5:
                raise RuntimeError("no rt/lowstate within 5 s (DDS interface? robot on?)")
            time.sleep(0.01)

    def _cb(self, msg):
        self.q = np.array([msg.motor_state[i].q for i in range(35)], float)

    def body35(self):
        return self.q.copy()


def _make_safe_controller(rarm, max_joint_vel, log):
    """H2_ArmController with the teleop wrapper's safety (portal/teleop_delta.py patch 3), as a subclass."""
    weight_joint = rarm.H2_JointIndex.kNotUsedJoint0

    class SafeH2ArmController(rarm.H2_ArmController):
        def _ctrl_motor_state(self):
            with self.ctrl_lock:                          # hold the CURRENT pose (upstream starts at zeros)
                self.q_target = self.get_current_dual_arm_q()
                self.tauff_target = gravity_torques(self.q_target)
            self._last_cmd = None
            self._vel = float(max_joint_vel)
            super()._ctrl_motor_state()

        def clip_arm_q_target(self, target_q, velocity_limit):
            cur = self.get_current_dual_arm_q()
            last = getattr(self, "_last_cmd", None)
            base = cur if last is None else np.clip(last, cur - 0.3, cur + 0.3)
            lim = getattr(self, "_vel", 1.0)
            delta = np.asarray(target_q, float) - base
            scale = np.max(np.abs(delta)) / (lim * self.control_dt) if np.any(delta) else 0.0
            self._last_cmd = np.clip(base + delta / max(scale, 1.0), cur - 0.3, cur + 0.3)
            return self._last_cmd

        def move_home(self, speed):
            q0 = self.get_current_dual_arm_q()
            segs = home_pose.plan(q0, speed)
            qh = home_pose.load()[0]
            log(f"[HOME] {home_pose.describe(segs)}, {home_pose.total_time(segs):.1f}s at {speed} rad/s")
            vel, self._vel, t0 = self._vel, max(speed * 2.0, 0.1), time.time()
            try:
                while segs:
                    q, done = home_pose.sample(segs, time.time() - t0)
                    self.ctrl_dual_arm(q, gravity_torques(q))
                    if done:
                        break
                    time.sleep(0.01)
                t1 = time.time()
                while time.time() - t1 < 3.0 and np.max(np.abs(self.get_current_dual_arm_q() - qh)) > 0.08:
                    time.sleep(0.05)
            finally:
                self._vel = vel
            import arm_check   # portal/ is on sys.path (home_pose)
            ok = arm_check.check_home(self.get_current_dual_arm_q(), qh, "inference", "the inference home move", q0)
            err = float(np.max(np.abs(self.get_current_dual_arm_q() - qh)))
            log(f"[HOME] {'reached' if ok else 'NOT reached'}, max joint error {err:.3f} rad")
            return ok

        def release(self):
            if self.motion_mode:
                for w in np.linspace(1, 0, num=101):
                    self.msg.motor_cmd[weight_joint].q = float(w)
                    time.sleep(0.02)
            log("[ROBOT] arm_sdk weight faded to 0; arms back to the robot's own controller")

    return SafeH2ArmController


class _Grippers:
    """Dex1 left/right. Input values use the controller's own scale (5 = closed ... 7 = open, contract.gripper_to_dex1_input)."""

    def __init__(self, dry_run, allow_missing, log):
        from multiprocessing import Array, Lock, Value
        import teleop.robot_control.robot_hand_unitree as rhu
        self.dry_run, self.log = dry_run, log
        self.seen = {"left": False, "right": False}
        if dry_run:
            from unitree_sdk2py.core.channel import ChannelSubscriber
            self.vals = [float("nan"), float("nan")]
            self._subs = []
            for i, (side, topic) in enumerate((("left", rhu.kTopicGripperLeftState), ("right", rhu.kTopicGripperRightState))):
                s = ChannelSubscriber(topic, rhu.MotorStates_)
                s.Init(lambda m, i=i, side=side: self._dry_cb(i, side, m), 10)
                self._subs.append(s)
            time.sleep(1.0)
        else:
            seen = self.seen

            class SafeDex1(rhu.Dex1_1_Gripper_Controller):
                def _subscribe_gripper_state(self):     # teleop_delta patch 4: go on with whichever gripper answers
                    t0 = time.time()
                    while True:
                        lm, rm = self.LeftGripperState_subscriber.Read(), self.RightGripperState_subscriber.Read()
                        if lm is not None: self.left_gripper_state_value.value = lm.states[0].q; seen["left"] = True
                        if rm is not None: self.right_gripper_state_value.value = rm.states[0].q; seen["right"] = True
                        age = time.time() - t0
                        if not self.gripper_sub_ready and (all(seen.values()) or (any(seen.values()) and age > 3) or age > 10):
                            self.gripper_sub_ready = True
                        time.sleep(0.002)

            self.inL, self.inR = Value("d", 7.0, lock=True), Value("d", 7.0, lock=True)   # start OPEN
            self.ctrl = SafeDex1(self.inL, self.inR, Lock(), Array("d", 2, lock=False), Array("d", 2, lock=False))
        missing = [k for k, v in self.seen.items() if not v]
        log(f"[GRIPPER] Dex1 present: {self.seen}")
        if "left" in missing and not allow_missing:
            raise RuntimeError("left Dex1 gripper not answering (start the dex1 service, or --allow-missing-grippers)")

    def _dry_cb(self, i, side, msg):
        self.vals[i] = msg.states[0].q
        self.seen[side] = True

    def state(self):
        if self.dry_run:
            return np.array(self.vals, float)
        return np.array([self.ctrl.left_gripper_state_value.value if self.seen["left"] else float("nan"),
                         self.ctrl.right_gripper_state_value.value if self.seen["right"] else float("nan")])

    def command(self, grip_in):
        if self.dry_run:
            return
        with self.inL.get_lock():
            self.inL.value = float(grip_in[0])
        with self.inR.get_lock():
            self.inR.value = float(grip_in[1])


class _Cameras:
    """teleimager clients (BGR). Age = time since the frame CONTENT last changed (the head stream repeats frames)."""
    TOPICS = {"head": "head_camera", "wrist_left": "left_wrist_camera", "wrist_right": "right_wrist_camera"}

    def __init__(self, ip, log):
        self.clients, self.last, self.changed = {}, {}, {}
        try:
            from teleimager.client import TeleImageClient
            cfg, _ = TeleImageClient.scan(ip)
        except Exception as e:      # camera service down: no clients (H2Robot.images decides whether that is fatal)
            log(f"[CAMERA] teleimager at {ip} not reachable ({type(e).__name__}: {e})")
            return
        for cam, topic in self.TOPICS.items():
            c = cfg.get(topic, {})
            if c.get("enable_zmq"):
                self.clients[cam] = TeleImageClient(topic, server_host=ip, zmq_port=c["zmq_port"], request_bgr=True)
        log(f"[CAMERA] teleimager {ip}: {sorted(self.clients)} (head binocular: {cfg.get('head_camera', {}).get('binocular')})")

    def read(self):
        imgs, ages, now = {}, {}, time.time()
        for cam, cl in self.clients.items():
            fr = cl.get_frame()
            bgr = fr.bgr if fr else None
            if bgr is None:
                continue
            key = (len(fr.jpg), fr.jpg[-64:])
            if self.last.get(cam) != key:
                self.last[cam], self.changed[cam] = key, now
            imgs[cam], ages[cam] = bgr, now - self.changed[cam]
        return imgs, ages

    def close(self):
        for cl in self.clients.values():
            try:
                cl.close()
            except Exception:
                pass


# ====================================================================================================== replay
class ReplayRobot(RobotBase):
    """Open-loop playback of a recorded episode on a virtual clock (sleep() advances time instantly)."""

    def __init__(self, episode_dir: str, start_frame: int = 0, fps: float = 30.0, log=print):
        import cv2
        self.cv2, self.dir, self.fps, self.log = cv2, Path(episode_dir), fps, log
        self.F = json.loads((self.dir / "data.json").read_text())["data"]
        self.n = len(self.F)
        self.t = 0.0
        self.start = int(start_frame)
        self.commands = []                   # (t, frame, q14, grip_in) actually "sent"
        self._img_cache = {}
        log(f"[REPLAY] {self.dir} : {self.n} frames, starting at frame {self.start}")

    def now(self): return self.t
    def sleep(self, dt): self.t += max(0.0, dt)

    def frame(self, t=None) -> int:
        t = self.t if t is None else t
        return int(min(self.n - 1, self.start + round(t * self.fps)))

    def finished(self) -> bool:
        return self.start + self.t * self.fps >= self.n - 1

    def body35(self):
        f = self.F[self.frame()]["states"]
        b = np.array(f["body"]["qpos"], float)
        b[15:22], b[22:29] = f["left_arm"]["qpos"], f["right_arm"]["qpos"]
        return b

    def gripper_q(self):
        f = self.F[self.frame()]["states"]
        return np.array([f["left_ee"]["qpos"][0], f["right_ee"]["qpos"][0]], float)

    def images(self):
        k = self.frame()
        if k not in self._img_cache:
            col = self.F[k]["colors"]
            self._img_cache = {k: {
                "head": self.cv2.imread(str(self.dir / col["color_0"])),        # left eye only: contract passes it through
                "wrist_left": self.cv2.imread(str(self.dir / col["color_2"])),
                "wrist_right": self.cv2.imread(str(self.dir / col["color_3"])),
            }}
        return dict(self._img_cache[k]), {c: 0.0 for c in CAMS}

    def command(self, q14, grip_in):
        if not np.all(np.isfinite(q14)):
            raise RuntimeError(f"refusing a non-finite arm command: {q14}")
        self.commands.append((self.t, self.frame(), np.asarray(q14, float).copy(), np.asarray(grip_in, float).copy()))
