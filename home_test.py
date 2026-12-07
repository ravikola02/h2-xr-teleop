#!/usr/bin/env python3
"""H2 arm homing test (no VR). MOTION MODE ONLY: Unitree's balance controller stays on; arms via rt/arm_sdk.

Uses upstream xr_teleoperate's H2_ArmController (same joints, gains, arm_sdk weight), with safety changes:
  1. starts by HOLDING the current arm pose (upstream jumps to zeros at launch),
  2. eases to home (all 14 arm joints = 0: upper arms down, elbows 90 deg, forearms forward)
     on a cosine profile, peak joint speed = --speed rad/s,
  3. holds until you press Enter (or --hold seconds), then fades arm_sdk weight 1 -> 0 over 2 s
     (Unitree's controller takes the arms back). Ctrl+C at any time: freeze where it is, then fade out.

Robot must be in Unitree motion-control mode (R3 remote), standing or on its stand, arms clear, e-stop ready.
Run:  cd ~/remote_teleop/xr_teleoperate/teleop && ~/remote_teleop/env/bin/python ~/remote_teleop/home_test.py
"""
import argparse, math, os, sys, time
import numpy as np

TELEOP = os.path.expanduser("~/remote_teleop/xr_teleoperate")
sys.path.insert(0, TELEOP)
if os.path.isdir(os.path.join(TELEOP, "teleop")):
    os.chdir(os.path.join(TELEOP, "teleop"))

ap = argparse.ArgumentParser()
ap.add_argument("--speed", type=float, default=0.3, help="peak joint speed while homing, rad/s (max 0.6)")
ap.add_argument("--hold", type=float, default=0.0, help="seconds to hold home before fading out; 0 = wait for Enter")
ap.add_argument("--network-interface", default="eth0")
ap.add_argument("--fake", action="store_true", help=argparse.SUPPRESS)  # offline logic test, no robot
ap.add_argument("--yes", action="store_true", help="skip the go/home prompts (operator already confirmed)")
args = ap.parse_args()
speed = min(max(args.speed, 0.05), 0.6)

if args.fake:   # offline test double: same interface, no DDS
    class H2_JointIndex: kNotUsedJoint0 = 0
    class _Cmd: q = 0.0
    class Ctrl:
        def __init__(self, motion_mode=True, simulation_mode=False):
            self.q = np.array([0.3, 0.2, -0.1, 0.9, 0.0, 0.1, 0.0] * 2); self.q_target = self.q.copy(); self.log = []
            self.msg = type("M", (), {"motor_cmd": {0: _Cmd()}})()
        def get_current_dual_arm_q(self): return self.q.copy()
        def ctrl_dual_arm(self, q, tau): self.q_target = q.copy(); self.q = q.copy(); self.log.append(q.copy())
    def make_controller(): return Ctrl()
else:
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from teleop.robot_control.robot_arm import H2_ArmController, H2_JointIndex

    class SafeH2(H2_ArmController):
        """Hold the CURRENT pose when the 250 Hz control thread starts, instead of jumping to zeros."""
        def _ctrl_motor_state(self):
            with self.ctrl_lock:
                self.q_target = self.get_current_dual_arm_q()
                from gravity import gravity_torques
                self.tauff_target = gravity_torques(self.q_target)
            super()._ctrl_motor_state()

    def make_controller():
        ChannelFactoryInitialize(0, args.network_interface)
        return SafeH2(motion_mode=True, simulation_mode=False)

def fade_out(ctrl):
    print("fading arm_sdk weight 1 -> 0 over 2 s (Unitree controller takes the arms back)...", flush=True)
    for w in np.linspace(1.0, 0.0, 101):
        ctrl.msg.motor_cmd[H2_JointIndex.kNotUsedJoint0].q = float(w)
        time.sleep(0.02)
    time.sleep(0.3)
    print("done; arms released to Unitree's controller.", flush=True)

print(__doc__.split("Run:")[0], flush=True)
sys.path.insert(0, os.path.expanduser("~/remote_teleop/portal"))
import home_pose
import arm_check
from gravity import gravity_torques
if not args.fake and not args.yes:
    if input("Robot in motion-control mode, arms clear, e-stop ready? type 'go' to connect: ").strip().lower() != "go":
        sys.exit("aborted, nothing sent.")
ctrl = make_controller()
time.sleep(0.5)
q0 = ctrl.get_current_dual_arm_q()
segs = home_pose.plan(q0, speed); T = home_pose.total_time(segs)
dist = float(np.max(np.abs(home_pose.load()[0] - q0)))
np.set_printoptions(precision=3, suppress=True)
print(f"holding current pose. arm q now (L1..L7, R1..R7): {q0}", flush=True)
print(f"largest joint offset from home: {dist:.3f} rad -> {len(segs)} segments ({home_pose.describe(segs)}), {T:.1f} s at peak {speed:.2f} rad/s", flush=True)
last = q0
try:
    if not args.fake and not args.yes and input("type 'home' to move to home pose (anything else = release without moving): ").strip().lower() != "home":
        fade_out(ctrl); sys.stdout.flush(); os._exit(0)
    t0 = time.time(); seg_seen = -1
    while segs:
        t = time.time() - t0; last, done = home_pose.sample(segs, t)
        k = 0; acc = 0.0
        for i, (_, _, Ti) in enumerate(segs):
            if t < acc + Ti: k = i; break
            acc += Ti; k = i
        if k != seg_seen:
            seg_seen = k; print(f"  segment {k + 1}/{len(segs)}: {(['opening sideways', 'shaping arms (out to the side)', 'bringing arms in to home'] if len(segs) > 1 else ['straight to home'])[min(k, 2) if len(segs) > 1 else 0]}", flush=True)
        ctrl.ctrl_dual_arm(last, gravity_torques(last))
        if done: break
        time.sleep(0.01)
    time.sleep(0.7)
    q = ctrl.get_current_dual_arm_q(); qh = home_pose.load()[0]
    if args.fake or arm_check.check_home(q, qh, "home_test", "the home test", q0):
        print(f"at home. tracking error max {np.max(np.abs(q - qh)):.3f} rad. arm q: {q}", flush=True)
    else:
        print(f"NOT at home (see ERROR above). arm q: {q}", flush=True)
    if args.hold > 0 or args.fake or args.yes:
        time.sleep(args.hold)
    else:
        input("holding home pose. press Enter to release... ")
except KeyboardInterrupt:
    ctrl.ctrl_dual_arm(last, gravity_torques(last))     # freeze where it is
    print("\nCtrl+C: frozen at current target.", flush=True)
fade_out(ctrl)
if args.fake:
    lg = np.array(ctrl.log); v = np.max(np.abs(np.diff(lg, axis=0)), axis=1) / 0.01
    print(f"[fake] steps={len(lg)} start={lg[0]} end={lg[-1]} peak speed~{v.max():.3f} rad/s")
sys.stdout.flush(); os._exit(0)
