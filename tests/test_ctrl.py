"""Offline test of teleop_delta's H2 controller patches on a fake controller object (no DDS)."""
import os, sys, threading, time, numpy as np
sys.path.insert(0, os.path.expanduser("~/remote_teleop/portal"))
import teleop_delta as td
import teleop.robot_control.robot_arm as rarm
C = rarm.H2_ArmController
ok = lambda c, m: print(("PASS  " if c else "FAIL  ") + m, flush=True)

class W: q = 1.0
class Fake:
    control_dt = 1 / 250.0; motion_mode = True
    def __init__(s, q): s.q = np.array(q, float); s.ctrl_lock = threading.Lock(); s.q_target = np.zeros(14); s.tauff_target = np.zeros(14); s._last_cmd = None
    s_msg = None
    def get_current_dual_arm_q(s): return s.q.copy()
f = Fake([0.5] * 14); f.msg = type("M", (), {"motor_cmd": {rarm.H2_JointIndex.kNotUsedJoint0: W()}})()

# speed limit on commanded trajectory: target 1 rad away, measured q stuck (gravity) -> command still advances at max_joint_vel
cmds = [C.clip_arm_q_target(f, np.full(14, 1.5), 30.0) for _ in range(250)]
v = np.max(np.abs(np.diff(np.array(cmds), axis=0)), axis=1) / f.control_dt
ok(abs(v.max() - td.PARAMS["max_joint_vel"]) < 1e-6, f"speed limit: commanded joint speed {v.max():.2f} rad/s (limit {td.PARAMS['max_joint_vel']})")
ok(np.max(np.abs(cmds[-1] - f.q)) <= 0.3 + 1e-9, f"command never leads measured position by > 0.3 rad (lead {np.max(np.abs(cmds[-1]-f.q)):.3f})")

# launch hold: control thread start sets target = current pose (we stub the original loop)
orig = td.rarm.H2_ArmController._ctrl_motor_state
seen = {}
def fake_orig(self): seen["q_target"] = self.q_target.copy()
import types
patched = C._ctrl_motor_state
# rebuild patched function around a stub original
src_closure = patched.__closure__
g = Fake([0.2, -0.4] * 7)
td._patch_controller.__globals__  # noqa
class Stub(Fake): pass
Stub._ctrl_motor_state = fake_orig
td._patch_controller(Stub, rarm.H2_JointArmIndex, rarm.H2_JointIndex.kNotUsedJoint0)
s = Stub([0.2, -0.4] * 7); s.msg = f.msg; s._ctrl_motor_state()
ok(np.allclose(seen["q_target"], s.q), "launch: control loop starts by holding the CURRENT arm pose (not zeros)")

# go-home: slow cosine ramp to zero, then arm_sdk weight fades 1 -> 0
h = Fake([0.6, 0.0] * 7); h.q_target = h.q.copy(); h.msg = type("M", (), {"motor_cmd": {rarm.H2_JointIndex.kNotUsedJoint0: W()}})()
traj = []; stop = threading.Event()
def follow():   # fake robot tracks the target perfectly
    while not stop.is_set():
        with h.ctrl_lock:
            if not np.array_equal(h.q, h.q_target): h.q = h.q_target.copy(); traj.append((time.time(), h.q.copy()))
        time.sleep(0.005)
th = threading.Thread(target=follow, daemon=True); th.start(); t0 = time.time()
C.ctrl_dual_arm_go_home(h); stop.set(); dt = time.time() - t0
ts = np.array([a for a, _ in traj]); tr = np.array([b for _, b in traj]); w = 5
vmax = (np.max(np.abs(tr[w:] - tr[:-w]), axis=1) / (ts[w:] - ts[:-w])).max()
ok(np.max(np.abs(h.q - np.asarray(td.home_pose.load()[0]))) < 1e-6, f"go-home reaches the new home pose (took {dt:.1f} s incl. 2 s weight fade)")
ok(vmax <= td.PARAMS["home_speed"] * 1.3, f"go-home peak speed ~{vmax:.2f} rad/s (setting {td.PARAMS['home_speed']}; upstream would jump at up to 30)")
ok(abs(h.msg.motor_cmd[rarm.H2_JointIndex.kNotUsedJoint0].q) < 1e-9, "arm_sdk weight faded to 0 after homing")
os._exit(0)
