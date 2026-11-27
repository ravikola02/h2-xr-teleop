"""Offline tests: grip clutch (real H2 IK), proportional trigger remap, grip-starts-following. No DDS, nothing sent."""
import os, sys, json, math, time, threading, types, numpy as np
sys.path.insert(0, os.path.expanduser("~/remote_teleop/portal"))
import teleop_delta as td
import atexit as _ae; _SAVED_PARAMS = open(td.PARAMS_FILE).read()
_orig_exit = os._exit
def _restore_exit(c=0):
    open(td.PARAMS_FILE, "w").write(_SAVED_PARAMS); _orig_exit(c)
os._exit = _restore_exit
td._imu_started = True
from teleop.robot_control.robot_arm_ik import H2_ArmIK
ok = lambda c, m: print(("PASS  " if c else "FAIL  ") + m, flush=True)
json.dump(dict(td.DEFAULTS), open(td.PARAMS_FILE, "w")); os.utime(td.PARAMS_FILE, None); td.PARAMS._t = 0
def pose(x, y, z): T = np.eye(4); T[:3, 3] = [x, y, z]; return T
def feed(L, R, grip):
    with td.Shared.lock:
        td.Shared.world = {"left": L, "right": R}; td.Shared.head = pose(0, 0, 1.5); td.Shared.valid = {"left": True, "right": True}; td.Shared.head_valid = True
    td.Shared.controller = True; td.Shared.clutch = {"left": grip[0], "right": grip[1]}
ik = H2_ArmIK(); q0 = np.array([0.0, 0.3, 0.0, 1.2, 0.0, 0.0, 0.0, 0.0, -0.3, 0.0, 1.2, 0.0, 0.0, 0.0]); fk0 = td._fk(ik, q0)
step = lambda n=1: [ik.solve_ik(np.eye(4), np.eye(4), q0, np.zeros(14)) for _ in range(n)]
tgt = lambda s: td.ARMS[s].filt[:3, 3].copy()
for a in td.ARMS.values(): a.reset()
td._frame["yaw0"] = None

feed(pose(0.3, 0.2, 1.0), pose(0.3, -0.2, 1.0), (False, False)); step()
feed(pose(0.5, 0.2, 1.2), pose(0.3, -0.2, 1.0), (False, False)); step(20)
ok(np.allclose(tgt("left"), fk0["left"][:3, 3], atol=1e-6), "grip released: moving the controller does NOT move the arm")
ok(td.ARMS["left"].state.startswith("released"), f"state shown: '{td.ARMS['left'].state}'")
feed(pose(0.5, 0.2, 1.2), pose(0.3, -0.2, 1.0), (True, False)); step()
ok(np.allclose(tgt("left"), fk0["left"][:3, 3], atol=1e-6), "grip pressed: no jump at the moment of grabbing")
feed(pose(0.6, 0.2, 1.2), pose(0.3, -0.2, 1.0), (True, False)); step(40)
d = tgt("left") - fk0["left"][:3, 3]; ok(abs(d[0] - 0.1) < 2e-3, f"grip held, controller +10 cm forward -> arm +{d[0]*100:.1f} cm")
ok(np.allclose(tgt("right"), fk0["right"][:3, 3], atol=1e-6), "right arm (grip not held) stays put")
held = tgt("left").copy()
feed(pose(0.2, 0.2, 0.9), pose(0.3, -0.2, 1.0), (False, False)); step(20)
ok(np.allclose(tgt("left"), held, atol=1e-6), "grip released mid-move: arm freezes where it is")
feed(pose(0.2, 0.2, 0.9), pose(0.3, -0.2, 1.0), (True, False)); step(); feed(pose(0.2, 0.2, 1.0), pose(0.3, -0.2, 1.0), (True, False)); step(40)
d = tgt("left") - held; ok(abs(d[2] - 0.1) < 2e-3 and abs(d[0]) < 2e-3, f"re-grab from another spot, +10 cm up -> arm +{d[2]*100:.1f} cm up from where it froze (ratchet)")

# trigger remap via the patched get_tele_data
fake_data = types.SimpleNamespace(left_ctrl_squeeze=True, right_ctrl_squeeze=False, left_ctrl_squeezeValue=1.0, right_ctrl_squeezeValue=0.0,
                                  left_ctrl_triggerValue=10.0, right_ctrl_triggerValue=0.0, motion_data_ready=True)
orig = td._orig_get; td._orig_get = lambda self: fake_data
fake_self = types.SimpleNamespace(use_hand_tracking=False, tvuer=types.SimpleNamespace(left_arm_pose=np.eye(4), right_arm_pose=np.eye(4), head_pose=np.eye(4)))
out = td._get_tele_data(fake_self); td._orig_get = orig
ok(abs(out.left_ctrl_triggerValue - 7.0) < 1e-9 and abs(out.right_ctrl_triggerValue - 5.0) < 1e-9,
   f"trigger released -> {out.left_ctrl_triggerValue} (gripper fully open), fully pulled -> {out.right_ctrl_triggerValue} (closed)")
mid = types.SimpleNamespace(**{**fake_data.__dict__, "left_ctrl_triggerValue": 5.0}); td._orig_get = lambda self: mid
out = td._get_tele_data(fake_self); td._orig_get = orig
ok(abs(out.left_ctrl_triggerValue - 6.0) < 1e-9, f"half pull -> {out.left_ctrl_triggerValue} (gripper half closed, proportional)")
ok(td.Shared.clutch == {"left": True, "right": False}, f"grip state read from controllers: {td.Shared.clutch}")

# grip starts following
td.Shared.clutch = {"left": False, "right": False}
g = {"READY": True, "START": False, "STOP": False}
class _TVU:
    @property
    def head_pose(self):
        M = np.eye(4); M[:3, 3] = [0, 0, 1.5 + 1e-4 * np.random.rand()]; return M   # live, jittering head = VR session active
class TV:
    use_hand_tracking = False
    pressed = False
    tvuer = _TVU()
    def get_tele_data(self): td.Shared.clutch = {"left": False, "right": self.pressed}
tv = TV(); g["tv_wrapper"] = tv
th = threading.Thread(target=td._grip_autostart, args=(g,), daemon=True); th.start(); time.sleep(0.5)
ok(g["START"] is False, "ready, no grip: following not started")
gx = {"READY": True, "START": False, "STOP": False}
class TVnoVR(TV): tvuer = types.SimpleNamespace(head_pose=np.zeros((4, 4)))
tvn = TVnoVR(); tvn.pressed = True; gx["tv_wrapper"] = tvn
threading.Thread(target=td._grip_autostart, args=(gx,), daemon=True).start(); time.sleep(0.5); gx["STOP"] = True
ok(gx["START"] is False, "grip pressed but NOT in VR yet (no head tracking): following does not start")
tv.pressed = True; time.sleep(0.3)
ok(g["START"] is False, "grip squeeze in VR does NOT start tracking (default now: Home & Start button / right B)")
g2 = {"READY": True, "START": False, "STOP": False, "tv_wrapper": types.SimpleNamespace(use_hand_tracking=True, get_tele_data=lambda: None)}
td.Shared.clutch = {"left": True, "right": True}
threading.Thread(target=td._grip_autostart, args=(g2,), daemon=True).start(); time.sleep(0.4); g2["STOP"] = True
ok(g2["START"] is False, "hand-tracking mode: never auto-starts (portal/keyboard start)")
os._exit(0)
