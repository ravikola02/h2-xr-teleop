"""Offline: right A = record toggle (upstream exit suppressed); right B = home (before and during tracking)."""
import os, sys, time, threading, types, numpy as np
sys.path.insert(0, os.path.expanduser("~/remote_teleop/portal"))
import teleop_delta as td
ok = lambda c, m: print(("PASS  " if c else "FAIL  ") + m, flush=True)
base = dict(left_ctrl_squeeze=False, right_ctrl_squeeze=False, left_ctrl_squeezeValue=0.0, right_ctrl_squeezeValue=0.0,
            left_ctrl_triggerValue=10.0, right_ctrl_triggerValue=10.0, motion_data_ready=True)
fake_self = types.SimpleNamespace(use_hand_tracking=False, tvuer=types.SimpleNamespace(left_arm_pose=np.eye(4), right_arm_pose=np.eye(4), head_pose=np.eye(4)))
orig = td._orig_get
def press(a=False, b=False):
    d = types.SimpleNamespace(**base, right_ctrl_aButton=a, right_ctrl_bButton=b); td._orig_get = lambda self: d
    out = td._get_tele_data(fake_self); td._orig_get = orig; return out
td.Shared.record_req = td.Shared.home_req = False; td.Shared._a_prev = td.Shared._b_prev = False
o = press(a=True); r1 = td.Shared.record_req; td.Shared.record_req = False
ok(o.right_ctrl_aButton is False, "right A is hidden from upstream (it would exit the teleop)")
press(a=True); r2 = td.Shared.record_req; press(); press(a=True); r3 = td.Shared.record_req; td.Shared.record_req = False
ok(r1 and not r2 and r3, "right A: one record toggle per press")
press(b=True); ok(td.Shared.home_req, "right B: home request"); td.Shared.home_req = False; press()
g = {"READY": True, "START": True, "STOP": False, "RECORD_RUNNING": False, "args": types.SimpleNamespace(record=True),
     "tv_wrapper": types.SimpleNamespace(use_hand_tracking=False, tvuer=types.SimpleNamespace(head_pose=np.eye(4)))}
td.Shared.record_req = True
threading.Thread(target=td._grip_autostart, args=(g,), daemon=True).start(); time.sleep(0.3); g["STOP"] = True
ok(g.get("RECORD_TOGGLE") is True, "tracking + --record: A sets upstream RECORD_TOGGLE")
# B before tracking: arms home via controller, tracking NOT started
class FakeArm:
    def __init__(s): s.q = np.full(14, 0.4); s.q_target = s.q.copy(); s.tauff_target = np.zeros(14); s.ctrl_lock = threading.Lock()
    def get_current_dual_arm_q(s): return s.q.copy()
fa = FakeArm(); stop = threading.Event()
def follow():
    while not stop.is_set():
        with fa.ctrl_lock: fa.q = fa.q_target.copy()
        time.sleep(0.005)
threading.Thread(target=follow, daemon=True).start()
g2 = {"READY": True, "START": False, "STOP": False, "arm_ctrl": fa, "tv_wrapper": None}
td._CMD["busy"] = None; td.Shared.home_req = True
threading.Thread(target=td._grip_autostart, args=(g2,), daemon=True).start(); time.sleep(30); g2["STOP"] = True; stop.set()
ok(np.max(np.abs(fa.q - np.asarray(td.home_pose.load()[0]))) < 1e-6 and g2["START"] is False, f"B before tracking: arms at new home (err {np.max(np.abs(fa.q - np.asarray(td.home_pose.load()[0]))):.4f}), tracking not started")
# B during tracking: solve_ik returns a smooth ramp to home, then resumes with re-anchor
from teleop.robot_control.robot_arm_ik import H2_ArmIK
ik = H2_ArmIK(); td._imu_started = True
q = np.array([0.0, 0.3, 0.0, 1.2, 0.0, 0.0, 0.0, 0.0, -0.3, 0.0, 1.2, 0.0, 0.0, 0.0])
td.Shared.home_req = True; traj = []; t0 = time.time()
while time.time() - t0 < 25:
    sol, tau = ik.solve_ik(np.eye(4), np.eye(4), q, np.zeros(14)); traj.append((time.time(), sol.copy())); q = sol
    if not td._HOME["active"] and time.time() - t0 > 0.5: break
    time.sleep(0.02)
tr = np.array([b for _, b in traj]); ts = np.array([a for a, _ in traj]); v = (np.abs(np.diff(tr, axis=0)).max(axis=1) / np.diff(ts)).max()
ok(np.max(np.abs(q - np.asarray(td.home_pose.load()[0]))) < 1e-6 and not td._HOME["active"], f"B while tracking: path to new home (err {np.max(np.abs(q - np.asarray(td.home_pose.load()[0]))):.4f}), peak {v:.2f} rad/s, then tracking resumes")
ok(all(a.filt is None for a in td.ARMS.values()), "after homing: arms re-anchor at home on the next update (no jump)")
os._exit(0)
