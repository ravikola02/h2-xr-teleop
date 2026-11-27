"""Twist is delta-based: arbitrary controller orientation at the grab -> no jump; only the change since the grab is applied."""
import os, sys, json, math, numpy as np
sys.path.insert(0, os.path.expanduser("~/remote_teleop/portal"))
import teleop_delta as td
td._imu_started = True
from teleop.robot_control.robot_arm_ik import H2_ArmIK
ok = lambda c, m: print(("PASS  " if c else "FAIL  ") + m, flush=True)
saved = json.load(open(td.PARAMS_FILE)); p = dict(saved); p.update(scale=1.0, ema_alpha=1.0, rotation=True)
json.dump(p, open(td.PARAMS_FILE, "w")); os.utime(td.PARAMS_FILE, None); td.PARAMS._t = 0; td.PARAMS.poll(force=True)
def Rx(a): a = math.radians(a); return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
def Ry(a): a = math.radians(a); return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
def Rz(a): a = math.radians(a); return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
def T(R, p): M = np.eye(4); M[:3, :3] = R; M[:3, 3] = p; return M
def ang(A, B): return math.degrees(math.acos(max(-1, min(1, (np.trace(A.T @ B) - 1) / 2))))
def feed(L, grip=True):
    with td.Shared.lock:
        td.Shared.world = {"left": L, "right": T(np.eye(3), [0.3, -0.2, 1.0])}; td.Shared.head = T(np.eye(3), [0, 0, 1.5])
        td.Shared.valid = {"left": True, "right": True}; td.Shared.head_valid = True
    td.Shared.controller = True; td.Shared.clutch = {"left": grip, "right": False}
ik = H2_ArmIK(); q0 = np.array([0.0, 0.3, 0.0, 1.2, 0.0, 0.0, 0.0, 0.0, -0.3, 0.0, 1.2, 0.0, 0.0, 0.0]); fk = td._fk(ik, q0)
step = lambda n=1: [ik.solve_ik(np.eye(4), np.eye(4), q0, np.zeros(14)) for _ in range(n)]
for a in td.ARMS.values(): a.reset()
Rgrab = Rz(25) @ Ry(70) @ Rx(40)                                   # awkward controller orientation at the grab
feed(T(Rgrab, [0.3, 0.2, 1.0])); step()
ok(ang(td.ARMS["left"].filt[:3, :3], fk["left"][:3, :3]) < 1e-4, f"grab with controller tilted 70 deg / rolled 40 deg: hand orientation unchanged (no jump)")
twist = Rz(30)                                                      # then twist 30 deg about vertical (world frame)
feed(T(twist @ Rgrab, [0.3, 0.2, 1.0])); step(3)
Rh = td.ARMS["left"].filt[:3, :3]
ok(abs(ang(Rh, fk["left"][:3, :3]) - 30) < 0.5, f"twist 30 deg after the grab -> hand rotates {ang(Rh, fk['left'][:3, :3]):.1f} deg")
ok(ang(Rh, twist @ fk["left"][:3, :3]) < 0.5, "same rotation axis (gravity-aligned vertical) applied to the hand's grab-time orientation")
feed(T(twist @ Rgrab, [0.3, 0.2, 1.0]), grip=False); step(3); frozen = td.ARMS["left"].filt[:3, :3].copy()
feed(T(Rx(-50) @ twist @ Rgrab, [0.3, 0.2, 1.0]), grip=False); step(3)
ok(ang(td.ARMS["left"].filt[:3, :3], frozen) < 1e-4, "grip released, controller twisted 50 deg: hand orientation frozen")
feed(T(Rx(-50) @ twist @ Rgrab, [0.3, 0.2, 1.0]), grip=True); step()
feed(T(Rz(-30) @ Rx(-50) @ twist @ Rgrab, [0.3, 0.2, 1.0]), grip=True); step(3)
ok(ang(td.ARMS["left"].filt[:3, :3], fk["left"][:3, :3]) < 0.5, "re-grab, twist back -30 deg -> hand returns to its original orientation (ratchet works for twist)")
json.dump(saved, open(td.PARAMS_FILE, "w")); os._exit(0)
