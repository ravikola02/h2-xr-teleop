"""Offline test of teleop_delta's control law with the real H2 IK (no DDS, nothing sent to the robot)."""
import os, sys, json, math, numpy as np
sys.path.insert(0, os.path.expanduser("~/remote_teleop/portal"))
import teleop_delta as td
import atexit as _ae; _SAVED_PARAMS = open(td.PARAMS_FILE).read()
_orig_exit = os._exit
def _restore_exit(c=0):
    open(td.PARAMS_FILE, "w").write(_SAVED_PARAMS); _orig_exit(c)
os._exit = _restore_exit
td._imu_started = True                       # no DDS in this test
from teleop.robot_control.robot_arm_ik import H2_ArmIK
import pinocchio as pin

def setp(**kw):
    p = dict(td.DEFAULTS); p.update(kw); json.dump(p, open(td.PARAMS_FILE, "w")); os.utime(td.PARAMS_FILE, None); td.PARAMS._t = 0
def pose(x, y, z, yaw_deg=0.0):
    T = np.eye(4); T[:3, 3] = [x, y, z]; a = math.radians(yaw_deg)
    T[:3, :3] = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]); return T
def feed(L, Rr, head=None, valid=(True, True)):
    with td.Shared.lock:
        td.Shared.world = {"left": L, "right": Rr}; td.Shared.head = pose(0, 0, 1.5) if head is None else head
        td.Shared.valid = {"left": valid[0], "right": valid[1]}; td.Shared.head_valid = True
def step(ik, q, n=1):
    for _ in range(n): sol, _ = ik.solve_ik(np.eye(4), np.eye(4), q, np.zeros(14)); q = sol
    return q
def tgt(side): return td.ARMS[side].filt[:3, 3].copy()
def reset():
    for a in td.ARMS.values(): a.reset()
    td._frame["yaw0"] = None
ok = lambda c, m: print(("PASS  " if c else "FAIL  ") + m, flush=True)

ik = H2_ArmIK(); q0 = np.array([0.0, 0.3, 0.0, 1.2, 0.0, 0.0, 0.0] * 1 + [0.0, -0.3, 0.0, 1.2, 0.0, 0.0, 0.0])
fk0 = td._fk(ik, q0)
setp(); reset()
L0, R0 = pose(0.3, 0.2, 1.0), pose(0.3, -0.2, 1.0)

feed(L0, R0); q = step(ik, q0, 1)
ok(np.allclose(tgt("left"), fk0["left"][:3, 3], atol=1e-6) and np.allclose(tgt("right"), fk0["right"][:3, 3], atol=1e-6),
   "anchor: first target = robot's current hand pose (no jump)")

feed(pose(0.4, 0.2, 1.0), R0); step(ik, q0, 1)
d1 = tgt("left") - fk0["left"][:3, 3]
ok(abs(d1[0] - 0.8 * 0.1) < 1e-3, f"EMA alpha 0.8: one step moves 80% of a 10 cm hand move (moved {d1[0]*100:.1f} cm)")
step(ik, q0, 30); d = tgt("left") - fk0["left"][:3, 3]
ok(abs(d[0] - 0.1) < 1e-3 and abs(d[1]) < 1e-3 and abs(d[2]) < 1e-3, f"delta: hand +10 cm forward -> robot hand +{d[0]*100:.1f} cm forward, side {d[1]*100:.1f}, up {d[2]*100:.1f}")
ok(np.allclose(tgt("right"), fk0["right"][:3, 3], atol=1e-6), "other hand unchanged")

reset(); setp(scale=0.5); feed(L0, R0); step(ik, q0, 1); feed(pose(0.3, 0.2, 1.2), R0); step(ik, q0, 40)
d = tgt("left") - fk0["left"][:3, 3]; ok(abs(d[2] - 0.1) < 2e-3, f"scale 0.5: hand +20 cm up -> robot +{d[2]*100:.1f} cm up")

reset(); setp(); head90 = np.eye(4); head90[:3, :3] = pose(0, 0, 0, 90)[:3, :3]; head90[:3, 3] = [0, 0, 1.5]
feed(L0, R0, head=head90); step(ik, q0, 1); feed(pose(0.3, 0.3, 1.0), R0, head=head90); step(ik, q0, 40)
d = tgt("left") - fk0["left"][:3, 3]
ok(abs(d[0] - 0.1) < 2e-3 and abs(d[1]) < 2e-3, f"heading: operator faces world +y, hand moves +y 10 cm -> robot forward {d[0]*100:.1f} cm, side {d[1]*100:.1f} cm")
headtilt = head90.copy(); headtilt[:3, :3] = head90[:3, :3] @ pose(0, 0, 0, 0)[:3, :3]; headtilt[:3, 3] = [0.2, 0.1, 1.3]
before = tgt("left").copy(); feed(pose(0.3, 0.3, 1.0), R0, head=headtilt); step(ik, q0, 20)
ok(np.allclose(tgt("left"), before, atol=1e-6), "head moving/leaning with hands still -> robot hands don't move")

reset(); setp(); feed(L0, R0); step(ik, q0, 1); feed(pose(0.35, 0.2, 1.0), R0); step(ik, q0, 30); held = tgt("left").copy()
feed(pose(0.9, 0.9, 0.2), R0, valid=(False, True)); step(ik, q0, 20)
ok(np.allclose(tgt("left"), held, atol=1e-6), "tracking lost -> left arm holds")
feed(pose(0.0, 0.0, 0.5), R0); step(ik, q0, 1); feed(pose(0.05, 0.0, 0.5), R0); step(ik, q0, 40)
d = tgt("left") - held; ok(abs(d[0] - 0.05) < 2e-3 and abs(d[2]) < 2e-3, f"tracking back elsewhere -> re-anchors, then +5 cm -> +{d[0]*100:.1f} cm (no jump)")

reset(); setp(); feed(L0, R0); step(ik, q0, 1); base = tgt("left").copy()
feed(pose(0.3 + 0.5, 0.2, 1.0), R0); step(ik, q0, 1)
ok(np.allclose(tgt("left"), base, atol=1e-6), "single 50 cm glitch -> ignored")

reset(); setp(); feed(L0, R0); step(ik, q0, 1); a0 = td.ARMS["left"].E0[:3, 3]
for k in range(1, 60): feed(pose(0.3 + 0.02 * k, 0.2, 1.0), R0); step(ik, q0, 1)
step(ik, q0, 30); x = tgt("left")[0]; xmax = max(td.DEFAULTS["workspace"]["x"][1], a0[0])
ok(x <= xmax + 1e-6, f"workspace: hand pushed 1.2 m forward -> robot x stops at {x:.3f} m (limit {xmax:.2f})")

reset(); setp(); fk_low = td._fk(ik, np.zeros(14)); feed(L0, R0); step(ik, np.zeros(14), 1)
ok(np.allclose(tgt("left"), fk_low["left"][:3, 3], atol=1e-6), f"anchor outside box is respected (no yank): start z={fk_low['left'][2,3]:.3f}")

setp(); print("params restored to defaults")
os._exit(0)
