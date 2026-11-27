"""Offline tests for the 'hitting the limit' run: holding arms never move; nothing moves before VR tracking; heading at grab."""
import os, sys, json, math, numpy as np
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
def setp(**kw):
    p = json.loads(json.dumps(td.DEFAULTS)); p.update(kw); json.dump(p, open(td.PARAMS_FILE, "w")); os.utime(td.PARAMS_FILE, None); td.PARAMS._t = 0; td.PARAMS.poll(force=True)
def pose(x, y, z, yaw=0.0):
    T = np.eye(4); T[:3, 3] = [x, y, z]; a = math.radians(yaw); T[:3, :3] = [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]; return T
def feed(L, R, head_valid=True, valid=True, grip=(True, True), head=None):
    with td.Shared.lock:
        td.Shared.world = {"left": L, "right": R}; td.Shared.head = pose(0, 0, 1.5) if head is None else head
        td.Shared.valid = {"left": valid, "right": valid}; td.Shared.head_valid = head_valid
    td.Shared.controller = True; td.Shared.clutch = {"left": grip[0], "right": grip[1]}
def reset():
    for a in td.ARMS.values(): a.reset()
ik = H2_ArmIK()
hang = np.array([0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.25, 0.0, 0.0, 0.0, 0.0, 0.0])   # elbows straight: hands hanging low/behind
fk = td._fk(ik, hang); hx = fk["left"][:3, 3]
step = lambda q, n=1: [ik.solve_ik(np.eye(4), np.eye(4), q, np.zeros(14)) for _ in range(n)]
tgt = lambda s: td.ARMS[s].filt[:3, 3].copy()

setp(workspace={"x": [0.45, 0.75], "z": [-0.45, 0.85], "y_left": [-0.2, 0.8], "y_right": [-0.8, 0.2]}); reset()
print(f"      hanging hand at x={hx[0]:.3f} z={hx[2]:.3f} (box x starts at 0.45 for this test -> hand is OUTSIDE)")
feed(pose(0.3, 0.2, 1.0), pose(0.3, -0.2, 1.0), valid=False); step(hang, 30)
ok(np.allclose(tgt("left"), hx, atol=1e-9), "tracking lost + hand outside the box: arm stays exactly put (was yanked to the box edge before)")
feed(pose(0.3, 0.2, 1.0), pose(0.3, -0.2, 1.0), grip=(False, False)); step(hang, 30)
ok(np.allclose(tgt("left"), hx, atol=1e-9), "grip released + hand outside the box: arm stays put")
feed(pose(0.3, 0.2, 1.0), pose(0.3, -0.2, 1.0), grip=(True, False)); step(hang, 1)
ok(np.allclose(tgt("left"), hx, atol=1e-9), "grab while outside the box: no jump")
feed(pose(0.3, 0.2, 1.05), pose(0.3, -0.2, 1.0), grip=(True, False)); step(hang, 40)
d = tgt("left") - hx; ok(abs(d[2] - 0.05) < 2e-3 and abs(d[0]) < 2e-3, f"outside the box, move +5 cm up -> +{d[2]*100:.1f} cm, x unchanged (box edge not forced)")

setp(); reset()
feed(pose(0.3, 0.2, 1.0), pose(0.3, -0.2, 1.0), head_valid=False); step(hang, 5)
feed(pose(0.5, 0.2, 1.3), pose(0.3, -0.2, 1.0), head_valid=False); step(hang, 30)
ok(np.allclose(tgt("left"), hx, atol=1e-9), "before entering VR (no real head tracking): grip + controller motion moves nothing")

reset(); h90 = pose(0, 0, 1.5, 90)
feed(pose(0.3, 0.2, 1.0), pose(0.3, -0.2, 1.0), head=pose(0, 0, 1.5, 0), grip=(False, False)); step(hang, 3)
feed(pose(0.3, 0.2, 1.0), pose(0.3, -0.2, 1.0), head=h90, grip=(True, False)); step(hang, 1)        # grab while facing world +y
feed(pose(0.3, 0.3, 1.0), pose(0.3, -0.2, 1.0), head=h90, grip=(True, False)); step(hang, 40)      # push along world +y
d = tgt("left") - hx; ok(abs(d[0] - 0.1) < 2e-3 and abs(d[1]) < 2e-3, f"heading taken at the GRAB: facing +y, push +y 10 cm -> robot forward {d[0]*100:.1f} cm, side {d[1]*100:.1f} cm")

setp(rotation=False); reset()
feed(pose(0.3, 0.2, 1.0), pose(0.3, -0.2, 1.0)); step(hang, 1)
feed(pose(0.3, 0.2, 1.0, 45), pose(0.3, -0.2, 1.0)); step(hang, 30)
ok(np.allclose(td.ARMS["left"].filt[:3, :3], fk["left"][:3, :3], atol=1e-6), "rotation=False: twisting the controller leaves the hand orientation unchanged")
setp(); reset()
feed(pose(0.3, 0.2, 1.0), pose(0.3, -0.2, 1.0)); step(hang, 1)
feed(pose(0.3, 0.2, 1.0, 45), pose(0.3, -0.2, 1.0)); step(hang, 40)
ang = math.degrees(math.acos(max(-1, min(1, (np.trace(fk["left"][:3, :3].T @ td.ARMS["left"].filt[:3, :3]) - 1) / 2))))
ok(abs(ang - 45) < 1.0, f"rotation=True: controller yaw 45 deg -> hand rotates {ang:.1f} deg")
setp(); os._exit(0)
