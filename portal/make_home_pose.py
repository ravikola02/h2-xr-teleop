#!/usr/bin/env python3
"""Compute the H2 teleop home pose by IK and save it to ~/remote_teleop/portal/run/home_pose.json.
Default (user spec 2026-11-28): relative to the all-zero arm pose (elbows 90 deg, forearms forward), each hand
+10 cm up, +10 cm outward (20 cm wider apart), wrist rolled 90 deg about the approach axis (left +90, right -90).
    ~/remote_teleop/env/bin/python make_home_pose.py [--up 0.10] [--out 0.10] [--roll 90] [--open-roll 0.9]
"""
import argparse, json, math, os, sys, numpy as np, pinocchio as pin
T = os.path.expanduser("~/remote_teleop/xr_teleoperate"); sys.path.insert(0, T); os.chdir(os.path.join(T, "teleop"))
from teleop.robot_control.robot_arm_ik import H2_ArmIK
ap = argparse.ArgumentParser(); ap.add_argument("--up", type=float, default=0.10); ap.add_argument("--out", type=float, default=0.10)
ap.add_argument("--roll", type=float, default=90.0); ap.add_argument("--open-roll", type=float, default=0.9); a = ap.parse_args()
ik = H2_ArmIK(); m = ik.reduced_robot.model; d = m.createData(); lo, hi = m.lowerPositionLimit, m.upperPositionLimit
fid = {"L": m.getFrameId("L_ee"), "R": m.getFrameId("R_ee")}
def fk(q):
    pin.framesForwardKinematics(m, d, q); return {s: pin.SE3(d.oMf[f]) for s, f in fid.items()}
def Rx(t): c, s = math.cos(t), math.sin(t); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
f0 = fk(np.zeros(14)); r = math.radians(a.roll)
tg = {"L": pin.SE3(f0["L"].rotation @ Rx(+r), f0["L"].translation + [0, +a.out, a.up]),
      "R": pin.SE3(f0["R"].rotation @ Rx(-r), f0["R"].translation + [0, -a.out, a.up])}
q = np.zeros(14); q[4], q[11] = 0.95 * r, -0.95 * r
for _ in range(500):
    pin.framesForwardKinematics(m, d, q); pin.computeJointJacobians(m, d, q)
    e = np.concatenate([pin.log6(d.oMf[fid[s]].inverse() * tg[s]).vector for s in "LR"])
    if np.linalg.norm(e) < 1e-7: break
    J = np.vstack([pin.getFrameJacobian(m, d, fid[s], pin.LOCAL) for s in "LR"])
    q = np.clip(pin.integrate(m, q, 0.5 * J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(12), e)), lo, hi)
err = float(np.linalg.norm(e)); f = fk(q)
if err > 1e-4: sys.exit(f"home pose not reachable within joint limits (residual {err:.3f}); nothing saved")
out = {"q_home": [round(float(v), 5) for v in q], "open_roll": a.open_roll, "spec": {"up_m": a.up, "out_m": a.out, "wrist_roll_deg": a.roll},
       "hand_pos": {s: [round(float(v), 4) for v in f[s].translation] for s in "LR"},
       "joint_order": [m.names[i] for i in range(1, m.njoints)], "residual": err}
path = os.path.expanduser("~/remote_teleop/portal/run/home_pose.json"); os.makedirs(os.path.dirname(path), exist_ok=True)
json.dump(out, open(path, "w"), indent=2); print(json.dumps({k: out[k] for k in ("q_home", "hand_pos", "spec", "residual")}))
