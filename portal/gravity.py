"""Gravity feed-forward torques for the H2 arms, computed exactly like upstream xr_teleoperate's H2_ArmIK:

    tau = pin.rnea(reduced_model, data, q, v=0, a=0)      (teleop: sol_tauff, sent with every ctrl_dual_arm)

on the same model: xr_teleoperate/assets/h2/H2.urdf with every non-arm joint locked at 0 (torso upright). Teleop sent
these torques with every arm command while the training data was recorded; without them the arms sag 0.04-0.06 rad
below their targets (seen 2026-12-03: homing 0.056 rad short, inference ratcheting 4 cm per chunk).

Usage: from gravity import gravity_torques;  ctrl.ctrl_dual_arm(q14, gravity_torques(q14))
q14 / result in H2_JointArmIndex order: [left 7, right 7] x (shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw).
"""
import os
import threading

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_CANDIDATES = [
    os.path.join(_HERE, "..", "xr_teleoperate", "assets", "h2", "H2.urdf"),          # robot: ~/remote_teleop
    os.path.expanduser("~/remote_teleop/xr_teleoperate/assets/h2/H2.urdf"),
    os.path.expanduser("~/dev/xr_teleoperate/assets/h2/H2.urdf"),                     # host clone (offline tests)
]
ARM_JOINTS = [f"{s}_{a}_joint" for s in ("left", "right") for a in
              ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
_lock = threading.Lock()
_M = {}


def _model():
    if not _M:
        import pinocchio as pin
        urdf = next((p for p in _CANDIDATES if os.path.exists(p)), None)
        if urdf is None:
            raise FileNotFoundError("H2.urdf not found (xr_teleoperate/assets/h2/H2.urdf)")
        full = pin.buildModelFromUrdf(urdf)
        lock = [full.getJointId(n) for n in full.names[1:] if n not in ARM_JOINTS]
        m = pin.buildReducedModel(full, lock, pin.neutral(full))
        _M.update(pin=pin, model=m, data=m.createData(), urdf=urdf,
                  idx=np.array([m.joints[m.getJointId(n)].idx_q for n in ARM_JOINTS]))
    return _M


def gravity_torques(q14) -> np.ndarray:
    """(14,) feed-forward torques holding the arms at q14 against gravity. Never raises: zeros on any problem."""
    try:
        q14 = np.asarray(q14, dtype=float).reshape(-1)
        if q14.shape != (14,) or not np.all(np.isfinite(q14)):
            return np.zeros(14)
        with _lock:
            M = _model()
            q = np.zeros(M["model"].nq); q[M["idx"]] = q14
            z = np.zeros(M["model"].nv)
            tau = M["pin"].rnea(M["model"], M["data"], q, z, z)[M["idx"]]
        return np.where(np.isfinite(tau), tau, 0.0)
    except Exception as e:     # a missing torque must never stop the arms from being commanded
        print(f"[gravity] torque computation failed ({type(e).__name__}: {e}); sending 0", flush=True)
        return np.zeros(14)
