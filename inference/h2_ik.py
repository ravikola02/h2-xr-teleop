"""Dual-arm IK for the H2 + Dex1 on the DATASET's URDF (assets/h2_dex1_v2.urdf), solved for the grasp point.

Why not upstream xr_teleoperate's H2_ArmIK: it uses assets/h2/H2.urdf, whose wrist-pitch pivot sits 4.1 cm further back
along the forearm than in h2_dex1_v2.urdf (same total length, so they only agree at wrist pitch 0), and it solves for
wrist_yaw + 0.05 m. The policy's observations are FK of h2_dex1_v2, so its targets must be solved on the same model or
every query/execute round trip picks up a few cm of bias.

Formulation copied from H2_ArmIK (casadi Opti + IPOPT): 50 |dp|^2 + 0.8 |log R|^2 + 0.01 |q|^2 + 0.1 |q - q_seed|^2
within the URDF joint limits. Differences: frame = grasp point (dex1_base + 0.132 m x) with dex1 axes; targets given in
the TORSO frame (waist joints cancel, as in the dataset FK); no hidden moving-average filter (the G1 review found the
upstream filter mixes stale solutions after pause/home); a NaN never leaves solve().
Arm joint order everywhere: [left 7, right 7] x (shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw)
= H2_JointArmIndex order.
"""
from __future__ import annotations

import os

# IPOPT/MUMPS with multi-threaded BLAS on a 7-variable-per-arm problem: 190 ms per solve from thread contention,
# 2.7 ms single-threaded (measured on the host). Must be set before numpy/casadi load BLAS; the entry scripts set it too.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import casadi
import numpy as np
import pinocchio as pin
from pinocchio import casadi as cpin

HERE = os.path.dirname(os.path.abspath(__file__))
URDF = os.path.join(HERE, "assets", "h2_dex1_v2.urdf")
ARM = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
ARM_JOINTS = [f"{s}_{a}_joint" for s in ("left", "right") for a in ARM]
GRASP_IN_DEX1 = np.array([0.132, 0.0, 0.0])


class H2Dex1ArmIK:
    def __init__(self, urdf: str = URDF, max_iter: int = 50):
        full = pin.buildModelFromUrdf(urdf)
        lock = [full.getJointId(n) for n in full.names[1:] if n not in ARM_JOINTS]
        self.model = pin.buildReducedModel(full, lock, pin.neutral(full))
        self.data = self.model.createData()
        assert self.model.nq == 14, self.model.nq
        # reduced-model q index of each arm joint, in H2_JointArmIndex order
        self.idx = np.array([self.model.joints[self.model.getJointId(n)].idx_q for n in ARM_JOINTS])
        self.lo = self.model.lowerPositionLimit[self.idx].copy()
        self.hi = self.model.upperPositionLimit[self.idx].copy()

        # grasp frames: wrist_yaw joint -> dex1_base (fixed, from the URDF) -> + 0.132 m along the fingers
        self.fid = {}
        for side in ("left", "right"):
            base = self.model.frames[self.model.getFrameId(f"{side}_dex1_base_link")]
            place = base.placement * pin.SE3(np.eye(3), GRASP_IN_DEX1)
            self.fid[side] = self.model.addFrame(pin.Frame(f"{side}_grasp", base.parentJoint, place, pin.FrameType.OP_FRAME))
        self.data = self.model.createData()
        torso = self.model.getFrameId("torso_link")
        pin.framesForwardKinematics(self.model, self.data, pin.neutral(self.model))
        self.T_root_torso = self.data.oMf[torso].homogeneous.copy()     # waist locked at 0
        self.T_torso_root = np.linalg.inv(self.T_root_torso)

        cmodel = cpin.Model(self.model)
        cdata = cmodel.createData()
        cq = casadi.SX.sym("q", 14, 1)
        cTl, cTr = casadi.SX.sym("tl", 4, 4), casadi.SX.sym("tr", 4, 4)
        cpin.framesForwardKinematics(cmodel, cdata, cq)
        Ml, Mr = cdata.oMf[self.fid["left"]], cdata.oMf[self.fid["right"]]
        terr = casadi.Function("terr", [cq, cTl, cTr], [casadi.vertcat(Ml.translation - cTl[:3, 3], Mr.translation - cTr[:3, 3])])
        rerr = casadi.Function("rerr", [cq, cTl, cTr], [casadi.vertcat(cpin.log3(Ml.rotation @ cTl[:3, :3].T),
                                                                      cpin.log3(Mr.rotation @ cTr[:3, :3].T))])
        self.opti = casadi.Opti()
        self.vq = self.opti.variable(14)
        self.pseed = self.opti.parameter(14)
        self.ptl, self.ptr = self.opti.parameter(4, 4), self.opti.parameter(4, 4)
        self.opti.subject_to(self.opti.bounded(self.model.lowerPositionLimit, self.vq, self.model.upperPositionLimit))
        self.opti.minimize(50 * casadi.sumsqr(terr(self.vq, self.ptl, self.ptr)) + 0.8 * casadi.sumsqr(rerr(self.vq, self.ptl, self.ptr))
                           + 0.01 * casadi.sumsqr(self.vq) + 0.1 * casadi.sumsqr(self.vq - self.pseed))
        self.opti.solver("ipopt", {"expand": True, "detect_simple_bounds": True, "calc_lam_p": False, "print_time": False,
                                   "ipopt.sb": "yes", "ipopt.print_level": 0, "ipopt.max_iter": max_iter, "ipopt.tol": 1e-4,
                                   "ipopt.acceptable_tol": 5e-4, "ipopt.acceptable_iter": 5, "ipopt.warm_start_init_point": "yes"})
        # compiled once: Opti.solve() rebuilds the solver every call (~150 ms); the function form costs ~1-3 ms
        self._f = self.opti.to_function("h2_ik", [self.vq, self.pseed, self.ptl, self.ptr], [self.vq])

    # ------------------------------------------------------------------------------------------------ helpers
    def _to_model(self, q14):
        q = np.zeros(14)
        q[self.idx] = q14
        return q

    def _from_model(self, q):
        return np.asarray(q, float).reshape(-1)[self.idx]

    def fk_torso(self, q14) -> tuple[np.ndarray, np.ndarray]:
        """Grasp frames (4x4, dex1 axes) of both arms in the torso frame."""
        pin.framesForwardKinematics(self.model, self.data, self._to_model(q14))
        return tuple(self.T_torso_root @ self.data.oMf[self.fid[s]].homogeneous for s in ("left", "right"))

    def clip(self, q14):
        return np.clip(q14, self.lo, self.hi)

    def errors(self, q14, Tl, Tr) -> tuple[float, float]:
        """Worst position (m) and rotation (rad) error of q14 against torso-frame targets."""
        el, er = self.fk_torso(q14)
        dp = max(np.linalg.norm(el[:3, 3] - Tl[:3, 3]), np.linalg.norm(er[:3, 3] - Tr[:3, 3]))
        dr = max(np.linalg.norm(pin.log3(el[:3, :3] @ Tl[:3, :3].T)), np.linalg.norm(pin.log3(er[:3, :3] @ Tr[:3, :3].T)))
        return float(dp), float(dr)

    # ------------------------------------------------------------------------------------------------- solve
    def solve(self, T_left_torso, T_right_torso, seed_q14) -> tuple[np.ndarray, dict]:
        """-> (q14, info). info: ok (converged and finite), pos_err (m), rot_err (rad). On a non-finite result the
        seed is returned with ok False, so a NaN can never reach a motor command."""
        seed = self._to_model(self.clip(np.asarray(seed_q14, float)))
        Tl = self.T_root_torso @ np.asarray(T_left_torso, float)
        Tr = self.T_root_torso @ np.asarray(T_right_torso, float)
        try:
            q = np.asarray(self._f(seed, seed, Tl, Tr)).reshape(-1)
            converged = bool(self._f.stats().get("success", True))
        except Exception:
            q, converged = seed, False
        q14 = self._from_model(q)
        if not np.all(np.isfinite(q14)):
            return self._from_model(seed), {"ok": False, "pos_err": float("inf"), "rot_err": float("inf"), "nan": True}
        q14 = self.clip(q14)
        pe, re = self.errors(q14, T_left_torso, T_right_torso)
        return q14, {"ok": converged, "pos_err": pe, "rot_err": re}
