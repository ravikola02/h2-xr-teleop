#!/usr/bin/env python3
"""Delta-control wrapper for upstream xr_teleoperate (H2). Upstream code is NOT modified: this file patches a few
functions in memory, then runs teleop/teleop_hand_and_arm.py unchanged (same CLI: --arm=H2 --ee=dex1 --ipc --record ...).

Control law (per arm), anchored when following starts:
    W(t)  : operator wrist pose in the headset WORLD frame (gravity aligned, independent of head motion)
    yaw0  : operator heading (head yaw) at anchor;   tilt : robot pelvis roll/pitch from the IMU (rt/lowstate)
    dp    = tilt^T * yaw0^T * (p_W(t) - p_W0)                      # gravity aligned, in the robot frame
    dR    = (tilt^T yaw0^T) (R_W(t) R_W0^T) (yaw0 tilt)
    target= ( p_E0 + scale * dp ,  dR * R_E0 )   -> workspace box -> EMA(alpha) -> upstream IK
E0 = robot hand pose at anchor (forward kinematics of the measured arm joints), so following starts with no jump.

Safety added (all live-tunable via portal/run/teleop_params.json):
  * launch holds the CURRENT arm pose (upstream jumps to zeros)        * exit homes on a slow cosine ramp, then fades arm_sdk
  * joint speed limit on the commanded trajectory (no gravity sag)    * workspace box per hand
  * tracking loss / stale headset data -> hold that arm, re-anchor when tracking is back
  * single-frame jumps > jump_reject_m -> ignored (3 in a row -> re-anchor)
"""
import json, math, os, runpy, sys, threading, time, types
import numpy as np

R = os.path.expanduser("~/remote_teleop")
TELEOP = os.path.join(R, "xr_teleoperate")
RUN = os.path.join(R, "portal", "run")
PARAMS_FILE = os.path.join(RUN, "teleop_params.json")
STATUS_FILE = os.path.join(RUN, "teleop_status.json")
os.makedirs(RUN, exist_ok=True)

# upstream configures logging_mp at the top of its script, which must precede any getLogger(); our imports below call
# getLogger, so configure it here exactly like upstream and make upstream's own call a no-op
import logging_mp
logging_mp.basicConfig(level=logging_mp.INFO)
logging_mp.basicConfig = lambda *a, **k: None

sys.path.insert(0, TELEOP)
if os.path.isdir(os.path.join(TELEOP, "teleop")):
    os.chdir(os.path.join(TELEOP, "teleop"))

DEFAULTS = {
    "control": "delta",          # "delta" | "absolute" (upstream behaviour, still with EMA/workspace/speed limit)
    "scale": 1.0,                # VR hand displacement -> robot hand displacement
    "ema_alpha": 0.8,            # new = alpha*target + (1-alpha)*previous ; 1.0 = no smoothing
    "max_joint_vel": 2.0,        # rad/s while following (upstream: 30)
    "home_speed": 0.3,           # rad/s peak while homing (Home & Start, right B, exit)
    "imu_tilt_comp": True,       # correct deltas for pelvis roll/pitch
    "jump_reject_m": 0.15,       # ignore single-frame hand jumps larger than this
    "stale_s": 0.5,              # headset data unchanged this long -> hold
    "allow_locomotion": False,
    "clutch": True,              # controllers: hold the GRIP (middle finger) to move that arm; release = freeze
    "grip_starts_following": False,  # controllers: first grip squeeze starts following (off: use the Home & Start button)
    "trigger_proportional": True,    # controllers: whole index-trigger pull maps linearly to Dex1 open -> closed
    "record_button": True,       # controllers: right A toggles recording (needs --record); upstream's "A = exit" is disabled
    "home_button": True,         # controllers: right B eases both arms to home (pauses tracking, re-anchors at home)
    "ego_side_by_side": True,    # binocular head camera: show BOTH eye images side by side in ego/immersive (instead of stereo fusion)   # controller thumbsticks walk the robot / both-sticks Damp (upstream motion mode). OFF by default
    "workspace": {"x": [-0.20, 0.75], "z": [-0.45, 0.85], "y_left": [-0.20, 0.80], "y_right": [-0.80, 0.20]},
    "rotation": True,            # also apply the controller's ROTATION change since the grab (False = position only)
}


# ------------------------------------------------------------------------------------------------ params (live)
class Params:
    def __init__(self):
        self.p = json.loads(json.dumps(DEFAULTS)); self._mtime = None; self._t = 0.0; self.version = 0
        if not os.path.exists(PARAMS_FILE):
            self.save()
        self.poll(force=True)

    def save(self):
        tmp = PARAMS_FILE + ".tmp"
        with open(tmp, "w") as f: json.dump(self.p, f, indent=2)
        os.replace(tmp, PARAMS_FILE)

    def poll(self, force=False):
        now = time.time()
        if not force and now - self._t < 0.5:
            return False
        self._t = now
        try:
            m = os.path.getmtime(PARAMS_FILE)
            if m == self._mtime: return False
            new = json.load(open(PARAMS_FILE)); self._mtime = m
        except Exception:
            return False
        old = dict(self.p)
        for k, v in new.items():
            if k in DEFAULTS: self.p[k] = v
        p = self.p   # clamp to sane ranges
        p["scale"] = float(min(max(p["scale"], 0.1), 3.0)); p["ema_alpha"] = float(min(max(p["ema_alpha"], 0.05), 1.0))
        p["max_joint_vel"] = float(min(max(p["max_joint_vel"], 0.1), 6.0)); p["home_speed"] = float(min(max(p["home_speed"], 0.1), 1.0))
        changed = any(old.get(k) != p[k] for k in ("scale", "control", "imu_tilt_comp", "workspace"))
        self.version += 1
        return changed

    def __getitem__(self, k): return self.p[k]


PARAMS = Params()


# ------------------------------------------------------------------------------------------------ small SO(3) helpers
def so3_log(Rm):
    c = max(-1.0, min(1.0, (np.trace(Rm) - 1.0) / 2.0)); th = math.acos(c)
    if th < 1e-9: return np.zeros(3)
    w = np.array([Rm[2, 1] - Rm[1, 2], Rm[0, 2] - Rm[2, 0], Rm[1, 0] - Rm[0, 1]])
    if abs(math.pi - th) < 1e-6:   # near pi: fall back to eigen decomposition
        vals, vecs = np.linalg.eig(Rm); v = np.real(vecs[:, np.argmin(np.abs(vals - 1.0))]); return v / np.linalg.norm(v) * th
    return w * th / (2.0 * math.sin(th))


def so3_exp(w):
    th = np.linalg.norm(w)
    if th < 1e-12: return np.eye(3)
    k = w / th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def yaw_only(Rm):
    x = Rm[:, 0].copy(); x[2] = 0.0; n = np.linalg.norm(x)
    if n < 1e-6: return np.eye(3)
    x /= n; z = np.array([0.0, 0.0, 1.0]); y = np.cross(z, x)
    return np.column_stack([x, y, z])


def rp_matrix(roll, pitch):
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]); Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    return Ry @ Rx


# ------------------------------------------------------------------------------------------------ shared state
class Shared:
    lock = threading.Lock()
    world = {"left": None, "right": None}       # 4x4 world-frame wrist poses (robot basis, unitree arm convention)
    head = None                                  # 4x4 world head pose (robot basis)
    head_valid = False                           # real headset tracking (not upstream's default pose)
    valid = {"left": False, "right": False}
    last_change = {"left": 0.0, "right": 0.0}
    _prev = {"left": None, "right": None}
    imu_rp = None                                # (roll, pitch) of pelvis
    controller = False                           # input mode is controllers
    xr_active = False                            # headset session (VR / pass-through) live
    clutch = {"left": False, "right": False}     # grip held per controller
    record_req = False                           # right A pressed (edge) -> toggle recording
    home_req = False                             # right B pressed (edge) -> arms to home
    _a_prev = False
    _b_prev = False
    status = {}


def _write_status():
    try:
        tmp = STATUS_FILE + ".tmp"
        with open(tmp, "w") as f: json.dump({"t": time.time(), **Shared.status, "params": PARAMS.p}, f)
        os.replace(tmp, STATUS_FILE)
    except Exception:
        pass


# ------------------------------------------------------------------------------------------------ patch 1: televuer
sys.path.insert(0, os.path.join(R, "portal"))
import home_pose                      # shared home pose + box-safe path (open sideways/up, shape, bring in)
import arm_check                      # exact errors -> portal pop-up (homing result, arms not following)
from gravity import gravity_torques   # upstream's sol_tauff (rnea on H2.urdf) for the wrapper's own arm commands
import televuer.tv_wrapper as tvw
_orig_transform = tvw.transform_IPunitree_Brobot_world_arm_to_head_then_waist
_capture = []


def _transform_capture(arm_world, head_world, mode):
    _capture.append((np.array(arm_world, dtype=float), np.array(head_world, dtype=float)))
    return _orig_transform(arm_world, head_world, mode)


tvw.transform_IPunitree_Brobot_world_arm_to_head_then_waist = _transform_capture
_orig_get = tvw.TeleVuerWrapper.get_tele_data


def _valid_raw(m):
    m = np.asarray(m, dtype=float)
    d = np.linalg.det(m) if m.shape == (4, 4) else 0.0
    return bool(np.isfinite(d) and not np.isclose(d, 0.0, atol=1e-6))


def _get_tele_data(self):
    raw_l, raw_r, raw_h = self.tvuer.left_arm_pose, self.tvuer.right_arm_pose, self.tvuer.head_pose
    _capture.clear()
    data = _orig_get(self)
    if len(_capture) >= 2:
        now = time.time()
        with Shared.lock:
            Shared.head = _capture[0][1]; Shared.head_valid = _valid_raw(raw_h)
            for side, raw, (arm, _) in (("left", raw_l, _capture[0]), ("right", raw_r, _capture[1])):
                Shared.world[side] = arm
                ok = _valid_raw(raw) and bool(getattr(data, "motion_data_ready", True))
                prev = Shared._prev[side]
                if prev is None or not np.allclose(prev, arm, atol=1e-7):
                    Shared.last_change[side] = now
                Shared._prev[side] = arm
                ev = getattr(getattr(self, "tvuer", None), "_xr_event_t", None)
                fresh = (now - ev.value < PARAMS["stale_s"]) if ev is not None else (now - Shared.last_change[side] < PARAMS["stale_s"])
                Shared.valid[side] = ok and fresh
    try:
        _ev = getattr(getattr(self, "tvuer", None), "_xr_event_t", None)
        _dbg("data", ("last xr event {:.2f}s ago | ".format(time.time() - _ev.value) if _ev is not None and _ev.value else "no xr events yet | ") + "valid L/R={}/{} rawdet L/R/H={:.2f}/{:.2f}/{:.2f} motion_ready={} head_valid={} stale L/R={:.1f}/{:.1f}s squeeze L/R={}/{} sqv L/R={:.2f}/{:.2f}".format(
            Shared.valid["left"], Shared.valid["right"], np.linalg.det(np.asarray(raw_l)), np.linalg.det(np.asarray(raw_r)), np.linalg.det(np.asarray(raw_h)),
            getattr(data, "motion_data_ready", None), Shared.head_valid, time.time() - Shared.last_change["left"], time.time() - Shared.last_change["right"],
            getattr(data, "left_ctrl_squeeze", None), getattr(data, "right_ctrl_squeeze", None),
            float(getattr(data, "left_ctrl_squeezeValue", 0) or 0), float(getattr(data, "right_ctrl_squeezeValue", 0) or 0)))
    except Exception as e:
        _dbg("data", f"debug error {e}")
    if not getattr(self, "use_hand_tracking", True):
        Shared.controller = True
        for side in ("left", "right"):
            Shared.clutch[side] = bool(getattr(data, f"{side}_ctrl_squeeze", False)) or float(getattr(data, f"{side}_ctrl_squeezeValue", 0.0)) > 0.5
        a = bool(getattr(data, "right_ctrl_aButton", False)); b = bool(getattr(data, "right_ctrl_bButton", False))
        if a and not Shared._a_prev and PARAMS["record_button"]:
            Shared.record_req = True
        if b and not Shared._b_prev and PARAMS["home_button"]:
            Shared.home_req = True
        Shared._a_prev, Shared._b_prev = a, b
        if PARAMS["record_button"]:
            data.right_ctrl_aButton = False        # upstream would treat right A as "exit teleop"
        for side in ("left", "right"):
            if PARAMS["trigger_proportional"]:   # 10 (released) .. 0 (pulled)  ->  7 (gripper open) .. 5 (closed): linear over the full pull
                tv = float(getattr(data, f"{side}_ctrl_triggerValue", 10.0))
                setattr(data, f"{side}_ctrl_triggerValue", 5.0 + 0.2 * min(max(tv, 0.0), 10.0))
    return data


tvw.TeleVuerWrapper.get_tele_data = _get_tele_data
_orig_tvw_init = tvw.TeleVuerWrapper.__init__


def _tvw_init(self, *a, **k):
    if k.get("binocular") and PARAMS["ego_side_by_side"]:
        k["binocular"] = False      # show the whole side-by-side [left | right] head frame in one window
        print("[teleop_delta] headset view: both head cameras side by side", flush=True)
    _orig_tvw_init(self, *a, **k)


tvw.TeleVuerWrapper.__init__ = _tvw_init

# ------------------------------------------------------------------------------------------------ debug: what the headset sends
XR_DEBUG = os.path.join(RUN, "xr_debug.log")
_dbg_t = {"ctrl": 0.0, "hand": 0.0, "data": 0.0}


def _dbg(kind, msg):
    now = time.time()
    if now - _dbg_t[kind] < 1.0: return
    _dbg_t[kind] = now
    try:
        with open(XR_DEBUG, "a") as f: f.write(f"{time.strftime('%H:%M:%S')} [{kind}] {msg}\n")
    except Exception:
        pass


import televuer.televuer as tvm
from multiprocessing import Value as _MPValue
_orig_tv_init = tvm.TeleVuer.__init__


def _tv_init(self, *a, **k):
    self._xr_event_t = _MPValue("d", 0.0, lock=False)   # last CONTROLLER_MOVE / HAND_MOVE time, shared with the vuer process
    _orig_tv_init(self, *a, **k)


tvm.TeleVuer.__init__ = _tv_init
_orig_ctrl_move = tvm.TeleVuer.on_controller_move


def _shape(x):
    if isinstance(x, dict): return "dict(" + ",".join(sorted(map(str, x.keys())))[:200] + ")"
    if isinstance(x, (list, tuple)): return f"list[{len(x)}]"
    return type(x).__name__


async def _ctrl_move_dbg(self, event, session, fps=60):
    try:
        self._xr_event_t.value = time.time()
    except Exception:
        pass
    try:
        v = event.value
        info = {k: _shape(v[k]) for k in (v.keys() if isinstance(v, dict) else [])}
        err = None
        try:
            np.asarray(v["left"], dtype=float).reshape(16); np.asarray(v["right"], dtype=float).reshape(16)
            ls, rs = v["leftState"], v["rightState"]
            info["leftState.squeeze"] = ls.get("squeeze"); info["rightState.squeeze"] = rs.get("squeeze")
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        _dbg("ctrl", f"CONTROLLER_MOVE keys={info}" + (f"  WOULD FAIL in upstream handler -> {err}" if err else ""))
    except Exception as e:
        _dbg("ctrl", f"CONTROLLER_MOVE unreadable event: {e}")
    return await _orig_ctrl_move(self, event, session, fps)


tvm.TeleVuer.on_controller_move = _ctrl_move_dbg
_orig_hand_move = tvm.TeleVuer.on_hand_move


async def _hand_move_dbg(self, event, session, fps=60):
    try:
        self._xr_event_t.value = time.time()
    except Exception:
        pass
    _dbg("hand", "HAND_MOVE event received (hand tracking active)")
    return await _orig_hand_move(self, event, session, fps)


tvm.TeleVuer.on_hand_move = _hand_move_dbg


# ------------------------------------------------------------------------------------------------ patch 2: IK (delta law)
import pinocchio as pin
import teleop.robot_control.robot_arm_ik as rik

_imu_started = False


def _start_imu():
    """Listen-only subscriber for pelvis roll/pitch (rt/lowstate). DDS factory is initialised by teleop before IK runs."""
    global _imu_started
    if _imu_started: return
    _imu_started = True
    try:
        from unitree_sdk2py.core.channel import ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
        def cb(m):
            rpy = m.imu_state.rpy
            Shared.imu_rp = (float(rpy[0]), float(rpy[1]))
        sub = ChannelSubscriber("rt/lowstate", LowState_); sub.Init(cb, 10)
        _start_imu.sub = sub
    except Exception as e:
        print(f"[teleop_delta] IMU subscriber unavailable ({e}); tilt compensation off", flush=True)


class ArmDelta:
    def __init__(self, side): self.side = side; self.reset()

    def reset(self):
        self.W0 = None; self.E0 = None; self.filt = None; self.prev_raw = None; self.jumps = 0; self.state = "unanchored"
        self.ref = None      # hand pose when teleop took over (never clamped away from)
        self.Rw2r = None     # world(gravity) -> robot rotation fixed at the moment of the grab (operator's heading then)


ARMS = {"left": ArmDelta("left"), "right": ArmDelta("right")}
_frame = {"yaw0": None}


def _fk(ik, q):
    model = ik.reduced_robot.model; data = model.createData()
    pin.framesForwardKinematics(model, data, q)
    out = {}
    for side, fname in (("left", "L_ee"), ("right", "R_ee")):
        M = data.oMf[model.getFrameId(fname)]; T = np.eye(4); T[:3, :3] = M.rotation; T[:3, 3] = M.translation; out[side] = T
    return out


def _clamp_ws(side, p, anchors=()):
    """Clamp to the workspace box, widened to always contain the given anchor points (never yank a hand that starts outside)."""
    ws = PARAMS["workspace"]; y = ws["y_left"] if side == "left" else ws["y_right"]
    lo = np.array([ws["x"][0], y[0], ws["z"][0]], dtype=float); hi = np.array([ws["x"][1], y[1], ws["z"][1]], dtype=float)
    for a in anchors:
        lo = np.minimum(lo, a); hi = np.maximum(hi, a)
    q = np.minimum(np.maximum(p, lo), hi)
    return q, bool(np.any(np.abs(q - p) > 1e-9))


def _ema(prev, target, a):
    out = np.eye(4)
    out[:3, 3] = a * target[:3, 3] + (1 - a) * prev[:3, 3]
    out[:3, :3] = prev[:3, :3] @ so3_exp(a * so3_log(prev[:3, :3].T @ target[:3, :3]))
    return out


_HOME = {"active": False, "segs": None, "t0": 0.0, "T": 0.0}


def home_ramp_start(q_now):
    segs = home_pose.plan(np.asarray(q_now, dtype=float), PARAMS["home_speed"])
    _HOME.update(active=True, segs=segs, t0=time.time(), T=home_pose.total_time(segs), q0=np.asarray(q_now, dtype=float).copy())
    print(f"[teleop_delta] right B -> arms to home ({_HOME['T']:.1f} s: {home_pose.describe(segs)}), tracking paused", flush=True)


def make_solve(orig):
    def solve_ik(self, left_wrist, right_wrist, current_q=None, current_dq=None, *a, **kw):
        _start_imu()
        if Shared.home_req and not _HOME["active"] and current_q is not None:
            Shared.home_req = False; home_ramp_start(current_q)
        if _HOME["active"]:      # tracking paused: return a smooth joint-space ramp to home instead of the IK solution
            qh, done = home_pose.sample(_HOME["segs"], time.time() - _HOME["t0"]) if _HOME["segs"] else (np.asarray(current_q, dtype=float), True)
            s_ = 1.0 if done else 0.0
            for arm in ARMS.values(): arm.state = "homing"
            Shared.status = {"arms": {k: {"state": "homing", "clamped": False, "target": None} for k in ARMS}, "clutch": dict(Shared.clutch)}
            if s_ >= 1.0 and (current_q is None or np.max(np.abs(np.asarray(current_q) - home_pose.load()[0])) < 0.08 or time.time() - _HOME["t0"] > _HOME["T"] + 2.0):
                _HOME["active"] = False
                for arm in ARMS.values(): arm.reset()          # next call anchors at the (now home) measured pose
                if current_q is not None and not arm_check.check_home(current_q, home_pose.load()[0], "teleop", "right B (home)", _HOME.get("q0"), background=True):
                    print("[teleop_delta] home NOT reached (see the error); tracking resumes from where the arms are", flush=True)
                else:
                    print("[teleop_delta] home reached -> tracking resumed (hold GRIP to move an arm)", flush=True)
            return qh, pin_gravity(self, qh)               # gravity feed-forward, exactly like upstream's sol_tauff
        if PARAMS.poll():                                   # scale/mode changed: re-anchor at the current smoothed target
            for arm in ARMS.values(): arm.W0 = None; arm.prev_raw = None; arm.jumps = 0
            _frame["yaw0"] = None
        q = np.asarray(current_q, dtype=float) if current_q is not None else np.zeros(self.reduced_robot.model.nq)
        fk = None
        with Shared.lock:
            world = {k: (None if v is None else v.copy()) for k, v in Shared.world.items()}
            valid = dict(Shared.valid); head = None if Shared.head is None else Shared.head.copy()
        head_ok = head is not None and Shared.head_valid
        Rtilt = rp_matrix(*Shared.imu_rp) if (PARAMS["imu_tilt_comp"] and Shared.imu_rp is not None) else np.eye(3)
        absolute = PARAMS["control"] == "absolute"
        targets = {"left": np.asarray(left_wrist, dtype=float), "right": np.asarray(right_wrist, dtype=float)}
        flags = {}
        for side, arm in ARMS.items():
            W = world.get(side)
            if fk is None and (arm.filt is None or arm.E0 is None):
                fk = _fk(self, q)
            if arm.filt is None:
                arm.filt = fk[side].copy()
            if arm.ref is None:
                arm.ref = arm.filt[:3, 3].copy()
            hold = True
            if absolute:
                raw = targets[side].copy(); arm.state = "absolute"; hold = False
            elif W is None or not valid.get(side, False) or not head_ok:
                arm.state = "hold (tracking lost)"; arm.W0 = None      # re-anchor when tracking returns
                raw = arm.filt.copy()
            elif Shared.controller and PARAMS["clutch"] and not Shared.clutch.get(side, False):
                arm.state = "released (hold grip to move)"; arm.W0 = None   # re-anchor at the next grip press
                raw = arm.filt.copy()
            else:
                if arm.W0 is None:   # grab: anchor controller pose, robot hand pose and the operator's heading right now
                    arm.W0 = W.copy(); arm.E0 = arm.filt.copy(); arm.prev_raw = None; arm.jumps = 0
                    arm.Rw2r = (yaw_only(head[:3, :3]) @ Rtilt).T
                Rw2r = arm.Rw2r
                dp = Rw2r @ (W[:3, 3] - arm.W0[:3, 3])
                raw = np.eye(4); raw[:3, 3] = arm.E0[:3, 3] + PARAMS["scale"] * dp
                if PARAMS["rotation"]:
                    raw[:3, :3] = (Rw2r @ (W[:3, :3] @ arm.W0[:3, :3].T) @ Rw2r.T) @ arm.E0[:3, :3]
                else:
                    raw[:3, :3] = arm.E0[:3, :3]
                arm.state = "following"; hold = False
            if hold:
                arm.prev_raw = None
            elif arm.prev_raw is not None and np.linalg.norm(raw[:3, 3] - arm.prev_raw[:3, 3]) > PARAMS["jump_reject_m"]:
                arm.jumps += 1
                if arm.jumps >= 3:
                    arm.W0 = None; arm.jumps = 0; arm.state = "re-anchor (jumps)"
                raw = arm.prev_raw.copy()
            else:
                arm.jumps = 0
            arm.prev_raw = None if hold else raw.copy()
            clamped = False
            if not hold:   # only MOVEMENT is limited; a holding arm is never pushed anywhere
                anchors = [a for a in (arm.ref, None if arm.E0 is None else arm.E0[:3, 3]) if a is not None]
                raw[:3, 3], clamped = _clamp_ws(side, raw[:3, 3], anchors)
            arm.filt = _ema(arm.filt, raw, PARAMS["ema_alpha"])
            flags[side] = {"state": arm.state, "clamped": clamped, "target": np.round(arm.filt[:3, 3], 3).tolist()}
        Shared.status = {"arms": flags, "clutch": dict(Shared.clutch) if Shared.controller else None, "imu_rp_deg": None if Shared.imu_rp is None else [round(math.degrees(x), 1) for x in Shared.imu_rp]}
        if time.time() - getattr(solve_ik, "_ts", 0) > 0.2: solve_ik._ts = time.time(); _write_status()
        return orig(self, arm_target(ARMS["left"]), arm_target(ARMS["right"]), current_q, current_dq, *a, **kw)
    return solve_ik


def arm_target(arm): return arm.filt.copy()


def pin_gravity(ik, q):
    """Upstream H2_ArmIK's own torque: pin.rnea(reduced model, q, v=0, a=0) (falls back to gravity.py)."""
    try:
        import pinocchio as pin
        z = np.zeros(ik.reduced_robot.model.nv)
        return pin.rnea(ik.reduced_robot.model, ik.reduced_robot.data, np.asarray(q, dtype=float), z, z)
    except Exception:
        return gravity_torques(q)


for _name in dir(rik):
    _cls = getattr(rik, _name)
    if isinstance(_cls, type) and _name.endswith("_ArmIK") and hasattr(_cls, "solve_ik"):
        _cls.solve_ik = make_solve(_cls.solve_ik)


# ------------------------------------------------------------------------------------------------ patch 3: arm controller safety
import teleop.robot_control.robot_arm as rarm


def _patch_controller(cls, arm_index_enum, weight_joint):
    orig_ctrl = cls._ctrl_motor_state

    def _ctrl_motor_state(self):
        with self.ctrl_lock:                       # hold CURRENT pose instead of upstream's jump to zeros
            self.q_target = self.get_current_dual_arm_q()
            self.tauff_target = gravity_torques(self.q_target)   # with gravity feed-forward, like every teleop command
        self._last_cmd = None
        orig_ctrl(self)

    def clip_arm_q_target(self, target_q, velocity_limit):
        cur = self.get_current_dual_arm_q()
        base = cur if getattr(self, "_last_cmd", None) is None else np.clip(self._last_cmd, cur - 0.3, cur + 0.3)
        lim = PARAMS["max_joint_vel"] if not getattr(self, "_homing", False) else max(velocity_limit, 0.1)
        delta = np.asarray(target_q) - base
        scale = np.max(np.abs(delta)) / (lim * self.control_dt) if np.any(delta) else 0.0
        self._last_cmd = np.clip(base + delta / max(scale, 1.0), cur - 0.3, cur + 0.3)   # never lead measured q by > 0.3 rad
        if getattr(self, "_wd", None) is None:
            self._wd = arm_check.FollowWatchdog("teleop")
        self._wd.update(self._last_cmd, cur)
        return self._last_cmd

    def ctrl_dual_arm_go_home(self):
        print("[teleop_delta] homing slowly...", flush=True)
        self._homing = True
        q0 = self.get_current_dual_arm_q(); segs = home_pose.plan(q0, PARAMS["home_speed"]); qh = home_pose.load()[0]; t0 = time.time()
        while segs:
            q, done = home_pose.sample(segs, time.time() - t0)
            with self.ctrl_lock:
                self.q_target = q; self.tauff_target = gravity_torques(q)
            if done: break
            time.sleep(0.01)
        t1 = time.time()
        while time.time() - t1 < 3.0 and np.max(np.abs(self.get_current_dual_arm_q() - qh)) > 0.08:
            time.sleep(0.05)
        arm_check.check_home(self.get_current_dual_arm_q(), qh, "teleop", "STOP (homing before exit)", q0)
        if self.motion_mode and weight_joint is not None:
            for w in np.linspace(1, 0, num=101):
                self.msg.motor_cmd[weight_joint].q = float(w); time.sleep(0.02)
        print("[teleop_delta] homing finished, control released.", flush=True)

    cls._ctrl_motor_state = _ctrl_motor_state
    cls.clip_arm_q_target = clip_arm_q_target
    cls.ctrl_dual_arm_go_home = ctrl_dual_arm_go_home


_patch_controller(rarm.H2_ArmController, rarm.H2_JointArmIndex, rarm.H2_JointIndex.kNotUsedJoint0)

# ------------------------------------------------------------------------------------------------ patch 4: grippers never hang
import teleop.robot_control.robot_hand_unitree as rhu


def _dex1_subscribe(self):
    """Upstream waits forever unless BOTH grippers report. Here: go on with whichever answer within 3 s; with none after
    10 s, continue arms-only (gripper commands then go nowhere). Never blocks teleop start-up."""
    t0 = time.time(); seen = {"left": False, "right": False}; announced = False
    while True:
        lm, rm = self.LeftGripperState_subscriber.Read(), self.RightGripperState_subscriber.Read()
        if lm is not None: self.left_gripper_state_value.value = lm.states[0].q; seen["left"] = True
        if rm is not None: self.right_gripper_state_value.value = rm.states[0].q; seen["right"] = True
        age = time.time() - t0
        if not self.gripper_sub_ready and (all(seen.values()) or (any(seen.values()) and age > 3) or age > 10):
            self.gripper_sub_ready = True
        if self.gripper_sub_ready and not announced:
            announced = True; Shared.status["grippers"] = dict(seen)
            missing = [k for k, v in seen.items() if not v]
            print(f"[teleop_delta] Dex1 grippers present: {seen}" + (f"  -> continuing WITHOUT {missing}" if missing else ""), flush=True)
        time.sleep(0.002)


rhu.Dex1_1_Gripper_Controller._subscribe_gripper_state = _dex1_subscribe

# ------------------------------------------------------------------------------------------------ patch 5: no accidental walking
import teleop.utils.motion_switcher as msw
_orig_move = msw.LocoClientWrapper.Move


def _move(self, vx, vy, vyaw):
    if PARAMS["allow_locomotion"]:
        return _orig_move(self, vx, vy, vyaw)


def _damp(self):   # upstream calls .Damp(), which LocoClientWrapper does not even define (would crash the loop)
    if PARAMS["allow_locomotion"]:
        return self.Enter_Damp_Mode()
    print("[teleop_delta] both thumbsticks pressed: Damp ignored (allow_locomotion is off)", flush=True)


msw.LocoClientWrapper.Move = _move
msw.LocoClientWrapper.Damp = _damp

print(f"[teleop_delta] delta wrapper active: params {PARAMS_FILE} -> {json.dumps(PARAMS.p)}", flush=True)

# ------------------------------------------------------------------------------------------------ run upstream unchanged
XR_STATE_FILE = os.path.join(RUN, "xr_state.json")
XR_UDP = ("127.0.0.1", 9010)          # pass-through app (via portal websocket) -> this process
_CMD = {"home_start": False, "busy": None}


def _drive(coro):
    """televuer's handlers are 'async' but never await anything: run them to completion synchronously."""
    try:
        coro.send(None)
    except StopIteration:
        pass


def _xr_bridge(g):
    """Receive head/controller frames from the single-port pass-through app and feed televuer's own input handlers
    (same data shapes the vuer client sends), plus commands such as home_start."""
    import socket as _s
    sock = _s.socket(_s.AF_INET, _s.SOCK_DGRAM); sock.setsockopt(_s.SOL_SOCKET, _s.SO_REUSEADDR, 1)
    sock.bind(XR_UDP); sock.settimeout(0.5)
    Z = [0.0] * 16
    while not g.get("STOP"):
        try:
            msg = json.loads(sock.recv(65535).decode())
        except Exception:
            continue
        tv = g.get("tv_wrapper")
        if msg.get("type") == "cmd":
            if msg.get("cmd") == "home_start": _CMD["home_start"] = True
            continue
        if tv is None or msg.get("type") != "pose":
            continue
        tvu = tv.tvuer
        try:
            if msg.get("head"):
                _drive(tvu.on_cam_move(types.SimpleNamespace(value={"camera": {"matrix": msg["head"]}}), None))
            if not getattr(tv, "use_hand_tracking", True):
                ev = {"left": msg.get("left") or Z, "right": msg.get("right") or Z,
                      "leftState": msg.get("leftState") or {}, "rightState": msg.get("rightState") or {}}
                _drive(tvu.on_controller_move(types.SimpleNamespace(value=ev), None))
        except Exception as e:
            _dbg("ctrl", f"bridge error {e}")


def _home_then_start(g, start=True):
    """Ease both arms to home (all arm joints 0: elbows 90 deg, forearms forward), then (start=True) set upstream START."""
    ac = g.get("arm_ctrl")
    if ac is None:
        print("[teleop_delta] home & start: arm controller not ready", flush=True); return
    _CMD["busy"] = "homing"
    q0 = ac.get_current_dual_arm_q(); segs = home_pose.plan(q0, PARAMS["home_speed"]); qh = home_pose.load()[0]; t0 = time.time()
    print(f"[teleop_delta] homing: {home_pose.describe(segs)} ({home_pose.total_time(segs):.1f} s)", flush=True)
    while not g.get("STOP") and segs:
        q, done = home_pose.sample(segs, time.time() - t0)
        with ac.ctrl_lock:
            ac.q_target = q; ac.tauff_target = gravity_torques(q)
        if done: break
        time.sleep(0.01)
    t1 = time.time()
    while time.time() - t1 < 2.0 and np.max(np.abs(ac.get_current_dual_arm_q() - qh)) > 0.08:
        time.sleep(0.05)
    for arm in ARMS.values(): arm.reset()        # first IK call anchors at the (now home) measured pose
    _CMD["busy"] = None
    if not g.get("STOP") and not arm_check.check_home(ac.get_current_dual_arm_q(), qh, "teleop",
                                                      "Home & Start" if start else "right B (home)", q0):
        print("[teleop_delta] home NOT reached -> tracking NOT started (see the error)", flush=True)
        return
    if start and not g.get("STOP"):
        g["START"] = True
        print("[teleop_delta] home reached -> tracking started (hold GRIP to move an arm)", flush=True)
    elif not start:
        print("[teleop_delta] home reached (tracking not started; use Home & Start)", flush=True)


def _xr_active(tv, mem):
    """Headset session live (immersive VR or pass-through) = real head pose that keeps updating."""
    try:
        h = np.asarray(tv.tvuer.head_pose, dtype=float)
    except Exception:
        return False
    now = time.time()
    if not _valid_raw(h):
        return False
    if mem.get("h") is None or not np.allclose(mem["h"], h, atol=1e-7):
        mem["h"] = h; mem["t"] = now
    return now - mem.get("t", 0) < 1.5


def _grip_autostart(g):
    """Publishes the headset-session state for the portal, and (controllers) starts following on the first grip
    squeeze once the session is live. Safe because with the clutch an arm only moves while its grip is held."""
    mem = {}; last_pub = 0.0
    while True:
        time.sleep(0.05)
        tv = g.get("tv_wrapper")
        active = _xr_active(tv, mem) if tv is not None else False
        Shared.xr_active = active
        if time.time() - last_pub > 0.5:
            last_pub = time.time()
            ev = getattr(getattr(tv, "tvuer", None), "_xr_event_t", None) if tv is not None else None
            st = {"t": time.time(), "xr_active": active, "ready": bool(g.get("READY")), "following": bool(g.get("START")), "busy": _CMD["busy"] or ("homing" if _HOME["active"] else None),
                  "input": None if tv is None else ("hand" if getattr(tv, "use_hand_tracking", True) else "controller"),
                  "last_xr_event_age": None if (ev is None or not ev.value) else round(time.time() - ev.value, 2)}
            try:
                with open(XR_STATE_FILE + ".tmp", "w") as f: json.dump(st, f)
                os.replace(XR_STATE_FILE + ".tmp", XR_STATE_FILE)
            except Exception:
                pass
        if g.get("STOP"):
            return
        if _CMD["home_start"]:
            _CMD["home_start"] = False
            if g.get("READY") and not g.get("START") and active and _CMD["busy"] is None:
                threading.Thread(target=_home_then_start, args=(g,), daemon=True).start()
            else:
                print(f"[teleop_delta] home & start ignored (ready={bool(g.get('READY'))} following={bool(g.get('START'))} "
                      f"vr_session={active} busy={_CMD['busy']})", flush=True)
        if Shared.home_req and not g.get("START") and g.get("READY") and _CMD["busy"] is None:
            Shared.home_req = False
            threading.Thread(target=_home_then_start, args=(g, False), daemon=True).start()
        if Shared.record_req:
            Shared.record_req = False
            if g.get("START") and g.get("args") is not None and getattr(g["args"], "record", False):
                g["RECORD_TOGGLE"] = True
                print(f"[teleop_delta] right A -> recording {'stop/save' if g.get('RECORD_RUNNING') else 'start'}", flush=True)
            else:
                print("[teleop_delta] right A ignored (not tracking yet, or teleop launched without --record)", flush=True)
        if g.get("START") or not g.get("READY") or not PARAMS["grip_starts_following"] or not active:
            continue
        if tv is None or getattr(tv, "use_hand_tracking", True):
            continue
        try:
            tv.get_tele_data()      # main loop is idle until START, so polling here is safe
        except Exception:
            continue
        if any(Shared.clutch.values()):
            g["START"] = True
            print("[teleop_delta] VR session live + grip pressed -> following started", flush=True)


if __name__ == "__main__":
    script = os.path.join(TELEOP, "teleop", "teleop_hand_and_arm.py")
    sys.argv = [script] + sys.argv[1:]
    g = {"__name__": "__main__", "__file__": script, "__builtins__": __builtins__}
    threading.Thread(target=_grip_autostart, args=(g,), daemon=True).start()
    threading.Thread(target=_xr_bridge, args=(g,), daemon=True).start()
    exec(compile(open(script).read(), script, "exec"), g)     # upstream file unchanged; its globals live in g
