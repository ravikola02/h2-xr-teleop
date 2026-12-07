"""Shared error reporting for the H2 teleop tools: exact, operator-readable errors for the portal pop-up.

Any process (teleop wrapper, home_test.py, the inference client) calls report_error(); it is printed AND appended to
portal/run/errors.jsonl, which the portal turns into a pop-up in the 2D page and the headset panel.

check_home() compares the MEASURED arm joints with the home pose after a homing move. When the arms did not get
there, the detail includes the robot's locomotion state (LocoClient FSM id + MotionSwitcher mode, read-only RPCs),
because the usual cause is a robot state that ignores rt/arm_sdk: per the H2 manual, outside programs drive the arms
only in PhaseWalk with Upper Body active.
"""
import json
import os
import threading
import time

import numpy as np

RUN = os.path.expanduser("~/remote_teleop/portal/run")
ERRORS_FILE = os.path.join(RUN, "errors.jsonl")
JOINTS = [f"{s} {j}" for s in ("L", "R") for j in ("shoulder pitch", "shoulder roll", "shoulder yaw", "elbow",
                                                    "wrist roll", "wrist pitch", "wrist yaw")]
HOME_TOL = 0.10          # rad, worst joint
ARM_SDK_HINT = ("The robot is not accepting arm commands (rt/arm_sdk). The H2 moves the arms for outside programs only in "
                "FSM 703 PhaseWalk (with the arm SDK switch on); e.g. 601 HybridWalk ignores them (seen 2026-12-03). Switch "
                "to PhaseWalk with the remote, or ask Claude to send SetFsmId(703), with the feet on the ground / robot on "
                "its stand, then retry.")
_lock = threading.Lock()


def report_error(source: str, title: str, detail: str = "") -> dict:
    e = {"t": time.time(), "source": source, "title": title, "detail": detail}
    print(f"[ERROR] {source}: {title}" + (f"\n        {detail}" if detail else ""), flush=True)
    try:
        os.makedirs(RUN, exist_ok=True)
        with _lock, open(ERRORS_FILE, "a") as f:
            f.write(json.dumps(e) + "\n")
    except Exception:
        pass
    return e


def robot_mode_text(timeout: float = 2.0) -> str:
    """'locomotion FSM 601, motion mode ai' (best effort; needs ChannelFactoryInitialize done by the caller)."""
    out = {}

    def q():
        try:
            from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
            lc = LocoClient(); lc.SetTimeout(timeout); lc.Init()
            code, fsm = lc.GetFsmId()
            out["fsm"] = fsm if code == 0 else f"? (code {code})"
        except Exception as ex:
            out["fsm"] = f"? ({type(ex).__name__})"
        try:
            from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
            ms = MotionSwitcherClient(); ms.SetTimeout(timeout); ms.Init()
            code, d = ms.CheckMode()
            out["mode"] = (d or {}).get("name", "?") if code == 0 else f"? (code {code})"
        except Exception as ex:
            out["mode"] = f"? ({type(ex).__name__})"

    t = threading.Thread(target=q, daemon=True); t.start(); t.join(2 * timeout + 1)
    return f"locomotion FSM {out.get('fsm', '? (timeout)')}, motion mode {out.get('mode', '? (timeout)')}"


def check_home(q_meas, q_home, source: str, where: str, q_start=None, background: bool = False) -> bool:
    """True if the measured arm joints are within HOME_TOL of home; otherwise report an exact error.
    background=True returns at once and writes the report from a thread (use it inside control loops: the robot-state
    query can take a few seconds)."""
    if background:
        ok = check_home_quiet(q_meas, q_home)
        if not ok:
            threading.Thread(target=check_home, args=(q_meas, q_home, source, where, q_start), daemon=True).start()
        return ok
    q_meas, q_home = np.asarray(q_meas, float), np.asarray(q_home, float)
    err = np.abs(q_meas - q_home)
    if not np.all(np.isfinite(err)) or err.max() <= HOME_TOL:
        return True
    k = int(np.argmax(err))
    moved = None if q_start is None else float(np.max(np.abs(q_meas - np.asarray(q_start, float))))
    not_moving = moved is not None and moved < 0.05
    detail = (f"After {where}: worst joint {JOINTS[k]} is {err[k]:.2f} rad from home (limit {HOME_TOL:.2f}); "
              + (f"the arms moved only {moved:.2f} rad during the move. " if moved is not None else "")
              + f"Robot state: {robot_mode_text()}. "
              + (ARM_SDK_HINT if not_moving else "Something blocked the arms (obstacle, joint limit or torque limit), "
                 "or the robot is not accepting arm commands. " + ARM_SDK_HINT))
    report_error(source, "Arms did NOT reach home" + (" (they did not move at all)" if not_moving else ""), detail)
    return False


def check_home_quiet(q_meas, q_home) -> bool:
    err = np.abs(np.asarray(q_meas, float) - np.asarray(q_home, float))
    return not np.all(np.isfinite(err)) or err.max() <= HOME_TOL


class FollowWatchdog:
    """Commanded arm targets lead the measured joints by > lead_rad for > secs -> one error (re-arms on recovery)."""

    def __init__(self, source: str, lead_rad: float = 0.25, secs: float = 2.0):
        self.source, self.lead, self.secs = source, lead_rad, secs
        self.since, self.fired = None, False

    def update(self, q_cmd, q_meas):
        gap = np.abs(np.asarray(q_cmd, float) - np.asarray(q_meas, float))
        now = time.time()
        if gap.max() > self.lead:
            self.since = self.since or now
            if not self.fired and now - self.since > self.secs:
                self.fired = True
                k = int(np.argmax(gap))
                msg = (f"For {self.secs:.0f} s the commanded arm position has been {gap[k]:.2f} rad ahead of the measured one "
                       f"(worst: {JOINTS[k]}); the arms are not following.")
                threading.Thread(target=lambda: report_error(self.source, "Arms are NOT following commands",
                                                             msg + f" Robot state: {robot_mode_text()}. " + ARM_SDK_HINT),
                                 daemon=True).start()
        else:
            self.since, self.fired = None, False
