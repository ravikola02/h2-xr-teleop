"""Shared H2 home pose + box-safe homing path (used by teleop_delta.py and home_test.py).
Path from any arm pose:  (1) open sideways: shoulder roll outward to >= open_roll (left +, right -), other joints held
                         (2) while out to the side, set pitch/yaw/elbow/wrists to their home values
                         (3) bring the arms in: shoulder roll to its home value.
Each segment is a cosine ramp whose peak joint speed equals `speed` (rad/s)."""
import json, math, os, numpy as np
HOME_FILE = os.path.expanduser("~/remote_teleop/portal/run/home_pose.json")
L_ROLL, R_ROLL = 1, 8                     # shoulder roll indices in the 14-joint arm vector
_DEFAULT = {"q_home": [-0.0508, 0.3008, 0.2428, -0.2528, 1.2191, -0.1360, -0.3652,
                       -0.0508, -0.3008, -0.2428, -0.2528, -1.2191, -0.1360, 0.3652], "open_roll": 0.9}


def load():
    try:
        h = json.load(open(HOME_FILE))
    except Exception:
        h = _DEFAULT
    return np.asarray(h["q_home"], dtype=float), float(h.get("open_roll", 0.9))


def waypoints(q_now):
    """[open sideways, home shape while open, home] from the current arm pose."""
    q_home, open_roll = load(); q = np.asarray(q_now, dtype=float).copy()
    w1 = q.copy(); w1[L_ROLL] = max(q[L_ROLL], open_roll); w1[R_ROLL] = min(q[R_ROLL], -open_roll)
    w2 = q_home.copy(); w2[L_ROLL] = w1[L_ROLL]; w2[R_ROLL] = w1[R_ROLL]
    return [w1, w2, q_home.copy()]


def plan(q_now, speed):
    """List of (q_from, q_to, duration) cosine segments; tiny segments are skipped."""
    segs, prev = [], np.asarray(q_now, dtype=float).copy()
    for w in waypoints(q_now):
        dist = float(np.max(np.abs(w - prev)))
        if dist > 1e-3:
            segs.append((prev.copy(), w, max(0.8, (math.pi / 2) * dist / speed)))
        prev = w
    return segs


def sample(segs, t):
    """Joint target at time t (s) since the start of the plan; returns (q, done)."""
    for q0, q1, T in segs:
        if t < T:
            s = 0.5 - 0.5 * math.cos(math.pi * t / T); return q0 + (q1 - q0) * s, False
        t -= T
    return (segs[-1][1].copy() if segs else None), True


def total_time(segs):
    return sum(T for _, _, T in segs)
