"""Offline test of the Dex1 gripper-wait patch with fake subscribers (no DDS)."""
import os, sys, threading, time, types
sys.path.insert(0, os.path.expanduser("~/remote_teleop/portal"))
import teleop_delta as td
from multiprocessing import Value
ok = lambda c, m: print(("PASS  " if c else "FAIL  ") + m, flush=True)
class Msg:
    def __init__(s, q): s.states = [types.SimpleNamespace(q=q)]
def run(left, right, wait):
    o = types.SimpleNamespace(gripper_sub_ready=False, left_gripper_state_value=Value("d", 0.0), right_gripper_state_value=Value("d", 0.0),
        LeftGripperState_subscriber=types.SimpleNamespace(Read=lambda: Msg(3.8) if left else None),
        RightGripperState_subscriber=types.SimpleNamespace(Read=lambda: Msg(0.3) if right else None))
    threading.Thread(target=td._dex1_subscribe, args=(o,), daemon=True).start()
    t = time.time()
    while not o.gripper_sub_ready and time.time() - t < wait: time.sleep(0.01)
    return o.gripper_sub_ready, round(time.time() - t, 1), o.left_gripper_state_value.value
r, dt, lq = run(True, True, 2);   ok(r and dt < 0.5, f"both grippers: ready immediately ({dt}s)")
r, dt, lq = run(True, False, 6);  ok(r and 2.8 < dt < 4, f"right missing: continues after {dt}s with left (q={lq})")
r, dt, lq = run(False, False, 12); ok(r and 9.8 < dt < 11, f"none: continues arms-only after {dt}s (no hang)")
os._exit(0)
