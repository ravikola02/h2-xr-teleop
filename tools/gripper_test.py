"""Open/close test for ONE Dex1-1 gripper via the existing dex1_1_service (DDS rt/dex1/<side>/cmd).
Slow ramp (1 rad/s), Unitree default gains (kp=5, kd=0.05), targets clamped to [0.3, 5.1] (q=0 closed, 5.4 open).
Aborts (stops publishing -> service brakes the motor) if tracking error > 1 rad for 0.5 s.
Usage: gripper_test.py left|right
"""
import os, sys, time
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_
from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_

side = sys.argv[1]; assert side in ("left", "right")
Q_MIN, Q_MAX, SPEED, KP, KD, RATE = 0.3, 5.1, 1.0, 5.0, 0.05, 100.0
ChannelFactoryInitialize(0, "eth0")
state = {"q": None}
sub = ChannelSubscriber(f"rt/dex1/{side}/state", MotorStates_); sub.Init(lambda m: state.__setitem__("q", m.states[0].q), 10)
pub = ChannelPublisher(f"rt/dex1/{side}/cmd", MotorCmds_); pub.Init()
t = time.time()
while state["q"] is None and time.time() - t < 3: time.sleep(0.01)
if state["q"] is None: print("no gripper state; is dex1_1_service running?"); sys.stdout.flush(); os._exit(1)
q0 = state["q"]; start = min(max(q0, Q_MIN), Q_MAX)
waypoints = [("open", 5.0), ("close", 0.4), ("back to start", start)]
print(f"{side} gripper start q={q0:.3f}", flush=True)
msg = MotorCmds_(cmds=[unitree_go_msg_dds__MotorCmd_()])
c = msg.cmds[0]; c.kp, c.kd, c.dq, c.tau = KP, KD, 0.0, 0.0
target, bad_since, last_print = start, None, 0
try:
    for name, goal in waypoints:
        print(f"-> {name} (q={goal:.2f})", flush=True)
        while True:
            step = SPEED / RATE
            target = goal if abs(goal - target) <= step else target + step * (1 if goal > target else -1)
            c.q = min(max(target, Q_MIN), Q_MAX); pub.Write(msg)
            err = abs(c.q - state["q"])
            bad_since = (bad_since or time.time()) if err > 1.0 else None
            if bad_since and time.time() - bad_since > 0.5:
                raise RuntimeError(f"tracking error {err:.2f} rad for 0.5 s at target {c.q:.2f}, actual {state['q']:.2f}")
            if time.time() - last_print > 0.25:
                print(f"   target {c.q:5.2f}  actual {state['q']:5.2f}", flush=True); last_print = time.time()
            if target == goal and err < 0.15: break
            time.sleep(1.0 / RATE)
        hold = time.time()
        while time.time() - hold < 0.8: pub.Write(msg); time.sleep(1.0 / RATE)
    print(f"DONE: {side} gripper final q={state['q']:.3f}", flush=True)
except Exception as e:
    print(f"ABORTED: {e}", flush=True)
finally:
    print("stopped publishing -> service returns motor to BRAKE", flush=True)
    sys.stdout.flush(); os._exit(0)
