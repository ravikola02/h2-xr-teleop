"""READ-ONLY: list Unitree robot services and their status via RobotStateClient.ServiceList (no switching)."""
import os, sys
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.go2.robot_state.robot_state_client import RobotStateClient
ChannelFactoryInitialize(0, "eth0")
c = RobotStateClient(); c.SetTimeout(5.0); c.Init()
code, lst = c.ServiceList()
print("ServiceList code:", code, flush=True)
for s in (lst or []):
    print(f"  {s.name:32s} status={s.status} protect={s.protect}", flush=True)
sys.stdout.flush(); os._exit(0)
