#!/usr/bin/env python3
"""Turn on the H2 head-camera stream to PC2 (Unitree's documented procedure, H2 'Bilateral Data Stream Acquisition'):
   video_hub OFF (conflicts) -> stereo_patch_pc1 ON -> set receiver IP via PC1 :9080 -> restart stereo_patch_pc1 -> verify UDP.
stereo_patch_pc1 is not auto-started by Unitree, so run this after every robot boot.  --off reverts (stereo off, video_hub on).
"""
import os, socket, sys, time, urllib.request
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.go2.robot_state.robot_state_client import RobotStateClient

PC1, RECEIVER = "192.168.123.161", os.environ.get("HEAD_CAM_RECEIVER", "192.168.123.162")
ChannelFactoryInitialize(0, "eth0")
c = RobotStateClient(); c.SetTimeout(10.0); c.Init()

def status(name):
    code, lst = c.ServiceList()
    return {s.name: s.status for s in (lst or [])}.get(name, "missing")
def switch(name, on):
    code = c.ServiceSwitch(name, on)
    code = code[0] if isinstance(code, tuple) else code
    print(f"  ServiceSwitch({name}, {on}) -> code {code}", flush=True)
def wait_port(p, sec):
    t = time.time()
    while time.time() - t < sec:
        try: socket.create_connection((PC1, p), 1.0).close(); return round(time.time() - t, 1)
        except OSError: time.sleep(0.5)
    return None
def udp(port, sec=3.0):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("0.0.0.0", port)); s.settimeout(0.3); n = 0; t = time.time()
    while time.time() - t < sec:
        try: s.recvfrom(65535); n += 1
        except socket.timeout: pass
    s.close(); return n

if "--off" in sys.argv:
    switch("stereo_patch_pc1", False); time.sleep(2); switch("video_hub", True); time.sleep(2)
    print("stereo_patch_pc1:", status("stereo_patch_pc1"), " video_hub:", status("video_hub"), "(0 = running)")
    sys.stdout.flush(); os._exit(0)

print("before: stereo_patch_pc1 =", status("stereo_patch_pc1"), " video_hub =", status("video_hub"), "(0 = running, 1 = stopped)", flush=True)
print("1) video_hub OFF", flush=True); switch("video_hub", False); time.sleep(3)
print("   video_hub =", status("video_hub"), flush=True)
print("2) stereo_patch_pc1 ON", flush=True); switch("stereo_patch_pc1", True)
dt = wait_port(9080, 30); print(f"   port 9080: {'open after %ss' % dt if dt is not None else 'still closed after 30 s'}; stereo_patch_pc1 =", status("stereo_patch_pc1"), flush=True)
if dt is None:
    print("stopping here: the stereo service did not open its API."); sys.stdout.flush(); os._exit(1)
print(f"3) set receiver IP -> {RECEIVER}", flush=True)
try: print("   reply:", urllib.request.urlopen(f"http://{PC1}:9080/set?ip={RECEIVER}", timeout=5).read()[:200], flush=True)
except Exception as e: print("   set failed:", e, flush=True)
print("4) restart stereo_patch_pc1 so the IP takes effect", flush=True)
switch("stereo_patch_pc1", False); time.sleep(3); switch("stereo_patch_pc1", True)
dt = wait_port(9080, 30); print(f"   port 9080: {'open after %ss' % dt if dt is not None else 'closed'}", flush=True)
time.sleep(3)
print("5) video check on PC2:", {p: udp(p, 2.0) for p in (5002, 5004, 5006)}, "packets in 2 s per port", flush=True)
print("after: stereo_patch_pc1 =", status("stereo_patch_pc1"), " video_hub =", status("video_hub"), flush=True)
sys.stdout.flush(); os._exit(0)
