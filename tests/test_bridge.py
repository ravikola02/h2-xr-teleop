"""End-to-end (no robot motion): portal websocket -> UDP -> wrapper bridge -> REAL televuer shared memory; Home & Start."""
import os, sys, time, json, ssl, asyncio, threading, types, numpy as np
os.environ["XR_TELEOP_CERT"] = os.path.expanduser("~/remote_teleop/certs/cert.pem"); os.environ["XR_TELEOP_KEY"] = os.path.expanduser("~/remote_teleop/certs/key.pem")
sys.path.insert(0, os.path.expanduser("~/remote_teleop/portal"))
import teleop_delta as td
from televuer import TeleVuerWrapper
import aiohttp
ok = lambda c, m: print(("PASS  " if c else "FAIL  ") + m, flush=True)
tvw = TeleVuerWrapper(use_hand_tracking=False, binocular=False, img_shape=[448, 1088], display_mode="pass-through", zmq=False, webrtc=False,
                      webrtc_url="https://127.0.0.1:60001/offer", arm_reference_mode="head_yaw")
time.sleep(3)
g = {"tv_wrapper": tvw, "STOP": False, "READY": True, "START": False}
threading.Thread(target=td._xr_bridge, args=(g,), daemon=True).start()
threading.Thread(target=td._grip_autostart, args=(g,), daemon=True).start()
def cm(M): return np.asarray(M, float).reshape(16, order="F").tolist()
head = np.eye(4); head[:3, 3] = [0.1, 1.6, -0.2]
L = np.eye(4); L[:3, 3] = [-0.2, 1.1, -0.4]; Rr = np.eye(4); Rr[:3, 3] = [0.2, 1.1, -0.4]
st = lambda sq, tv: {"trigger": tv > 0.5, "triggerValue": tv, "squeeze": sq, "squeezeValue": 1.0 if sq else 0.0, "thumbstick": False,
                     "thumbstickValue": [0, 0], "aButton": False, "bButton": False}
K = open(os.path.expanduser("~/remote_teleop/portal/access_key")).read().strip()
async def send_ws(n, jitter=True):
    ctx = ssl.create_default_context(); ctx.check_hostname = False; ctx.verify_mode = ssl.CERT_NONE
    async with aiohttp.ClientSession() as s:
        async with s.ws_connect(f"wss://127.0.0.1:8443/ws/xr?key={K}", ssl=ctx) as ws:
            for i in range(n):
                h = head.copy(); h[0, 3] += 1e-4 * i if jitter else 0
                await ws.send_str(json.dumps({"type": "pose", "head": cm(h), "left": cm(L), "right": cm(Rr), "leftState": st(True, 0.5), "rightState": st(False, 0.0)}))
                await asyncio.sleep(0.016)
asyncio.run(send_ws(60))
tv = tvw.tvuer
ok(np.allclose(tv.left_arm_pose, L) and np.allclose(tv.right_arm_pose, Rr), "controller poses arrived in televuer shared memory (via portal websocket)")
ok(abs(tv.head_pose[1, 3] - 1.6) < 1e-3, f"head pose arrived (height {tv.head_pose[1, 3]:.2f} m)")
d = tvw.get_tele_data()
ok(d.left_ctrl_squeeze and not d.right_ctrl_squeeze, "grips: left held, right released")
ok(abs(d.left_ctrl_triggerValue - 6.0) < 1e-6, f"half trigger pull -> gripper value {d.left_ctrl_triggerValue} (proportional)")
ok(td.Shared.valid["left"] and td.Shared.valid["right"] and td.Shared.head_valid, "tracking valid for both controllers + head")
# Home & Start with a fake arm (robot follows target perfectly)
class FakeArm:
    def __init__(s): s.q = np.full(14, 0.5); s.q_target = s.q.copy(); s.tauff_target = np.zeros(14); s.ctrl_lock = threading.Lock()
    def get_current_dual_arm_q(s): return s.q.copy()
fa = FakeArm(); g["arm_ctrl"] = fa; stop = threading.Event()
def follow():
    while not stop.is_set():
        with fa.ctrl_lock: fa.q = fa.q_target.copy()
        time.sleep(0.005)
threading.Thread(target=follow, daemon=True).start()
async def keep_head(sec):     # keep the VR session 'live' (head updating) while homing
    ctx = ssl.create_default_context(); ctx.check_hostname = False; ctx.verify_mode = ssl.CERT_NONE
    async with aiohttp.ClientSession() as s:
        async with s.ws_connect(f"wss://127.0.0.1:8443/ws/xr?key={K}", ssl=ctx) as ws:
            r = await s.post("https://127.0.0.1:8443/api/teleop/homestart?key=" + K, ssl=ctx); print("      portal homestart:", (await r.json()).get("msg"))
            t0 = time.time(); i = 0
            while time.time() - t0 < sec:
                h = head.copy(); h[0, 3] += 1e-4 * (i % 50); i += 1
                await ws.send_str(json.dumps({"type": "pose", "head": cm(h), "left": cm(L), "right": cm(Rr), "leftState": st(False, 0), "rightState": st(False, 0)}))
                await asyncio.sleep(0.016)
td._CMD["home_start"] = True        # same as the portal would send (portal refuses here: teleop service not running under portal)
asyncio.run(keep_head(30))
stop.set()
ok(np.max(np.abs(fa.q - np.asarray(td.home_pose.load()[0]))) < 1e-6, f"Home & Start: arms at new home (err {np.max(np.abs(fa.q - np.asarray(td.home_pose.load()[0]))):.4f})")
ok(g["START"] is True, "after homing: tracking START set")
g["STOP"] = True
import multiprocessing as _mp
for _c in _mp.active_children(): _c.kill()
os._exit(0)
