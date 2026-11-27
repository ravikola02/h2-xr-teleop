#!/usr/bin/env python3
"""H2 VR control portal: start/stop camera + hand services, launch and drive xr_teleoperate (via its --ipc mode),
and browse recorded episodes (metadata only). Runs on H2 PC2 inside ~/remote_teleop; serves HTTPS for the headset browser.

  ~/remote_teleop/env/bin/python ~/remote_teleop/portal/portal.py            # real
  PORTAL_DRY=1 ~/remote_teleop/env/bin/python ~/remote_teleop/portal/portal.py   # every service = harmless dummy process
"""
import asyncio, json, os, re, secrets, signal, ssl, subprocess, sys, threading, time, urllib.request
from pathlib import Path

import zmq
from aiohttp import web

HOME = Path.home()
R = HOME / "remote_teleop"
PORTAL = R / "portal"
LOGS = PORTAL / "logs"
DATA = Path(os.environ.get("PORTAL_DATA", R / "data"))
TELEOP_DIR = R / "xr_teleoperate" / "teleop"
CERT, KEY = R / "certs" / "cert.pem", R / "certs" / "key.pem"
PORT = int(os.environ.get("PORTAL_PORT", "8443"))
DRY = os.environ.get("PORTAL_DRY") == "1"
PC1_CAM_API = "http://192.168.123.161:9080"
PC2_ROBOT_IP = "192.168.123.162"
LOGS.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

TOKEN_FILE = PORTAL / "access_key"
if not TOKEN_FILE.exists():
    TOKEN_FILE.write_text(secrets.token_urlsafe(12))
    TOKEN_FILE.chmod(0o600)
TOKEN = TOKEN_FILE.read_text().strip()
PIN_FILE = PORTAL / "pin"
if not PIN_FILE.exists():
    PIN_FILE.write_text(f"{secrets.randbelow(10000):04d}")
    PIN_FILE.chmod(0o600)
PIN = PIN_FILE.read_text().strip()
HTTP_PORT = int(os.environ.get("PORTAL_HTTP_PORT", "8080"))   # plain-http helper: redirects to https PORT
LOGIN_FAILS = {"n": 0, "until": 0.0}


def dummy(name):  # dry mode: a process that just logs, so start/stop/status plumbing can be tested safely
    return [sys.executable, "-u", "-c", f"import time\nprint('[dry] {name} running')\nwhile True: time.sleep(1)"]


# ----------------------------------------------------------------------------------------------- services
SERVICES = {
    "camera": dict(
        label="Camera service (existing teleimager v2.0.2; head + both wrist cams)",
        cmd=[str(HOME / "miniconda3/envs/teleimager/bin/teleimager-server"), "--config",
             os.environ.get("PORTAL_CAM_CONFIG", str(PORTAL / "teleimager_h2_portal.yaml"))],
        cwd=str(HOME), env={}, detect="envs/teleimager/bin/teleimager-server"),
    "dex1": dict(
        label="Dex1-1 gripper service (existing ~/dex1_1_service)",
        cmd=[str(HOME / "dex1_1_service/bin/dex1_1_gripper_server")],
        cwd=str(HOME / "dex1_1_service/bin"),
        env={"LD_LIBRARY_PATH": str(HOME / "dex1_1_service/lib")}, detect="dex1_1_gripper_server"),
    "inspire_dfx": dict(
        label="Inspire DFX hand service (existing ~/dfx_inspire_service)",
        cmd=[str(HOME / "dfx_inspire_service/build/inspire_g1"), "--network", "eth0"],
        cwd=str(HOME / "dfx_inspire_service/build"), env={}, detect="dfx_inspire_service/build/inspire_g1"),
    "teleop": dict(label="xr_teleoperate (~/remote_teleop)", cmd=None, cwd=str(TELEOP_DIR),
                   env={"XR_TELEOP_CERT": str(CERT), "XR_TELEOP_KEY": str(KEY)}, detect="teleop_hand_and_arm.py"),
}
PROCS = {}  # name -> Popen we started
CAM_HEAD = {"on": None}  # head camera included in the running camera service (None = unknown/external)


def find_external(pattern):
    """PIDs (not started by us) whose cmdline contains pattern; returns [(pid, user_is_me)]."""
    out, me = [], os.getuid()
    for p in Path("/proc").iterdir():
        if not p.name.isdigit() or int(p.name) == os.getpid():
            continue
        try:
            cmd = (p / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            if pattern in cmd and "portal.py" not in cmd:
                out.append((int(p.name), p.stat().st_uid == me))
        except OSError:
            pass
    return out


def svc_status(name):
    s = SERVICES[name]
    p = PROCS.get(name)
    if p is not None and p.poll() is None:
        return {"state": "running", "pid": p.pid, "owner": "portal"}
    ext = [] if DRY else find_external(s["detect"])
    if ext:
        return {"state": "running", "pid": ext[0][0], "owner": "external" + ("" if ext[0][1] else " (other user / root)")}
    if p is not None:
        return {"state": "exited", "code": p.returncode, "owner": "portal"}
    return {"state": "stopped"}


def log_tail(name, n=12):
    f = LOGS / f"{name}.log"
    if not f.exists():
        return ""
    with open(f, "rb") as fh:
        fh.seek(0, 2); size = fh.tell(); fh.seek(max(0, size - 6000))
        text = fh.read().decode(errors="replace")
    text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text)  # strip ANSI colours
    return "\n".join(text.splitlines()[-n:])


def start_service(name, cmd=None):
    st = svc_status(name)
    if st["state"] == "running":
        return {"ok": False, "msg": f"{name} already running (pid {st['pid']}, {st['owner']})"}
    s = SERVICES[name]
    real = cmd or s["cmd"]
    cmd = dummy(name) if DRY else real
    env = dict(os.environ, PYTHONUNBUFFERED="1", **s["env"])
    log = open(LOGS / f"{name}.log", "ab", buffering=0)
    log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} start: {' '.join(real)}{'  [DRY: dummy process instead]' if DRY else ''}\n".encode())
    PROCS[name] = subprocess.Popen(cmd, cwd=s["cwd"] if not DRY else str(PORTAL), env=env, stdout=log,
                                   stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    return {"ok": True, "msg": f"started {name} (pid {PROCS[name].pid})"}


def stop_service(name, grace=6.0):
    p = PROCS.get(name)
    pid = p.pid if (p is not None and p.poll() is None) else None
    if pid is None:
        st = svc_status(name)
        if st["state"] != "running":
            return {"ok": True, "msg": f"{name} not running"}
        if not st["owner"].startswith("external") or "root" in st["owner"]:
            return {"ok": False, "msg": f"{name} is owned by another user/root (pid {st['pid']}); stop it in its own terminal"}
        pid = st["pid"]
    try:
        pgid = os.getpgid(pid)
    except ProcessLookupError:
        return {"ok": True, "msg": f"{name} already gone"}
    for sig, wait in ((signal.SIGINT, grace), (signal.SIGTERM, 3.0), (signal.SIGKILL, 1.0)):
        try:
            os.killpg(pgid, sig) if (p is not None and p.pid == pid) else os.kill(pid, sig)
        except ProcessLookupError:
            break
        t = time.time()
        while time.time() - t < wait:
            if not Path(f"/proc/{pid}").exists() or (p is not None and p.poll() is not None):
                return {"ok": True, "msg": f"{name} stopped with {sig.name}"}
            time.sleep(0.1)
    return {"ok": True, "msg": f"{name} stopped"}


# ----------------------------------------------------------------------------------------------- teleop IPC
HB = {"state": None, "t": 0.0}


def hb_thread():
    ctx = zmq.Context.instance()
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.SUBSCRIBE, b"")
    sub.setsockopt(zmq.RCVTIMEO, 500)
    sub.connect("ipc://@xr_teleoperate_hb.ipc")
    while True:
        try:
            HB["state"], HB["t"] = sub.recv_json(), time.time()
        except zmq.Again:
            pass
        except Exception:
            time.sleep(0.5)


def ipc_cmd(cmd):
    if DRY:
        return {"status": "ok", "msg": f"[dry] would send {cmd}"}
    ctx = zmq.Context.instance()
    s = ctx.socket(zmq.REQ)
    s.setsockopt(zmq.LINGER, 0); s.setsockopt(zmq.RCVTIMEO, 2000); s.setsockopt(zmq.SNDTIMEO, 2000)
    s.connect("ipc://@xr_teleoperate_data.ipc")
    try:
        s.send_json({"reqid": secrets.randbelow(10**9) + 2, "cmd": cmd})
        return s.recv_json()
    except zmq.Again:
        return {"status": "error", "msg": "teleop IPC did not answer (is teleop running with --ipc?)"}
    finally:
        s.close()


def teleop_cmdline(o):
    ee = o.get("ee", "dex1")
    if ee not in ("dex1", "inspire_dfx", "none"):
        raise ValueError("ee must be dex1, inspire_dfx or none")
    c = [str(R / "env/bin/python"), str(PORTAL / "teleop_delta.py"), "--arm=H2"] + ([] if ee == "none" else [f"--ee={ee}"]) + [
         f"--img-server-ip={PC2_ROBOT_IP}", "--network-interface=eth0", "--headless", "--ipc",
         f"--input-mode={'controller' if o.get('input') == 'controller' else 'hand'}"]
    view = o.get("view", "pass-through")
    if view not in ("pass-through", "ego", "immersive"):
        raise ValueError("view must be pass-through, ego or immersive")
    c.append(f"--display-mode={view}")
    if o.get("mode", "motion") == "motion":
        c.append("--motion")
    if True:   # always launch with the recorder ready: nothing is saved until right A / Record toggles it on
        name = re.sub(r"[^A-Za-z0-9 _.-]", "", o.get("task_name") or "task").strip() or "task"
        c += ["--record", f"--task-dir={DATA}", f"--task-name={name}", f"--task-goal={o.get('task_goal') or ''}"]
    return c


def pc1_camera_api():
    try:
        with urllib.request.urlopen(PC1_CAM_API + "/", timeout=1.5):
            return "up"
    except urllib.error.HTTPError:
        return "up"
    except Exception:
        return "down"


# ----------------------------------------------------------------------------------------------- data (metadata only)
_META_CACHE = {}


def episode_meta(ep: Path):
    key = (str(ep), ep.stat().st_mtime)
    if key in _META_CACHE:
        return _META_CACHE[key]
    m = {"episode": ep.name, "frames": 0, "cameras": [], "size_mb": 0.0, "modified": time.strftime("%Y-%m-%d %H:%M", time.localtime(ep.stat().st_mtime))}
    size, cams, frames = 0, set(), set()
    cd = ep / "colors"
    if cd.is_dir():
        for f in os.scandir(cd):
            size += f.stat().st_size
            mm = re.match(r"(\d+)_(.+)\.jpg$", f.name)
            if mm:
                frames.add(mm.group(1)); cams.add(mm.group(2))
    for sub in ("depths", "audios"):
        if (ep / sub).is_dir():
            size += sum(f.stat().st_size for f in os.scandir(ep / sub))
    j = ep / "data.json"
    if j.exists():
        size += j.stat().st_size
        with open(j, "r", encoding="utf-8", errors="replace") as fh:   # parse only the header: info + text
            head = fh.read(64 * 1024)
        cut = head.find('"data"')
        if cut > 0:
            try:
                hdr = json.loads(head[:cut].rstrip().rstrip(",") + "}")
                info, text = hdr.get("info", {}), hdr.get("text", {})
                m.update(date=info.get("date"), fps=(info.get("image") or {}).get("fps"), goal=text.get("goal"),
                         desc=text.get("desc"))
            except Exception as e:
                m["header_error"] = str(e)[:120]
    m["frames"], m["cameras"], m["size_mb"] = len(frames), sorted(cams), round(size / 1e6, 1)
    if m.get("fps"):
        m["duration_s"] = round(m["frames"] / float(m["fps"]), 1)
    _META_CACHE[key] = m
    return m


def safe_episode(task, ep):
    p = (DATA / task / ep).resolve()
    if DATA.resolve() not in p.parents or not p.is_dir():
        raise web.HTTPNotFound()
    return p


# ----------------------------------------------------------------------------------------------- http
@web.middleware
async def auth(request, handler):
    if request.path in ("/login", "/api/login"):
        return await handler(request)
    key = request.query.get("key") or request.cookies.get("portal_key") or request.headers.get("X-Portal-Key")
    if not secrets.compare_digest(key or "", TOKEN):
        if request.path == "/":
            raise web.HTTPFound("/login")
        return web.Response(status=403, text="403: log in with the PIN at /login")
    resp = await handler(request)
    if request.query.get("key"):
        resp.set_cookie("portal_key", TOKEN, secure=True, httponly=True, samesite="Strict")
    return resp


async def index(request):
    return web.FileResponse(PORTAL / "index.html")


# ------------------------------------------------------------------------------------------------ single-port pass-through app
import socket as _socket
XR_UDP = ("127.0.0.1", 9010)
_udp = _socket.socket(_socket.AF_INET, _socket.SOCK_DGRAM)


def to_teleop(obj):
    try:
        _udp.sendto(json.dumps(obj).encode(), XR_UDP)
    except Exception:
        pass


async def xr_page(request):
    return web.FileResponse(PORTAL / "xr.html", headers={"Cache-Control": "no-store"})


async def static_file(request):
    name = request.match_info["name"]
    f = (PORTAL / "static" / name).resolve()
    if (PORTAL / "static").resolve() not in f.parents or not f.is_file():
        raise web.HTTPNotFound()
    return web.FileResponse(f, headers={"Cache-Control": "max-age=86400"})


async def xr_ws(request):
    """Headset pose/button stream from the pass-through app -> teleop wrapper (UDP, local)."""
    ws = web.WebSocketResponse(heartbeat=10, max_msg_size=1 << 20)
    await ws.prepare(request)
    async for m in ws:
        if m.type == web.WSMsgType.TEXT:
            try:
                to_teleop(json.loads(m.data))
            except Exception:
                pass
        elif m.type == web.WSMsgType.ERROR:
            break
    return ws


async def homestart(request):
    if svc_status("teleop")["state"] != "running":
        return web.json_response({"ok": False, "msg": "launch teleop first"})
    xs = xr_state()
    if not DRY and (not xs or not xs.get("xr_active")):
        return web.json_response({"ok": False, "msg": "VR/pass-through session not live yet"})
    if xs and xs.get("following"):
        return web.json_response({"ok": False, "msg": "already tracking"})
    to_teleop({"type": "cmd", "cmd": "home_start"})
    return web.json_response({"ok": True, "msg": "homing, then tracking starts"})


_HEAD = {"client": None, "err": None}


async def head_jpg(request):
    """Latest side-by-side head-camera JPEG (robot-view panel in the pass-through app)."""
    if svc_status("camera")["state"] != "running":
        raise web.HTTPServiceUnavailable(text="camera service not running")
    def grab():
        if _HEAD["client"] is None:
            from teleimager.client import TeleImageClient
            _HEAD["client"] = TeleImageClient("head_camera", server_host=PC2_ROBOT_IP, zmq_port=55555, request_bgr=False)
        f = _HEAD["client"].get_frame()
        return getattr(f, "jpg", None) if f is not None else None
    try:
        jpg = await asyncio.get_running_loop().run_in_executor(None, grab)
    except Exception as e:
        _HEAD["client"] = None
        raise web.HTTPServiceUnavailable(text=f"head camera: {e}")
    if not jpg:
        raise web.HTTPServiceUnavailable(text="no frame yet")
    return web.Response(body=jpg, content_type="image/jpeg", headers={"Cache-Control": "no-store"})


async def login_page(request):
    return web.FileResponse(PORTAL / "login.html")


async def login(request):
    now = time.time()
    if now < LOGIN_FAILS["until"]:
        return web.json_response({"ok": False, "msg": f"too many tries, wait {int(LOGIN_FAILS['until'] - now)} s"})
    body = await request.json()
    if secrets.compare_digest(str(body.get("pin", "")), PIN):
        LOGIN_FAILS["n"] = 0
        resp = web.json_response({"ok": True})
        resp.set_cookie("portal_key", TOKEN, secure=True, httponly=True, samesite="Strict", max_age=30 * 24 * 3600)
        return resp
    LOGIN_FAILS["n"] += 1
    if LOGIN_FAILS["n"] >= 5:
        LOGIN_FAILS["n"] = 0; LOGIN_FAILS["until"] = now + 30
    return web.json_response({"ok": False, "msg": "wrong PIN"})


async def status(request):
    hb_age = time.time() - HB["t"] if HB["t"] else None
    return web.json_response({
        "dry": DRY, "time": time.strftime("%H:%M:%S"),
        "services": {n: {**svc_status(n), "label": SERVICES[n]["label"], "log": log_tail(n)} for n in SERVICES},
        "teleop_state": HB["state"] if (hb_age is not None and hb_age < 2.0) else None,
        "teleop_live": teleop_live_status(), "teleop_params": read_params(), "grippers": grippers_detected(), "xr": xr_state(),
        "pc1_camera_api": "dry" if DRY else pc1_camera_api(), "camera_head": CAM_HEAD["on"],
        "vr_url_port": 8012, "data_dir": str(DATA),
    })


async def service_action(request):
    name, action = request.match_info["name"], request.match_info["action"]
    if name not in SERVICES or name == "teleop":
        raise web.HTTPNotFound()
    loop = asyncio.get_running_loop()
    if action == "start":
        if name == "camera" and not DRY:
            body = await request.json() if request.can_read_body else {}
            if body.get("point_pc1", True) and body.get("head", True):   # same first step as the existing h2cam alias
                try:
                    urllib.request.urlopen(f"{PC1_CAM_API}/set?ip={PC2_ROBOT_IP}", timeout=3).read()
                except Exception as e:
                    print(f"PC1 camera API: {e}", file=sys.stderr)
            head = bool(body.get("head", True))
            cfgf = PORTAL / ("teleimager_h2_portal.yaml" if head else "teleimager_h2_portal_nohead.yaml")
            cmd = [SERVICES["camera"]["cmd"][0], "--config", os.environ.get("PORTAL_CAM_CONFIG", str(cfgf))]
            r = start_service(name, cmd)
            if r["ok"]:
                CAM_HEAD["on"] = head
            return web.json_response(r)
        if name == "camera" and DRY:
            body = await request.json() if request.can_read_body else {}
            CAM_HEAD["on"] = bool(body.get("head", True))
        r = start_service(name)
    elif action == "stop":
        r = await loop.run_in_executor(None, stop_service, name)
    else:
        raise web.HTTPNotFound()
    return web.json_response(r)


RUNDIR = PORTAL / "run"
PARAMS_FILE = RUNDIR / "teleop_params.json"
PARAM_DEFAULTS = {"control": "delta", "scale": 1.0, "ema_alpha": 0.8, "max_joint_vel": 2.0}
PARAM_LIMITS = {"scale": (0.1, 3.0), "ema_alpha": (0.05, 1.0), "max_joint_vel": (0.1, 6.0)}


def read_params():
    try:
        return json.loads(PARAMS_FILE.read_text())
    except Exception:
        return dict(PARAM_DEFAULTS)


async def teleop_params(request):
    """GET: current delta-control params. POST: update (validated); the running teleop picks them up within 0.5 s."""
    if request.method == "POST":
        body = await request.json()
        p = read_params()
        for k, (lo, hi) in PARAM_LIMITS.items():
            if k in body:
                p[k] = float(min(max(float(body[k]), lo), hi))
        if body.get("control") in ("delta", "absolute"):
            p["control"] = body["control"]
        if "allow_locomotion" in body:
            p["allow_locomotion"] = bool(body["allow_locomotion"])
        if "rotation" in body:
            p["rotation"] = bool(body["rotation"])
        RUNDIR.mkdir(exist_ok=True)
        tmp = PARAMS_FILE.with_suffix(".tmp"); tmp.write_text(json.dumps(p, indent=2)); os.replace(tmp, PARAMS_FILE)
        return web.json_response({"ok": True, "msg": "applied: " + ", ".join(f"{k}={p.get(k)}" for k in ("control", "scale", "ema_alpha", "max_joint_vel")), "params": p})
    return web.json_response(read_params())


def xr_state():
    """Headset-session state published by the running teleop (None if teleop not running / stale)."""
    if svc_status("teleop")["state"] != "running":
        return None
    try:
        st = json.loads((RUNDIR / "xr_state.json").read_text())
        return st if time.time() - st.get("t", 0) < 2.0 else None
    except Exception:
        return None


def teleop_live_status():
    try:
        st = json.loads((RUNDIR / "teleop_status.json").read_text())
        return st if time.time() - st.get("t", 0) < 2.0 else None
    except Exception:
        return None


def grippers_detected():
    """Which Dex1 grippers the running dex1 service detected (parsed from its log of the latest start)."""
    st = svc_status("dex1")
    if st["state"] != "running":
        return None
    try:
        text = (LOGS / "dex1.log").read_text(errors="replace")
        text = text[text.rfind("===== "):] if "===== " in text else text
        return {"left": "Side: left" in text, "right": "Side: right" in text}
    except Exception:
        return {"left": None, "right": None}


async def start_all(request):
    """One button: head-camera stream (if PC1 stereo API is down or the camera isn't running), camera service, Dex1 service."""
    steps = []
    if not DRY and pc1_camera_api() == "down":          # only (re)start the head stream if PC1's stereo API is not up
        r = await headcam_on(request); steps.append("head stream: " + json.loads(r.text)["msg"])
        await asyncio.sleep(5)                            # let the restarted stream settle before the camera server opens it
    if svc_status("camera")["state"] != "running":
        head = DRY or pc1_camera_api() == "up"
        cfgf = PORTAL / ("teleimager_h2_portal.yaml" if head else "teleimager_h2_portal_nohead.yaml")
        cmd = None if DRY else [SERVICES["camera"]["cmd"][0], "--config", str(cfgf)]
        for attempt in range(1, 4):                       # the server exits if a camera fails at start-up: retry
            r = start_service("camera", cmd)
            await asyncio.sleep(0.5 if DRY else 10)
            if svc_status("camera")["state"] == "running":
                break
            await asyncio.sleep(3)
        if r["ok"]: CAM_HEAD["on"] = head
        steps.append(f"camera: {svc_status('camera')['state']} (attempt {attempt})" + ("" if head else " (WITHOUT head camera)"))
    else:
        steps.append("camera: already running")
    if svc_status("dex1")["state"] != "running":
        steps.append("grippers: " + start_service("dex1")["msg"])
    else:
        steps.append("grippers: already running")
    return web.json_response({"ok": True, "msg": " · ".join(steps)})


async def headcam_on(request):
    """Unitree's documented procedure (stereo_patch_pc1 is not auto-started): video_hub off, stereo patch on, set IP, restart."""
    if DRY:
        return web.json_response({"ok": True, "msg": "[dry] would run head_camera_on.py"})
    def run():
        r = subprocess.run([str(R / "env/bin/python"), str(R / "head_camera_on.py")], cwd=str(R),
                           capture_output=True, text=True, timeout=150)
        out = (r.stdout + r.stderr).strip().splitlines()
        (LOGS / "headcam.log").write_text("\n".join(out) + "\n")
        return out
    out = await asyncio.get_running_loop().run_in_executor(None, run)
    video = [l for l in out if "video check" in l]
    return web.json_response({"ok": any("open after" in l for l in out), "msg": (video[-1] if video else out[-1] if out else "no output")})


async def teleop_launch(request):
    o = await request.json()
    mode = o.get("mode", "motion")
    if mode == "motion" and not o.get("confirm_clear"):
        return web.json_response({"ok": False, "msg": "confirm the area around the arms is clear"})
    if mode == "debug" and not o.get("confirm_hung"):
        return web.json_response({"ok": False, "msg": "debug mode turns OFF the balance controller: confirm the robot is hung"})
    if CAM_HEAD["on"] is False and o.get("view", "pass-through") != "pass-through":
        return web.json_response({"ok": False, "msg": "camera service runs WITHOUT the head camera: use pass-through view (or restart the camera service with the head camera)"})
    hand = o.get("ee", "dex1")
    missing = [n for n in (("camera",) if hand == "none" else ("camera", hand)) if svc_status(n)["state"] != "running"]
    if missing and not DRY:
        return web.json_response({"ok": False, "msg": f"start these first: {', '.join(missing)}"})
    try:
        cmd = teleop_cmdline(o)
    except ValueError as e:
        return web.json_response({"ok": False, "msg": str(e)})
    return web.json_response(start_service("teleop", cmd))


async def teleop_cmd(request):
    c = request.match_info["cmd"]
    m = {"follow": "CMD_START", "record": "CMD_RECORD_TOGGLE", "stop": "CMD_STOP"}
    if c not in m:
        raise web.HTTPNotFound()
    if c == "follow" and not DRY:
        xs = xr_state()
        if not xs or not xs.get("xr_active"):
            return web.json_response({"status": "error", "msg": "enter VR or pass-through in the headset first (VR session not active yet)"})
    return web.json_response(await asyncio.get_running_loop().run_in_executor(None, ipc_cmd, m[c]))


async def teleop_kill(request):
    """Emergency path: CMD_STOP (teleop sends arms home, exits), then signals if it is still alive."""
    loop = asyncio.get_running_loop()
    first = await loop.run_in_executor(None, ipc_cmd, "CMD_STOP")
    t = time.time()   # give the arms-home sequence time to finish before any signal
    while not DRY and time.time() - t < 15 and svc_status("teleop")["state"] == "running":
        await asyncio.sleep(0.25)
    if svc_status("teleop")["state"] != "running":
        return web.json_response({"ok": True, "msg": f"teleop exited cleanly after stop ({first.get('status')})"})
    r = await loop.run_in_executor(None, stop_service, "teleop", 4.0)
    waited = "dry mode, no wait" if DRY else "teleop still alive after 15 s"
    return web.json_response({"ok": True, "msg": f"stop sent ({first.get('status')}), {waited}; {r['msg']}"})


async def data_list(request):
    def scan():
        tasks = []
        for t in sorted(p for p in DATA.iterdir() if p.is_dir()):
            eps = sorted(e for e in t.iterdir() if e.is_dir() and e.name.startswith("episode_"))
            tasks.append({"task": t.name, "episodes": [episode_meta(e) for e in eps]})
        return tasks
    return web.json_response({"data_dir": str(DATA), "tasks": await asyncio.get_running_loop().run_in_executor(None, scan)})


async def data_frame(request):
    ep = safe_episode(request.query["task"], request.query["episode"])
    files = sorted(f for f in os.listdir(ep / "colors") if f.endswith(".jpg")) if (ep / "colors").is_dir() else []
    if not files:
        raise web.HTTPNotFound()
    i = min(max(int(request.query.get("i", "0")), 0), len(files) - 1)
    return web.FileResponse(ep / "colors" / files[i])


def main():
    threading.Thread(target=hb_thread, daemon=True).start()
    app = web.Application(middlewares=[auth])
    app.add_routes([web.get("/xr", xr_page), web.get("/static/{name}", static_file), web.get("/ws/xr", xr_ws),
                    web.post("/api/teleop/homestart", homestart), web.get("/api/cam/head.jpg", head_jpg),
                    web.get("/", index), web.get("/login", login_page), web.post("/api/login", login), web.get("/api/status", status),
                    web.post("/api/service/{name}/{action}", service_action),
                    web.post("/api/teleop/launch", teleop_launch), web.post("/api/headcam/on", headcam_on), web.post("/api/startall", start_all),
                    web.get("/api/teleop/params", teleop_params), web.post("/api/teleop/params", teleop_params), web.post("/api/teleop/kill", teleop_kill),
                    web.post("/api/teleop/{cmd}", teleop_cmd),
                    web.get("/api/data", data_list), web.get("/api/data/frame", data_frame)])
    ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    ctx.load_cert_chain(CERT, KEY)
    print(f"H2 portal {'(DRY MODE) ' if DRY else ''}on https://0.0.0.0:{PORT}/  (PIN {PIN}; plain http :{HTTP_PORT} redirects here)", flush=True)

    async def pipe(r, w):
        try:
            while data := await r.read(65536):
                w.write(data); await w.drain()
        except Exception:
            pass
        finally:
            try: w.close()
            except Exception: pass

    async def mux(reader, writer):
        """Port 8080 speaks both: TLS (browser auto-upgraded to https) is proxied to the portal; plain http gets a redirect."""
        try:
            first = await asyncio.wait_for(reader.read(1), 10)
            if first == b"\x16":
                ur, uw = await asyncio.open_connection("127.0.0.1", PORT)
                uw.write(first); await uw.drain()
                await asyncio.gather(pipe(reader, uw), pipe(ur, writer)); return
            head = first + await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 10)
            lines = head.decode(errors="replace").split("\r\n")
            path = lines[0].split(" ")[1] if len(lines[0].split(" ")) > 1 else "/"
            host = next((l.split(":", 1)[1].strip() for l in lines if l.lower().startswith("host:")), "192.168.100.129").split(":")[0]
            writer.write(f"HTTP/1.1 302 Found\r\nLocation: https://{host}:{PORT}{path}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".encode())
            await writer.drain()
        except Exception:
            pass
        finally:
            try: writer.close()
            except Exception: pass

    async def run():
        r = web.AppRunner(app); await r.setup()
        await web.TCPSite(r, "0.0.0.0", PORT, ssl_context=ctx).start()
        await asyncio.start_server(mux, "0.0.0.0", HTTP_PORT)
        await asyncio.Event().wait()
    signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(KeyboardInterrupt))
    try:
        asyncio.run(run())
    except KeyboardInterrupt:      # stop_portal.sh / systemctl stop: clean exit (code 0, so systemd does not restart it)
        print("portal stopped", flush=True); sys.exit(0)


if __name__ == "__main__":
    main()
