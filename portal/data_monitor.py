#!/usr/bin/env python3
"""H2 data monitor: a separate, read-only viewer for recorded teleop episodes (own port, own process).
    ~/remote_teleop/env/bin/python ~/remote_teleop/portal/data_monitor.py      -> http://<robot-ip>:8090  (same PIN as the portal)
Lists tasks/episodes from data.json headers only; the frame viewer loads images on demand; per-frame joint data is parsed
from data.json only when asked for (one episode cached).
"""
import json, os, re, secrets, time
from pathlib import Path
from aiohttp import web

R = Path.home() / "remote_teleop"
PORTAL = R / "portal"
DATA = Path(os.environ.get("MONITOR_DATA", R / "data"))
PORT = int(os.environ.get("MONITOR_PORT", "8090"))
PIN = (PORTAL / "pin").read_text().strip() if (PORTAL / "pin").exists() else f"{secrets.randbelow(10000):04d}"
SESSION = secrets.token_urlsafe(16)          # cookie value for this monitor process
FAILS = {"n": 0, "until": 0.0}
_META, _ITEMS = {}, {"key": None, "items": None}

CAM_LABELS = {4: {"color_0": "Head · left eye", "color_1": "Head · right eye", "color_2": "Left wrist", "color_3": "Right wrist"},
              3: {"color_0": "Head", "color_1": "Left wrist", "color_2": "Right wrist"}}


def episode_meta(ep: Path):
    key = (str(ep), ep.stat().st_mtime)
    if key in _META: return _META[key]
    m = {"episode": ep.name, "frames": 0, "cameras": [], "size_mb": 0.0, "modified": time.strftime("%Y-%m-%d %H:%M", time.localtime(ep.stat().st_mtime))}
    size, cams, frames = 0, set(), set()
    if (ep / "colors").is_dir():
        for f in os.scandir(ep / "colors"):
            size += f.stat().st_size
            mm = re.match(r"(\d+)_(.+)\.jpg$", f.name)
            if mm: frames.add(int(mm.group(1))); cams.add(mm.group(2))
    j = ep / "data.json"
    if j.exists():
        size += j.stat().st_size
        head = open(j, encoding="utf-8", errors="replace").read(64 * 1024)
        cut = head.find('"data"')
        if cut > 0:
            try:
                hdr = json.loads(head[:cut].rstrip().rstrip(",") + "}")
                info, text = hdr.get("info", {}), hdr.get("text", {})
                m.update(date=info.get("date"), fps=(info.get("image") or {}).get("fps"), goal=text.get("goal"), desc=text.get("desc"))
            except Exception:
                pass
    m.update(frames=len(frames), first=min(frames) if frames else 0, last=max(frames) if frames else 0, cameras=sorted(cams),
             size_mb=round(size / 1e6, 1), labels=CAM_LABELS.get(len(cams), {}))
    if m.get("fps"): m["duration_s"] = round(m["frames"] / float(m["fps"]), 1)
    _META[key] = m
    return m


def safe_ep(task, ep):
    p = (DATA / task / ep).resolve()
    if DATA.resolve() not in p.parents or not p.is_dir(): raise web.HTTPNotFound()
    return p


@web.middleware
async def auth(request, handler):
    if request.path in ("/login", "/api/login") or request.cookies.get("monitor") == SESSION:
        return await handler(request)
    if request.path == "/": raise web.HTTPFound("/login")
    return web.Response(status=403, text="log in at /login")


async def login_page(request): return web.FileResponse(PORTAL / "login.html")


async def login(request):
    now = time.time()
    if now < FAILS["until"]: return web.json_response({"ok": False, "msg": f"too many tries, wait {int(FAILS['until'] - now)} s"})
    body = await request.json()
    if secrets.compare_digest(str(body.get("pin", "")), PIN):
        FAILS["n"] = 0; r = web.json_response({"ok": True}); r.set_cookie("monitor", SESSION, httponly=True, samesite="Strict", max_age=30 * 24 * 3600); return r
    FAILS["n"] += 1
    if FAILS["n"] >= 5: FAILS["n"] = 0; FAILS["until"] = now + 30
    return web.json_response({"ok": False, "msg": "wrong PIN"})


async def index(request): return web.FileResponse(PORTAL / "monitor.html")


async def episodes(request):
    tasks = []
    if DATA.exists():
        for t in sorted(p for p in DATA.iterdir() if p.is_dir()):
            eps = sorted(e for e in t.iterdir() if e.is_dir() and e.name.startswith("episode_"))
            tasks.append({"task": t.name, "episodes": [episode_meta(e) for e in eps]})
    return web.json_response({"data_dir": str(DATA), "tasks": tasks})


async def frame(request):
    ep = safe_ep(request.query["task"], request.query["episode"])
    cam = re.sub(r"[^A-Za-z0-9_]", "", request.query.get("cam", "color_0"))
    f = ep / "colors" / f"{int(request.query.get('i', 0)):06d}_{cam}.jpg"
    if not f.exists(): raise web.HTTPNotFound()
    return web.FileResponse(f, headers={"Cache-Control": "max-age=3600"})


async def item(request):
    """Per-frame states/actions (parses this episode's data.json once, keeps one episode cached)."""
    ep = safe_ep(request.query["task"], request.query["episode"]); key = (str(ep), (ep / "data.json").stat().st_mtime)
    if _ITEMS["key"] != key:
        try:
            _ITEMS["items"] = json.load(open(ep / "data.json")).get("data", []); _ITEMS["key"] = key
        except Exception as e:
            return web.json_response({"error": f"data.json not readable yet ({e}); is the episode still being written?"})
    items = _ITEMS["items"]; i = int(request.query.get("i", 0))
    it = next((x for x in items if x.get("idx") == i), items[i] if 0 <= i < len(items) else None)
    if it is None: return web.json_response({"error": "no such frame"})
    return web.json_response({k: v for k, v in it.items() if k not in ("colors", "depths", "audios")})


def main():
    app = web.Application(middlewares=[auth])
    app.add_routes([web.get("/", index), web.get("/login", login_page), web.post("/api/login", login),
                    web.get("/api/episodes", episodes), web.get("/api/frame", frame), web.get("/api/item", item)])
    print(f"H2 data monitor on http://0.0.0.0:{PORT}/  (PIN {PIN}; data {DATA})", flush=True)
    web.run_app(app, host="0.0.0.0", port=PORT, print=None)


if __name__ == "__main__":
    main()
