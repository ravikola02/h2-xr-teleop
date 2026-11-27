# H2 XR teleop

VR / pass-through teleoperation for the **Unitree H2** humanoid with **Dex1-1 grippers**, running entirely on the robot's
development PC (PC2) — no external workstation. Built on top of the unmodified upstream
[`unitreerobotics/xr_teleoperate`](https://github.com/unitreerobotics/xr_teleoperate) (tested at `7e5026e`, Nov 2026),
which is patched **in memory** by a wrapper; upstream files are never edited.

## What it adds
| | |
|---|---|
| **Delta control** | the robot hand moves by the controller's change since you grab (position + twist), gravity-aligned, heading taken at the grab, pelvis tilt compensated from the IMU; live-tunable scale and EMA smoothing |
| **Grip clutch** | hold a controller's **grip** to move that arm, release to freeze; **index trigger** = gripper (proportional) |
| **Buttons** | **right A** = record start/stop · **right B** = arms to home · left Y = show/hide panel |
| **Safe homing** | box-safe path: open sideways/up (shoulder roll 1.4 rad), shape the arms while out to the side, bring in; home = hands +10 cm up, +10 cm apart each, wrist rolled 90° about the approach axis |
| **Safety** | launch holds the current pose (upstream jumps to zero), joint-speed limit on the commanded trajectory, workspace box (never yanks a holding arm), tracking-loss / stale-headset hold, jump rejection, thumbstick walking + Damp disabled by default, missing gripper never hangs start-up |
| **Single-port pass-through app** | WebXR `immersive-ar` page with an in-view control panel (start services, launch, Home & Start, record, STOP, scale/α/speed, robot camera view); poses stream over the same port |
| **Portal** | HTTPS control page (PIN login), one-button "start robot services", service logs, live status |
| **Data monitor** | separate read-only viewer on its own port: episodes, all 4 cameras, playback, per-frame joint data |
| **Cameras** | binocular head camera (left 5004 \| right 5006, side by side via GStreamer compositor) + two wrist cameras pinned by USB serial |
| **Boot** | systemd units: portal + monitor at boot, head-camera stream + cameras + grippers started automatically (the teleop itself is never auto-launched) |

## Layout
```
portal/teleop_delta.py        wrapper: patches upstream (televuer capture, delta IK law, controller safety, bridge, buttons) and runs it
portal/home_pose.py           shared home pose + homing path;   make_home_pose.py  recompute home by IK (--up --out --roll --open-roll)
portal/portal.py              control portal (aiohttp): services, teleop launch/IPC, /xr app, websocket bridge, head-camera JPEG
portal/xr.html                single-port WebXR pass-through app (three.js, served from portal/static)
portal/index.html, login.html 2D portal + PIN pad
portal/data_monitor.py, monitor.html   separate data monitor (port 8090)
portal/teleimager_h2_portal*.yaml      camera configs (binocular head + wrists; wrists-only fallback)
portal/*.service, robot_services_boot.sh   systemd units + boot script
head_camera_on.py             turns on the H2 head-camera stream (video_hub off, stereo_patch_pc1 on, receiver IP, restart)
home_test.py                  no-VR arm homing test;  tools/gripper_test.py  Dex1 open/close test
install.sh                    self-contained env install (CPU torch, conda pinocchio, params-proto<3)
tests/                        offline tests (control law, clutch, hold, twist, controller, buttons, grippers, end-to-end bridge)
tools/convert_h2_to_lerobot.py   recordings -> LeRobot v3 dataset (per-camera image sizes)
bash_aliases                  h2headcam, h2cam, h2dex, h2grip, h2home, h2teleop, h2params, h2portal ...
```

## Setup on PC2 (192.168.123.162)
```bash
mkdir -p ~/remote_teleop && cd ~/remote_teleop && git clone <this repo> repo && cp -r repo/* .
./install.sh                                          # clones upstream xr_teleoperate + unitree_sdk2_python, builds ./env
curl -L -o portal/static/three.module.min.js https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.min.js
mkdir -p certs && openssl req -x509 -nodes -days 365 -newkey rsa:2048 -keyout certs/key.pem -out certs/cert.pem \
  -subj "/CN=h2-pc2" -addext "subjectAltName=IP:<wifi-ip>,IP:192.168.123.162,IP:127.0.0.1"
env/bin/python portal/make_home_pose.py               # writes portal/run/home_pose.json
sudo cp portal/h2-*.service /etc/systemd/system/ && sudo systemctl daemon-reload && sudo systemctl enable --now h2-portal h2-monitor h2-robot-services
```
The portal creates `portal/access_key` and a 4-digit `portal/pin` on first start.

## Use
Headset browser: `<robot-wifi-ip>:8080` → PIN → **Enter pass-through control** → **Enter pass-through**.
In the panel: Start services → Launch teleop (press twice) → **▶ Home & Start** → hold **grip** to move, **A** to record
an episode (A again saves it), **B** to send the arms home, **STOP** to end (arms home slowly, then control returns to Unitree).
Recordings: `~/remote_teleop/data/<task>/episode_NNNN` (head left/right eye, left/right wrist + joint states/actions);
view them at `http://<robot-wifi-ip>:8090`.

## Notes / known limits
* H2 PC1 is not accessible; the head-camera service `stereo_patch_pc1` must be enabled after every boot (done by the boot unit).
* The left-eye stream drops ~1.1 s every ~4.5 s; the compositor repeats the last left frame (no stalls, but repeated left frames in data).
* Motion mode only by default (balance controller stays on); debug mode needs an explicit "robot is hung" confirmation.
* Hand tracking still uses upstream's vuer page (port 8012); the pass-through app is for controllers.
