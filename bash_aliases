# H2 teleop commands (updated 2026-11-28). Everything lives in ~/remote_teleop; originals in ~/.config untouched.
RT=~/remote_teleop
RTPY=$RT/env/bin/python

# 1. head-camera stream: video_hub OFF, stereo_patch_pc1 ON, receiver IP = PC2, restart (needed once after every boot)
alias h2headcam='$RTPY $RT/head_camera_on.py'
alias h2headcam-off='$RTPY $RT/head_camera_on.py --off'

# 2. camera service (existing teleimager v2.0.2): binocular head [left|right] + both wrist cams (JR0002 L, JR0001 R)
#    h2cam-nohead: wrist cams only (use pass-through view)
alias h2cam='~/miniconda3/envs/teleimager/bin/teleimager-server --config $RT/portal/teleimager_h2_portal.yaml'
alias h2cam-nohead='~/miniconda3/envs/teleimager/bin/teleimager-server --config $RT/portal/teleimager_h2_portal_nohead.yaml'
alias h2camtest='(cd $RT/dry_test && $RTPY cam3_test.py 2>&1 | grep -E "^RESULT|config from|disabled|Error")'

# 3. Dex1-1 gripper service (serial ports are world-writable, no sudo needed); gripper test: h2grip left|right
alias h2dex='(cd ~/dex1_1_service/bin && LD_LIBRARY_PATH=~/dex1_1_service/lib ./dex1_1_gripper_server)'
alias h2grip='$RTPY $RT/dry_test/gripper_test.py'

# 4. arm homing test, no VR (motion mode, eases to home at 0.3 rad/s): h2home [--speed 0.2] [--hold 10]
alias h2home='(cd $RT/xr_teleoperate/teleop && $RTPY $RT/home_test.py)'

# 5. delta teleop, keyboard control in this terminal: r = start following, s = record start/stop, q = quit (homes slowly)
#    defaults: H2, dex1, motion mode, pass-through view; extra args pass through, e.g.
#    h2teleop --record --task-name "pick cube"      h2teleop --display-mode=ego      h2teleop --ee=inspire_dfx
h2teleop() {
    (cd $RT/xr_teleoperate/teleop && XR_TELEOP_CERT=$RT/certs/cert.pem XR_TELEOP_KEY=$RT/certs/key.pem \
     $RTPY $RT/portal/teleop_delta.py --arm=H2 --ee=dex1 --img-server-ip=192.168.123.162 --network-interface=eth0 \
       --headless --motion --display-mode=pass-through --record --task-dir=$RT/data --task-name=task "$@")
}

# delta params (live while teleop runs): h2params            -> show
#                                        h2params scale=0.5 alpha=0.8 vel=1.0 control=delta
h2params() {
    $RTPY - "$@" <<'PYEOF'
import json, os, sys
f = os.path.expanduser("~/remote_teleop/portal/run/teleop_params.json")
p = json.load(open(f)) if os.path.exists(f) else {"control": "delta", "scale": 1.0, "ema_alpha": 0.8, "max_joint_vel": 2.0}
keys = {"scale": ("scale", 0.1, 3.0), "alpha": ("ema_alpha", 0.05, 1.0), "vel": ("max_joint_vel", 0.1, 6.0)}
for a in sys.argv[1:]:
    k, _, v = a.partition("=")
    if k == "control" and v in ("delta", "absolute"): p["control"] = v
    elif k in keys: n, lo, hi = keys[k]; p[n] = min(max(float(v), lo), hi)
    else: sys.exit(f"unknown setting {a!r}; use scale= alpha= vel= control=delta|absolute")
if len(sys.argv) > 1:
    os.makedirs(os.path.dirname(f), exist_ok=True); json.dump(p, open(f + ".tmp", "w"), indent=2); os.replace(f + ".tmp", f)
print({k: p.get(k) for k in ("control", "scale", "ema_alpha", "max_joint_vel")})
PYEOF
}

# 6. VR portal (buttons for all of the above): headset https://192.168.100.129:8443/?key=$(cat ~/remote_teleop/portal/access_key)
alias h2portal='$RT/portal/start_portal.sh'
alias h2portal-stop='$RT/portal/stop_portal.sh'

# delta teleop WITHOUT a hand (arms only) - use while a gripper is not responding (dex1 teleop waits for BOTH grippers)
h2teleop-arms() {
    (cd $RT/xr_teleoperate/teleop && XR_TELEOP_CERT=$RT/certs/cert.pem XR_TELEOP_KEY=$RT/certs/key.pem \
     $RTPY $RT/portal/teleop_delta.py --arm=H2 --img-server-ip=192.168.123.162 --network-interface=eth0 \
       --headless --motion --display-mode=pass-through --record --task-dir=$RT/data --task-name=task "$@")
}
