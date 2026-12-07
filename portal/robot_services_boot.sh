#!/bin/bash
# Boot-time "Start robot services": wait for the portal and PC1, turn on the head-camera stream (stereo patch, not
# auto-started by Unitree), then start cameras + grippers. Never launches the teleop (that takes over the arms).
K=$(cat /home/unitree/remote_teleop/portal/access_key); B=https://127.0.0.1:8443; C="curl -sk --max-time 330 -H X-Portal-Key:$K -H Content-Type:application/json"
log() { echo "$(date +%T) $*"; }
for i in $(seq 1 60); do $C $B/api/status >/dev/null 2>&1 && break; sleep 5; done
log "portal up"
for i in $(seq 1 30); do       # PC1 services can take a while after power-on
    r=$($C -X POST $B/api/headcam/on 2>/dev/null); log "head stream: $r"
    echo "$r" | grep -q '"ok": true' && break; sleep 10
done
sleep 5                        # let the head stream settle
log "start all: $($C -X POST $B/api/startall)"
