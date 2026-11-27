#!/bin/bash
# Start the H2 VR control portal.   ./start_portal.sh          real services
#                                   ./start_portal.sh --dry    dummy processes only (safe test)
cd "$(dirname "$0")" && mkdir -p logs
if pgrep -f "^[^ ]*python[^ ]* [^ ]*remote_teleop/portal/portal.py" >/dev/null; then echo "portal already running"; exit 0; fi
[ "$1" = "--dry" ] && export PORTAL_DRY=1
nohup ~/remote_teleop/env/bin/python ~/remote_teleop/portal/portal.py > logs/portal.log 2>&1 < /dev/null &
sleep 2; head -1 logs/portal.log
WIP=$(ip -4 -o addr show | awk "/wlx/{print \$4}" | cut -d/ -f1 | head -1)
echo "headset: type  ${WIP:-192.168.100.129}:8080   then PIN $(cat pin 2>/dev/null)   (or https://${WIP:-192.168.100.129}:${PORTAL_PORT:-8443}/?key=$(cat access_key))"
