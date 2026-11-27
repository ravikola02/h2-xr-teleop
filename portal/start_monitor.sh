#!/bin/bash
# Start the H2 data monitor (separate read-only viewer for recordings).   MONITOR_DATA=<dir> to view another folder
cd "$(dirname "$0")" && mkdir -p logs
PAT="^[^ ]*python[^ ]* [^ ]*remote_teleop/portal/data_monitor.py"
if pgrep -f "$PAT" >/dev/null; then echo "data monitor already running"; else
nohup ~/remote_teleop/env/bin/python ~/remote_teleop/portal/data_monitor.py > logs/monitor.log 2>&1 < /dev/null & sleep 2; fi
WIP=$(ip -4 -o addr show | awk '/wlx/{print $4}' | cut -d/ -f1 | head -1)
echo "data monitor: http://${WIP:-192.168.100.129}:${MONITOR_PORT:-8090}   (PIN $(cat pin 2>/dev/null))"
