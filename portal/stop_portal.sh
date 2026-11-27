#!/bin/bash
# Stops the portal web server only; services it started keep running (stop them from the page first).
PAT="^[^ ]*python[^ ]* [^ ]*remote_teleop/portal/portal.py"
pgrep -f "$PAT" >/dev/null || { echo "portal not running"; exit 0; }
pkill -INT -f "$PAT"
for i in $(seq 1 30); do pgrep -f "$PAT" >/dev/null || { echo "portal stopped"; exit 0; }; sleep 0.2; done
pkill -TERM -f "$PAT"; sleep 1
pgrep -f "$PAT" >/dev/null && { pkill -KILL -f "$PAT"; echo "portal killed"; } || echo "portal stopped"
