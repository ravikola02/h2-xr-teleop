#!/bin/bash
PAT="^[^ ]*python[^ ]* [^ ]*remote_teleop/portal/data_monitor.py"
pkill -INT -f "$PAT" && { sleep 1; pkill -KILL -f "$PAT" 2>/dev/null; echo "data monitor stopped"; } || echo "data monitor not running"
