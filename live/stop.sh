#!/bin/bash
# Stop live play (data stays in /tmp/slither/live; self-play and the web page keep running).
touch /tmp/slither/live5/STOP; for p in $(pgrep -f "([l]ive5/)?code/launch.sh|[l]ive5/code/(live.py|learn.py|brain.py)"); do kill $p; done
for p in $(pgrep -u $USER -f "[c]hrome-headless-shell"); do kill $p 2>/dev/null; done; echo stopped
