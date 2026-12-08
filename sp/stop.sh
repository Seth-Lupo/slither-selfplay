#!/bin/bash
# Stop self-play (keeps ckpt.pt and dash/; the public dashboard keeps running).
touch ${SP_ROOT:-/tmp/slither/sp4}/STOP; for p in $(pgrep -f "[s]p4?/code/launch.sh|[t]orchrun|[t]rain.py"); do kill $p; done; echo stopped
