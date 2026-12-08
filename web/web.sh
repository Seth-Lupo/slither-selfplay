#!/bin/bash
# On the GPU node: serve the dashboards (/tmp/slither/rl/web: /sp/ = self-play, /live/ = live fine-tune) on 127.0.0.1:8773.
# Started automatically by sp/launch.sh and live/launch.sh (deployed to /tmp/slither/rl/code/web.sh by scripts/deploy_node.sh).
# View from your laptop:  ssh -J <login-node> -L 8773:localhost:8773 <gpu-node>   then open http://localhost:8773/sp/ or /live/
# Optional public URL: set CF_CONFIG=/path/to/cloudflared/config.yml (your own Cloudflare tunnel, ingress -> http://localhost:8773).
W=/tmp/slither/rl/web; LOG=/tmp/slither/rl/logs; PY=/tmp/slither/mg/venv/bin/python; mkdir -p $W $LOG
( while true; do cd $W && $PY -m http.server 8773 --bind 127.0.0.1 >> $LOG/web.log 2>&1; sleep 5; done ) &
if [ -n "$CF_CONFIG" ]; then
  CF=/tmp/slither/rl/cloudflared
  [ -x $CF ] || { curl -sL -o $CF https://github.com/cloudflare/cloudflared/releases/download/2025.6.1/cloudflared-linux-amd64 && chmod +x $CF; }
  ( while true; do $CF tunnel --config $CF_CONFIG run >> $LOG/tunnel.log 2>&1; sleep 10; done ) &
fi
wait
