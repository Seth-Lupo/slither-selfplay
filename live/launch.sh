#!/bin/bash
# On the GPU node: live5 = the self-play v4 policy fine-tuned in 180 real games (30 processes x 2 proxies x 3), PPO on GPU 3.
# Profiles: meat + survival first (obs.py SWEEP). CPU-node scaling (brain.py, launch_cpu.sh) is parked.
# Self-play keeps running alongside. Dashboard: /live/ on web/web.sh (port 8773). LIVE_INIT / NP override the start policy / actor count.   Stop: bash /tmp/slither/live/code/stop.sh
R=/tmp/slither/live5; PY=/tmp/slither/mg/venv/bin/python
export LIVE_ROOT=$R SP_CODE=/tmp/slither/sp4/code HARNESS=/tmp/slither/harness PLAYWRIGHT_BROWSERS_PATH=/tmp/slither/harness/browsers
export SLITHER_RENDER=nogpu SLITHER_DEBUG_DIR=$R/dash/debug HF_HOME=/tmp/slither/mg/hf_home HF_TOKEN=$(cat /tmp/slither/mg/.hf_token) HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
mkdir -p $R/frag $R/dash/s $R/logs; rm -f $R/STOP
[ -f $R/hub_token ] || (umask 077; head -c 24 /dev/urandom | base64 > $R/hub_token)
[ -f $R/init_policy.pt ] || cp ${LIVE_INIT:-/tmp/slither/sp4/policy.pt} $R/init_policy.pt        # self-play v4 (true-width view)
# v3 (previous live agent) baseline for the dashboard
[ -f $R/dash/baseline.json ] || [ ! -f /tmp/slither/rl2/dash/episodes.jsonl ] || $PY -c "
import json,numpy as np
E=[json.loads(l) for l in open('/tmp/slither/rl2/dash/episodes.jsonl') if l.strip()]; E=[e for e in E if e.get('died')][-2000:]
f=lambda g:[e for e in E if bool(e.get('greedy'))==g]
o={k:dict(n=len(f(g)),surv_med=float(np.median([e['seconds'] for e in f(g)])),best_med=float(np.median([e['best'] for e in f(g)]))) for k,g in (('sample',False),('greedy',True))}
json.dump(o,open('$R/dash/baseline.json','w'));print(o)"
W=/tmp/slither/rl/web; mkdir -p $W/sp $W/live
printf '<meta http-equiv="refresh" content="0; url=live/">' > $W/index.html   # live is the main page (self-play page parked)
cp $R/code/dash/index.html $W/live/index.html; ln -sfn $R/dash $W/live/data
pgrep -f "[h]ttp.server 8773" > /dev/null || setsid nohup bash /tmp/slither/rl/code/web.sh > $R/logs/websh.log 2>&1 < /dev/null &
keep() { local name=$1 gpu=$2; shift 2
  ( while [ ! -f $R/STOP ]; do echo "[$(date +%F' '%T)] start $name" >> $R/logs/$name.log
      CUDA_VISIBLE_DEVICES=$gpu "$@" >> $R/logs/$name.log 2>&1; echo "[$(date +%F' '%T)] $name exited $?" >> $R/logs/$name.log; sleep 15; done ) & }
keep learner 3 $PY $R/code/learn.py
NP=${NP:-30}                                # 30 x 2 proxies x 3 = 180 games (views built on the GPU)
for r in $(seq 0 $((NP - 1))); do keep actor$r $((r % 8)) $PY $R/code/live.py --rank $r --proxy_lo $((2 * r)) --proxy_hi $((2 * r + 2)) --per_proxy 3 --stagger 3; done
echo "started live: logs in $R/logs"
wait
