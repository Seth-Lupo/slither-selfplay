#!/bin/bash
# On a CPU node: live-play workers for ranks RLO..RLO+NP-1 (2 proxies x PP games each; the policy runs on the GPU node), mirrored to the
# GPU node by sync.py through its hub.   bash launch_cpu.sh RLO NP HUB_URL [PP]      Stop: touch /tmp/slither/live4c/STOP + kill
R=/tmp/slither/live4c; PY=/tmp/slither/harness/.venv/bin/python; RLO=$1; NP=$2; PP=${4:-5}
export LIVE_ROOT=$R HUB=$3 SP_CODE=$R/sp_code HARNESS=/tmp/slither/harness PLAYWRIGHT_BROWSERS_PATH=/tmp/slither/harness/browsers
export SLITHER_RENDER=nogpu SLITHER_DEBUG_DIR=$R/dash/debug WEBLOG=$R/weblog PYTHONUNBUFFERED=1 POLICY_THREADS=2 OMP_NUM_THREADS=2
mkdir -p $R/frag $R/dash/s $R/logs; rm -f $R/STOP
keep() { local name=$1; shift
  ( while [ ! -f $R/STOP ]; do echo "[$(date +%F' '%T)] start $name" >> $R/logs/$name.log
      "$@" >> $R/logs/$name.log 2>&1; echo "[$(date +%F' '%T)] $name exited $?" >> $R/logs/$name.log; sleep 15; done ) & }
keep sync $PY $R/code/sync.py
for r in $(seq $RLO $((RLO + NP - 1))); do keep actor$r $PY $R/code/live.py --rank $r --proxy_lo $((2 * r)) --proxy_hi $((2 * r + 2)) --per_proxy $PP --stagger 3; done
echo "started cpu live: ranks $RLO..$((RLO + NP - 1))"
wait
