#!/bin/bash
# Run ON the GPU node, inside your Slurm job, from a clone of this repo:   bash scripts/deploy_node.sh
# Puts the code where the launch scripts expect it (node-local /tmp is wiped with the job, so rerun after a new allocation),
# builds the Python env, installs headless Chromium, and downloads the starting weights from Hugging Face.
#   /tmp/slither/sp4/code     <- sp/        (self-play)            /tmp/slither/sp/init_selfplay_v3_u683.pt <- default SP_INIT (v4 recipe)
#   /tmp/slither/live5/code   <- live/      (real-server PPO)      /tmp/slither/sp4/policy.pt <- recommended/selfplay_pretrained.pt (default live init)
#   /tmp/slither/harness      <- harness/   (browser env)          /tmp/slither/rl/code/web.sh     <- web/web.sh (dashboards)
#   /tmp/slither/mg/venv      Python 3.11 + torch (the launch scripts use this interpreter)
# Code-only redeploy after edits (skips env + weights):   CODE_ONLY=1 bash scripts/deploy_node.sh
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd); T=/tmp/slither; HF=${HF_WEIGHTS:-mundoamundo/slither-selfplay}
mkdir -p $T/sp4/code $T/live5/code $T/harness $T/rl/code $T/rl/logs $T/rl/web $T/sp $T/mg
rsync -a --exclude __pycache__ $REPO/sp/ $T/sp4/code/
rsync -a --exclude __pycache__ $REPO/live/ $T/live5/code/
rsync -a --exclude __pycache__ --exclude .venv --exclude browsers $REPO/harness/ $T/harness/
cp $REPO/web/web.sh $T/rl/code/web.sh
echo "code deployed"
[ -n "${CODE_ONLY:-}" ] && exit 0

export PLAYWRIGHT_BROWSERS_PATH=$T/harness/browsers UV_CACHE_DIR=$T/uvcache
source /etc/profile.d/modules.sh 2>/dev/null || true; module load uv 2>/dev/null || true
command -v uv > /dev/null || { pip install --user -q uv && export PATH=$HOME/.local/bin:$PATH; }
PY=$T/mg/venv/bin/python
[ -x $PY ] || uv venv -q $T/mg/venv --python 3.11
uv pip install -q -p $PY "torch==2.9.1" --index-url https://download.pytorch.org/whl/cu128
uv pip install -q -p $PY numpy pillow scipy huggingface_hub playwright
$T/mg/venv/bin/playwright install chromium-headless-shell 2>&1 | tail -1
ldd $T/harness/browsers/chromium_headless_shell-*/chrome-*/chrome-headless-shell 2>/dev/null | grep "not found" || echo "chromium libs ok"
[ -f $T/mg/.hf_token ] || (umask 077; printf '%s' "${HF_TOKEN:-}" > $T/mg/.hf_token)   # only needed for HF backups (HF_BUCKET)

$PY - <<PYEOF
import shutil
from huggingface_hub import hf_hub_download as get
for src, dst in [("1_selfplay_pretrained/v3_old_view/selfplay_v3_u683.pt", "$T/sp/init_selfplay_v3_u683.pt"), ("recommended/selfplay_pretrained.pt", "$T/sp4/policy.pt")]:
    shutil.copy(get("$HF", src), dst); print("weights:", src, "->", dst)
PYEOF
curl -s -o /dev/null -w "slither.io reachable: HTTP %{http_code}\n" --max-time 10 http://slither.io/ || echo "slither.io NOT reachable from this node"
[ -f $T/proxies.txt ] && echo "proxies: $(grep -cv '^#' $T/proxies.txt) in $T/proxies.txt" || echo "NOTE: put your proxy list in $T/proxies.txt before live/launch.sh (format: README)"
echo "ready.  self-play: bash $T/sp4/code/launch.sh     live: bash $T/live5/code/launch.sh"
