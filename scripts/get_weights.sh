#!/bin/bash
# Download checkpoints from Hugging Face into ./weights (same layout as the HF repo). Needs uv (or: pip install huggingface_hub).
#   bash scripts/get_weights.sh                    # just the policies (~200 MB): every policy*.pt / live*.pt + notes
#   bash scripts/get_weights.sh all                # everything incl. 150 MB optimizer+league checkpoints (~1.4 GB)
#   bash scripts/get_weights.sh 'live/live5/*'     # any glob
cd "$(dirname "$0")/.."
case "${1:-}" in
  "")  INC=(--include "*policy*.pt" --include "live/*/live*.pt" --include "*.json" --include "*.md") ;;
  all) INC=() ;;
  *)   INC=(--include "$1") ;;
esac
uvx --from huggingface_hub hf download ${HF_WEIGHTS:-mundoamundo/slither-selfplay} "${INC[@]}" --local-dir weights
