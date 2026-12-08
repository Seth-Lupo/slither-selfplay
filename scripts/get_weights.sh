#!/bin/bash
# Download checkpoints from Hugging Face into ./weights (same layout as the HF repo; see its README or manifest.json).
#   bash scripts/get_weights.sh              # recommended/ policies: pure self-play + live fine-tuned (~30 MB)
#   bash scripts/get_weights.sh policies     # every policy, no training states (~230 MB)
#   bash scripts/get_weights.sh all          # everything incl. 150 MB training states for resuming (~1.4 GB)
#   bash scripts/get_weights.sh '2_live_finetuned/live5_*/*'    # any glob
cd "$(dirname "$0")/.."
case "${1:-}" in
  "")       INC=(--include "recommended/*" --exclude "*trainstate*" --include "*.md" --include "manifest.json") ;;
  policies) INC=(--exclude "*trainstate*") ;;
  all)      INC=() ;;
  *)        INC=(--include "$1" --include "*.md" --include "manifest.json") ;;
esac
uvx --from huggingface_hub hf download ${HF_WEIGHTS:-mundoamundo/slither-selfplay} "${INC[@]}" --local-dir weights
