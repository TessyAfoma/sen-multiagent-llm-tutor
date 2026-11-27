#!/usr/bin/env bash
# reproduce_calibrated.sh - re-run every Section 3.5 analysis (Table 8) offline.
#
# Replays the stored model responses, so no API key or model calls are needed.
# Runs: 5 configurations x 5 seeds x 2 response sets (calibrated learner), label draws 1-4,
# and the original combined-configuration learner (registered and corrected, 5 seeds),
# then rebuilds outputs/calibrated/SUMMARY_step3.csv and TABLE8_pooled.csv.
# Usage:  bash reproduce_calibrated.sh [parallel_jobs]   (default 4; about 8-10 minutes on a laptop)
set -euo pipefail
cd "$(dirname "$0")"
JOBS="${1:-4}"
SEEDS="42 43 44 45 46"
CONFIGS=("--epsilon 0 --rounds 2" "--epsilon 0 --rounds 20" "--epsilon 0 --rounds 20 --intent-state"
         "--epsilon 0.2 --rounds 20" "--epsilon 0.2 --rounds 20 --intent-state")
{
  for rs in 1 2; do for cfg in "${CONFIGS[@]}"; do for s in $SEEDS; do
    echo "--learner calibrated --reply-set $rs $cfg --seeds $s"; done; done; done
  for d in 1 2 3 4; do for s in $SEEDS; do
    echo "--learner calibrated --epsilon 0.2 --rounds 20 --intent-state --label-draw $d --seeds $s"; done; done
  for s in $SEEDS; do
    echo "--learner r3combined --epsilon 0 --rounds 2 --seeds $s"
    echo "--learner r3combined --epsilon 0.2 --rounds 20 --intent-state --seeds $s"; done
} | xargs -P "$JOBS" -L 1 python run_calibrated_corrected.py > /dev/null
python summarise_calibrated.py > /dev/null
python pooled_calibrated.py
echo "Done: outputs/calibrated/SUMMARY_step3.csv, outputs/calibrated/TABLE8_pooled.csv"
