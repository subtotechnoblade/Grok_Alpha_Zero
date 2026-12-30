#!/bin/bash
# Train Connect 4 for a fixed number of generations, then score every generation on the dev set.
#   bash Connect4/benchmark/run_all.sh <name> <generations> [first generation to score, default 0]
# The run's settings are the overrides in Connect4/benchmark/runs/<name>.args.
# Rerun the same line to resume a stopped run. Log: tmp/c4_bench/<name>.log
# The test set is only touched by final.sh.
NAME=$1
GENS=$2
FIRST=${3:-0}
SIMS=250
WORKERS=32
source ~/miniconda3/etc/profile.d/conda.sh
conda activate WSL_tensorflow_general
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
RUN=~/grok_runs/connect4_$NAME/Grok_Zero_Train
mkdir -p "$RUN" tmp/c4_bench
ln -sfn "$RUN" Connect4/Grok_Zero_Train
LOG=tmp/c4_bench/$NAME.log
STATUS=tmp/c4_bench/$NAME.status

step() {
    echo "$(date '+%F %T') $1" | tee -a "$STATUS" >> "$LOG"
}

step "start, run folder $(readlink -f Connect4/Grok_Zero_Train), $GENS generations"
python -u -m Connect4.benchmark.train --generations "$GENS" --name "$NAME" $(cat Connect4/benchmark/runs/$NAME.args) \
    --stopping_rule "$GENS generations unless the dev set shows no gain between checkpoints; the last network is the one reported" >> "$LOG" 2>&1
code=$?
step "training exited with $code"
[ $code -ne 0 ] && exit $code

step "scoring generations $FIRST-$GENS on the dev set"
python -u -m Connect4.benchmark.score --run "$RUN" --gens $(seq "$FIRST" "$GENS") --set dev --sims $SIMS --workers $WORKERS --name "$NAME" >> "$LOG" 2>&1
step "all done"
