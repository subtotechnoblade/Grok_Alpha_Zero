#!/bin/bash
# Train Connect 4 in blocks of generations. After each block, score its generations on the dev set and apply the stopping rule.
#   bash Connect4/benchmark/run_staged.sh <name> <generations> [block size, default 5]
# The run's settings are the overrides in Connect4/benchmark/runs/<name>.args.
# Rerun the same line to resume a stopped run. Log: tmp/c4_bench/<name>.log
# The test set is only touched by final.sh.
NAME=$1
GENS=$2
STEP=${3:-5}
SIMS=250
WORKERS=32
RULE="at most $GENS generations; from generation 15, stop when two blocks of $STEP generations in a row set no new best mean dev accuracy (network-only or search); the last network is the one reported"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate WSL_tensorflow_general
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
RUN=~/grok_runs/connect4_$NAME/Grok_Zero_Train
mkdir -p "$RUN" tmp/c4_bench
ln -sfn "$RUN" Connect4/Grok_Zero_Train
LOG=tmp/c4_bench/$NAME.log
STATUS=tmp/c4_bench/$NAME.status
SCORES=Connect4/benchmark/results/$NAME/dev_sims$SIMS

step() {
    echo "$(date '+%F %T') $1" | tee -a "$STATUS" >> "$LOG"
}

step "start, run folder $(readlink -f Connect4/Grok_Zero_Train), up to $GENS generations in blocks of $STEP"
DONE=0
while [ "$DONE" -lt "$GENS" ]; do
    NEXT=$((DONE + STEP))
    [ "$NEXT" -gt "$GENS" ] && NEXT=$GENS
    if [ ! -f "$RUN/$NEXT/TRT_cache/model_ctx.onnx" ]; then
        step "training to generation $NEXT"
        python -u -m Connect4.benchmark.train --generations "$NEXT" --name "$NAME" $(cat Connect4/benchmark/runs/$NAME.args) \
            --stopping_rule "$RULE" >> "$LOG" 2>&1
        code=$?
        step "training exited with $code"
        [ $code -ne 0 ] && exit $code
    fi
    FIRST=$((DONE + 1))
    [ "$DONE" -eq 0 ] && FIRST=0
    TODO=""
    for g in $(seq "$FIRST" "$NEXT"); do
        [ -f "$SCORES/gen_$g.json" ] || TODO="$TODO $g"
    done
    if [ -n "$TODO" ]; then
        step "scoring generations$TODO on the dev set"
        python -u -m Connect4.benchmark.score --run "$RUN" --gens $TODO --set dev --sims $SIMS --workers $WORKERS --name "$NAME" >> "$LOG" 2>&1
        code=$?
        [ $code -ne 0 ] && step "scoring exited with $code" && exit $code
    fi
    VERDICT=$(python -m Connect4.benchmark.stop_check --name "$NAME" --step "$STEP" --upto "$NEXT" --sims $SIMS)
    code=$?
    step "$VERDICT"
    [ $code -eq 3 ] && step "stopped by the rule at generation $NEXT" && exit 0
    [ $code -ne 0 ] && step "stop check failed with $code" && exit $code
    DONE=$NEXT
done
step "all done"
