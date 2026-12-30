#!/bin/bash
# The one look at the test set: score generations 0..<last> and the baselines, then play the solver.
#   bash Connect4/benchmark/final.sh <name> <last generation> [generations to score, default all]
# Log: tmp/c4_bench/<name>_final.log
NAME=$1
GENS=$2
shift 2
LIST=${*:-$(seq 0 "$GENS")}
SIMS=250
WORKERS=32
source ~/miniconda3/etc/profile.d/conda.sh
conda activate WSL_tensorflow_general
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
RUN=~/grok_runs/connect4_$NAME/Grok_Zero_Train
LOG=tmp/c4_bench/${NAME}_final.log
STATUS=tmp/c4_bench/${NAME}_final.status

step() {
    echo "$(date '+%F %T') $1" | tee -a "$STATUS" >> "$LOG"
}

step "scoring baselines on the test set"
python -u -m Connect4.benchmark.score --baselines --set test --sims $SIMS --workers $WORKERS --name "$NAME" >> "$LOG" 2>&1
step "scoring generations $(echo $LIST) on the test set"
python -u -m Connect4.benchmark.score --run "$RUN" --gens $LIST --set test --sims $SIMS --workers $WORKERS --name "$NAME" >> "$LOG" 2>&1
step "playing the solver"
python -u -m Connect4.benchmark.vs_solver --run "$RUN" --gen "$GENS" --games 200 --sims $SIMS --name "$NAME" >> "$LOG" 2>&1
python -u -m Connect4.benchmark.vs_solver --run "$RUN" --gen "$GENS" --games 200 --sims $SIMS --block --name "$NAME" >> "$LOG" 2>&1
python -u -m Connect4.benchmark.report --name "$NAME" --set test --sims $SIMS >> "$LOG" 2>&1
step "all done"
