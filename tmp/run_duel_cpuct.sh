#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate WSL_tensorflow_general
cd /mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero
while pgrep -f "Gomoku/duel.py" > /dev/null; do sleep 30; done
RUN=~/grok_runs/gomoku_newtech/Grok_Zero_Train
python Gomoku/duel.py --new 9 --old 9 --new_run $RUN --old_run $RUN --new_cpuct 1.4 --old_cpuct 2.0 \
    --openings free --games_per_opening 100 --sims 2000 --workers 6 \
    --name ${1:-duel_gen9_cpuct1.4_vs_2.0} "${@:2}" > tmp/${1:-duel_gen9_cpuct1.4_vs_2.0}.log 2>&1
