#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate WSL_tensorflow_general
cd /mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero
GEN=${1:-3}
RUN=~/grok_runs/gomoku_movesleft/Grok_Zero_Train
NAME=duel_v2_gen${GEN}_cpuct1.4_vs_2.0
python Gomoku/duel.py --new $GEN --old $GEN --new_run $RUN --old_run $RUN --new_cpuct 1.4 --old_cpuct 2.0 \
    --openings free --games_per_opening 50 --sims 2000 --workers 6 --name $NAME > tmp/$NAME.log 2>&1
