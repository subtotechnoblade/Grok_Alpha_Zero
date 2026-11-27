#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate WSL_tensorflow_general
cd /mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero
until grep -aq "duel finished" tmp/duel_v2_gen13_vs_v2_gen9_searched.log; do sleep 15; done
RUN=~/grok_runs/gomoku_movesleft/Grok_Zero_Train
NAME=duel_v2_gen13_vs_b10_scratch_searched
python Gomoku/duel.py --new 13 --old 10 --new_run $RUN --old_run ~/grok_runs/capacity_test/duel_runs \
    --random_openings 25 --opening_sims 800 --sims 2000 --workers 12 --explore_black 0 --explore_white 0 \
    --name $NAME > tmp/$NAME.log 2>&1
echo "=== duel finished $(date)" >> tmp/$NAME.log
