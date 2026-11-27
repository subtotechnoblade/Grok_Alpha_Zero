#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate WSL_tensorflow_general
cd /mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero
RUN=~/grok_runs/gomoku_movesleft/Grok_Zero_Train
V0=/mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero/tmp/gomoku_run2_archive_gen0-16_balanced/Grok_Zero_Train
for SPEC in "16 $V0 v0_gen16" "9 $RUN v2_gen9"; do
    set -- $SPEC
    NAME=duel_v2_gen13_vs_$3_searched
    python Gomoku/duel.py --new 13 --old $1 --new_run $RUN --old_run $2 \
        --random_openings 25 --opening_sims 800 --sims 2000 --workers 12 --explore_black 0 --explore_white 0 \
        --name $NAME > tmp/$NAME.log 2>&1
    echo "=== duel finished $(date)" >> tmp/$NAME.log
done
