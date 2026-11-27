#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate WSL_tensorflow_general
cd /mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero
RUN=~/grok_runs/gomoku_movesleft/Grok_Zero_Train
V0=/mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero/tmp/gomoku_run2_archive_gen0-16_balanced/Grok_Zero_Train
echo "=== stopped at 31/50 by hand $(date)" >> tmp/duel_v2_gen13const_vs_gen9_pairs.log
for NEW in 10 13; do
    NAME=duel_v2_gen${NEW}_vs_v0_gen16_pairs
    python Gomoku/duel.py --new $NEW --old 16 --new_run $RUN --old_run $V0 \
        --random_openings 25 --sims 2000 --workers 12 --explore_black 0 --explore_white 0 \
        --name $NAME > tmp/$NAME.log 2>&1
    echo "=== duel finished $(date)" >> tmp/$NAME.log
done
bash tmp/run_gomoku_movesleft.sh
