#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate WSL_tensorflow_general
cd /mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero
NAME=duel_v2_gen9_vs_v0_gen16_lowrandom
python Gomoku/duel.py --new 9 --old 16 \
    --new_run ~/grok_runs/gomoku_movesleft/Grok_Zero_Train \
    --old_run /mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero/tmp/gomoku_run2_archive_gen0-16_balanced/Grok_Zero_Train \
    --openings free --games_per_opening 50 --sims 2000 --workers 12 \
    --explore_black 2 --explore_white 0 --explore_margin 0.05 \
    --name $NAME > tmp/$NAME.log 2>&1
