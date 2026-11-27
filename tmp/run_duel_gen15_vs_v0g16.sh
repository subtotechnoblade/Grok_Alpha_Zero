#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate WSL_tensorflow_general
cd /mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero
RUN=~/grok_runs/gomoku_movesleft/Grok_Zero_Train
V0=/mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero/tmp/gomoku_run2_archive_gen0-16_balanced/Grok_Zero_Train
NAME=duel_v2_gen15_vs_v0_gen16_searched
python Gomoku/duel.py --new 15 --old 16 --new_run $RUN --old_run $V0 \
    --random_openings 25 --opening_sims 800 --sims 2000 --workers 12 --explore_black 0 --explore_white 0 \
    --name $NAME > tmp/$NAME.log 2>&1
echo "=== duel finished $(date)" >> tmp/$NAME.log
bash /mnt/c/Users/TryHarder/AppData/Local/Temp/claude/0b4c8a91558bcf79/783bf139-2ba7-4790-af64-c776b27af3a6/scratchpad/lr_ab.sh
