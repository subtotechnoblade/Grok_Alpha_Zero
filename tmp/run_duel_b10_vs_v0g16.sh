#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate WSL_tensorflow_general
cd /mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero
NAME=duel_b10_scratch_vs_v0_gen16_pairs
python Gomoku/duel.py --new 10 --old 16 --new_run ~/grok_runs/capacity_test/duel_runs \
    --old_run /mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero/tmp/gomoku_run2_archive_gen0-16_balanced/Grok_Zero_Train \
    --random_openings 25 --sims 2000 --workers 12 --explore_black 0 --explore_white 0 \
    --name $NAME > tmp/$NAME.log 2>&1
bash /mnt/c/Users/TryHarder/AppData/Local/Temp/claude/0b4c8a91558bcf79/c67c2cd4-d9b3-457e-8efb-3a4a3f6369a5/scratchpad/capacity_ft.sh
