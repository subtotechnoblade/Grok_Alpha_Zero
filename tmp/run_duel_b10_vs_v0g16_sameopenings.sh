#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate WSL_tensorflow_general
cd /mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero
until grep -aq "lr A/B done\|LR AB FAILED" tmp/lr_ab_gen16.log && ! pgrep -f "lr_ab.py" > /dev/null; do sleep 20; done
V0=/mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero/tmp/gomoku_run2_archive_gen0-16_balanced/Grok_Zero_Train
NAME=duel_b10_scratch_vs_v0_gen16_gen15openings
python Gomoku/duel.py --new 10 --old 16 --new_run ~/grok_runs/capacity_test/duel_runs --old_run $V0 \
    --openings_from tmp/duel_v2_gen15_vs_v0_gen16_searched/games.jsonl --sims 2000 --workers 12 \
    --explore_black 0 --explore_white 0 --name $NAME > tmp/$NAME.log 2>&1
echo "=== duel finished $(date)" >> tmp/$NAME.log
