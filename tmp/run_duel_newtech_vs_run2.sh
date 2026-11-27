#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate WSL_tensorflow_general
cd /mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero
GEN=${1:-6}
OLD=${2:-$GEN}
python Gomoku/duel.py --new $GEN --old $OLD \
    --new_run ~/grok_runs/gomoku_newtech/Grok_Zero_Train \
    --old_run /mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero/tmp/gomoku_run2_archive_gen0-16_balanced/Grok_Zero_Train \
    --openings free balanced --games_per_opening 50 --sims 2000 --workers 6 \
    --name duel_newtech_gen${GEN}_vs_run2_gen${OLD} > tmp/duel_newtech_gen${GEN}_vs_run2_gen${OLD}.log 2>&1
