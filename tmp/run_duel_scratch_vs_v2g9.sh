#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate WSL_tensorflow_general
cd /mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero
D=~/grok_runs/capacity_test/duel_runs
mkdir -p $D
ln -sfn ~/grok_runs/capacity_test/b10_scratch $D/10
ln -sfn ~/grok_runs/capacity_test/b4_scratch $D/4
for B in 10 4; do
  NAME=duel_b${B}_scratch_vs_v2_gen9_lowrandom
  python Gomoku/duel.py --new $B --old 9 --new_run $D --old_run ~/grok_runs/gomoku_movesleft/Grok_Zero_Train \
      --openings free --games_per_opening 50 --sims 2000 --workers 12 \
      --explore_black 2 --explore_white 0 --explore_margin 0.05 \
      --name $NAME > tmp/$NAME.log 2>&1
done
