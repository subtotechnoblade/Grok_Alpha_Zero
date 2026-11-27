#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate WSL_tensorflow_general
cd /mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero
B10=~/grok_runs/capacity_test/duel_runs
until grep -aq "duel finished" tmp/duel_v2_gen13_vs_b10_scratch_searched.log && [ -f $B10/10/TRT_cache/model_ctx.onnx ] && ! pgrep -f "[c]ache_tensorrt" > /dev/null; do sleep 15; done
RUN=~/grok_runs/gomoku_movesleft/Grok_Zero_Train
NAME=duel_v2_gen13_vs_b10_scratch_free
python Gomoku/duel.py --new 13 --old 10 --new_run $RUN --old_run $B10 \
    --openings free --games_per_opening 50 --sims 2000 --workers 12 \
    --name $NAME > tmp/$NAME.log 2>&1
echo "=== duel finished $(date)" >> tmp/$NAME.log
