#!/bin/bash
# After the running duel exits: run 3 gen 4 vs run 2 gen 4 (same generation), then resume run 3.
source ~/miniconda3/etc/profile.d/conda.sh
conda activate WSL_tensorflow_general
cd /mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero
LOG=tmp/quoridor_9x9_run3.log
OUT=tmp/duel_run3_vs_run1.log
RUN2=tmp/quoridor_9x9_archive_run2_gen0-4_heads/Grok_Zero_Train

while pgrep -f "^python -m Arch_AB.net_duel" > /dev/null; do sleep 10; done
echo "=== run 3 gen 4 vs run 2 gen 4, $(date) ===" >> $OUT
python -m Arch_AB.net_duel Quoridor/Grok_Zero_Train/4/model.onnx $RUN2/4/model.onnx --minutes 12 --workers 4 \
    --sims 800 --k 16 --label "run3 gen4 vs run2 gen4" >> $OUT 2>&1

echo "=== resume: run 3 after duels, $(date) ===" >> $LOG
python pipeline.py --game Quoridor >> $LOG 2>&1
