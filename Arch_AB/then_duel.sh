#!/bin/bash
# Wait for run 3s gen-5 network, stop the run, duel it against run 1 gens 5 and 12, then resume run 3.
source ~/miniconda3/etc/profile.d/conda.sh
conda activate WSL_tensorflow_general
cd /mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero
LOG=tmp/quoridor_9x9_run3.log
OUT=tmp/duel_run3_vs_run1.log
RUN1=tmp/quoridor_9x9_archive_gen0-12_noaux/Grok_Zero_Train
NEW=Quoridor/Grok_Zero_Train/5/model.onnx

echo "=== waiting for $NEW and gen 5 self play, $(date) ===" >> $OUT
until [ -f "$NEW" ] && tr '\r' '\n' < $LOG | sed -n '/Generation: 5 \/ 99/,$p' | grep -q "Running with"; do sleep 30; done
sleep 30
pkill -INT -f "^python pipeline.py"
while pgrep -f "^python pipeline.py" > /dev/null; do sleep 5; done
echo "=== run 3 stopped, $(date) ===" >> $OUT

for OLD in 5 12; do
    echo "=== run 3 gen 5 vs run 1 gen $OLD, $(date) ===" >> $OUT
    python -m Arch_AB.net_duel $NEW $RUN1/$OLD/model.onnx --minutes 12 --workers 4 --sims 800 --k 16 \
        --label "run3 gen5 vs run1 gen$OLD" >> $OUT 2>&1
done

echo "=== resume: run 3 after duels, $(date) ===" >> $LOG
python pipeline.py --game Quoridor >> $LOG 2>&1
