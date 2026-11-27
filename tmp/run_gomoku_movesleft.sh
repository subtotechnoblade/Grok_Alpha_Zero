#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate WSL_tensorflow_general
cd /mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero
RUN=~/grok_runs/gomoku_movesleft/Grok_Zero_Train
mkdir -p "$RUN"
ln -sfn "$RUN" Gomoku/Grok_Zero_Train
LOG=tmp/gomoku_movesleft.log
echo "=== gomoku moves-left start $(date), run folder $(readlink -f Gomoku/Grok_Zero_Train) ===" >> $LOG
python pipeline.py --game Gomoku >> $LOG 2>&1
echo "=== gomoku moves-left exited with $? at $(date) ===" >> $LOG
