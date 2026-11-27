#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate WSL_tensorflow_general
cd /mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero
LOG=tmp/gomoku_run3.log
echo "=== gomoku run 3 start $(date) ===" >> $LOG
python pipeline.py --game Gomoku >> $LOG 2>&1
echo "=== gomoku run 3 exited with $? at $(date) ===" >> $LOG
