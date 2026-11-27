#!/bin/bash
cd /mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero
echo "=== arch A/B resume $(date) ===" >> Arch_AB/results/train.log
bash Arch_AB/run_train.sh >> Arch_AB/results/train.log 2>&1

ARCHIVE=tmp/quoridor_9x9_archive_run2_gen0-4_heads
mkdir -p $ARCHIVE
mv Quoridor/Grok_Zero_Train $ARCHIVE/
cp tmp/quoridor_9x9_run2_aux.log $ARCHIVE/

source ~/miniconda3/etc/profile.d/conda.sh
conda activate WSL_tensorflow_general
echo "=== run 3: heads + wdl + uint8 + ema + k16, $(date) ===" >> tmp/quoridor_9x9_run3.log
python pipeline.py --game Quoridor >> tmp/quoridor_9x9_run3.log 2>&1
