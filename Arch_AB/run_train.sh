#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate WSL_tensorflow_general
cd /mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero
for seed in 0 1 2; do
    for name in base_5x128 res_6x128 res_7x128 nbt_5x128 mish_5x128 se_5x128 rep_5x128 wall_5x128; do
        if grep -q "\"name\": \"$name\", \"seed\": $seed," Arch_AB/results/train.jsonl 2>/dev/null; then continue; fi
        python -m Arch_AB.train_ab "$name" --seed "$seed" --save 2>&1 | grep -E "^$name|Error|Traceback"
    done
done
echo ALL_DONE
