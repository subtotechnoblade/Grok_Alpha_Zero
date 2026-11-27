#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate WSL_tensorflow_general
cd /mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero
RUN=~/grok_runs/gomoku_movesleft/Grok_Zero_Train
NAME=duel_v2_gen13const_vs_gen9_pairs
python -c "
import multiprocessing as mp
import pipeline
from Gomoku.game import Gomoku
from Gomoku.Build_Model import build_model
from Gomoku.config import build_config, train_config, optimizer_config
c = (build_config, train_config, optimizer_config)
p = '$RUN/13'
for fn, args in ((pipeline.Create_onnx, (Gomoku, build_model, pipeline.configs_for(c, 13), p)),
                 (pipeline.cache_tensorrt, (Gomoku, c, p))):
    pr = mp.Process(target=fn, args=args); pr.start(); pr.join()
    assert pr.exitcode == 0
" > tmp/$NAME.log 2>&1 || { echo "ONNX FAILED" >> tmp/$NAME.log; exit 1; }
python Gomoku/duel.py --new 13 --old 9 --new_run $RUN --old_run $RUN \
    --random_openings 25 --sims 2000 --workers 12 --explore_black 0 --explore_white 0 \
    --name $NAME >> tmp/$NAME.log 2>&1
echo "=== duel finished $(date)" >> tmp/$NAME.log
bash tmp/run_gomoku_movesleft.sh
