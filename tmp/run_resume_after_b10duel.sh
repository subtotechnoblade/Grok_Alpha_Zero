#!/bin/bash
until grep -aq "duel finished" /mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero/tmp/duel_b10_scratch_vs_v0_gen16_gen15openings.log 2>/dev/null; do sleep 20; done
bash /mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero/tmp/run_gomoku_movesleft.sh
