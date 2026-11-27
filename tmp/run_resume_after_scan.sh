#!/bin/bash
sleep 20
while pgrep -f "scan_white.sh|blunders.py|heldout_b10.py" > /dev/null; do sleep 15; done
bash /mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero/tmp/run_gomoku_movesleft.sh
