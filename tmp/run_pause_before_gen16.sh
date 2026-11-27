#!/bin/bash
LOG=/mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero/tmp/gomoku_movesleft.log
START=$(wc -l < $LOG)
setsid bash /mnt/c/Users/TryHarder/Desktop/Pythoncode/Grok_Zero/tmp/run_gomoku_movesleft.sh &
sleep 30
until tail -n +$START $LOG | tr '\r' '\n' | grep -aq "Started training for generation: 15"; do
    pgrep -f "pipeline.py --game Gomoku" > /dev/null || { echo "=== pause watcher: run exited early $(date)" >> $LOG; exit 1; }
    sleep 10
done
P=$(pgrep -f "python pipeline.py --game Gomoku" | head -1)
G=$(ps -o pgid= -p $P | tr -d ' ')
kill -INT -- -$G
echo "=== paused before gen 16 training for lr A/B $(date)" >> $LOG
