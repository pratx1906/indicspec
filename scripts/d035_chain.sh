#!/usr/bin/env bash
# D-035: wait for answer generation, then train H-ind and the H-en control (one GPU job at a time).
set -uo pipefail
LOG=~/.cache/indicspec/logs/d035_chain.log
echo "[$(date -Is)] chain waiting for d035_gen" >> "$LOG"
while pgrep -f d035_gen.sh >/dev/null; do sleep 30; done
grep -q "d035_gen exit 0" ~/.cache/indicspec/logs/d035_gen.log || { echo "[$(date -Is)] gen failed; stop" >> "$LOG"; exit 1; }
for name in hind hen; do
  bash "/mnt/c/Users/Pratyush Dixit/Desktop/Inference/scripts/d035_train.sh" "$name" "${EPOCHS:-5}" \
    || { echo "[$(date -Is)] train $name failed" >> "$LOG"; exit 1; }
  echo "[$(date -Is)] train $name ok" >> "$LOG"
done
echo "[$(date -Is)] chain exit 0" >> "$LOG"
