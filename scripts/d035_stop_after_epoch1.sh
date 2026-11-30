#!/usr/bin/env bash
# D-035: plateau stop. Training accuracy of H-ind is flat from ~5k steps, so stop H-ind once its
# first epoch has been checkpointed. H-en is trained later, after H-ind is evaluated (owner).
# Stops the chain (so it does not start a 2-epoch H-en), then the H-ind trainer by exact PID.
set -uo pipefail
REPO="/mnt/c/Users/Pratyush Dixit/Desktop/Inference"
W=~/.cache/indicspec/d035
L=~/.cache/indicspec/logs/d035_train_hind.log
LOG=~/.cache/indicspec/logs/d035_chain.log
log() { echo "[$(date -Is)] $*" >> "$LOG"; }
log "plateau-stop watcher: waiting for end of H-ind epoch 1"
until grep -q "Training epoch 2/2 started" "$L"; do sleep 30; done
STEPS=$(grep -oE "global_step=[0-9]+" "$L" | tail -1 | cut -d= -f2)
# wait until the epoch-1 checkpoint is on disk
for i in $(seq 1 60); do
  [ -n "$(find "$W/hind/ckpt" -mindepth 1 -maxdepth 1 -type d 2>/dev/null)" ] && break; sleep 10
done
ls "$W/hind/ckpt" >> "$LOG"
CHAIN=$(pgrep -f "scripts/d035_chain.sh" | head -1)
TRAIN=$(pgrep -f "speculators train .*d035-hind" | head -1)
log "epoch 1 done at step $STEPS; stopping chain pid $CHAIN and H-ind trainer pid $TRAIN"
[ -n "$CHAIN" ] && kill "$CHAIN"
[ -n "$TRAIN" ] && kill -INT "$TRAIN"
# wait for the trainer and its vLLM extract server (port 8101) to exit
for i in $(seq 1 60); do
  if ! pgrep -f "speculators train .*d035-hind" >/dev/null && ! curl -sf http://127.0.0.1:8101/health >/dev/null; then break; fi
  sleep 10
done
sleep 20
touch "$W/hind/.trained"; echo "$STEPS" > "$W/hind/steps"
log "H-ind stopped after 1 epoch ($STEPS steps); H-en waits for the H-ind evaluation (owner)"
