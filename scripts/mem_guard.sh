#!/usr/bin/env bash
# RAM watchdog (WSL side, after the 2026-12-01 crash): every 5 s, if MemAvailable < GUARD_MIN_GB (default 3),
# stop the running chain (PID in ~/.cache/indicspec/chain.pid) and all sweeps/servers. GPU memory is untouched.
MIN_GB=${GUARD_MIN_GB:-3}
LOG=~/.cache/indicspec/logs/mem_guard.log
PIDF=~/.cache/indicspec/chain.pid
echo "[$(date -Is)] mem_guard start (min ${MIN_GB} GB)" >> "$LOG"
while [ -f "$PIDF" ]; do
  avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
  if [ "$avail" -lt "$MIN_GB" ]; then
    echo "[$(date -Is)] LOW RAM: ${avail} GB available -> stopping chain and sweeps" >> "$LOG"
    kill "$(cat "$PIDF")" 2>/dev/null
    bash "/mnt/c/Users/Pratyush Dixit/Desktop/Inference/scripts/stop_sweeps.sh" >> "$LOG" 2>&1
    rm -f "$PIDF"; break
  fi
  sleep 5
done
echo "[$(date -Is)] mem_guard end" >> "$LOG"
