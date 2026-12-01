#!/usr/bin/env bash
# Stop the current chain (PID file) and all sweeps/servers.
PIDF=~/.cache/indicspec/chain.pid
[ -f "$PIDF" ] && kill "$(cat "$PIDF")" 2>/dev/null
rm -f "$PIDF"
bash "/mnt/c/Users/Pratyush Dixit/Desktop/Inference/scripts/stop_sweeps.sh"
