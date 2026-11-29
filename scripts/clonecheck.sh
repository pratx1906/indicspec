#!/usr/bin/env bash
# Clean-clone reproduction check (WSL): clone the repo, rebuild the benchmark and every table, diff with git.
set -u
D=$HOME/.cache/indicspec/clonecheck
rm -rf "$D"; git clone -q "/mnt/c/Users/Pratyush Dixit/Desktop/Inference" "$D" && cd "$D"
echo "cloned $(git log --oneline -1)"
nice -n 19 taskset -c 23 bash scripts/reproduce.sh > $HOME/.cache/indicspec/logs/clonecheck.log 2>&1
echo "=== exit $?" >> $HOME/.cache/indicspec/logs/clonecheck.log
