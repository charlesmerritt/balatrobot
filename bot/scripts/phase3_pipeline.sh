#!/bin/sh
# Phase 3 pipeline after the deck comparison: BC data (v1-v4 + deck1 logs)
# -> BC net bc2 -> greedy in-game BC eval on DECK -> PPO run NAME (background).
# Usage: scripts/phase3_pipeline.sh DECK NAME   (e.g. BLUE ppo1)
set -e
cd "$(dirname "$0")/.." || exit 1
DECK=$1
NAME=$2
uv run python scripts/bc.py build --runs v1_red,v2_red,v3_red,v4_red,deck1 --out runs/bc/data_v1v4_deck1.npz > runs/logs/bc_build2.log 2>&1
uv run python scripts/bc.py train --data runs/bc/data_v1v4_deck1.npz --name bc2 --epochs 8 > runs/logs/bc2_train.log 2>&1
uv run python scripts/evaluate.py --policy net:runs/bc/bc2/policy.npz --games 120 --instances 12 --deck "$DECK" \
  --name bc2_eval_$(echo "$DECK" | tr 'A-Z' 'a-z') --note "BC bc2 greedy (network on shop/pack/blind, planner plays)" \
  > runs/logs/bc2_eval.log 2>&1
mkdir -p runs/rl/"$NAME"
setsid nohup uv run python scripts/train.py --name "$NAME" --init runs/bc/bc2/net.pt --instances 12 --deck "$DECK" \
  >> runs/rl/"$NAME"/train.log 2>&1 < /dev/null &
echo "train.py started: $!" >> runs/logs/bc2_eval.log
