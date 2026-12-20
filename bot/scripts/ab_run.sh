#!/bin/sh
# Paired A/B on the dev seeds, both arms at the same time (same load), each
# with its own port range. Usage:
#   scripts/ab_run.sh NAME_A CFG_A NAME_B CFG_B GAMES INSTANCES_PER_ARM [DECK] [EXTRA_ARGS]
# CFG_* is an --expert-cfg value ('' = baseline expert, JSON, or runs/cfg/<name>).
# Names must differ in their first 12 characters (instance names).
cd "$(dirname "$0")/.." || exit 1
A=$1; CA=$2; B=$3; CB=$4; N=$5; K=$6; DECK=${7:-CHECKERED}; EXTRA=$8
uv run python scripts/evaluate.py --games "$N" --instances "$K" --seeds dev --deck "$DECK" --name "$A" \
  --expert-cfg "$CA" --port-base 14000 --note "A/B arm A vs $B" $EXTRA > "runs/logs/$A.log" 2>&1 &
PA=$!
sleep 20
uv run python scripts/evaluate.py --games "$N" --instances "$K" --seeds dev --deck "$DECK" --name "$B" \
  --expert-cfg "$CB" --port-base 16000 --note "A/B arm B vs $A" $EXTRA > "runs/logs/$B.log" 2>&1 &
PB=$!
echo "arm A pid $PA, arm B pid $PB"
wait $PA $PB
uv run python scripts/ab_compare.py "$A" "$B" > "runs/logs/ab_${A}_vs_${B}.json" 2>&1
