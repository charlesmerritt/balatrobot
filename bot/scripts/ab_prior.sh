#!/bin/sh
# Paired A/B on the dev seed set: planner without (A, = v3 behaviour) and with
# (B, = v4 default) the rollout-policy prior. Runs sequentially; each
# evaluate.py stops its own instances when done.
cd "$(dirname "$0")/.." || exit 1
uv run python scripts/evaluate.py --games 200 --instances 8 --seeds dev --name ab_prior_off \
  --prior 0 --hl-weight 0.003 --note "A/B: no prior, hl .003 (v3 planner)" > runs/logs/ab_prior_off.log 2>&1
uv run python scripts/evaluate.py --games 200 --instances 8 --seeds dev --name ab_prior_on \
  --note "A/B: prior .01, hl .001 (v4 planner)" > runs/logs/ab_prior_on.log 2>&1
