# Cost of offering every legal move as a candidate

As of 2026-12-01. Answers issue #10 (map #9) on the fork. Facts and measurements only, no design.

Code is cited as `path:line` against branch `dev` at `799ce53`. Lua endpoints are under `src/lua/endpoints/`, and
Python is under `bot/src/balatro_rl/`. Consumable target limits come from the game's own `game.lua`, read out of
the local `Balatro.exe`, which is a zip (`P_CENTERS`, lines 534-586).

**Data.** Decision logs are from `bot/runs/decisions/`. "Recent" means the current generator (`abA_base1`,
`abB_v5a`, `deck1`): 16 files and 252,008 decisions. "All" adds `v1_red`..`v4_red` and the smoke runs, for
334,742 decisions. Raw gamestates are from `bot/data/plays/*.jsonl` (8,004 SELECTING_HAND `pre` states) and
`bot/data/samples/shop_c*.json` (12 ante-1 shops). The net is ppo3 `policy_v43.npz`, copied read-only.

**Load.** ppo3 was training on 12 actors the whole time, with a load average of about 13.5 on 12 cores. All times
are wall-clock under that load, so they are pessimistic. Numpy forwards were run with `OMP_NUM_THREADS=1`, as the
actors run (`bot/scripts/train.py:111`). The scripts are not committed; they lived in the session scratchpad.

## Summary

| Phase | Legal moves (p10 / p50 / p90 / p99 / max) | Candidates today (p10 / p50 / p90 / max) |
| --- | --- | --- |
| SELECTING_HAND | 223 / **441** / 480 / 1,279 / 4,765 | 5 / **13** / 17 / 24 |
| SHOP | 6 / **10** / 12 / 14 / 16 | 2 / **7** / 9 / 15 |
| SMODS_BOOSTER_OPENED | 4 / **6** / 138 / 260 / 529 | 3 / **4** / 6 / 6 |
| BLIND_SELECT | 1 / 2 / 2 / 2 / 2 | 1 / 2 / 2 / 2 |
| ROUND_EVAL | 1 | 1 |

These are recent logs. "Legal moves" excludes rearrangements, which are counted separately below. The "all" logs
give the same medians: play 441 / 13, shop 10 / 7, pack 6 / 4.

- **Plays and discards account for 99% of play-phase legal moves.** With 8 cards in hand (81% of play decisions),
  there are 218 plays and 218 discards. The planner already scores all 218 plays exactly. What costs time is
  P(clear) by Monte Carlo. One sample for every play and discard takes a median of **94 ms** (p90 305 ms) on
  4-5-joker states, against today's whole planner budget of 0.8 s.
- **The shop is already close to complete.** The expert values every affordable buy, voucher, pack and reroll.
  What it drops are joker sells with a non-negative contribution, low-value uses, and rearrangements. But 2.2 of
  its ~6.4 candidates per shop are *two-call sequences* (sell+buy swaps, buy+use), which are not legal moves.
- **Packs expand only through targets.** An Arcana or Spectral pick with hand targets has C(8,1..3) target sets
  per card. That is 37.6 targeted picks per pack decision on average, against 0.69 proposed today.
- **No heuristic value exists for an arbitrary target set.** That covers tarot targets, both in the hand and in
  packs. `use_plan` returns one (targets, value) plan per card. For plays and discards, by contrast, MC P(clear)
  works for any move.
- **Most of the net's choice rests on the expert's value features.** With the value, gap and rank columns zeroed
  (what an unscored candidate looks like), ppo3's argmax agrees with the expert's argmax at 19% in the shop
  (uniform random: 16%), down from 76%. Blind select drops from 96% to 9%, packs from 75% to 44%, and plays from
  74% to 63% (51% if the planner columns are zeroed too).
- **The numpy forward scales linearly and cheaply.** It takes 0.19 ms at K = 14 and 2.5 ms at K = 450. The
  learner is the problem. Padding to the minibatch's maximum K costs about 2.5 GiB of saved activations per
  1,024-row minibatch at K = 450, against 0.1-0.16 GiB today.
- **A joker rearrangement is one API call carrying one full permutation.** With 5 jokers there are 119
  non-identity orders. On 80 real 5-joker sets, 63 had *one* distinct score over all 120 orders, 10 had 2, and the
  maximum was 10.

## 1. Legal moves per phase (from real states)

Method: `count_legal.py` (scratchpad) recomputes the legal single-step moves from each logged summary `s`. A
**legal move** is one API call the game accepts in that state (see `bot/CONTEXT.md`, "Legal move"). The rules
used, with their sources:

- **Play** is any 1..`highlighted_limit` (5) subset of the hand (`play.lua:47`). Cards are played in hand order:
  the endpoint clicks them by index (`play.lua:71`). The played *order* is therefore a separate legal move, a hand
  rearrangement. Cerulean Bell's forced card is not in the summary and is ignored, which overcounts slightly.
- **Discard** is the same subsets, when `discards_left > 0`.
- **Use** applies to a held consumable. A targeted card can only be used in SELECTING_HAND (`use.lua:61`). It
  takes `min_highlighted..max_highlighted` hand cards (`use.lua:95-96`). From `game.lua` (min, max): Magician,
  Empress, Hierophant, Strength and Hanged Man are (1, 2). Death is (2, 2). Star, Moon, Sun and World are (1, 3).
  Lovers, Chariot, Justice, Devil, Tower, Talisman, Deja Vu, Trance, Medium and Cryptid are (1, 1). Aura is
  special-cased to (1, 1) (`pack.lua:23-27`). Untargeted cards count as one move each. Whether a card is usable
  in context (Judgement with full slots, for example) is not checked, which overcounts slightly.
- **Sell** applies to a joker (non-eternal) or a consumable, in SELECTING_HAND or SHOP only (`sell.lua:35`).
- **Shop:** buy a shop card if it is affordable and has a slot (a joker needs a free slot unless it is
  NEGATIVE), buy a voucher or pack if affordable, reroll if `money >= reroll_cost`, or `next_round`.
- **Pack:** pick card *i* (a joker needs a slot), and a targeted tarot or spectral is multiplied by its target
  sets over the cards in hand. Skip is one move. Sell and use are not allowed in packs (`sell.lua:35`,
  `use.lua:39`).
- **Rearrange** jokers, consumables or the hand. Each call carries one full permutation (section 6). It is
  allowed in SELECTING_HAND, SHOP and SMODS_BOOSTER_OPENED (`rearrange.lua:44`).

### Mean legal moves per decision, by type, against the candidates proposed (recent logs)

| Phase | Move type | Legal / decision | Candidates / decision |
| --- | --- | --- | --- |
| SELECTING_HAND | play | 230.3 | 6.62 |
| | discard | 198.5 | 4.87 |
| | sell joker | 4.51 | 0.002 |
| | use, targeted (× target sets) | 2.24 | 0.057 |
| | use, untargeted | 0.15 | 0.002 |
| | sell consumable | 0.23 | 0.000 |
| | rearrange jokers (n!-1) | 123.4 | 0.004 |
| SHOP | sell joker | 4.55 | 0.000 |
| | buy pack | 1.36 | 1.36 |
| | leave | 1.0 | 1.0 |
| | reroll | 0.87 | 0.87 |
| | buy voucher | 0.55 | 0.55 |
| | buy consumable | 0.48 | 0.17 (+0.31 as buy+use) |
| | use, untargeted | 0.20 | 0.07 |
| | buy joker (free slot) | 0.16 | 0.16 |
| | sell consumable | 0.31 | 0.01 |
| | *sequence* sell+buy (swap) | n/a | **1.85** |
| | *sequence* buy+use | n/a | **0.31** |
| | rearrange jokers | 121.3 | 0.025 |
| SMODS_BOOSTER_OPENED | pick targeted (× target sets) | 37.6 | 0.69 |
| | pick untargeted tarot/spectral/planet | 2.21 | 2.09 |
| | skip | 1.0 | 1.0 |
| | pick joker | 0.24 | 0.24 |
| | pick playing card | 0.14 | 0.14 |
| | rearrange jokers | 117.3 | 0 |

Distribution facts:

- **Hand size** across play decisions: 8 cards 65,616, 9 cards 7,885, 7 cards 2,548, 6 cards 3,374, 10 cards
  1,005, and 11-13 cards 96. With 1..5 cards drawn from n, n = 8 gives 218 subsets, n = 9 gives 381, n = 10
  gives 637 and n = 13 gives 2,379. Double that when discards remain.
- **Jokers held** across play, shop and pack decisions: 5 jokers in 148,382 of 218,136 (68%), 6 jokers in 7,720
  (Negative), and 4 jokers in 11,092.
- **Including joker and consumable rearrangements**, the medians become 560 (play), 129 (shop) and 125 (pack). The
  p99s become 1,398, 731 and 767. A hand rearrangement adds n!-1 more: 40,319 at 8 cards.
- **BLIND_SELECT** is complete already: select, plus skip unless the blind is the boss (`expert.py:219-236`).

## 2. What the candidate generator prunes today

- **Plays** (`planner.py:168-305`). Every legal play is scored exactly at the root (`planner.py:171-201`). The
  planner then proposes only these:
  - In "win" mode: up to 6 certain or likely winners and the next 3 (`planner.py:207-231`).
  - Otherwise: the top 5 distinct (hand type, score) plays (`planner.py:237-246`), "dump" variants of the top 3
    (`:248-278`), and blind plays with face-down cards (`:279-305`).
- **Discards** come only from `keep_options` keep-sets (flush and straight draws, rank groups, high cards) and the
  scoring core of the top 3 plays (`planner.py:307-333`). Each keep-set maps to one discard, worst cards first
  (`planner.py:451-457`).
- **Modes** (recent logs, info.planner):
  - "win": 28,626 decisions. "comfortable": 12,265. Neither uses MC: P(clear) is set to 1.0/0.7 or 0.99/0.5
    (`planner.py:214-231`, `:383-393`).
  - "mc": 39,786 decisions, 15 candidates median (max 24) and 392 samples median, within the 0.8 s budget
    (`planner.py:394-447`).
- **Consumables in the hand:** one planned target set per card, and only if its value exceeds 0.004
  (`expert.py:243-259`). A sell is proposed only when no plan exists and the card's hold value is at most 0.004
  (`:260-272`).
- **Joker sells in the hand:** Verdant Leaf only (`expert.py:274-297`). **Joker sells in the shop:** only
  negative-contribution jokers, gated on a negative `UTILITY` key (`expert.py:568-581`).
- **Rearrange:** one candidate at most, the best order over all n! (n ≤ 5) or by pairwise swaps (n > 5). It is
  proposed only if an xMult joker or a Polychrome is held and the gain exceeds 0.01 (`expert.py:783-860`).
- **Shop:**
  - Joker purchases with full slots appear as **sell-then-buy swaps**, one per (shop joker, owned joker) pair
    that `joker_options` keeps (`expert.py:359-395`).
  - Planets and no-target tarots/spectrals are bought **and used** in one candidate (`:401-450`).
  - Judgement and Wraith are skipped with full joker slots under `jfix` (`:421-426`).
  - Held targeted consumables are never used in the shop (the API forbids it) and are sold only if worthless
    (`:530-545`).
- **Packs:** a tarot or spectral whose `use_plan` is None is dropped (`expert.py:748-749`). Otherwise one target
  set is proposed per card (`:750-761`). A joker with no `joker_options` is dropped (`:722-724`).

## 3. Cost per candidate

### Play phase: exact score, then MC P(clear) for every legal play and discard

Method: `time_play.py` runs on raw `pre` states from `bot/data/plays`. For each state it calls `score_run` on
every legal play. It then runs `Planner._simulate` (the planner's own rollout, common random numbers, engine
cache shared across candidates) for every legal play **and** every legal discard on 8 shuffled piles. Two
samples were drawn:

- **A**: 120 random states. They mix boss and joker counts (median 2 jokers), and 44% have discards left.
- **B**: 50 states with ≥ 4 jokers (median 5) and discards left. B is closer to the logged distribution.

| Measure | A: p50 | A: p90 | B: p50 | B: p90 | B: max |
| --- | --- | --- | --- | --- | --- |
| `score_run`, per play (µs) | 39 | 88 | 48 | 134 | 194 |
| `score_run`, all 218-381 plays (ms) | 8.1 | 24.8 | 10.6 | 29.2 | 42.2 |
| `_simulate`, per play per sample (µs) | 100 | 325 | 262 | 773 | 1,055 |
| `_simulate`, per discard per sample (µs) | 144 | 340 | 152 | 603 | 920 |
| one sample for **all** legal plays + discards (ms) | 29 | 138 | **94** | **305** | 431 |
| `Planner.plan` as the expert runs it (ms) | 15 | 128 | 34 | 485 | 804 |

Implied cost per play-phase decision for MC on every legal play and discard (B):

| Samples per move | p50 | p90 |
| --- | --- | --- |
| 8 (the planner's first halving stage) | 0.75 s | 2.4 s |
| 48 | 4.5 s | 14.6 s |
| 392 (today's median sample total, over 15 candidates) | far outside any per-decision budget | |

For comparison, the whole planner budget is 0.8 s (`expert.py:83`, `train.py:605`). Standard error of a P(clear)
estimate is at most 0.18 at N = 8 and 0.072 at N = 48.

The exact root score of all plays costs about 10 ms. The planner already pays it: every legal play gets `score`,
`score_min` and `hand_name` today (`planner.py:186-201`).

### Shop: heuristic value for an arbitrary shop move

Method: `time_shop.py` uses the 12 real ante-1 shop gamestates, with jokers, hand levels, ante and vouchers spliced
in from real 4-5-joker states (36 states, median 5 jokers, money set to 30). Times are first calls on a fresh
`BuildEval`. Later calls hit its cache, which is why several p50s are 0.

| Call | p50 (ms) | p90 (ms) | max (ms) |
| --- | --- | --- | --- |
| `Expert.decide` (whole shop, ~8 candidates) | 922 | 2,385 | 3,492 |
| `V.base` (first build evaluation) | 50 | 114 | 198 |
| `joker_options` per shop joker (buy + every swap) | 284 | 658 | 937 |
| `reroll_value` | 423 | 1,043 | 1,239 |
| `joker_contrib` (value of selling each joker) | 0 (cached) | 172 | 307 |
| `voucher_value` | 0 | 81 | 223 |
| `pack_value` | 0 | 181 | 660 |
| `planet_value` | 15 | 60 | 60 |
| `order_gain` (all 120 orders × 10 piles) | 0 (gate off) | 81 | 205 |

The logged expert shop decision takes 686 ms at p50, 2,242 ms at p90 and 4,783 ms at p99 (recent logs). The
missing single-step shop moves are:

- the **sell** of every joker: one `joker_contrib` call covers all jokers, ≤ 0.3 s, often cached;
- **use** of every untargeted held consumable: `use_plan`, cheap;
- **buy without use** of a planet: `hold_value` returns 0 for every planet (`consumables.py:297-298`), so this
  move would get the same value as "leave" unless `planet_value` is reused;
- **rearrange**: see section 6.

None of these raises the shop's cost by more than about one `joker_contrib` plus one `order_gain`.

### Actor time budget (context)

ppo3 ran 4,128 training and 1,129 eval games in 17.3 h on 12 actors (`bot/runs/rl/ppo3/metrics.jsonl`, v43).
That is about 304 games/h, or about 142 s per game per actor. On the recent logs, the expert spends about 19 s per
game in SELECTING_HAND (56 decisions) and 74 s in SHOP (68 decisions). Adding 8-sample MC for every legal
play/discard to each of 56 play decisions would add about 42 s per game at p50 (B), or about 30%. At 48 samples it
would add about 250 s, roughly tripling game time.

## 4. What the candidate inputs become for unscored options

`features.candidate_features` (`features.py:465-513`) builds the 60-d v1 vector, which ppo3 uses (net cfg
`feat_version 1`, `cx_dim 60`). For a candidate dict without expert numbers (`f` has no `value`, `p_clear`,
`score` and so on):

- `value` reads as 0.0 (`features.py:466`), so it is indistinguishable from expert-valued zeros: "leave shop" (0.0,
  `expert.py:351`), "skip blind" (0.0, `:233`), and "skip pack" (0.0, `:710`).
- `gap = value - vmax` and its ×10 and ×100 clipped copies, `is_best` and `rank` (`:476-487`) are all derived from
  `value`, so they all mean "the expert rated this 0".
- `n/20` (`:488`) is 0.05-1.2 in training data (K ≤ 24). It would be 22 at K = 441 and 238 at K = 4,765, far
  outside anything seen.
- Play/discard columns `p_clear`, `score`, `progress`, `money`, `n_mc`, `certain`, `prior` and `mode`
  (`:496-510`) become 0. `n_cards` survives (if the generator fills it). The hand-type one-hot (`:511`) is empty
  unless `hand` is filled.
- Item tokens survive when `f.item` / `f.key` / `f.set` are present, because `candidate_tokens` reads them
  (`:437-462`). The kind and set one-hots survive.
- Every legal play already has an exact `score` and `hand_name` at the planner root, so only `p_clear`,
  `progress`, `n_mc` and `value` are missing for unproposed plays. Unproposed discards have none of these.

**How much the trained net leans on the value columns.** Method: `net_scale.py` takes 6,000 logged decisions from
`abA_base1` (every 7th, K > 1) and runs ppo3 v43's argmax three ways: as logged, with columns value, gap ×3,
is_best and rank set to 0, and additionally with the planner and shop numerics set to 0. The table gives agreement
with the expert's argmax.

| Phase | n | As logged | Value/gap/rank zeroed | All expert numerics zeroed | Uniform random |
| --- | --- | --- | --- | --- | --- |
| BLIND_SELECT | 615 | 0.961 | 0.088 | 0.088 | 0.500 |
| SHOP | 2,520 | 0.764 | 0.190 | 0.169 | 0.160 |
| SMODS_BOOSTER_OPENED | 613 | 0.746 | 0.437 | 0.437 | 0.260 |
| SELECTING_HAND | 2,252 | 0.738 | 0.632 | 0.514 | 0.115 |

The "as logged" agreement is below BC's 98-99% because ppo3 has moved away from the expert. Without the value
columns, the shop choice is close to random against the expert. The play choice keeps more, through `n_cards`,
the hand one-hot and the item tokens.

## 5. Does the candidate-pointer net scale to ~400+ candidates?

**Actor (numpy forward).** Forward cost is linear in K: per-candidate MLP `cand` (124→128→128) and head
(384→128→1) (`policy_net.py:239-253`). Measured with `NumpyPolicy.forward`, ppo3 v43 weights (float64),
`OMP_NUM_THREADS=1`, a real 14-candidate play decision tiled to K, and the median of 300 runs (60 for
K ≥ 1,000):

| K | 2 | 7 | 14 | 24 | 100 | 218 | **450** | 1,000 | 5,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| forward ms (p50) | 0.12 | 0.14 | **0.19** | 0.22 | 0.64 | 1.22 | **2.49** | 5.63 | 25.9 |

`featurize` takes 0.15 ms at K = 14 and 2.2 ms at K = 450. A second run gave the same numbers within 5%.

The actors set `OMP_NUM_THREADS=1` (`train.py:111`). Without it, BLAS threading on this loaded machine made
K = 100-450 cost 5-16 ms. Either way, the forward is negligible next to the expert's ~0.3-0.9 s per decision.

**Learner (torch, padded minibatches).** `Frozen.batch` pads every minibatch to its own maximum K
(`dataset.py:95`), and minibatches are 1,024 rows (`train.py:625`, `:404-408`). So one 9-card hand decision
(763 moves) pads a whole minibatch of mostly 7-candidate shop rows to K = 763. Measured with `learner_pad.py`
(`build_torch_net(feat_version=1)`, CPU, 2 threads, B = 256, bytes held by autograd's saved tensors scaled to
B = 1,024):

| K | 14 | 24 | 450 | 1,300 |
| --- | --- | --- | --- | --- |
| saved for backward, per 1,024-row minibatch | 103 MiB | 158 MiB | **2,503 MiB** | 7,182 MiB |
| CPU fwd+bwd time at B = 256 (ms) | 41 | 50 | 695 | 1,974 |

The learner GPU is an RTX 3060 with 12 GiB, 2.2 GiB in use by ppo3 when read. The p99 play decision (1,279 legal
moves), padded, would use most of it. The max (4,765) would not fit at B = 1,024.

## 6. Joker rearrangement

- **One API call = one full permutation.** `rearrange` takes `jokers: int[]` (`rearrange.lua:7-9`, `:30-34`).
  It must have exactly as many indices as jokers (`:144`), with no duplicates (`:165`). It is allowed in
  SELECTING_HAND, SHOP and SMODS_BOOSTER_OPENED (`:44`). Exactly one of hand, jokers or consumables per call
  (`:54`).
- **Count with 5 jokers:** 5! = 120 orders, 119 of them a change. With 6 (Negative): 719. Hand: 8! - 1 = 40,319.
  Consumables: 1 with 2 held.
- **How many orders are distinct** (`joker_perms.py`): 80 distinct real 5-joker sets from `bot/data/plays`, each
  scored with the expert's own order evaluation (`expert.py:807-830`: mean log score of the best fast play on 10
  build-evaluation piles) over all 120 orders. The number of distinct values was:

  | Distinct values | 1 | 2 | 3 | 4 | 5 | 10 |
  | --- | --- | --- | --- | --- | --- | --- |
  | Joker sets | 63 | 10 | 1 | 3 | 2 | 1 |

  - The expert's gate (an xMult joker or a Polychrome, `expert.py:789-792`) fired on 37 of the 80. In 20 of those
    37, the order made no difference.
  - Gain of the best order over the current one: p50 0, p90 0.028, max 0.48 (log-score units). 10% of sets exceed
    the expert's 0.01 threshold.
  - Evaluating all 120 orders took 72 ms at p50 and 187 ms at p90.
- **Caveat.** This measures *scoring* only. Order also changes non-scoring effects the score model does not
  capture: Blueprint and Brainstorm copying economy jokers, and Ceremonial Dagger destroying its right neighbour.
  Today's logs propose a rearrange in 0.4% of play decisions and 2.5% of shop decisions.

## Caveats

- Legal counts come from the logged summary. The summary omits the forced card (Cerulean Bell), per-card
  usability conditions (Judgement or Ankh with no room, Hex with no jokers), free rerolls and Credit Card debt.
  Counts are therefore slightly high for consumables and slightly off for rerolls.
- `bot/data/plays` states come from an earlier collection (median 2 jokers). Sample B restricts to ≥ 4 jokers to
  match the logs, where 68% of decisions hold 5.
- Shop timings come from spliced states (real shop items and real late-game jokers), not logged late-game shops.
  The logged `ms` field of shop decisions (p50 686 ms) is the closest unspliced figure.
- Every time was measured while ppo3 used all 12 cores.
