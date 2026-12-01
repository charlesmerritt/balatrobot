# Measuring synergy with the build simulator

As of 2026-12-01. This note answers issue #11 (map #9): can the existing build-strength simulator measure
**synergy**, meaning the amount by which pieces of a build score more together than apart? The terms used are the
ones in `bot/CONTEXT.md`. It reports facts and measurements only. It does not design the final synergy score.

Code is cited as `path:line` against `bot/` at commit `799ce53` (branch `dev`), which matches the main checkout's
`bot/src` file for file. Run data come from the main checkout's `bot/runs/`, read on 2026-12-01 and only read. Every
figure in this note was computed for it, offline with the simulator, by scratch scripts that are not in the repo.
The formulas below are enough to reproduce them.

**Timings are pessimistic.** They were taken while `ppo3` trained on 12 game instances on this 12-core machine
(load average 6 to 18). The measurement used 4 `nice` processes.

## Summary

1. **The simulator can measure synergy, and it measures it with little noise.** "Strength" is `Stats.mlog`, which
   is E[log(1 + round total)] over common-random-number (CRN) draw orders (`shop.py:333`, `shop.py:386-456`). With
   it, the whole-minus-sum and leave-one-out measures defined below have a within-ante test-retest reliability of
   0.97 at n = 16 samples, and ≥ 0.98 at n = 64. A single pair interaction has noise sd 0.05 log-units against a
   spread of 0.18 across pairs.
2. **The scale decides what counts as synergy.** In log space, which is the space strength lives in and the one
   blind targets grow in, the effects behave like this:
   - Stacking xMult is exactly additive. Cavendish + Hologram X2 gives an interaction of +0.001.
   - +Chips × +Mult is about additive (+0.02).
   - +Mult + +Mult is strongly *sub*-additive (−0.63).

   In linear score space every multiplicative pair looks synergistic (+39% to +47% of the total). So "xMult
   stacking" counts as synergy only in linear space. In log space, the synergies left over are the real ones: a
   retrigger, copy or probability joker with a target, a joker with matching hand levels, or a suit joker with a
   matching deck.
3. **On 5,447 real ante-start builds (CHECKERED, expert, 891 games), the average build has *negative* log-space
   synergy.** The whole-minus-sum measure is −0.44 at ante 2 and +0.18 at ante 8 (sd ≈ 0.7), and 72% of builds
   are below 0. The cause is that the expert's builds are full of +Mult jokers (Gros Michel, Misprint, Raised Fist,
   Mystic Summit…), and they crowd each other. The positive tail is real and recognisable: Bloodstone + Oops
   (+1.09), Bloodstone + Seltzer (+1.01), Photograph + Sock and Buskin (+0.62), Pareidolia + Scary Face (+0.61),
   Blueprint + Blackboard (+0.60), Baseball + its uncommons (leave-one-out minus solo, +1.14).
4. **Sees:**
   - copy jokers: Blueprint (+1.10 with Cavendish)
   - retriggers: Hanging Chad + Photograph +0.76, Hack + Fibonacci +0.36
   - Pareidolia + face jokers (+0.68)
   - suit jokers + suit-fixing tarots (Lusty +0.64, Bloodstone +0.67 with 9 cards turned to Hearts)
   - hand-type xMult + planets (Order + Straight levels +0.47, Duo + Pair +0.12, Tribe + Flush +0.09)
   - Bull + money (+0.92)
   - Baron + Mime (+0.31)

   **Misses:**
   - economy: To the Moon + interest, Golden, Rocket (exactly 0)
   - scaling jokers' dependence on the build. Constellation + planets is exactly 0. Runner is valued as highly on
     a flush deck as on a straight deck, because `project()` grows it unconditionally.
   - progress toward a synergy. Steel Joker + new Steel cards is exactly 0, because the joker's value is read from
     its tooltip and not recomputed.
   - Brainstorm. Interaction 0 when it ends up leftmost, because `heuristic_order` only places Blueprint.
   - transient pieces counted as permanent: Seltzer has a solo of +0.46 and a leave-one-out of +0.92, but it lasts
     10 hands.
5. **Cost.** A full measure over all 2^k joker subsets takes 32 evaluations for 5 jokers: 1.44 s mean per build
   state per core at n = 16, 0.039 s per evaluation, and 4.35 s at n = 64. The cheap whole-minus-sum needs only
   k + 2 evaluations, about 0.27 s. A game has about 102 strategy decisions but only about 50 distinct builds.
   Cached per build, that adds about 14 s per game for the cheap measure and about 70 s for the full subset
   measure, against a median game of 133 s (ppo3 training). That is about +10% and about +50% game time
   respectively on an already CPU-bound machine.
6. **It does not predict winning beyond plain build strength in the positive direction.** Logistic regressions of
   the outcome on z(mlog) + z(measure), per ante, show:
   - Antes 2-4: no measure adds anything (all CIs cover 0, except an isolated ante-2/3 blip).
   - Antes 5-8: every joker-synergy measure has a **negative** coefficient. Whole-minus-sum: −0.24 [−0.40, −0.08]
     at ante 5, −0.31 [−0.50, −0.12] at ante 6, −0.25 [−0.47, −0.04] at ante 7, −0.32 [−0.61, −0.03] at ante 8.
     Pooled over antes 5-8 it is −0.27 [−0.37, −0.17] per sd, and the gain in AUC is ≤ 0.007.
   - At equal strength, builds whose strength depends on interactions lose more often. Builds whose pieces score
     well alone, or whose strength comes from hand levels and deck rather than jokers, win more. Pooled: joker
     gain −0.36 [−0.45, −0.27], joker-free strength S(∅) +0.23 [+0.17, +0.29] per sd.
   - On ppo3/ppo2 *final* builds at ante 8 (1,645 ppo3 games), synergy adds nothing (−0.04 [−0.20, +0.12]), while
     the xMult count does (+0.31 [+0.17, +0.45]).

## Setup

### Strength

`S(build) = Stats.mlog` = mean over n sampled draw orders of log(1 + total). The total comes from a full simulated
round in `total_mode`: every hand is played, and a discard chases the best draw (`shop.py:401-456`, `sim.py:734`).
Builds are made with `Valuer.build(jokers=…, hands=…, deck=…)` (`shop.py:747-776`), so the measure includes the
valuer's choices:
- scaling jokers at a projected value (`project`, `shop.py:231-291`)
- `heuristic_order` (`shop.py:656-671`)
- STRUCT hand, discard and hand-size modifiers (`shop.py:171-178`)

All subsets of one state share one `BuildEval`, and so the same draw orders (CRN). The rollout re-chooses its plays
for each subset, so a piece is valued under play adapted to the build it sits in. That is what a synergy measure
should do.

### Measures (all in log-units of strength)

For a build with jokers J = {1..k}, levels L and deck D, write S_X for the strength with joker subset X and the
same L and D:

- **Whole minus sum (`syn_tot`)**: (S_J − S_∅) − Σ_x (S_{x} − S_∅). This is what the jokers add together, minus
  what each adds alone to an empty build.
- **Leave-one-out minus solo (`syn_loo`)**: Σ_x [(S_J − S_{J∖x}) − (S_{x} − S_∅)]. For each piece, how much more
  the build loses without it than the piece is worth alone. It also gives a per-joker score.
- **Pair interaction in context (`pair_ctx`)**: I(a,b | J) = S_J − S_{J∖a} − S_{J∖b} + S_{J∖ab}. The issue's
  formula, with the rest of the build as the base. Reported as the sum over pairs (`pair_ctx_sum`) and as the sum
  of the positive part only (`pair_ctx_pos`, a "superlinear aggregate").
- **Pair interaction from empty (`pair_emp`)**: S_{ab} − S_a − S_b + S_∅.
- **Jokers × levels (`syn_lv`)**: (S_J(L) − S_J(L₀)) − (S_∅(L) − S_∅(L₀)), with L₀ = all hands at level 1.
- **Jokers × deck (`syn_dk`)**: the same with D₀ = the unmodified starting deck. D₀ gets different draw orders,
  because CRN only holds for the same deck, so this one is noisier.
- **Linear-space whole minus sum (`syn_tot_lin`)**: the `syn_tot` formula on E[total], divided by E[total] of the
  whole build.

Each state evaluates every subset for k ≤ 5. For k ≥ 6 it evaluates ∅, singles, J∖x, J∖xy and J. On top of that:
4 evaluations for L₀ and D₀, and k for singles at L₀.

### Data

- **Ante-start states.** The first `BLIND_SELECT` of each ante in the expert decision logs
  `runs/decisions/{abA_base1, abB_v5a, deck1}/w*.jsonl`. The `Run` is rebuilt from the summary with
  `replay.run_of`. Outcomes are joined from `runs/eval/<run>.jsonl` by `game_id`, and infra failures are dropped.
  CHECKERED only, antes 2-8, ≥ 2 jokers: **5,447 states from 891 games**, with win rates of 41% (ante 2) to 75%
  (ante 8, among games that reached it). These are the expert's builds. The ppo runs keep no per-decision logs.
- **Final builds of ppo games that reached ante 8.** From `runs/eval/rl_ppo3_{train,eval}.jsonl`, every second
  game: 1,645 games, 78% won. Lossy:
  - jokers are keys only, with no tooltip, so scaling jokers are at their fresh values
  - the deck is assumed to be the unmodified CHECKERED deck
  - levels are rebuilt from `HAND_BASE`

## Cost

Measured in the main 5,447-state run (n = 16, 4 processes, busy machine):

| jokers k | states | evaluations / state | s / state / core |
| --- | --- | --- | --- |
| 2 | 96 | 10 | 0.28 |
| 3 | 339 | 14 | 0.46 |
| 4 | 471 | 21 | 0.69 |
| 5 | 4,508 | 40 | 1.61 |
| 6 | 33 | 38 | 1.56 |

- **Per evaluation.** 0.039 s at n = 16. The same 273 states took 1.40 s at n = 16 and 4.35 s at n = 64, so cost
  is about linear in n. That matches the "~0.06 s per new build" that `scripts/augment_st.py` reports for the
  `strength_info` evaluation.
- **Per game.** Counted over 208 expert games in `abA_base1/w0.jsonl`: 102.3 strategy decisions (SHOP,
  BLIND_SELECT, packs), but only 49.9 distinct (jokers with tooltips, levels, ante) builds and 14.5 distinct joker
  sets. Caching per build is therefore worth about 2×. Caching solos per (joker, levels, deck) is worth more,
  because they do not depend on the other jokers.
- **Online budget.** Median game length is 133 s (ppo3 training games).
  - Cheap `syn_tot` (S_∅ + k solos + S_J, with S_J already computed for `info["st"]`): about 6 evaluations, about
    0.25 s per new build, about 12-14 s per game (about +10%).
  - `syn_loo`: also needs J∖x. The expert computes these through `joker_contrib`, but only for selling decisions
    (`shop.py:899-923`), so they add about k evaluations more.
  - Full subset or pair measure: about 1.4 s per new build, about 70 s per game (about +50%).

  Every actor runs its own simulator on the same 12 saturated cores, so this is CPU taken from the game
  processes. It is not idle time.
- **Scoring candidate moves.** Rewarding the change in the score at a shop decision would multiply this by the
  number of candidates (2-10), unless only the chosen move's resulting build is scored. The issue's reward-on-change
  design needs only the latter.

## Noise

There were three independent runs on the same states: seeds 0, 1 and 2 at n = 16 (544 states in common), and
seed 3 at n = 64 (273 states). In the table:
- "noise sd" is the test-retest sd at n = 16, var(s1 − s2)/2.
- "spread" is the between-state sd within an ante.
- Reliability = 1 − noise var / spread var.
- The n = 64 noise is derived from var(n16 − n64) − var(n16 noise), and is rough.

| measure | noise sd (n=16) | spread (within ante) | reliability n=16 | noise sd (n=64) | reliability n=64 |
| --- | --- | --- | --- | --- | --- |
| mlog (strength) | 0.063 | 0.585 | 0.99 | 0.01 | 1.00 |
| syn_tot | 0.130 | 0.729 | 0.97 | 0.08 | 0.99 |
| syn_loo | 0.206 | 1.299 | 0.97 | 0.17 | 0.98 |
| pair_ctx_sum | 0.238 | 0.658 | 0.87 | 0.18 | 0.92 |
| pair_ctx_pos | 0.124 | 0.562 | 0.95 | 0.07 | 0.99 |
| pair_emp_sum | 0.286 | 1.052 | 0.93 | 0.14 | 0.98 |
| syn_lv | 0.089 | 0.323 | 0.92 | ~0 | ~1.00 |
| syn_dk (no CRN) | 0.075 | 0.171 | 0.81 | 0.07 | 0.81 |
| syn_tot_lin | 0.025 | 0.188 | 0.98 | 0.03 | 0.98 |

- A single pair interaction has noise sd 0.049 against a spread of 0.181 over 4,919 pairs.
- In the controlled probes (6 seeds, n = 32), interaction sds were 0.00-0.15 log-units. The largest belong to
  probabilistic or draw-dependent effects: Order + Straight levels 0.12, Tribe + Order 0.12, suit tarots + Flush
  levels 0.15.
- Deterministic multiplicative pairs have sd 0, because CRN makes them exact.
- Differencing four noisy strengths makes the measures noisier than strength itself, but CRN keeps them far below
  the between-build spread.

## What it sees and what it misses

### Controlled probes

A synthetic ante-4 build was used (4 hands, 3 discards, hand size 8, standard 52-card deck unless "checkered"):
I = S(A+B) − S(A) − S(B) + S(base), as the mean over 6 seeds at n = 32. "Lin" is the same in E[total], relative
to E[total] of A+B.

| probe | S(A)−S(base) | S(B)−S(base) | I (log) | sd | I (lin, rel.) |
| --- | --- | --- | --- | --- | --- |
| xMult + xMult: Cavendish + Hologram X2 | 1.10 | 0.87 | **+0.00** | 0.00 | +0.39 |
| +Mult + +Mult: Joker + Gros Michel | 0.86 | 1.63 | **−0.63** | 0.04 | +0.00 |
| +Chips × +Mult: Ice Cream + Gros Michel | 0.88 | 1.63 | +0.02 | 0.03 | +0.47 |
| hand-type +Mult + planets: Jolly + Pair lv+3 | 1.14 | 0.83 | −0.21 | 0.06 | +0.24 |
| hand-type xMult + planets: Duo + Pair lv+3 | 0.58 | 0.83 | +0.12 | 0.04 | +0.32 |
| Tribe + Flush lv+3 (checkered) | 0.64 | 1.39 | +0.09 | 0.04 | +0.41 |
| Order + Straight lv+3 | 0.45 | 1.19 | **+0.47** | 0.12 | +0.60 |
| same hand: Duo + Jolly | 0.58 | 1.14 | +0.10 | 0.05 | +0.36 |
| different hands: Tribe + Order | 0.29 | 0.45 | **−0.22** | 0.12 | −0.19 |
| suit +Mult + Sun ×3: Lusty + 9 cards→Hearts | 0.64 | 0.12 | **+0.64** | 0.11 | +0.51 |
| suit xMult + Sun ×3: Bloodstone + 9 cards→Hearts | 0.25 | 0.12 | **+0.67** | 0.08 | +0.50 |
| 9 cards→Hearts + Flush lv+3 | 0.12 | 1.16 | +0.21 | 0.15 | +0.21 |
| Blueprint + Cavendish | 0.00 | 1.10 | **+1.10** | 0.00 | +0.67 |
| Brainstorm + Cavendish | 0.00 | 1.10 | **0.00** | 0.00 | 0.00 |
| Blueprint + Joker | 0.00 | 0.86 | +0.45 | 0.02 | +0.36 |
| Hanging Chad + Photograph | 0.25 | 0.42 | **+0.76** | 0.05 | +0.60 |
| Sock and Buskin + Scary Face | 0.13 | 0.48 | +0.21 | 0.06 | +0.24 |
| Hack + Fibonacci | 0.09 | 1.42 | +0.36 | 0.04 | +0.37 |
| Pareidolia + Scary Face | 0.00 | 0.48 | +0.68 | 0.10 | +0.48 |
| To the Moon + $40 | 0.00 | 0.00 | **0.00** | 0.00 | 0.00 |
| Golden Joker + Rocket | 0.00 | 0.00 | **0.00** | 0.00 | 0.00 |
| Bull + $40 | 0.00 | 0.00 | +0.92 | 0.04 | +0.58 |
| Runner (+0) + Straight lv+3 | 0.62 | 1.19 | −0.21 | 0.07 | +0.13 |
| Runner (+0) on checkered + Flush lv+3 | 0.49 | 1.39 | −0.16 | 0.02 | +0.17 |
| Constellation (X1) + Flush lv+3 | 0.41 | 1.39 | **0.00** | 0.00 | +0.25 |
| Steel Joker (X1 tooltip) + 4 Steel cards | 0.00 | 0.20 | **0.00** | 0.00 | 0.00 |
| Steel Joker (X1.8 tooltip) + 4 Steel cards | 0.59 | 0.20 | 0.00 | 0.00 | +0.08 |
| Baron + Mime | 0.18 | 0.00 | +0.31 | 0.08 | +0.31 |

How to read the table:

- **Log versus linear.** In log space, xMult and chips × mult pairs are additive and +Mult pairs are
  sub-additive. log(c·(m₁+m₂)) is concave in the mults, while xMults add as logs. So the ticket's "xMult stacking"
  is not synergy in the log-space sense; it is plain multiplication. The linear-space measure rewards every
  multiplicative pair (+0.24 to +0.67) and cannot separate real synergy from multiplication.
- **Hand-type jokers + planets.** Seen, with the sign set by the joker's type. A +Mult hand joker plus levels of
  the same hand is sub-additive (Jolly −0.21), because both add mult to one hand. An xMult hand joker plus levels
  is positive, and it is strongest when the levels make the hand worth choosing at all (Order + Straight +0.47).
  Two hand-type jokers on *different* hands interfere (−0.22): a play scores only one hand type.
- **Suit jokers + suit-fixing tarots.** Seen strongly (+0.64 / +0.67). Deck edits get new draw orders, so the
  noise is higher (sd 0.08-0.11). On CHECKERED the starting deck is already two-suit, which is why `syn_dk` on real
  builds is small (−0.03 to −0.09).
- **Blueprint.** Seen: `heuristic_order` places Blueprint before the last xMult joker (`shop.py:660-671`), and the
  scorer resolves copies (`scoring.py:534-547`). **Brainstorm** copies the leftmost joker, but `heuristic_order`
  does not place it. With Brainstorm sorted leftmost it copies itself and scores 0. In real builds it copies
  whichever non-xMult joker ends up leftmost: mean leave-one-out minus solo +0.55, against +0.76 for Blueprint.
  The real game reorders jokers by permutation search after buying (`shop.py:656-659`), so the simulator
  undervalues Brainstorm.
- **Retriggers and probability jokers.** Seen. Retriggers are scored per card (`scoring.py:1150-1180`) and Oops
  is modelled (`scoring.py:472`).
- **Economy.** Missed by construction. Strength is a round score, and money jokers have no scoring effect. In real
  builds, Golden, Rocket and Egg show a non-zero solo only when they carry a Foil, Holo or Polychrome edition
  (all 87 non-zero cases). The money value lives outside the simulator: `ECON_PER_ROUND` / `Valuer.econ`
  (`shop.py:121-143`, `shop.py:837-846`) and `money_value` (`shop.py:586-607`). Money that *scores* is seen, because
  `Ctx.money` feeds Bull and Bootstraps (`shop.py:416`), but only at the current money.
- **Scaling jokers.** Valued at `project()`, a fixed growth that depends only on ante (and, for Vampire and Lucky
  Cat, on enhancement counts) (`shop.py:231-291`). The projection never asks whether the build will feed the
  scaling:
  - Constellation + planets: exactly 0 interaction.
  - Runner on a flush deck is projected at 0.49, close to its 0.62 on a standard deck, though it grows only on
    Straights.
  - Green Joker's projected solo is +0.98 on real builds, and it ranks among the worst "synergy" jokers (−0.45),
    because it is +Mult.
- **Progress toward a synergy.** Missed. A joker's current value is read from its tooltip (Steel Joker:
  `scoring.py:279`), not recomputed from the build. Adding Steel cards therefore changes nothing for Steel Joker in
  the simulator (I = 0.00), though in the game each Steel card adds X0.2. More generally the measure is a function
  of the build as it is now: a half-assembled combination is worth only what its present pieces score, and the
  missing partner is worth 0 until it is owned.
- **Transient pieces.** Treated as permanent. Seltzer keeps its tooltip and retriggers every card for every
  simulated hand: solo +0.46, leave-one-out +0.92, pairs with Bloodstone +1.01 and Photograph +0.59. Its real life
  is 10 hands. Ramen and Popcorn decay, and their projections take off only a fixed amount.

### Real builds: what the measure finds

These are from the 5,447 expert ante-start states. Pair interactions are in context, as means over occurrences:

- 52% of 49,514 joker pairs interact negatively, and 30% have |I| > 0.1.
- **Top pairs (n ≥ 20):**
  - Bloodstone + Oops +1.09
  - Bloodstone + Seltzer +1.01
  - Photograph + Sock and Buskin +0.62
  - Pareidolia + Scary Face +0.61
  - Blackboard + Blueprint +0.60
  - Photograph + Seltzer +0.59
  - Blueprint + Card Sharp +0.54
  - Order + Shortcut +0.46
  - Baseball + Card Sharp +0.40
  - Hanging Chad + Photograph +0.37 (n = 114)
  - Burglar + Mystic Summit +0.26: Burglar sets discards to 0, which is Mystic Summit's condition
- **Bottom pairs:**
  - Gros Michel + Half −0.55
  - Half + Mystic Summit −0.54
  - Half + Misprint −0.44
  - Green Joker + Misprint −0.28
  - generally any two +Mult jokers
- **Per joker (leave-one-out minus solo, n ≥ 40):**
  - Highest: Baseball +1.14 (solo +0.02, so all of its value is interaction), Oops +0.82, Blueprint +0.76,
    Sock and Buskin +0.57, Brainstorm +0.55, Pareidolia +0.54, Seltzer +0.46.
  - Lowest: every flat +Mult joker, −0.3 to −0.54 (Gros Michel, Misprint, Raised Fist, Mystic Summit, Droll,
    Green Joker, …).
- **xMult jokers sit near 0**, as log-additivity predicts: Card Sharp +0.07, Cavendish +0.05, Madness +0.02.

## Does it predict winning beyond plain build strength?

The setup is the HANDOFF Phase 4 one (`bot/HANDOFF.md:222-240`): a logistic regression of the outcome (run won)
on the build at the start of each ante. Here it uses z(mlog) + z(measure), within each ante. Reported values:
- the measure's coefficient in logit per sd, with a Wald 95% CI
- the likelihood-ratio p against mlog alone
- the gain in AUC

mlog alone has a coefficient per log-unit of 0.29, 1.10, 1.16, 1.57, 1.70, 2.00 and 2.14 at antes 2-8, and an AUC
of 0.55 to 0.79. That is consistent with HANDOFF's "~1.0-2.0 logit per log-unit".

| ante (n, wins) | syn_tot | syn_loo | pair_ctx_pos | syn_lv | syn_tot_lin | n xMult |
| --- | --- | --- | --- | --- | --- | --- |
| 2 (893, 369) | +0.07 [−0.07, +0.20] | +0.07 [−0.07, +0.21] | +0.05 [−0.09, +0.19] | −0.03 [−0.16, +0.10] | +0.02 [−0.15, +0.19] | +0.05 [−0.08, +0.18] |
| 3 (894, 371) | +0.09 [−0.05, +0.22] | +0.07 [−0.06, +0.21] | −0.03 [−0.17, +0.12] | −0.21 [−0.35, −0.07] | −0.27 [−0.46, −0.07] | −0.04 [−0.18, +0.10] |
| 4 (888, 373) | −0.12 [−0.27, +0.02] | −0.12 [−0.27, +0.03] | −0.15 [−0.30, +0.01] | −0.07 [−0.21, +0.07] | −0.21 [−0.41, −0.01] | +0.00 [−0.15, +0.15] |
| 5 (860, 372) | −0.24 [−0.40, −0.08] | −0.26 [−0.43, −0.09] | −0.34 [−0.52, −0.15] | −0.17 [−0.31, −0.02] | −0.30 [−0.50, −0.10] | −0.07 [−0.23, +0.09] |
| 6 (775, 372) | −0.31 [−0.50, −0.12] | −0.35 [−0.55, −0.15] | −0.34 [−0.54, −0.13] | −0.19 [−0.34, −0.03] | −0.44 [−0.65, −0.22] | −0.17 [−0.35, +0.01] |
| 7 (644, 372) | −0.25 [−0.47, −0.04] | −0.27 [−0.50, −0.05] | −0.37 [−0.60, −0.13] | −0.21 [−0.39, −0.03] | −0.39 [−0.62, −0.16] | −0.05 [−0.26, +0.15] |
| 8 (493, 370) | −0.32 [−0.61, −0.03] | −0.37 [−0.69, −0.05] | −0.53 [−0.86, −0.20] | −0.12 [−0.36, +0.11] | −0.47 [−0.76, −0.18] | −0.02 [−0.27, +0.22] |

Pooled over antes, with ante dummies and a per-ante z(mlog) slope:

| measure | antes 2-8 (n = 5,447) | antes 5-8 (n = 2,772) |
| --- | --- | --- |
| syn_tot | −0.10 [−0.16, −0.04], p = 0.002 | −0.27 [−0.37, −0.17], p < 1e-4 |
| pair_ctx_pos | −0.16 [−0.22, −0.09], p < 1e-4 | −0.36 [−0.48, −0.25], p < 1e-4 |
| syn_lv | −0.14 [−0.19, −0.08], p < 1e-4 | |
| syn_dk | +0.03 [−0.03, +0.09], p = 0.36 | |
| joker gain S_J − S_∅ | −0.36 [−0.45, −0.27] | |
| joker-free strength S_∅ | +0.23 [+0.17, +0.29] | |
| n xMult jokers | −0.03 [−0.10, +0.03] | −0.09 [−0.18, +0.01] |
| money | | +0.27 [+0.18, +0.36] |
| n scaling jokers | | +0.04 [−0.04, +0.13] |

All AUC gains over mlog alone are ≤ 0.016 per ante and ≤ 0.007 pooled.

Robustness of the negative `syn_tot` sign:

| subset | coefficient (pooled) |
| --- | --- |
| exactly 5 jokers (n = 4,508) | −0.13 [−0.21, −0.06] |
| without Baseball, Oops, Blueprint, Brainstorm, Seltzer and Bloodstone, antes 2-8 | −0.06 [−0.12, +0.01] |
| the same, antes 5-8 | −0.12 [−0.21, −0.02] |
| arm abA_base1 | −0.11 [−0.20, −0.01] |
| arm abB_v5a | −0.04 [−0.14, +0.05] |
| arm deck1 | −0.21 [−0.40, −0.02] |

**ppo3 final builds** (ante 8 reached, n = 1,645, 1,290 won): mlog 0.76 [0.62, 0.90] per sd, AUC 0.70.
- syn_tot −0.04 [−0.20, +0.12]
- syn_loo −0.04 [−0.21, +0.13]
- pair_ctx_pos −0.14 [−0.30, +0.03]
- syn_tot_lin −0.29 [−0.45, −0.12]
- syn_lv +0.27 [+0.13, +0.40]
- n xMult +0.31 [+0.17, +0.45]

Taken alone, without mlog, the synergy measures correlate positively with winning (syn_tot +0.30 [+0.16, +0.43]).
Within an ante they also correlate with mlog (r = 0.31 for syn_tot in expert data, 0.50 in ppo3 final builds).
All of that is explained by strength.

What these numbers say and do not say:

- **Simulator synergy is not an extra predictor of winning; at fixed strength it predicts slightly worse
  outcomes late.** At antes 5-8 the effect is about −0.25 to −0.35 logit per sd. Compare about +1.1 to +1.5 per sd
  for mlog. Several mechanisms in this note would produce that sign:
  - **Overstated interactions.** Seltzer is treated as permanent. Probability jokers are counted at expectation
    (Bloodstone, Oops).
  - **Fragility.** A build whose strength needs two pieces together loses it to a boss that debuffs or disables a
    joker (Crimson Heart, Verdant Leaf), or to a suit or face debuff.
  - **Fewer self-sufficient pieces.** At equal mlog, a high `syn_tot` means a lower sum of solos plus S_∅.

  The data here do not separate these mechanisms. Removing the six most "interaction-heavy" jokers halves the
  pooled effect but leaves it negative at antes 5-8.
- **The positive residuals are elsewhere.** In the expert data they are joker-free strength (levels and deck,
  S_∅) and money. In the ppo3 final builds they are the xMult count and levels × jokers. In the expert ante-start
  data, the xMult count is *not* significant beyond mlog (−0.03 pooled). That differs from the HANDOFF diagnosis
  (+0.16 to +0.40 logit per xMult joker), which used deck1 plus RED v2/v4 games and an older valuer.
- **Caveats.**
  - Observational: these are the expert's builds, chosen by a valuer that already prices strength.
  - The ppo final-build data are lossy (no tooltips, deck assumed).
  - Ante-8 samples are conditioned on reaching ante 8.
  - CIs are Wald CIs on one state per game per ante. They are not adjusted for the dozens of measure × ante tests
    in this note, so treat single p ≈ 0.02-0.05 cells as weak.

## Open points for the score design (facts, not decisions)

- **The scale must be chosen on purpose.** Log-space interaction finds combination synergies and calls xMult
  stacking neutral. Linear-space interaction calls everything multiplicative synergy.
- The simulator has no notion of **economy, future scaling or partial progress**. A synergy score that has to
  reward those needs inputs from outside the simulator:
  - `ECON_PER_ROUND`
  - a build-aware projection: does the build play Straights for Runner, use planets for Constellation, add Steel
    cards for Steel Joker?
  - which pieces of a known combination are missing
- **Two valuer gaps bias the simulator's synergy:**
  - Brainstorm placement (`heuristic_order`)
  - tooltip-frozen values (Steel Joker, and any joker whose value depends on the deck)
- **Transient jokers** (Seltzer, Ramen, Popcorn, Ice Cream) are scored at near-current value. They inflate both
  strength and interaction.
