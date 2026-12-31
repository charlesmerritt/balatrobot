# POMDP formulation vs. the PPO training paradigm

As of 2026-11-30. Scope: the unseeded formulation (ADR 0001) of the Balatro RL bot on CHECKERED / WHITE, as
implemented in `bot/` at that date. That includes the uncommitted changes in progress on that day: hard-case
replay cycles in `bot/scripts/train.py` and `bot/src/balatro_rl/hard_cases.py`, and run `ppo3`, which unfreezes the
play phase. The note sets the team's formal POMDP model of a Balatro run against what the trainer actually
optimises. It then derives ranked changes. Code is cited as `path:line` against the working tree of that date.
The game's own Lua (version `1.0.1o-FULL`, `~/.local/share/balatrobot-native/game/globals.lua:1`) is not in the
repo; it is cited from the local runtime copy under `~/.local/share/balatrobot-native/game/` (abbreviated
`GAME/`). Literature is cited to primary sources, listed under [References](#references). Run data (`bot/runs/`)
was read on 2026-11-30, and every figure computed from it is labelled as such.

## Summary

1. **The KL anchor and the entropy bonus set a fixed-point temperature that is large compared with typical shop
    advantages.** The trainer pulls toward a BC policy that is now about 15 points worse than the policy it
    regularises, and nothing anneals that pull. Ignoring clipping, the per-state optimum of the loss in
    `bot/scripts/train.py:442` is π ∝ π_BC^{β/(β+c_H)}·exp(Â/(β+c_H)) on *normalised* advantages
    (`train.py:398`). With ppo2/ppo3 settings that is a temperature of about 0.0024 in P(win) units. The anchor is
    bc2 (42.5% in game, `bot/HANDOFF.md:418`), while ppo2's greedy policy wins about 57-60%, and KL(π‖π_BC) has
    reached 0.80 nats. These are run data, from `bot/runs/rl/ppo2/metrics.jsonl` and `eval.jsonl`. A KL-regularised
    objective is not the unregularised one (Geist et al., 2019; Vieillard et al., 2020).
2. **Stochasticity is a measured cost, not a benefit, so the formal prescription holds: train stochastic, deploy
    deterministic, and anneal the entropy.** At ppo2 v140-179, sampled training games won 51.5% [50.0, 53.1]
    (n = 3,853), while greedy games won 57.4% [54.7, 60.1] (n = 1,293), and policy entropy *rose* from 0.26 (ppo1)
    to 0.41 (run data). A memoryless policy on lossy features could in principle prefer randomisation (Singh et al.,
    1994). The data show no sign of that here.
3. **GAE's λ counts network decisions, not game time, so credit for early-run strategy reaches the terminal reward
    almost entirely through the critic.** At about 96 network decisions per game (ppo2; 9,210 steps / 96 games),
    λ^T = 0.95^96 ≈ 0.007 (`train.py:250-273`). Unfreezing SELECTING_HAND in ppo3 shortens the horizon further in
    game time. The semi-MDP view (Sutton et al., 1999) says the discount, here the λ-weighting, should depend on
    elapsed duration.
4. **The policy's action set is a strict subset of the legal moves, so PPO optimises over a restricted policy class
    (`J*_{A'} ≤ J*`), contrary to `bot/CONTEXT.md:62-63`.** It can sell a joker only to swap it for one of the 2-3
    weakest (`bot/src/balatro_rl/shop.py:876-889`) or when the expert judges it harmful (`expert.py:568-583`). It
    cannot take a pack joker with full slots (`expert.py:720`), and it uses tarots only with the expert's targets
    (`expert.py:744-760`).
5. **The observation map ψ drops several components of the information state x_t, so the "Markov policy suffices"
    result (Prop. 2) does not yet apply to the network as built.** Missing are held tags (not exposed by the API,
    `src/lua/utils/gamestate.lua:720-811`), categorical joker state such as the Idol card or the Ancient suit
    (`features.py:313-317` keeps only numbers), the stake, and the remaining-pool composition. A recurrent "intent"
    (`bot/CONTEXT.md:46-49`) is not implemented (`policy_net.py:112-120`). Under Prop. 2 adding the missing
    components is the cheaper fix.
6. **Hard-case replays reweight seeds rather than restart from states, and their outcomes regress to the mean.**
    Each replay is a whole game from `start(seed)` (`hard_cases.py:1-16`, `train.py:880-906`), not a restart from
    the unfavourable state that `bot/CONTEXT.md:94-98` defines. A replay shifts the training objective to
    J_ν = 0.8·J + 0.2·J_hard and enters the critic's targets unmarked. The restart-distribution argument (Kakade &
    Langford, 2002) applies only to state restarts. That needs `save`/`load` snapshots with the RNG
    re-determinised, which `save_run` makes possible because it serialises `G.GAME.pseudorandom`
    (`GAME/functions/misc_functions.lua:1452-1480`).
7. **Prop. 1 and Prop. 2 hold only under an idealisation that the game's RNG violates in two checkable ways.**
    The Mark's face-down cards are not exchangeable with the deck. The planner models this (`planner.py:494-504`),
    but ψ does not. A 41-bit seed is also, information-theoretically, identified by the first round's draws. The
    policy class cannot exploit this, and ADR 0001 forbids it, so the formal model should state its
    "computationally bounded agent" assumption. The keyed-stream RNG
    (`GAME/functions/misc_functions.lua:298-313`) is also what makes common random numbers available almost for
    free.
8. **Checkpoint comparisons are unpaired and under-powered.** Checkpoints are compared on fresh-seed 60-game
    windows, each about ±12 points (`HANDOFF.md:148-151`). At J ≈ 0.5, an unpaired test needs about 1,570 games
    per arm to detect +5 points (α = 0.05, power 0.8), and a paired dev-seed test about 780. Showing J > 0.60 at
    95% confidence with 500 games requires an observed rate of at least about 64.4%.

## Background: the current paradigm

**Decision split.** The expert's candidate generator proposes the moves at every decision (`runner.py:267`).
`NetPolicy` decides only in `phases` and only when there are at least 2 candidates. It defers to the expert's
argmax elsewhere (`rl_policy.py:26-27, 66-67`). ppo1/ppo2 trained SHOP, SMODS_BOOSTER_OPENED and BLIND_SELECT
(`train.py:604`, `runs/rl/ppo2/config.json`). ppo3 (started 2026-11-30) adds SELECTING_HAND, where the network
chooses among the planner's candidates (`HANDOFF.md:129-134`). The planner maximises P(clear) plus small
tie-breaks: p_clear + 0.003·hands_left + 0.02·progress + 0.004·money (`planner.py:568-578`). Certain clears are
broken by money (`planner.py:216-224`).

**Network.** The network is a candidate-pointer network. State encoder: global vector g, four tokens, a DeepSets
mean+max over jokers, and a sum over consumables. Candidate encoder: features plus item tokens. Logits are masked
to the candidate set (`policy_net.py:83-120`). The critic is V(ψ(x)) from a separate, smaller encoder with no
candidate inputs (`policy_net.py:77-81, 99-102`). There is no recurrent state (`policy_net.py:112-120`), and the
policy featurises only the current decision (`rl_policy.py:69-76`).

**Features ψ.** The global vector holds: phase; ante, round and progress; money; hands and discards left; slot
counts and limits; reroll cost; blind scores and statuses; current blind and chips; per-hand
level/chips/mult/played/played-this-round; owned vouchers; composition of the unseen multiset and of the hand
(rank, suit, enhancement, edition, seal, debuff, unknown); the expert's base value and main hand; and the deck name
(`features.py:198-252`). Version 2 adds the expert's build-strength statistics (`features.py:265-282`,
`expert.py:150-190`). ppo2 and ppo3 use version 1 (`runs/rl/ppo2/policy_v179.npz` meta `feat_version: 1`).
Joker features are edition, sell value, eternal, debuff, position and parsed numeric live values
(`features.py:303-335`). Consumables are tokens only (`features.py:338-339`). Candidate features include the
expert's value, its gap to the best candidate, and the planner's p_clear (`features.py:465-513`). No seed or deck
order is used. The seed is stripped (`runner.py:107-110`), the deck becomes a canonically sorted multiset, and
face-down hand cards are masked into `unseen` (`state.py:362-375`).

**Learner.** PPO-clip runs over the network's own decision points only (`train.py:380-445`). GAE uses γ = 1 and
λ = 0.95 (`train.py:250-273, 632`). The reward is +1 on a win. Optional potential shaping
Φ = c·blinds_passed/24 with Φ(terminal) = 0 is off in every run (`train.py:264, 267, 633`;
`runs/rl/ppo2/config.json`). Advantages are normalised per batch (`train.py:398`). The loss is
pg + 0.5·vloss − c_H·H + β·KL(π‖π_BC) (`train.py:442`). The KL anchor is a frozen BC net (`train.py:316-327`).
ppo2 and ppo3 use β = 0.01 and c_H = 0.003 (defaults 0.05 and 0.002, `train.py:630-631`). Behaviour
log-probabilities come from actors that reload weights at game start (`train.py:150-155`, `rl_policy.py:84-95`).
Every 4th game per actor is greedy and is used only for evaluation (`train.py:169-185`).

**BC.** Soft cross-entropy against softmax(gap/τ), with τ = 0.005 in shop, packs and plays (`bc.py:43-52`). The
value head is trained by MSE on game outcomes. bc2's critic reached a correlation of 0.44 (`HANDOFF.md:414-416`).

**Seeds and replays.** Training and evaluation use fresh CSPRNG seeds (`seeds.py:20-25`, `train.py:173`).
Hand-queued seeds and hard-case replay cycles go through `seed_queue` (`train.py:836-906`). A hard case is a lost
game, or a game won on its last hand (`hard_cases.py:28-37`). It is replayed from the seed start, at most 3 times
or until 2 wins (`hard_cases.py:94-121`), with replays capped at 20% of training games (`hard_cases.py:25`,
`train.py:683-689`). Replays are trained on (`train.py:993`) but kept out of `recent200` (`train.py:982-989`).

**Reported results.** CHECKERED / WHITE, Wilson 95% CIs:

| Policy                       | Win rate [95% CI]  | Games | Source           |
| ---------------------------- | ------------------ | ----- | ---------------- |
| Expert                       | 47.0% [37.5, 56.7] | 100   | `HANDOFF.md:340` |
| BC (bc2)                     | 42.5% [34.0, 51.4] | 120   | `HANDOFF.md:418` |
| ppo1, pooled greedy          | 45.2% [40.8, 49.7] | 480   | `HANDOFF.md:425` |
| ppo2, greedy windows v88-177 | 57.2% [55.4, 59.0] | 2,880 | run data         |
| ppo2, last 10 windows        | 59.5% [55.5, 63.4] | 600   | run data         |

## The formal model (reference)

This note uses the team's model as given. The run is a finite, undiscounted POMDP ⟨S, A, f, R, O, φ, b₀⟩ in which
Nature draws a seed ω once and the dynamics s' = f(s, a; ω) are then deterministic. R = 1{win}, and the objective is
J(π) = P(win) (Kaelbling et al., 1998).

- **Prop. 1.** Within a round, the draw order is uniform over permutations of the unseen multiset U_t.
- **Prop. 2.** If future chance draws are independent of the past given the observable state, the information
    state x_t is sufficient, so the problem is an MDP on x_t.
- **Theorem 1.** A deterministic Markov optimal policy exists. Stochastic policies can help only when the policy is
    memoryless on lossy features (Singh et al., 1994).
- **Decomposition.** The run is a semi-MDP whose options are rounds. The correct tactical objective is
    1{clear}·V\*(x_end).
- **Bounds.** J(π) ≤ J\* ≤ E[W(ω)] (Brown et al., 2010).
- **Seed regimes.** U (seed unobservable), R (seed replayed n times) and K (seed known), with J_U = J\* ≤ J_R(n) ≤ J_K.

Two corrections from the game source refine the model; neither changes its conclusions for the policy class used
here.

- **Seed prior.** Vanilla seeds are not uniform over 34^8. `random_string` draws a digit with probability 0.3, a
    letter A-N with 0.385 and a letter P-Z with 0.315 (`GAME/functions/misc_functions.lua:270-276`), and seeds it
    from the cursor position and time (`misc_functions.lua:245`). The bot's prior *is* uniform
    (`seeds.py:20-25`). J is therefore defined relative to the bot's seed distribution. This is immaterial unless
    outcomes depend on the seed beyond `pseudohash`.

- **Keyed RNG streams.** Every random event draws from a per-purpose stream:
    `G.GAME.pseudorandom[key] ← frac(2.134453429141 + 1.72431234·x)`, rounded to 13 decimals and mixed with
    `hashed_seed` (`misc_functions.lua:298-313`). That value seeds LuaJIT's Tausworthe PRNG
    (`misc_functions.lua:315-319`; LuaJIT extensions documentation). Keys are tied to purpose and ante:

    - round shuffles use `'nr'..ante` (`GAME/functions/state_events.lua:344`);
    - shop card types use `'cdt'..ante` (`GAME/functions/UI_definitions.lua:766`);
    - joker rarity uses `'rarity'..ante..append` (`GAME/functions/common_events.lua:1969`).

    Two consequences follow. First, two trajectories on the same ω share Nature's draws until their actions advance
    different numbers of calls on a stream. Rerolls and pack openings do this, and so does the pool, which excludes
    every card currently in existence: `used_jokers` is set when a card is created and cleared when the last copy
    is removed (`GAME/card.lua:349-354, 4742-4748`; `common_events.lua:1987`). Second, the future shop distribution
    is a computable function of x_t, as Prop. 2 requires.

## Comparison by axis

### (a) Objective and credit assignment

**Current practice.** Rewards are terminal only, with γ = 1 and λ = 0.95 per network decision. The planner's
decisions are invisible to GAE: they are folded into the environment between two network decisions
(`train.py:250-273`). Shaping is implemented as r_t = c(Φ\_{t+1} − Φ_t), with r_T = won − cΦ_T at the last network
decision, so Φ(terminal) = 0 (`train.py:264, 267`). Shaping is off.

**What the POMDP indicates.**

- **Terminal handling and shaping are correct.** With γ = 1, intermediate rewards of 0 and Φ(terminal) = 0, the
    shaped return telescopes to won − Φ(s₀). That is the potential-based form, which leaves optimal policies
    unchanged (Ng et al., 1999). The sign conventions in `train.py:264, 267` are right. With no intermediate reward
    and γ = 1, folding the planner's steps into the environment is also an *exact* SMDP reduction: the option's
    reward is 0 and its discount γ^τ = 1 (Sutton et al., 1999).
- **λ counts decisions, not time.** GAE's λ trades bias against variance per decision (Schulman et al., 2016).
    Its weight decays per *decision*, and decisions are spread very unevenly over game time: a shop visit
    contributes many decisions, while a round played by the planner contributes none. The run has about 96 network
    decisions in ppo2, so the Monte-Carlo share of an early decision's advantage is about 0.95^96 ≈ 0.007. The rest
    comes through a critic whose BC correlation was 0.44 (`HANDOFF.md:416`). In ppo3, every play and discard is also
    a network decision (`HANDOFF.md:129-134`), so the effective horizon 1/(1−λ) = 20 decisions shrinks from roughly
    1.5 antes to roughly one round.

**Gap and consequence.** Early strategic choices, such as ante 1-3 joker purchases and economy, get advantages that
are mostly bootstrapped. These are exactly the choices the formal decomposition says matter. Their gradients
therefore inherit the critic's aliasing bias (axis b). In ppo3 the λ-horizon in game time changes with the phase
mix, which is a silent change of estimator.

**Recommendation.** Make the trace decay a function of elapsed game time: weight each step by λ^{Δτ_t}, with Δτ
measured in blinds passed between consecutive network decisions (λ_blind ≈ 0.8-0.9). Alternatively, use a
separate λ for SELECTING_HAND. Report the fraction of each advantage that is Monte-Carlo versus bootstrapped.

### (b) State and belief representation

**Current practice.** See Background. The policy is memoryless on ψ(x_t). `CONTEXT.md` defines an "intent" (a
recurrent strategic state, `bot/CONTEXT.md:46-49`), but no recurrent module exists in `policy_net.py` or
`rl_policy.py`.

**What the POMDP indicates.** Under Prop. 2 a Markov policy on the full x_t is optimal (Theorem 1), so recurrence
is representationally redundant *if ψ is complete*. Memory is useful only to reconstruct components that ψ drops
but that were observable earlier. Auditing x_t against ψ component by component:

| Component of x_t                                                         | In ψ?                                  | Evidence                                    |
| ------------------------------------------------------------------------ | -------------------------------------- | ------------------------------------------- |
| Deck as multiset, face-down hand cards folded in                         | Yes (aggregate composition only)       | `features.py:245`, `state.py:362-375`       |
| Hand levels, played counts                                               | Yes                                    | `features.py:233-242`                       |
| Vouchers owned                                                           | Yes                                    | `features.py:243-244`                       |
| Enhancements, editions, seals                                            | As counts, not per rank or suit        | `features.py:135-172`                       |
| Joker numeric live values (counters)                                     | First "other" value only               | `features.py:313-332`                       |
| Joker categorical state (Idol card, Ancient / Castle suit, Mail-In rank) | No: parsed, but dropped as non-numeric | `scoring.py:240-275`, `features.py:313-317` |
| Consumables                                                              | Key token only                         | `features.py:338-339`                       |
| Held tags (`G.GAME.tags`)                                                | No: the API does not expose them       | `src/lua/utils/gamestate.lua:720-811`       |
| Boss, offered tags                                                       | Yes (tokens)                           | `features.py:285-293`                       |
| Stake                                                                    | No (absent from the summary)           | `actions.py:82-145`                         |
| Remaining shop pool (cards in existence)                                 | Only implicitly                        | `common_events.lua:1987`                    |
| Interest cap / economy vouchers                                          | Via voucher flags                      | `features.py:243-244`                       |

The model also suggests belief features beyond the raw state:

1. Exact hypergeometric draw probabilities from U_t, such as P(flush draw completes), which the planner computes
    but ψ does not.
2. The pool-conditioned distribution of the next shop: P(xMult joker appears) given vouchers, rates and the
    `used_jokers` exclusion.
3. For The Mark, the constraint that the hidden hand cards are face cards. This breaks Prop. 1's exchangeability.
    The planner handles it (`planner.py:494-504`); ψ does not.

**Gap and consequence.** The table shows lossy aliasing: states that need different actions map to the same
features. Under aliasing, (i) the critic's targets are biased for every aliased state, and (ii) a memoryless
policy can be outperformed by stochastic ones (Singh et al., 1994), which partly explains the entropy rise in
axis (d). Many dropped components do appear in the expert's candidate values, but only for the candidates that
were proposed.

**Recommendation.**

- Close the audit before adding recurrence: categorical joker state, stake, held tags (after an API addition) and
    the belief features above.
- Rerun the deviation and win-rate diagnostics afterwards.
- Keep the "intent" glossary entry only if a recurrent module is actually planned, and note in `CONTEXT.md` that
    Prop. 2 makes it a learning aid, not a necessity.

### (c) Action space and hierarchy

**Current practice.** Strategy decisions are made by the network over the expert's candidates. Tactics are
decided by the planner (ppo1/ppo2), or by the network over the planner's top candidates (ppo3). The candidate sets
are pruned:

- full-slot joker purchases only as swaps with the 2-3 weakest jokers (`shop.py:876-889`);
- jokers sold only when their contribution is negative (`expert.py:568-583`);
- pack jokers impossible with full slots (`expert.py:720`);
- pack tarots only with the expert's chosen targets (`expert.py:744-760`);
- held targeted consumables not usable in the shop (`expert.py:544-545`).

**What the POMDP indicates.**

- **A pruned action set lowers the ceiling.** With A'(x) ⊂ A(x), the attainable optimum is J\*\_{A'} ≤ J\*.
- **The split is a team game.** With a fixed planner, PPO computes a best response to it: an identical-interest
    team game whose alternating improvement reaches at best a person-by-person optimum (Marschak & Radner, 1972).
- **The planner optimises the wrong tactical target.** It maximises P(clear) with linear money and hands
    tie-breaks (`planner.py:578`), whereas the correct option reward is 1{clear}·V\*(x_end).
- **ppo3 is a partial fix.** It lets the policy trade p_clear against end-of-round resources, but only within the
    planner's top-k candidates.
- **The literature favours tighter coupling.** Expert iteration distils search into the policy and uses the policy
    and value to guide the search (Anthony et al., 2017; Silver et al., 2017, 2018). For chance-heavy dynamics,
    Stochastic MuZero adds afterstates and chance nodes (Antonoglou et al., 2022).
- **Most shop actions are deterministic.** Buy, sell, use and rearrange have known effects on x, so their
    afterstate x' = after(x, a) is computable without a model.

**Gap and consequence.** (i) The pruned set is a hard ceiling that PPO cannot learn through. (ii) The tactical
surrogate's undervaluation of money and hands is consistent with the finding that 72% of losses die holding $20 or
more (`HANDOFF.md:170-172`). Recomputed on ppo2 v≥140 losses, the share is 65% (run data). Late money may be either
a strategy failure (not spent) or a tactical one (not needed). The current split cannot attribute it.

**Recommendation.**

1. Widen the strategy candidate set to all legal single moves (sell any joker, take a pack joker after a sell,
    every tarot target set up to a cap). Rely on masking and the KL prior to keep exploration sane.
2. Give the planner a terminal value: score rollout end states by P(clear)·V̂(x_end) using the critic, or at least
    the critic's ∂V/∂money at the current ante.
3. Add a one-ply afterstate evaluation V̂(after(x, a)) as a candidate feature or a search prior in the shop.

### (d) Policy class and stochasticity

**Current practice.** Actions are sampled in training and the argmax is taken in evaluation (`rl_policy.py:78-83`).
There is a constant entropy bonus (`train.py:442`). In the run data, entropy rose from 0.255 (ppo1 v32) to 0.414
(ppo2 v179), and the deviation from the expert's argmax rose from 12% to 25%. Over the same versions (v140-179),
greedy games won 57.4% against 51.5% for sampled games.

**What the POMDP indicates.** Theorem 1 says a deterministic Markov policy is optimal. Stochasticity helps only for
a memoryless policy on aliased features (Singh et al., 1994). In that case the *sampled* policy would beat its own
argmax.

**Gap and consequence.** The opposite holds, by about 6 points, so the randomisation is exploration cost rather
than a hedge against aliasing. Two consequences follow.

1. The critic estimates V^{π_sample}, not V^{π_greedy}. Advantages describe a policy that is never deployed, and
    the gap grows with entropy.
2. Rising entropy on a fixed-temperature objective (see axis e) means more decisions sit inside the "near-tie"
    band, which the closed form there predicts.

**Recommendation.**

- Anneal c_H toward 0, or target a fixed entropy per decision type.
- Log entropy and the greedy-sampled agreement per phase: SHOP buy/sell/reroll/leave, PACK, BLIND, PLAY.
- Track the greedy-minus-sampled win-rate gap as a first-class metric. A shrinking gap signals that exploration
    noise is falling.

### (e) Regularisation to BC

**Current practice.** β·KL(π‖π_BC) is a per-state loss term with constant β, and the anchor is still bc2 for ppo3
(`HANDOFF.md:131-132`). In run data, KL(π‖π_BC) = 0.80 nats at ppo2 v179. The anchor wins 42.5% in game; the
policy wins about 57-60%.

**What the POMDP indicates.** A KL-regularised MDP has a different optimum from the unregularised one. Its greedy
step is the softmax π ∝ π_ref·exp(Q/β) (Geist et al., 2019). Regularising toward the *previous* policy, as in mirror
descent, instead averages Q-estimates and converges to the unregularised optimum (Vieillard et al., 2020). The
trainer's loss puts the KL in the surrogate rather than the reward. Ignoring clipping, its per-state minimiser is:

π(·|x) ∝ π_BC(·|x)^{β/(β+c_H)} · exp(Â_n(x,·) / (β + c_H)),

where Â_n is the batch-normalised advantage.

- **ppo2/ppo3** (β = 0.01, c_H = 0.003): exponent 0.77, temperature 0.013 in Â_n units. With the observed
    advantage standard deviation of about 0.18 (`adv_std` in the run data), that is about 0.0024 in P(win) units.
- **ppo1** (β = 0.05, c_H = 0.002, adv_std ≈ 0.156): temperature about 0.008 in P(win). This agrees with the
    observation that ppo1's updates were "far too conservative" (`HANDOFF.md:428`).

**Gap and consequence.** (i) The effective regularisation strength changes with batch advantage scale, which no
one sets explicitly. (ii) The fixed point is never the unregularised optimum, and on decisions whose true
advantage gaps are below about 0.002 P(win) the policy remains a tempered BC mixture. (iii) Since the anchor is now
far worse than the policy, the pull is toward a known-inferior behaviour. For ppo3's play phase it is a pull toward
the myopic planner.

**Recommendation.**

- Re-anchor the KL to a recent PPO snapshot (for example every 20 updates), or anneal β → 0 on a schedule.
- Express β in raw advantage units; normalise advantages but scale β and c_H by σ_A.
- For ppo3's new play decisions, a separate, decaying β_play is defensible as a trust region.

### (f) Data distribution: fresh seeds, replays, hard cases

**Current practice.** Fresh CSPRNG seeds are used for regular and evaluation games. Hard-case cycles replay seeds
of lost or barely-won games from the start, adding 96 games per 384 fresh games (20%), at most 3 replays per seed
(`hard_cases.py`, `train.py:880-906`). Replays are trained on and enter the critic targets
(`train.py:993`, `train.py:397`). Only `recent200` excludes them.

**What the POMDP indicates.**

- **Replays change the objective.** Training on a seed distribution ν optimises J_ν. Here
    ν = 0.8·Uniform + 0.2·Law(ω | lost under recent π). The policy cannot see ω, so the gradient is that of a
    well-defined objective that slightly over-weights hard seeds. The critic learns V_ν(x) = E_ν[W | x], which is
    biased low where hard seeds are common.
- **Seed replay is not a restart distribution.** The restart-distribution theory (Kakade & Langford, 2002) concerns
    restarts at *states*. Its benefit comes from covering the states that the optimal policy visits. A whole-game
    seed replay does not deliver that coverage.
- **Replays carry regime-R information.** Replays of the same ω share most of their early observations (axis j), so
    the network could in principle fit seed-specific responses. Overfitting to finite training levels is documented
    (Zhang et al., 2018).
- **Prioritised level replay has a sound analogue.** It replays levels by estimated learning potential (Jiang et
    al., 2021a). Its robust variant trains only on curated replays, with a robustness guarantee (Jiang et al.,
    2021b). The present design, choosing by outcome and capping at 20%, is a cruder form of the same idea.

**Gap and consequence.**

- The CONTEXT definition ("an unfavourable *state*", `bot/CONTEXT.md:94-98`) and the implementation (whole-seed
    replay) differ.
- Selection on outcome produces regression to the mean. Winning seeds were also stochastic, given policy sampling
    and planner RNG. Replay wins of lost seeds will therefore exceed their original rate with no policy improvement,
    so the "retire after 2 wins" rule and any replay win-rate statistic are biased.
- The critic is contaminated with ν-weighted targets.

**Recommendation.**

1. Implement hard cases as *state* restarts: `save` at the last shop or blind-select before the collapse, `load`,
    then re-determinise by replacing `G.GAME.pseudorandom` with a fresh seed's streams. Between rounds the deck is
    reshuffled anyway (`state_events.lua:344`). Under Prop. 2, the continuation is then a fresh draw from the
    correct predictive distribution: a sound restart distribution, not regime R.
2. Until then, either drop replay steps from the critic's targets, or give the critic (not the actor) a replay
    flag. A baseline may depend on any information independent of the current action.
3. Report replay outcomes against a control: fresh-seed games at the same policy version.

### (g) Variance reduction from a resettable, seeded simulator

**Current practice.** Common random numbers (CRN) are used inside the expert: across planner candidates
(`planner.py:9-11`) and across builds in one shop visit (`shop.py:4-7`). Offline A/B comparisons pair on the dev
seeds (`evaluate.py:326`, `ab_compare.py:32`). Training uses no pairing: each game is a fresh seed, and the
policy gradient relies on the critic baseline alone.

**What the POMDP indicates.** A seeded, deterministic simulator gives control over the random numbers. PEGASUS
turns a POMDP into one with deterministic transitions by fixing scenarios (Ng & Jordan, 2000). TRPO's vine
procedure uses CRN across rollouts from the same state (Schulman et al., 2015). Here, `save` captures the RNG state
and deck order (`misc_functions.lua:1452-1480`). Rollouts after different actions a and a' from one snapshot
therefore share ω, which is a valid single draw from the posterior over ω given x. The outcome difference is then
an unbiased, CRN-reduced estimate of Q(x,a) − Q(x,a'). The repo's own A/B data show what pairing is worth: 41/200
discordant pairs at p ≈ 0.25 (`HANDOFF.md:319-320`), against an expected 2p(1−p) = 0.375 for independent games, so
pairing removed about 45% of the variance.

**Gap and consequence.** The largest available variance reduction is unused in training. It is also the cheapest
route to the per-decision Q-gaps that the KL temperature (axis e) is drowning out.

**Recommendation.** For high-stakes decision types (late-ante shop leave/reroll, joker swaps), periodically fork
snapshots: k rollouts per candidate with a shared RNG state. Use the paired outcome differences as advantage targets
or as an auxiliary loss for the critic. This is formulation-neutral when the RNG is re-determinised per fork pair,
and seeded experience otherwise (ADR 0001). That classification needs an explicit ADR decision.

### (h) Evaluation and statistics

**Current practice.** Greedy fresh-seed windows of 60 games feed a pooled curve with a Wilson band and a trend line
(`train.py:955-978`, `HANDOFF.md:148-158`). The headline requires at least 500 fresh-seed games
(`HANDOFF.md:40-41`). Expert-versus-policy comparisons are unpaired across months, on different sample sizes.

**What the statistics indicate.** Wilson intervals (Wilson, 1927) are appropriate. Required sample sizes, with
α = 0.05 two-sided and power 0.8:

| Effect at J ≈ 0.5 | Unpaired, per arm | Paired, discordance ≈ 0.25 |
| ----------------- | ----------------- | -------------------------- |
| +10 points        | about 390         | about 200                  |
| +5 points         | about 1,570       | about 780                  |
| +3 points         | about 4,360       | about 2,180                |

For the goal J > 0.60, one-sided at α = 0.05: with n = 500, the Wilson lower bound clears 0.60 only if the observed
rate is at least about 64.4%. If the true J is 0.62, about 3,700 games are needed for 80% power.

**Gap and consequence.**

- The expert baseline (n = 100, ±10 points) cannot be distinguished from ppo2 at small effects.
- 60-game windows are about ±12 points and invite reading noise as signal; the HANDOFF already warns of this
    (`HANDOFF.md:150-151`).
- A 500-game headline near 60% is unlikely to *establish* the goal.

**Recommendation.**

- Evaluate every candidate checkpoint, and the expert, on the same fixed dev-seed panel: 1,000 seeds, paired, with
    an exact McNemar / sign test.
- Reserve fresh seeds for the headline, and size the headline by the power calculation above rather than "≥ 500".
- Add the paired blinds-passed difference, which `ab_compare.py` already computes, as a lower-variance secondary
    endpoint.

### (i) Search at decision time

**Current practice.** Decision-time search exists only for tactics: Monte-Carlo shuffles of U_t with CRN and
successive halving (`planner.py:1-19`). Strategy is decided by a pure policy, plus expert values that are themselves
small simulations (`shop.py:1-14`).

**What the POMDP indicates.**

- POMCP plans online with particle beliefs and a black-box simulator (Silver & Veness, 2010). DESPOT searches over
    a fixed set of sampled scenarios with regularisation (Somani et al., 2013). ISMCTS searches over information sets
    to avoid strategy fusion (Cowling et al., 2012).
- Determinising a hidden state and solving each world separately suffers strategy fusion and non-locality (Frank &
    Basin, 1998; Long et al., 2010). Imitating clairvoyant plans is therefore unsound.
- Prop. 2 simplifies the strategy level considerably. The belief is x_t itself, chance enters only through
    documented generators (shop rolls, pack contents, shuffles), and most strategic actions are deterministic. A
    DESPOT-style scenario search is the closest fit: sample K future-shop scenarios from a rules-based shop sampler
    conditioned on x_t, roll out under the policy, and evaluate leaves with the critic. Expert iteration would then
    distil the search back into the network (Anthony et al., 2017).

**Gap and consequence.** Without a shop sampler and a usable critic, strategy-level search is not available, and the
policy's quality is capped by what 1 nat of PPO movement per 100k decisions can learn.

**Recommendation.** First, build the one-ply afterstate evaluation (axis c). It needs no sampler. Second, build a
rules-based shop/pack sampler and validate it against observed shops; its distribution is a function of x_t (see
The formal model). Third, run scenario search on the most consequential decisions only, such as joker swaps and
late leave/reroll, and distil.

### (j) Other issues the formal view flags

1. **Failed actions are recorded as taken.** `NetPolicy` records the step before the runner executes it
    (`rl_policy.py:84-95`, `runner.py:276, 308`). A JSON-RPC error bans the action and the policy re-decides
    (`runner.py:311-317`). The trajectory then contains a no-op transition credited with a noisy advantage.
    Recommendation: drop or mask steps whose action failed.
2. **Infra failures are discarded, not resumed.** Games with an infra failure (765 in ppo2, about 3%, run data) are
    dropped (`train.py:213-227`). When failures depend on actions (pack `buy` timeouts, `HANDOFF.md:509-510`), the
    gradient conditions on non-failure, which is missing-not-at-random. Recommendation: `save` at each decision and
    resume after a restart. Resuming the same game with the same RNG is not a replay.
3. **Replays may fingerprint the seed.** The first shop is a deterministic function of ω given the action prefix
    (keyed streams, `UI_definitions.lua:766, 776`), so replayed seeds present near-identical early observations.
    The 3-replay cap limits but does not remove the memorisation route that ADR 0001 is concerned with.
4. **The seed is identifiable in principle.** With |Ω| ≈ 2^40.7 and about 5 bits revealed per observed draw, the
    first round identifies ω generically. Prop. 2 is therefore an idealisation for computationally bounded agents.
    The rules (`HANDOFF.md:14-25`) and the policy class enforce this; the formal model should state it.
5. **The privileged critic option is open.** The value branch already has its own encoder (`policy_net.py:77-81`).
    A critic conditioned on (x_t, draw order) is a history-state critic, which is unbiased (Baisero & Amato, 2022),
    whereas a state-only critic is biased. It is an asymmetric actor-critic in the sense of Pinto et al. (2018).
    ADR 0001 governs what reaches the *policy*, so whether training-only privileged inputs are allowed should be
    decided in an ADR before any implementation.
6. **Unpaired baselines.** The expert's 47% (n = 100) and the current ppo2 numbers have never been compared on the
    same seeds (axis h).

## Ranked recommendations

| #   | Change                                                                                                                                               | Rationale                                                                                                     | Expected effect                                                | Cost                                                | How to verify                                                                    |
| --- | ---------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- | --------------------------------------------------- | -------------------------------------------------------------------------------- |
| 1   | Re-anchor the KL to a recent snapshot, or anneal β → 0; anneal c_H; scale both by σ_A                                                                | The fixed-point temperature of about 0.0024 P(win) is pulled toward a policy that is 15 points worse (axis e) | Sharper policy; greedy-sampled gap shrinks; likely +1-3 points | Low (flags in `train.py`)                           | Paired dev-panel A/B against the current ppo3 settings; per-phase KL and entropy |
| 2   | Paired dev-seed checkpoint evaluation; power-sized headline                                                                                          | Current windows cannot resolve the effects being chased (axis h)                                              | Correct decisions about every other change                     | Low                                                 | McNemar p-values; CI width                                                       |
| 3   | λ measured in game time (λ^{Δblinds}) or a per-phase λ                                                                                               | Early-strategy credit is about 99% bootstrapped; ppo3 changes the horizon silently (axis a)                   | Lower bias for antes 1-4 decisions                             | Low                                                 | Fraction of Monte-Carlo vs bootstrapped advantage; A/B                           |
| 4   | Complete ψ: categorical joker state, stake, held tags (needs an API field), belief features (draw odds, pool-conditioned shop odds, Mark constraint) | Prop. 2 holds only for complete x_t (axis b)                                                                  | Less aliasing; better critic                                   | Medium                                              | Critic held-out MSE / calibration; entropy                                       |
| 5   | Hard cases as state restarts with re-determinised RNG; keep replays out of the critic or flag them for it                                            | Seed replay reweights ν and biases V; it does not give restart coverage (axis f)                              | Sound curriculum on late-game states                           | Medium (`save` / `load` and editing `pseudorandom`) | Replay outcomes against a matched fresh control; critic bias on fresh games      |
| 6   | Widen strategy candidates to all legal single moves                                                                                                  | The pruned set caps J at J\*\_{A'} (axis c)                                                                   | Raises the ceiling; enables learned selling and economy        | Medium                                              | Deviation rate on new move kinds; A/B                                            |
| 7   | Planner leaf value P(clear)·V̂(x_end); shop one-ply afterstate V̂                                                                                      | Corrects the myopic tactical surrogate (axis c)                                                               | Targets late-game hoarding (65-72% of losses hold $20+)        | Medium                                              | Money at death; paired A/B                                                       |
| 8   | CRN fork advantages from snapshots for key decisions                                                                                                 | Largest unused variance reduction (axis g)                                                                    | Resolves small Q-gaps                                          | Medium-high                                         | Variance of advantage estimates; critic correlation                              |
| 9   | Drop failed-action steps; resume infra failures from `save`                                                                                          | Removes noise and missing-not-at-random selection (axis j)                                                    | Small, but removes bias                                        | Low                                                 | Infra-rate by action type; step counts                                           |
| 10  | Estimate the ceiling E[W(ω)] and tactical regret by offline clairvoyant search on dev seeds                                                          | Bounds how much headroom is strategic vs tactical (Brown et al., 2010)                                        | Diagnostic: prioritises 7 vs 11                                | High                                                | Seeded formulation only; never reported as unseeded                              |
| 11  | Strategy-level scenario search with a shop sampler, distilled (expert iteration)                                                                     | Fits Prop. 2 and the DESPOT / ExIt literature (axis i)                                                        | Largest potential gain                                         | High                                                | Sampler validated on logged shops; A/B                                           |
| 12  | ADR on privileged critic inputs                                                                                                                      | Lower variance, unbiased per Baisero & Amato (2022) (axis j)                                                  | Medium, uncertain                                              | Medium (ADR plus a value-branch input)              | Critic correlation; A/B                                                          |

## Open questions

1. How large are true per-decision advantage gaps in the shop, in P(win)? Recommendation 8 would measure them. This
    sets the β and c_H that are tolerable.
2. Is `G.GAME.pseudorandom` the complete RNG state in a save? The LuaJIT global PRNG is reseeded on every
    `pseudorandom` call (`misc_functions.lua:315-319`), but any unkeyed `math.random` use between calls would make
    re-determinisation inexact.
3. How much of the late-money pattern is strategic (unspent) and how much tactical (planner unaware of its value)?
    Recommendation 10's tactical regret answers this.
4. Does the API need a `tags` field (`G.GAME.tags`) and joker `ability` internals? These are visible to a human, so
    exposing them is fair under the project's rules.
5. What is E[W(ω)] on CHECKERED / WHITE? If it is far above 0.6, the gap to J\* is large and search pays. If not, the
    goal may sit near the information-theoretic ceiling of the unseeded formulation.

## References

- Anthony, T., Tian, Z., & Barber, D. (2017). Thinking fast and slow with deep learning and tree search. *Advances
    in Neural Information Processing Systems 30* (NeurIPS 2017), 5360-5370. arXiv:1705.08439.
- Antonoglou, I., Schrittwieser, J., Ozair, S., Hubert, T., & Silver, D. (2022). Planning in stochastic environments
    with a learned model. *International Conference on Learning Representations* (ICLR 2022).
- Baisero, A., & Amato, C. (2022). Unbiased asymmetric reinforcement learning under partial observability.
    *Proceedings of AAMAS 2022*, 44-52. arXiv:2105.11674.
- Brown, D. B., Smith, J. E., & Sun, P. (2010). Information relaxations and duality in stochastic dynamic programs.
    *Operations Research*, 58(4, Part 1), 785-801. doi:10.1287/opre.1090.0796.
- Cowling, P. I., Powley, E. J., & Whitehouse, D. (2012). Information set Monte Carlo tree search. *IEEE Transactions
    on Computational Intelligence and AI in Games*, 4(2), 120-143. doi:10.1109/TCIAIG.2012.2200894.
- Frank, I., & Basin, D. (1998). Search in games with incomplete information: A case study using Bridge card play.
    *Artificial Intelligence*, 100(1-2), 87-123.
- Geist, M., Scherrer, B., & Pietquin, O. (2019). A theory of regularized Markov decision processes. *ICML 2019*.
    arXiv:1901.11275.
- Jiang, M., Grefenstette, E., & Rocktäschel, T. (2021a). Prioritized level replay. *ICML 2021*. arXiv:2010.03934.
- Jiang, M., Dennis, M., Parker-Holder, J., Foerster, J., Grefenstette, E., & Rocktäschel, T. (2021b). Replay-guided
    adversarial environment design. *NeurIPS 2021*. arXiv:2110.02439.
- Kaelbling, L. P., Littman, M. L., & Cassandra, A. R. (1998). Planning and acting in partially observable
    stochastic domains. *Artificial Intelligence*, 101(1-2), 99-134.
- Kakade, S., & Langford, J. (2002). Approximately optimal approximate reinforcement learning. *ICML 2002*, 267-274.
- Long, J. R., Sturtevant, N. R., Buro, M., & Furtak, T. (2010). Understanding the success of perfect information
    Monte Carlo sampling in game tree search. *AAAI 2010*.
- LuaJIT. Extensions: `math.random()` (Tausworthe PRNG, period 2^223). https://luajit.org/extensions.html.
- Marschak, J., & Radner, R. (1972). *Economic Theory of Teams*. Cowles Foundation Monograph 22, Yale University
    Press.
- Ng, A. Y., Harada, D., & Russell, S. (1999). Policy invariance under reward transformations: Theory and
    application to reward shaping. *ICML 1999*, 278-287.
- Ng, A. Y., & Jordan, M. I. (2000). PEGASUS: A policy search method for large MDPs and POMDPs. *UAI 2000*.
    arXiv:1301.3878.
- Pinto, L., Andrychowicz, M., Welinder, P., Zaremba, W., & Abbeel, P. (2018). Asymmetric actor critic for
    image-based robot learning. *Robotics: Science and Systems XIV*. doi:10.15607/RSS.2018.XIV.008.
- Schulman, J., Levine, S., Moritz, P., Jordan, M. I., & Abbeel, P. (2015). Trust region policy optimization.
    *ICML 2015*. arXiv:1502.05477.
- Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2016). High-dimensional continuous control using
    generalized advantage estimation. *ICLR 2016*. arXiv:1506.02438.
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms.
    arXiv:1707.06347.
- Silver, D., & Veness, J. (2010). Monte-Carlo planning in large POMDPs. *NeurIPS 2010*, 2164-2172.
- Silver, D., et al. (2017). Mastering the game of Go without human knowledge. *Nature*, 550, 354-359.
- Silver, D., et al. (2018). A general reinforcement learning algorithm that masters chess, shogi, and Go through
    self-play. *Science*, 362(6419), 1140-1144.
- Singh, S. P., Jaakkola, T., & Jordan, M. I. (1994). Learning without state-estimation in partially observable
    Markovian decision processes. *ICML 1994*, 284-292.
- Somani, A., Ye, N., Hsu, D., & Lee, W. S. (2013). DESPOT: Online POMDP planning with regularization. *NeurIPS
    2013*.
- Sutton, R. S., Precup, D., & Singh, S. (1999). Between MDPs and semi-MDPs: A framework for temporal abstraction in
    reinforcement learning. *Artificial Intelligence*, 112(1-2), 181-211.
- Vieillard, N., Kozuno, T., Scherrer, B., Pietquin, O., Munos, R., & Geist, M. (2020). Leverage the average: An
    analysis of KL regularization in reinforcement learning. *NeurIPS 2020*. arXiv:2003.14089.
- Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of the
    American Statistical Association*, 22(158), 209-212.
- Zhang, C., Vinyals, O., Munos, R., & Bengio, S. (2018). A study on overfitting in deep reinforcement learning.
    arXiv:1804.06893.

### Verification notes

These bibliographic details were confirmed against arXiv, the publisher or the proceedings in this session:
Schulman 2015 (vine CRN quote) and 2016; PPO; Geist; Vieillard; Pinto (RSS); Baisero & Amato; Anthony (NeurIPS);
Antonoglou (ICLR, spotlight); Jiang 2021a and 2021b; PEGASUS; Singh 1994; Kakade & Langford; Brown et al.; Silver &
Veness; Somani et al.; Cowling et al.; Frank & Basin (via DBLP); Long et al.; Ng 1999; Sutton 1999; Silver 2017 and
2018; Wilson; Kaelbling 1998; Zhang 2018; LuaJIT.

Not verified in this session:

- the specific content claims attributed to Geist et al. (that the regularised optimum differs) and to Vieillard et
    al. (that the KL is taken toward the previous policy), which the abstracts do not state;
- the term "person-by-person optimal" in Marschak & Radner (only the bibliographic record was confirmed);
- Jiang 2021a's venue (ICML 2021), which the arXiv page does not state;
- the ICLR 2022 page range for Antonoglou et al.
