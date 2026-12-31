# HANDOFF — Balatro RL bot

Living document for whoever continues this work (human or agent). Update it at
every milestone. Newest status first.

## Goal (from the user)

RL bot that plays **unseeded** Balatro (fixed deck + stake allowed) and wins
**> 60%** of games over many random runs. Must succeed in shop and play phases.
Train with many headless instances in parallel. **Don't cheat.**

### Fairness rules we hold ourselves to

- **Two formulations (user, 2026-11-20, see
    `docs/adr/0001-seed-observability-is-explicit.md`)**: Balatro is treated
    as a POMDP whose observation either includes the seed or not, and every
    run, model and evaluation declares which:
    - **unseeded** (the main problem): the policy never observes the seed or
        anything derived from it (deck order, RNG state, save files, outcomes of
        other games on the same seed). The rules below apply to it.
    - **seeded**: the seed is observable, so replaying a seed, `save` / `load`
        snapshots and learning a policy for one seed are part of the problem.
    - No API call is banned outright; what matters is which formulation a use
        belongs to. Results of one formulation are never reported as the other.
        `set` / `add` change the game itself, so a game using them belongs to
        neither formulation (tests and diagnostics only).
- **Seeds in the unseeded formulation (user rule, 2026-10-25, replaces
    "never pass seed")**: passing `seed` to `start` is allowed only if each
    seed is random:
    - generate each seed with a CSPRNG in the runner (`balatro_rl/seeds.py`:
        `secrets.choice`, 8 chars of the vanilla alphabet `1-9` + `A-Z` minus
        `O`, matching `random_string` in misc_functions.lua);
    - never pick, filter or retry seeds based on outcomes (infra retries in
        random mode draw a fresh seed); never let the policy/expert/decision
        features see the seed (`GameRunner.fresh` strips `gamestate.seed`;
        `state.parse` ignores it; decision logs never contain it);
    - training and final evaluation always use fresh random seeds
        (`evaluate.py --seeds random`, the default). The fixed, logged dev set
        `bot/dev_seeds.txt` (1000 CSPRNG seeds, generated once; `--seeds dev`)
        is only for paired A/B comparisons while tuning. **The headline win rate
        must come from a fresh-seed run of ≥ 500 games.**
    - **Hand-queued seeds (user, 2026-11-08)**: the user may deliberately put
        chosen seeds into training from the dashboard (`train` mode, n games
        each: hand-picked hard cases). The rule above is about the pipeline
        choosing seeds deterministically or by outcome, which skews learning by
        training on the same seeds again and again; seeds the user inserts by
        hand are a curriculum decision and are allowed. Eval windows and
        headline numbers still use fresh random seeds only.
    - **Replay games (user, 2026-11-19/20, ADR 0001)**: a seed's first
        training game is unseeded, even when queued by hand. Any further training
        game on a seed training has already played is a replay game: a queued
        seed's 2nd..nth game, hard cases (lost runs replayed on their seed or from
        `save` snapshots, capped at 20% of training) and replays of recorded human
        runs. Replay games are seeded experience: an unseeded policy may train on
        them (it never observes the seed), but they are marked as replays, never
        pooled with unseeded games, and never count in an unseeded evaluation or
        the headline number.
    - the seed is logged per game in `runs/eval/<name>.jsonl` (`seed`) so
        results are reproducible; not in decision logs.
    - Checked in game source: `G.GAME.seeded` (set when `args.seed` is given,
        game.lua:2227) only gates career stats, unlocks/achievements, high-score
        submission, deck/joker win stickers and run-setup UI (seed shown in red,
        restart keeps the seed); gameplay RNG (`pseudorandom` from the seed) is
        identical. So seeded runs play exactly like unseeded ones.
- `scripts/check_seeds.py` (infra diagnostic) is the only code that reads
    `gamestate.seed`; nothing it reads reaches a policy or a log.
- `gamestate.cards` is `G.deck` **in draw order** — only ever use it as an
    unordered multiset (the in-game deck view shows the same information).
    `state.Run.deck` is a `Counter`; no order survives parsing.
- Cards with `state.hidden == true` in the **hand** (face-down from The
    Fish/House/Wheel/Mark) still expose rank/suit in the JSON — the bot must mask
    them. `state.parse(gs)` (default `mask_hidden=True`) turns them into
    `PlayingCard.unknown()` and adds them to `Run.unseen` (= deck + hidden hand
    cards, which is exactly what the in-game deck view reveals). Only the offline
    scoring validator uses `mask_hidden=False`.
    Note: every card in `gamestate.cards` has `hidden: true` (deck cards are face
    down) — that is normal and irrelevant (deck = multiset anyway).
- Profile is "Unlock All" (the in-game Options > Profile > Unlock All). That is
    the standard full card pool, not a cheat. Deck/stake are fixed per the brief.

## Status

- [x] Native Linux runtime (LOVE 11.5 AppImage + liblovely v0.9.0) — far
    lighter than Proton (~450 MB/instance, isolated processes).
- [x] Instance pool + JSON-RPC client (`src/balatro_rl/{pool,client}.py`).
- [x] Phase 1: gamestate parsing + fairness masking (`state.py`)
- [x] Phase 1: poker evaluator (`poker.py`) — exact port of the SMODS version
- [x] Phase 1: scoring engine (`scoring.py`), validated on real plays:
    **99.99% exact on 7,391 deterministic real plays (the one miss is an
    API race, not the engine); 613/613 random plays inside [min, max]**
    (see "Phase 1 results")
- [~] Phase 2: heuristic expert — **built; 27.0% [21.3, 33.5] on 200
    fresh-seed RED/WHITE games (v4)**. Tuning in progress (paired A/B on
    dev seeds running — see "Phase 2 status": numbers, running processes,
    failure modes, next steps).
- [~] Phase 3: RL — stack built (features, net, BC, PPO trainer); deck
    comparison + PPO launch in progress — see "Phase 3 status"
- [~] Phase 4: build (shop) diagnosis + valuation fixes, BC/PPO on top,
    evaluation ≥ 500 games — see "Phase 4 status"
- [x] Training dashboard + control panel (2026-11-06..08) — see "Dashboard
    status". Reading at ppo2 v50 (2026-11-08): greedy win rate improving,
    +1.3 points per 1k training games (95% CI +0.2..+2.4).
- [~] ppo4 (2026-12): wayfinder map "Wayfinder: beat ppo3 with wider candidates,
    new anchors and synergy shaping" (GitHub #9). Pilot of the widened
    candidate set (#14): pilots A-C done, stopped 2026-12-19, parity with
    ppo3 and no improvement claim — see "ppo4 pilot status".

## ppo4 pilot status (2026-12-19) — every legal move a candidate (#14)

- **Where it stands (2026-12-19)**: training stopped. Pilot C v40 is the last
    clean snapshot; v42-v44 trained on biased batches (pack-buy regression,
    below). No snapshot beat both ppo3 v43 and pilot B v20 on the dev seeds, so
    there is no confirmation run and no improvement claim. Closing #14 is the
    user's call (HITL); result posted on #14 (2026-12-19). Per-update metrics
    and evals: report artifact https://claude.ai/artifact/96svpLmDzs317KJNKh4QnE
    (private to the owner), built from `runs/rl/ppo4pilotC/metrics.jsonl` and
    `runs/eval/dev2_*`, so those raw files may be discarded.
- **Code**: branch `ppo4/wide-candidates` (worktree `../balatrobot-wide`, its
    `bot/runs` and `bot/data` are symlinks to this checkout's), merged with
    `dev`, pushed to `origin` (not merged into `dev`).
    ADR 0003; schedules from #12. Plan and pass bar pre-registered on #14
    (comment of 2026-12-17) before any pilot result.
- **Warm start** `runs/bc/wide1` (ppo3 v43 distilled over full legal sets).
    Held-out top-1 agreement with ppo3 looks low on plays (79%), but that is
    argmax over ~441 legal plays with many ties: greedy on the 200 dev seeds
    it wins **125/197 = 63.5% [56.5, 69.9]** vs ppo3 v43 **116/196 = 59.2%**;
    paired on 196 shared seeds +4.6 points, exact McNemar p = 0.29 (24 vs 33
    discordant). Not worse; 138 s/game vs 154 s.
    Run `pilot_wide1_dev200`; throwaway paired script in the session scratchpad
    (pairs `runs/eval/*.jsonl` by seed, non-infra games only).
- **Pilot A** `runs/rl/ppo4pilot` (pre-registered config, 2026-12-17 06:30):
    stopped at v6 of 20, **fails the stability bar**: approx_kl 0.039-0.051 in
    every policy update (bar < ~0.03; ppo3 ~0.017), clipfrac ~0.22, entropy
    and KL-to-snapshot rising. Speed passes (197-222 games/h; learner ~21 s per
    update, \<= 0.75 GB GPU). Paired greedy on the 200 dev seeds: v6 115/200 =
    57.5%; vs ppo3 v43 -1.5 points (p = 0.80, parity passes), vs wide1 -5.6
    (p = 0.20). Sampled training games win only 18-24% (ppo3 ~45%): the
    greedy/sampled gap is ~45 points. Critic EV 0.13-0.20, and its start
    (ppo3's critic) overestimates. A first launch on mixed Lua versions is in
    `runs/rl/_aborted/ppo4pilot_mixedlua`.
- **Pilot B** `runs/rl/ppo4pilotB` (10:12-19:07): A + `--target-kl 0.015`
    (train.py: an update's epochs stop once one epoch's mean approx_kl exceeds
    1.5x the target; metrics log `epochs_run`). **Passes the bar** with two KL
    breaches: approx_kl 0.019-0.027 in 16 of 18 policy updates, 0.047 at v3 and
    0.038 at v6. Entropy rose 1.29 -> 1.55 (no collapse) as dropout rose 0.20
    -> 0.285. Paired greedy, 200 dev seeds: **v20 131/200 = 65.5%**; vs ppo3
    v43 +5.6 (p = 0.22), vs wide1 +1.5 (p = 0.80), vs A v6 +8.0 (p = 0.068).
    Sampled training games stayed at 15-24%. 9 infra in ~2,550 games.
- **Why A was unstable**: v3 K-buckets give ~51 Adam steps per epoch where
    ppo3 took ~15 (Adam normalises steps, so weighting a small bucket's loss by
    its rows barely shrinks it). `--accum-rows 1024` sums bucket gradients
    into ppo3-sized steps (on the branch, not yet run).
- **Confirmation (pre-registered on #14), 500 fresh seeds** in
    `seedsets/confirm1.txt` (`evaluate.py --seeds file:<path>`, `python -m balatro_rl.seeds --new <path> [n]`): **ppo3 v43 307/500 = 61.4%
    [57.1, 65.6]; pilot B v20 310/500 = 62.0%** with its step-limit seeds as
    losses (314 as logged). Paired +0.6, p = 0.87: **parity, no
    improvement.** These are the first valid headline numbers for both.
- **Fixed after it** (branch, 883ce13): (1) B looped swapping two jokers
    until the step limit (a rearrange's permutation is relative, so its undo
    is offered again); the runner no longer offers a rearrange back to a
    joker order visited since the last other action. (2) Step-limit games are
    losses (reason `step limit`), not infra: evaluations had replayed them
    until a run finished, and training dropped them. (3) `pool.inst_name`:
    instance dirs carry a hash of the run name; both confirmation arms had
    shared `inst/confirm1_ppo{0-5}`.
- **Pilot C** `runs/rl/ppo4pilotC` (2026-12-18 02:20-11:48): B +
    `--accum-rows 1024`, fixed runner. **Stable every update** (approx_kl
    0.013-0.018, clipfrac 0.12-0.16, 192-218 games/h; entropy 1.33 -> 1.71).
    Dev, 200 seeds, all re-run under the fixed runner: ppo3 v43 118 (59.0%),
    B v20 125 (62.5%), **C v20 124 (62.0%)**; C vs ppo3 p = 0.55, C vs B
    p = 1.0. No confirmation (pre-registered: C had to beat both). 0 infra in
    those 600 games. Resumed at v20 with the speedups below and stopped at v44
    (2026-12-19). **C v40: 121/197 = 61.4% [54.5, 67.9]** on the same dev
    seeds; paired vs ppo3 v43 +3.0 points (p = 0.50), vs B v20 -1.0 (p = 0.90).
    Stable throughout (approx_kl 0.013-0.018 every update to v40).
- **Pack-buy regression (v41-v44 are biased)**: b8066e1 (Coupon Tag fix)
    made `buy` re-read the live cost for packs too, and pack buys hung. Infra
    rose from 34 games (cumulative, v40) to 1,717 (v44) and throughput fell to
    62-76 games/h; infra games are dropped, so the batches over-represented
    games that never bought a pack (batch win rate 3-7%, was ~18%). Fixed in
    e6c3f8a (live cost for cards only). Do not resume from v42-v44 or count
    them.
- **Actor speed**: CPU-bound, 12 actors + 12 games on 12 cores, ~200
    games/h; SHOP decisions are 82% of decision time. 8f5dae8 (memoised
    `poker.evaluate`, shared joker-order totals) makes them ~35% faster with
    byte-identical candidates (checked by replaying a recorded game's states).
    Skipping the shop valuation on dropped decisions would save more as
    dropout rises, but changes a few candidate sets and the expert info the
    state features read, so it needs its own pilot.
- **Fixed**: `sim.p_at_least` crashed when keep_options passed more good cards
    than the unseen total (b1f648f; the recurring `expert.py:361` infra).
    `crash.log` in each run dir now keeps full actor tracebacks.
- **Leads for after #14**: the normalised entropy bonus H/log K weighs a
    two-way blind choice ~9x a ~441-way play; in A, blind-select deviation
    from the expert rose 0.046 -> 0.15. Deaths are near misses (final hand ~72% of the
    requirement) with ~$30 unspent and full joker slots (ppo3 evals: 429/471
    losses at 5 jokers): under-used rerolls / joker replacement.
- **Infra bugs fixed in the Lua API (commits on `dev`, copied into the
    runtime copy `~/.local/share/balatrobot-native/mods/balatrobot`)**.
    These were almost all of ppo3's 135 infra failures, and an infra game is
    dropped from the stats, so they also biased which games were counted:
    1. `buy({pack})` decided whether to wait for a dealt hand from the first
        pack card's set; Black Hole (set Spectral) in a Celestial Pack made it
        wait forever (`buy ... timed out`, 70 in ppo3).
    2. `buy({pack})` could return while `G.pack_cards` was still the previous
        pack's area, before the new cards existed; a `pack` call then crashed
        the game (`card.lua: booster_obj is nil`; `pack ... RemoteDisconnected`,
        41 in ppo3). Regression test replays the seeded game that crashed.
    3. `pack({card})` had the same first-card-set bug as 1.
    4. `pack({card})` hung on Ankh with full joker slots (the game's
        `check_use` refuses it); now NOT_ALLOWED, and any consumable that fails
        `can_use_consumeable` is refused like the game's USE button.
    5. `skip()` answered before a pack tag (Charm, Meteor, ...) opened its free
        booster; the next call crashed the game (`game.lua:3418` after a
        `select`, or `booster_obj` after a `pack`). skip now answers inside the
        opened pack once it is ready; `pack` waits for an opened booster's cards
        whatever opened it; and pack closes wait for the state the pack was
        opened from (`G.GAME.PACK_INTERRUPT`), not SHOP. Shared readiness checks
        in `src/lua/utils/booster.lua` (`BB_BOOSTER`, loaded by balatrobot.lua,
        also in the runtime copy).
        After these, a 200-game dev-seed eval had 7 infra failures (was 70).
        `tests/lua/core` needs the test endpoints: run `make test` with the
        `.envrc` from docs/contributing.md (`BALATROBOT_DEBUG=1`, headless, fast).
        With it, 2026-12-19: CLI 74 passed / 9 skipped, Lua 464 passed / 2 skipped.
- **Debugging aids**: instances keep `game.log.1..3` across restarts
    (`pool.NativeInstance._rotate_logs`), so an infra failure's game log
    survives the restart. A failed game can be replayed call by call from its
    log against a runtime (`start(...)` onward, skipping `gamestate`/`health`,
    polling gamestate between calls like `GameRunner`); a runtime copy with
    an old endpoint (symlink `game`, `love`, `lovely`, `profile`; copy `mods`)
    shows whether a fix is what made the difference.

## ppo3 status (2026-11-30) — play phase unfrozen, hard-case replay cycles

- **Why**: the user asked for training on both the play and the shop phase,
    and for lost / hard seeds to be remembered and replayed in cycles that
    alternate with fresh random seeds.
- **Play-phase repair first** (`scripts/distill_play.py`): ppo2 never trained
    SELECTING_HAND, but its shared layers drifted. ppo2 v179's held-out
    tie-aware agreement with the planner on plays was 87.4% (BC: 99.2%).
    Fine-tuning ppo2 v179 for 20 epochs at lr 1e-3 (~50 s on the 3060) gave
    98.0% on plays with 98.5% argmax agreement with ppo2 on the shop (99.0%
    packs, 99.9% blind select). The critic was left unchanged. Output:
    `runs/bc/ppo2play/net.pt`, copied to `runs/rl/ppo2/ckpt_v179_play.pt` so
    the dashboard's lineage reads ppo1 -> ppo2 -> ppo3.
- **Hard cases** (`balatro_rl/hard_cases.py`, `runs/rl/<name>/hard_cases.jsonl`):
    a regular fresh-seed training game that is lost, or won on the last hand of
    the last blind, adds its seed. Every `--replay-every 384` fresh-seed
    training games, the trainer queues a cycle of `--replay-games 96` games on
    pool seeds through the seed queue (kind "hard"), least replayed first. That
    is 20% of training, the cap, which `train.py` enforces. A seed retires after
    `--replay-max 3` replays or 2 replay wins. Replay records carry `replay: "hard"` and `seeded.kind`, and are left out of `recent200`. Since this
    change, hand-queued seeded games are also left out of `recent200`, so
    `recent200` is fresh-seed only. Metrics lines add `batch_replay`,
    `replay_games` and `hard_active`. Each cycle logs a `replay_cycle` event.
- **Run `ppo3`** (started 2026-11-30, 12 actors, CHECKERED/WHITE):
    `train.py --name ppo3 --init runs/rl/ppo2/ckpt_v179_play.pt --phases SHOP,SMODS_BOOSTER_OPENED,BLIND_SELECT,SELECTING_HAND --lr 3e-4 --epochs 6 --kl-bc 0.01 --games-per-update 96 --ent 0.003 --value-warmup 2 --replay-every 384 --replay-games 96 --replay-max 3`. The KL anchor is
    still bc2. Log: `runs/rl/ppo3/train.log`. Stop / resume from the
    dashboard (`scripts/dashboard.py --run ppo3`) or `kill -TERM <pid>`.
- Compare against ppo2's last greedy windows (v172-177: 55-58%, 60 games
    each). Greedy eval now also lets the network choose plays.

## Dashboard status (2026-11-08) — learning curve, control panel

- Run: `uv run python scripts/dashboard.py --run ppo2` (page + control
    panel at http://127.0.0.1:8765/; it serves read-only with `--host 0.0.0.0`). `train.py --dashboard PORT` also serves it from a trainer,
    read-only and off by default. Code: `src/balatro_rl/dashboard/` (stdlib
    HTTP server + one HTML page; the page loads its fonts from Google Fonts).
    Trainer outputs feeding it: `events.jsonl` (start / resume / stop with
    hyperparameters and code version), `status.json` (heartbeat every ~5 s),
    `ts` on metrics lines, eval windows and per-game records.
- Learning curve: x-axis = training games consumed across the lineage
    (ppo1 -> ppo2); the line pools the last K greedy games (Smoothing
    200/500/1,000) with its Wilson band; single 60-game windows are faint
    dots (about +-12 points each); dashed = least-squares trend; the verdict
    ("Improving / No clear trend / Getting worse") comes from the trend's
    95% CI, plus first-K vs last-K.
    - 2026-11-07 (v21-v29): flat, +0.1 to +0.5 points per 1k training games
        (CI about -2..+2.5); the 40-60% swings of single windows were seed
        noise.
    - 2026-11-08 (v50, 4,981 ppo2 training games; the machine shut down at
        04:41 and the trainer stopped cleanly): improving, +1.3 points per 1k
        (CI +0.2..+2.4); first 500 vs last 500 greedy games 45.4% -> 52.4%
        (+7.0, CI +0.8..+13.2). Still short of the 60% goal.
- Numbered (yellow) badges only for real changes: run starts, resumes whose
    hyperparameters or training code changed (`code` = HEAD + fingerprint of
    uncommitted src/scripts changes, dashboard/watch code excluded), and
    procedure changes logged in the control panel (`runs/changelog.jsonl`).
    Plain restarts and actor-count changes are not numbered.
- "Why it loses" (last 800 finished games, training + greedy; reading
    2026-11-08): 89% of losses are to bosses (a loss with no recorded blind
    is not counted as one); the median loss reaches 74% of the blind's
    score, 48% of losses reach 75%+; Violet Vessel (ante 8) is the top killer
    at 56% reached, then Big Blind (86% reached) and The Needle; 72% of
    losses die holding $20+ (mean $34; interest caps at $25 held, so part of
    this is deliberate banking). Joker / hand lists are end-of-game
    correlations.
- Control panel:
    - Resume / stop the trainer (one at a time: actor ports collide). Resume
        runs `train.py --resume` with the run's saved settings passed as flags
        (`control.resume_args`); `train.py`'s own CLI is unchanged.
    - Actors: change the count live (`runs/rl/<name>/control.json`, polled
        every ~5 s; a retired actor finishes its game first).
    - Seeds: queue n games (1-1,000) on each given seed
        (`balatro_rl/seed_queue.py`: `runs/rl/<name>/seed_queue.jsonl`
        requests, `seed_queue_done.json` games played). `train` = extra
        training games (hand-picked hard cases, `seeded` on their records);
        `probe` = greedy, logged to `runs/eval/rl_<name>_probe.jsonl`, never
        trained on or in the curve. Queued games go before the regular schedule
        (up to two per working actor handed out at a time); the queue survives
        a stop (the next trainer plays the rest; a game cut short by a stop is
        replayed); "Clear queue" drops what has not started.
    - Watch a game (`scripts/watch.py --run <run>`: one greedy game with the
        run's newest weights in a visible window, separate from training; the
        "Example game" panel tails `runs/watch/dash_*/plays.jsonl`); clicking a
        seed in "Last greedy games" or the seed results replays it.
    - Log a change (numbered badge at the current training position).
- Reasoning rounds (`dashboard/advisor.py`): sends the setup, learning
    status, changes and failure digest to OpenRouter (default
    `anthropic/claude-opus-5.5`, reasoning effort high, ~$0.10-0.30 a round)
    and shows the diagnosis + proposals; on request or automatically every N
    finished games while training (off by default). Key:
    `OPENROUTER_API_KEY` in the dashboard's environment or `bot/.env`.
    Results + prompts: `runs/rl/<name>/insights.jsonl`. Proposals only.
- Headless instances open no window (2026-11-07): `NativeInstance` sets
    `SDL_VIDEODRIVER=offscreen` for headless games (`offscreen=False`
    reverts). Before, the mod's minimize / 1x1 / off-screen calls were
    ignored on Wayland (Hyprland), so every headless instance mapped an empty
    floating 640x400 window. `train.py --watch` shows actor 0's training
    games in a window instead.

## Phase 4 status (2026-10-26) — build diagnosis, shop v5, A/B

### Running processes (Phase 4)

- **A/B 1** `scripts/ab_run.sh abA_base1 '' abB_v5a v5a 400 2 CHECKERED --log-decisions` (started 03:37 Oct 26): paired dev-seed A/B, both arms
    concurrently with 2 instances each (ports 14000+ / 16000+). Arm A
    (baseline expert) evaluate.py main PID **2639696**, arm B (`runs/cfg/v5a.json`)
    main PID **2639874**. Logs `runs/logs/abA_base1.log`, `runs/logs/abB_v5a.log`,
    decision logs `runs/decisions/ab{A,B}_*`. Stop: `kill -TERM 2639696 2639874` (each stops its own instances). Compare any time:
    `uv run python scripts/ab_compare.py abA_base1 abB_v5a`.
- ppo2 keeps running (see Phase 3 "Running processes").

### Diagnosis (offline, ~1,000 expert games + ~2,400 BC/PPO CHECKERED games)

Tools (scratch, not in the repo): per-game traces from `runs/decisions/*`
(start of each ante = first BLIND_SELECT), a summary -> `Run` rebuild to
re-value logged states with the current `Valuer`, and a logistic regression
of the outcome on the build at the start of each ante.

- **Strength is the main predictor, but not all of it.** Logistic
    regression (deck1 + v2/v4 RED, ~900 games, per ante start): the
    simulated E[log round total] (`Stats.mlog`) has the largest coefficient
    (~1.0-2.0 logit per log-unit). Beyond it, each **xMult joker** adds
    +0.16 (ante 2) ... +0.40 (ante 8) logit (≈ +0.2 log-units of strength),
    each **scaling joker** ≈ +0.1 log-units, each **level of the most played
    hand** ≈ +0.12 log-units (antes 3-6; ~0.04 at 7-8), vouchers/
    enhancements ≈ 0. **Money**: +0.019-0.025 logit/$ at antes 3-6
    (≈ 0.02-0.025 log-units/$, matching `money_value` below the interest
    cap) but only 0.006-0.009 log-units/$ at antes 7-8, i.e. the valuer
    over-values late money 2-3x -> the expert leaves late shops with
    $36-46 (mean money at shop exit: ante 1 $1.4, 3 $12, 5 $30, 7 $36, 8 $45).
- Checkpoints (CHECKERED, winners vs losers): winners hold more xMult
    jokers (end of ante 4: 0 xMult -> 38% wins, >= 1 -> 55%; end of ante 6:
    23% vs 60-63%), more vouchers and slightly higher Flush levels.
- **Final builds** (2,386 CHECKERED BC/PPO games): games reaching ante 8
    that won had Flush level 6.0 vs 4.7 (lost), 1.8 vs 1.45 xMult jokers;
    late losers still hold weak +mult/+chip jokers (Misprint, Abstract,
    Blue Joker, Swashbuckler, Runner, Mystic Summit, Raised Fist, Odd Todd
    are 1.5-3x more common in losers), winners hold Card Sharp, Ramen,
    Photograph, Cavendish, Constellation, Hanging Chad, Tribe, Bloodstone.
    Only ~44% of all hand levels sit on the top hand (planets from Celestial
    packs spread over Full House / Straight / Pair ...).
- Death blinds (999 PPO-era losses at ante >= 6): **Violet Vessel 169**
    (dies in ~57% of encounters vs ~16% for the other ante-8 bosses), Big
    Blind 113, Crimson Heart 59, The Wall 50, The Needle 50, The Eye 45.
- Late deaths are not all hopeless: at the *first* decision of the death
    round the planner's P(clear) was > 0.5 in 34% (mean 0.35) of 217 expert
    late deaths — consistent with its calibration (coin-flip rounds), so
    the lever is still build strength.
- **Bug-like: Judgement held forever.** The expert buys/keeps
    `c_judgement` when the joker slots are full (`use_plan` -> None,
    `hold_value` 0.08, never sold): it sat in a consumable slot in 1,154 of
    6,920 CHECKERED shop decisions (antes 4-8). The Soul / Wraith have the
    same problem (no "sell a joker, then use" path).
- With full joker slots Buffoon packs are worth 0 (no sell-then-open
    path), so late Buffoon packs are never opened.
- Simulated tarot values (CRN deck edits on the BuildEval piles, n=32) are
    as noisy as the effects (±0.02-0.05 V): the `ENH_VALUE` constants are in
    the same range as the simulated means (Glass ≈ 0.03-0.13, Mult/Lucky/Bonus
    ≈ 0.01-0.04) — not worth the cost; not changed.

### Shop v5 (Valuer cfg switches, all off by default = v3/v4 expert)

`Expert(shop_cfg=...)`, `evaluate.py --expert-cfg <json | runs/cfg/NAME>`,
`train.py --expert-cfg`. Switches (see `shop.py` header): `xb` (+log-units
per xMult joker, also in contrib/sell and pack/reroll EVs), `scb` (scaling
jokers), `mlb` (main-hand level bonus replacing the flat +0.02; faded at
antes 7/8), `flush_main` (Flush counts as main on a >= 40%-one-suit deck),
`late_money` (money/interest value x min(1, shops_left/6); 0 after the last
shop), `showdown` (ante-8 boss target: Violet Vessel x6 with p 1/5),
`jfix` (Judgement/Wraith not bought with full joker slots; held ones are
sold or "sell weakest joker + use"), `buffoon_swap` ("sell weakest joker +
buy Buffoon pack" candidate when full). `runs/cfg/v5a.json` = xb .2, scb
.1, mlb .12, flush_main, late_money, showdown. Offline replay of 300 logged
CHECKERED shop decisions: v5a changes 0-3% of decisions at antes 1-3 and
20-27% at antes 4-8 (more rerolls, Celestial packs, xMult swaps).

### Network features v2 (build strength) and tooling

- `Expert(strength=True)` (default) adds `info["st"]` (11 numbers, see
    `Expert.strength_info`: E[log total] minus log of the next blind / this
    ante's boss / next ante's boss / ante-8 boss, P(round total >= each, +
    Violet Vessel), sd of log totals, best hand vs boss) and
    `info["st_main"]` at SHOP / BLIND_SELECT / pack decisions. v1 features
    ignore both (old nets see exactly the Phase 3 inputs).
- `featurize(..., version=2)`: global + 12 strength dims, candidates + 4
    flags (xMult joker +/-, scaling joker +/-, main-hand planet, planet).
    `build_torch_net(feat_version=2)`; `policy_net.load_state_into` widens a
    v1 state dict (zero columns: the widened net computes exactly the old
    policy; test in `tests/test_rl.py`). `NetPolicy` featurizes with the
    version stored in the npz meta (`cfg.feat_version`, inferred from
    `g_dim` for old nets).
- `bc.py build --feat-version 2`, `bc.py train --init <net.pt|ckpt.pt>`
    (widening), `train.py --feat-version 2 --ref <BC net.pt> --expert-cfg NAME` (resume keeps the checkpoint's version and saved cfg).
- `scripts/augment_st.py RUN ...` adds `info["st"]` to old decision logs
    in place (summary -> Run via `balatro_rl/replay.py`, ~0.06 s per new
    build, cached per build/visit).
- `scripts/ab_run.sh` (both arms concurrently, disjoint ports via
    `evaluate.py --port-base`), `scripts/ab_compare.py A B` (pairs on seed:
    Wilson CIs, discordant pairs + exact sign test, paired blinds-passed
    difference).

## Phase 3 status (2026-10-25 evening) — RL

### Decisions so far

- **Planner prior reverted** (paired A/B on dev seeds 1-200, same seeds):
    `ab_prior_off` (prior 0, hl .003 = v3 planner) 53/200 = 26.5% vs
    `ab_prior_on` (prior .01, hl .001 = v4) 46/200 = 23.0%; discordant pairs
    24 vs 17 (sign test p = 0.35), mean ante +0.18 (se 0.14) for off. Not
    significant but no evidence for the fix, so the defaults are now
    `PRIOR_BONUS = 0.0`, `hl_weight = 0.003` (planner, expert, evaluate.py).
- **Runtime patch 3 (speed, gotcha 17)**: on by default in evaluate.py /
    train.py (`--no-speed` to disable). Halves game-process CPU at equal
    action latency (deterministic benchmark, fixed seed, 60 actions with 0.3 s
    think time: action time 34.2/36.2 s off vs 36.3/31.8 s on; CPU 75% -> 38%;
    idle menu 44% -> 4%). The machine is CPU-bound (12 cores; each love
    process used to spin at ~95%), so this buys instances.
- evaluate.py: `--deck A,B,C` interleaves decks round-robin (per-deck
    summaries `<name>_<deck>`), `--policy net:<npz>[:sample]`, ≤ 16 instances.

### Deck comparison (`deck1`, 2026-10-25 18:13-19:49) — **CHECKERED chosen**

Expert (v3 planner defaults), WHITE stake, fresh CSPRNG seeds, decks
interleaved round-robin, 12 instances + speed patch, 600 games in 95.5 min
(~375 games/h). Wilson 95% CIs; infra failures excluded (8 total).

| deck          | games | wins | win rate [95% CI]      | mean ante | death-ante histogram                | s/game |
| ------------- | ----- | ---- | ---------------------- | --------- | ----------------------------------- | ------ |
| **CHECKERED** | 100   | 47   | **47.0% [37.5, 56.7]** | 7.80      | 3:2 4:3 5:3 6:8 7:20 8:17           | 128    |
| BLUE          | 100   | 44   | 44.0% [34.7, 53.8]     | 7.50      | 3:1 4:3 5:12 6:14 7:13 8:13         | 117    |
| PLASMA        | 100   | 43   | 43.0% [33.7, 52.8]     | 7.85      | 4:2 5:4 6:10 7:18 8:23              | 120    |
| RED           | 100   | 30   | 30.0% [21.9, 39.6]     | 7.08      | 2:1 4:6 5:13 6:15 7:23 8:12         | 113    |
| ZODIAC        | 100   | 24   | 24.0% [16.7, 33.2]     | 6.83      | 1:2 2:2 3:2 4:2 5:12 6:19 7:23 8:14 | 103    |
| BLACK         | 100   | 23   | 23.0% [15.8, 32.2]     | 5.73      | 1:8 2:6 3:7 4:9 5:13 6:21 7:6 8:7   | 85     |

CHECKERED / BLUE / PLASMA are statistically tied; CHECKERED has the best
point estimate (2-suit deck suits the flush planner), so training and the
final evaluation use **CHECKERED / WHITE**. (Plasma has the most late
deaths, i.e. the most near-wins — a candidate if CHECKERED plateaus.)
BLACK (-1 hand) dies early: the planner relies on hands.

### Running processes (check with `ps -eo pid,etime,cmd | grep "[e]valuate\|[t]rain.py"`)

- **PPO `ppo2`** (train.py python PID **2610046**, started 2026-10-26 02:28;
    12 actors, CHECKERED/WHITE) — initialized from ppo1's final weights
    (`runs/rl/ppo1/ckpt_final.pt`; KL anchor still the BC policy) with
    stronger updates: `--lr 3e-4 --epochs 6 --kl-bc 0.01 --games-per-update 96 --ent 0.003 --value-warmup 0`. Log `runs/rl/ppo2/train.log`. Stop: `kill -TERM 2610046` (~2 min). Resume: `cd bot && setsid nohup uv run python scripts/train.py --name ppo2 --resume --lr 3e-4 --epochs 6 --kl-bc 0.01 --games-per-update 96 --ent 0.003 >> runs/rl/ppo2/train.log 2>&1 < /dev/null &`
    (since 2026-11-07 `--resume` reuses config.json's settings unless a flag
    overrides them; easiest: Resume / Stop in the dashboard's control panel).
    First update (v1, 96 games): approx_kl 0.0029 (ppo1: ~0.001), clipfrac
    3.5%, KL to BC 0.015, batch win rate 56% (54/96). Target approx_kl ~0.01:
    if it stays < 0.005, raise --lr to 5e-4 or --epochs to 8 (resume); if >
    0.03 or the greedy eval drops, lower --lr.
- Next steps: (1) let ppo2 run ~8-12 h and compare pooled greedy evals
    against ppo1's 45.2% [40.8, 49.7] and the expert's 47%; (2) deaths are
    build shortfalls (see Results) -> invest in the shop: simulated tarot
    values, boss-aware targets (The Water/Needle/Wall), more planet/hand-level
    focus, maybe a denser RL signal; (3) final headline needs >= 500
    fresh-seed games.
- `ppo1` (stopped 02:27 at v32, 6.1 h): checkpoints kept in `runs/rl/ppo1/`
    (`ckpt_final.pt`, `ckpt_v{10,20,30}.pt`, `policy_v32.npz`).

### RL stack (files)

- `src/balatro_rl/vocab.py` — static token list (251 centers, 15 pack
    families, 24 tags, 30 blinds); never reorder.
- `src/balatro_rl/features.py` — `featurize(phase, summary, cands_json, info)` from exactly what decision logs store (fair: deck as counts, hidden
    cards "??", no seed). Global 236-d (phase, ante, money, blinds+status,
    levels, vouchers, deck/hand composition, shop build strength), tokens
    (boss, tags, current blind), joker tokens (key + edition/sell/parsed live
    value), consumable tokens, candidates 60-d (kind, set, expert value, gap
    to best, rank, cost, dv/util/ev, planner p_clear/score/hand ...) + item
    tokens (item, sold joker).
- `src/balatro_rl/policy_net.py` — candidate-pointer net (torch) + exact
    numpy forward for actors (`NumpyPolicy`, max |diff| 2e-6). Policy: state
    encoder (DeepSets mean+max over jokers) x candidate encoder -> logit;
    value: separate small encoder (value overfits; must not leak into policy).
- `src/balatro_rl/rl_policy.py` — `NetPolicy` (runner Policy): network on
    `RL_PHASES` = SHOP, SMODS_BOOSTER_OPENED, BLIND_SELECT; expert argmax
    elsewhere (planner keeps plays until unfrozen); records steps for PPO.
- `src/balatro_rl/dataset.py` — ragged storage + padded minibatches.
- `scripts/bc.py build|train` — BC data from decision logs (attempts split
    at t=0, outcome joined by decision count), soft CE vs softmax(gap/tau)
    (tau 0.005 shop/pack: sampled policy deviates on ~10% of shop decisions,
    mostly near-ties), value net early-stopped on held-out MSE.
- `scripts/train.py` — PPO (see docstring): spawned actor per instance,
    numpy inference, learner on GPU, KL to BC, greedy eval games every 4th
    game per actor (never trained on), checkpoints/resume.

### Results so far

- BC `bc1` (v1-v4 logs, 63k decisions, 8 epochs, 15 s on the 3060),
    held-out games top-1 agreement with the expert: SHOP 98.2% (tie-aware
    99.9%), packs 96.4% (100%), blind select 100%, play phase 83.3% (98.8%;
    near-ties between equal-value plays). Value net: held-out MSE 0.2037 vs
    0.2068 constant baseline (corr 0.24) — weak critic from ~420 games.
- BC `bc2` (v1-v4 + deck1 logs: 1,020 games, 150k decisions, all decks):
    held-out top-1 agreement SHOP 98.3% (tie-aware 99.9%), packs 96.3%
    (99.9%), blind 100%, play 85.8% (99.2%). Value net: MSE 0.181 vs 0.223
    baseline (corr 0.44). `runs/bc/bc2/{net.pt,policy.npz,metrics.json}`.
- **BC in-game** (`bc2_eval_checkered`, greedy network on shop/pack/blind,
    planner plays, 120 fresh-seed CHECKERED games): **42.5% [34.0, 51.4]**,
    mean ante 7.55, 0 infra — ≈ the expert's 47.0% [37.5, 56.7] (deck1).
- **ppo1** (BC init, lr 1e-4, 3 epochs, KL-to-BC 0.05, 48 games/update;
    6.1 h, 32 updates, 1,536 training + ~500 greedy eval games, ~250-320
    games/h total with 12 instances, infra 37 = 1.8%): flat. Greedy eval
    windows (60 games each, versions): v0-3 23, v3-7 28, v7-10 34, v10-14 26,
    v14-18 34, v18-22 24, v22-25 24, v25-29 24 -> pooled **217/480 = 45.2%
    [40.8, 49.7]**, mean ante ~7.7; training games (sampled) recent-200
    42-50%. Per update approx_kl 5e-4..1.4e-3, clipfrac 0.4-1.7%, KL to BC
    rose only to ~0.015, deviation from the expert's argmax stayed 11-12%:
    **updates were far too conservative to move the policy** -> ppo2.
- **Where late games are lost** (894 losses at ante >= 6, ppo1 games): the
    final score reached median 73% of the requirement (deciles 0.37 ... 0.95),
    and at the last decision of the death round the planner's own P(clear)
    was < 0.05 in 93% of cases (> 0.5 in only 6%). So deaths are **build
    shortfalls, not play mistakes**: the next gains must come from the shop
    (RL on shop/packs, or better build valuation), not the planner.

### PPO (algorithm choice and how to run)

- **Why PPO**: on-policy clipped updates are robust to the non-stationary,
    noisy game; behaviour log-probs recorded by the actors make slightly
    stale samples (actors reload weights at game start) safe via the ratio
    clip; the KL(pi || pi_BC) penalty + 3 critic-only warm-up updates keep the
    start at the expert. Off-policy alternatives (AWR / Q-learning over
    candidates) would reuse the 1,000 logged expert games better but need an
    accurate critic, which ~1k binary outcomes cannot give yet.
- Actors use a **numpy forward per decision** instead of batched GPU
    inference: decisions are sequential within a game with ~0.3 s of expert
    candidate generation between them, so batching saves nothing, and numpy
    keeps torch (~300 MB) out of 12 worker processes.
- Reward: +1 win, 0 loss, gamma 1, GAE lambda 0.95; `--shaping c` adds
    potential-based Phi = c * blinds_passed / 24 (Phi(terminal) = 0; default 0
    because with a learned critic it only matters where the critic is poor).
- Defaults: 48 training games per update, 3 epochs, minibatch 1024, policy
    lr 1e-4, critic lr 3e-4, clip 0.2, entropy 0.002, KL-to-BC 0.05, every
    4th game per actor greedy (eval only), eval window 60 games.
- Start: `setsid nohup uv run python scripts/train.py --name ppo1 --init runs/bc/bc2/net.pt --instances 12 --deck CHECKERED >> runs/rl/ppo1/train.log 2>&1 < /dev/null &`. Resume: same with `--resume` (reads ckpt.pt; deck,
    stake, phases and shop config come from config.json, every other setting
    from the command line, so pass the saved ones: the dashboard's Resume
    button does). Stop: `kill -TERM <main pid>`
    (checkpoints, stops actors and their instances within ~1 game; actors
    ignore SIGINT). Never two trainers with the same name.
- Learning curve: `runs/rl/<name>/metrics.jsonl` (per update: batch and
    recent-200 training-game win rate, entropy, KL to BC, deviation rate from
    the expert, value loss), `runs/rl/<name>/eval.jsonl` and
    `runs/eval_log.jsonl` (greedy windows, Wilson CI).
- Dashboard and control panel: see "Dashboard status" near the top.
- Unfreezing the play phase later: `--phases SHOP,SMODS_BOOSTER_OPENED,BLIND_SELECT,SELECTING_HAND` (the planner's
    candidates + p_clear features are already in the BC data).

## Phase 2 status (2026-10-25) — heuristic expert

### Results table (WHITE stake; Wilson 95% CI; infra failures excluded)

| run        | deck | games        | wins | win rate [95% CI]      | mean ante | death-ante histogram                 | notes                                                                                                                                                                                                                                                  |
| ---------- | ---- | ------------ | ---- | ---------------------- | --------- | ------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| v1_red     | RED  | 102          | 20   | 19.6% [13.1, 28.4]     | 6.42      | 2:2 3:5 4:8 5:21 6:16 7:17 8:13      | first expert; **biased: ~40 distinct seeds** (gotcha 16)                                                                                                                                                                                               |
| v2_red     | RED  | 100          | 33   | 33.0% [24.6, 42.7]     | 7.05      | 1:1 2:1 4:4 5:14 6:23 7:11 8:13      | far-horizon targets, simulated pack values, LAMBDA 0.5, planet re-scoring, n_build 16; **biased seeds**                                                                                                                                                |
| v3_red     | RED  | 19 (stopped) | 7    | 36.8% [19.1, 59.0]     | 6.84      | 1:1 4:2 5:1 6:4 7:3 8:1              | v2 + simulated reroll value; first run with real entropy (patched unseeded start, seeds not logged)                                                                                                                                                    |
| **v4_red** | RED  | 200          | 54   | **27.0% [21.3, 33.5]** | 6.92      | 1:1 2:4 3:2 4:10 5:22 6:48 7:28 8:31 | **first fresh-CSPRNG-seed baseline** (seeds logged); v3 + planner rollout-policy prior (+0.01), hands-left weight 0.001, blind plays + Mark-aware sampling. 9 infra (7 `buy` timeouts, 1 disconnect, 1 planner crash — now caught). 47 min, 103 s/game |

Every evaluation also appends a summary line to `runs/eval_log.jsonl` and
writes per-game records to `runs/eval/<name>.jsonl` (+ `.summary.json`).

### Running processes

- **`scripts/ab_prior.sh`** (driver PID 2331780, started 2026-10-25 ~14:10):
    paired A/B on the dev seed set, 200 games each, run one after the other
    with 8 instances: `ab_prior_off` (`--prior 0 --hl-weight 0.003`, the v3
    planner) then `ab_prior_on` (v4 planner defaults). ~50 min each; logs
    `runs/logs/ab_prior_{off,on}.log`, results `runs/eval/ab_prior_*.jsonl`
    (+ `eval_log.jsonl`). Each evaluate.py stops its own instances. To abort:
    `kill -TERM 2331780` and `kill -TERM <python3 evaluate.py main pid>`
    (`ps -eo pid,cmd | grep "[e]valuate.py"`). Compare per seed (join on
    `seed`): wins and death ante. Neither run is a headline number.

### Failure modes seen (analysis of v1–v4 logs)

- Deaths concentrate at antes 5–7 with the build ~25% short (median death
    reached 75% of the requirement in v1): growth is the bottleneck, not play.
    Winners had ~2.4x more hand levels than losers (v1) and more xMult jokers
    (Blackboard, Card Sharp, Baseball, Constellation). LAMBDA 0.5 + planet
    re-scoring (v2) raised planet purchases and the win rate.
- v4 death blinds: Big Blind 23, **The Water 12** (0 discards: the shop's
    strength model assumes normal discards — next: evaluate boss targets with
    that boss's round structure: Water d=0, Needle h=1, Manacle hs-1), Violet
    Vessel 11, Small Blind 10, The Wall 9, The Eye 8, The Needle 7.
- Infra: `buy` (pack) timeouts remain ~3% of games even with settle sleeps
    (gotcha 13); planner crashes are now caught (fallback to the exact best
    play, traceback in `info.planner_error`; evaluate.py also writes
    `runs/logs/<name>.crash.log`).
- Hardest blinds: Big Blind mid-ante, The Mark / The Fish (face-down cards;
    v4 adds blind plays + Mark-aware sampling), The Wall / Violet Vessel
    (x2/x3 requirement), The Needle (1 hand; modelled as a single-hand
    target in the shop), The Mouth, The Hook, The Flint.
- Planner pitfall (fixed in v4): when every candidate's MC estimate is ≈1
    the hands-left tie-break made it chase flushes with every discard and
    lose an ante-1 small blind that the plain rollout policy clears 99.75%
    of the time. The rollout policy's own action now gets a +0.01 prior and
    the hands-left weight is 0.001.
- Calibration (`scripts/calibration.py`): MC P(clear) is slightly
    pessimistic in 0.2–0.6 (rollout policy weaker than the planner), well
    calibrated near 0 and 1.

### Next steps (in order)

1. Tune with **paired A/B runs on the dev seed set** (`--seeds dev --games 200`, same seeds for A and B): candidates are LAMBDA (0.5 vs 0.8), money
    weights in `shop.money_value`, the Buffoon/Arcana pack constants, the
    reroll discount (0.85), PRIOR_BONUS. Compare win rate and mean ante.
2. Deck comparison: RED vs BLUE vs CHECKERED vs PLASMA, 200 fresh-seed
    games each (the engine handles Plasma's balance; Plasma blinds are x2 in
    the JSON already). Checkered (2 suits) should favour the flush planner.
3. Simulated tarot values (deck edits applied in place to the BuildEval
    piles keep common random numbers) instead of `consumables.ENH_VALUE`
    constants; Hermit timing; track last used tarot for The Fool.
4. Speed: first shop decision of a visit ~1–2 s (11–19 build evals at
    60–200 ms). Options: fewer `random_jokers` samples, cache across visits
    when only money changed, prune `fast_plays` further.
5. Not implemented: blind skipping for tags (valued 0), boss-specific shop
    preparation beyond The Needle, Luchador/Diet Cola/Invisible selling.
6. Headline: ≥ 500 fresh-seed games of the final expert, then Phase 3
    (behaviour cloning from `runs/decisions/*`, candidate-list policy).

### How it works (files)

- `src/balatro_rl/actions.py` — `Action` (kind, API `calls`, label,
    `features` incl. `value` = the expert's estimate, comparable within one
    decision), `Decision` (phase, parsed Run, candidates, `summary`, `info`),
    `Policy` protocol (`choose(decision) -> index`), `ExpertPolicy` (argmax),
    `summarize(run)` (compact fair state for logs: deck as counts).
- `src/balatro_rl/runner.py` — `GameRunner(client, generator, policy, log_file).play(deck, stake, game_id) -> GameResult`. Re-fetches state
    before every decision; polls for Certificate's card / Arcana-pack hands;
    JSON-RPC errors ban the action for that state and re-decide (6 in a row ->
    safe fallback); transport errors / stuck states / step or time limits ->
    `InfraError` (caller restarts the instance; game not counted). Settle
    sleeps after `use`/`reroll`/`sell` (see gotcha 13). Writes one JSONL
    decision record per decision.
- `src/balatro_rl/sim.py` — fast model of a round: `Ctx` (scoring context +
    engine cache keyed by played cards and only the *scoring-relevant* part
    of held cards), `fast_plays` (pruned play candidates: rank groups, two
    pair, full house, flushes, straights, high card + Stone/Splash/Square/
    Blackboard/Psychic padding), `keep_options` (flush/straight draws, rank
    groups, high cards with hypergeometric EVs), `rollout` (greedy round
    play-out on one sampled draw order; `total_mode` for build strength).
- `src/balatro_rl/planner.py` — play phase (see module doc): exact root
    enumeration, immediate-win shortcut with money tie-breaks, candidates
    (top plays + junk-dump variants + keep-set discards), Monte Carlo with
    common random numbers + successive halving under a 0.8 s budget. Value =
    P(clear) + 0.003·hands_left + 0.02·progress + 0.004·$.
- `src/balatro_rl/shop.py` — build strength: `BuildEval` (N sampled draw
    orders of the full deck, reused for every build in a shop visit) ->
    `Stats` (round totals, best single hand, play logs); `Valuer`:
    `V = Σ w·P_soft(total ≥ Q) + LAMBDA·E[log total]` over the next blind, this
    ante's boss and the next two antes' bosses (wider sigmoids further out;
    The Needle uses the best single hand). Jokers: ΔV with/without (or
    replacing one of the 2 weakest owned jokers), scaling jokers projected
    (`project`), economy jokers via `ECON_PER_ROUND` (fades when rich),
    `UTILITY` flat values, `STRUCT` hand-size/hands/discards modifiers.
    Planets: re-score the base rollouts' plays with the levelled hand
    (`BuildEval.rescore`). Packs: simulated (Buffoon = order statistics over
    values of random rarity-weighted jokers; Celestial = over all planet
    values; Telescope aware); Arcana/Spectral/Standard constants. Money:
    `money_value` (linear up to the interest cap + $10, 0.3x beyond, plus an
    interest-step term).
- `src/balatro_rl/consumables.py` — `use_plan(key, run, ...)` -> (targets,
    value) for every Tarot/Spectral/Planet (rules in the module doc),
    `hold_value` for buying ones that need targets later.
- `src/balatro_rl/expert.py` — `Expert.decide(gs) -> Decision` for all
    phases; joker order by permutation search (≤5 jokers) / pairwise swaps.
- `scripts/evaluate.py` — `--policy expert --games N --instances 8 --deck RED [--log-decisions] [--budget 0.8] [--n-build 16] [--name X]`; one
    worker *process* per instance (planner is CPU-bound), disjoint port ranges
    per worker (gotcha 12), SIGTERM-safe (summarizes partial results).
- `src/balatro_rl/seeds.py` — CSPRNG seeds (`random_seed`), `dev_seeds(n)`
    from `bot/dev_seeds.txt` (1000 fixed seeds, generated once — never
    regenerate). `evaluate.py --seeds random|dev|unseeded`.
- `scripts/check_seeds.py N RUNS` — infra check that starts are distinct.
- `scripts/ab_prior.sh` — example paired A/B driver (dev seeds).
- `scripts/analyze.py NAME [--game ID] [--shops]` — death rounds, final
    jokers, action counts, errors. `scripts/calibration.py NAME` — planner
    P(clear) vs outcome.
- Tests: `tests/test_planner.py`, `tests/test_shop.py`,
    `tests/test_runner.py` (fake client), helpers `make_run`,
    `full_deck_specs` in `tests/helpers.py`.

### Decision logs (behaviour-cloning data for Phase 3)

`runs/decisions/<eval name>/w<k>.jsonl`, one JSON object per decision:
`{"g": game_id, "t": decision index, "phase": state, "s": summarize(run), "c": [{"kind", "calls": [[method, params], ...], "label", "f": features}], "i": chosen index, "ms": decide time, "info": planner/valuer stats}`.
Game outcomes are in `runs/eval/<name>.jsonl` (join on `g` = `game_id`).
Features always include `value`; play/discard candidates also `p_clear`,
`score`, `hand`, `n_mc`, `mode`; shop candidates `item`, `set`, `cost`,
`dv`. ~1 MB per game.

## Phase 1 results (2026-10-25)

- Plays collected: see `data/plays/` (v2, the oracle) and `data/plays_v1/`
    (first run; its Certificate first-hand plays have wrong indices — see
    gotcha 6 — everything else in it is valid). Numbers at hand-off:
    - **v2 (`data/plays/`, 8,004 plays from 547 games, RED/WHITE, 8 instances,
        ~20 min)**: 7,391 deterministic plays, **7,390 exact (99.99%)**; 613
        random plays, **613/613 inside [min, max]**; overall 99.99%. The single
        miss is the Certificate race (gotcha 6), not an engine error.
    - v1 (`data/plays_v1/`, 1,579 plays): 1,420/1,423 deterministic exact
        (99.79%), 155/156 random in bounds; all 4 misses are Certificate races.
    - Coverage (v2): 142 of 150 jokers seen (129 in ≥ 20 plays). Never seen:
        Caino, Cavendish, Glass Joker, Lucky Cat, Perkeo, Steel Joker, Triboulet,
        Yorick (implemented from source, unit-tested where cheap, not yet
        validated on real plays); Chicot and Sixth Sense < 5 plays. All 21 boss
        blinds that appeared (ante ≤ 6; no finisher bosses yet: Amber Acorn,
        Verdant Leaf, Violet Vessel, Crimson Heart, Cerulean Bell) are 100%.
        Every enhancement and seal appears ≥ 14 times played and held; editions
        on playing cards are rare (foil 11, holo 8, polychrome 3 played).
    - Deaths: ante 1: 142, 2: 210, 3: 96, 4: 71, 5: 26, 6: 2 (greedy player,
        no wins). Full report saved in `runs/validate_v2.txt`.
- `uv run python -m balatro_rl.validate` prints overall / per-joker / per-boss
    match tables and the first mismatches; `uv run pytest tests -s` runs the unit
    tests (poker + scoring rules) and the real-play oracle (asserts ≥ 97%).
- Engine speed (measured on 60 logged states with ≥ 4 jokers): `best_play`
    (all ≤ 5-card subsets of 8 cards, 218 candidates) ≈ 10 ms in CPython, i.e.
    ≈ 50 µs per candidate (×3 when random effects are present; The Hook
    multiplies by the number of discard pairs). Fine for
    greedy play; Monte Carlo planning in Phase 2 will want caching (score
    depends only on the multiset of played cards + held cards) or a faster
    path that skips the min/max/exp triple run for deterministic hands
    (`score_play` already returns after one run when nothing is random).
- Collector throughput: ~400 plays/min with 8 instances (greedy player, games
    die in antes 1-5, ~16 plays per game).

### What the engine covers

- All 150 vanilla jokers are classified: either a handler (before /
    individual / repetition / joker_main / other_joker) or listed in
    `scoring.NO_SCORE_EFFECT` (no effect on the hand being scored). Unknown keys
    produce a warning and `exact=False`.
- Scaling jokers read their live value from `value.effect`; values that the
    game accumulates in floats are rebuilt step by step (`X_ACCUMULATE`) because
    the tooltip rounds (Constellation 1+0.1+0.1 = 1.2000000000000002 changes
    floor(chips\*mult)). `before`-phase updates (Green Joker, Ride the Bus, Spare
    Trousers, Runner, Square, Obelisk, Vampire, Midas Mask) and in-scoring
    growth (Wee Joker, Lucky Cat, Hiker's perma bonus on retriggers) are applied.
- Blueprint/Brainstorm (chains, blueprint_compat, `not context.blueprint`
    branches), Baseball Card (also for debuffed/effectless uncommon jokers, as
    in the game), Observatory, joker editions (foil/holo before joker_main,
    polychrome after), Plasma balance, Bull/Bootstraps with money earned during
    the hand (`dollar_buffer`), The Tooth's -$1/card before scoring.
- Bosses: Flint, Arm (levels down before chips/mult are read), Psychic, Eye,
    Mouth ("Not Allowed" → score 0, `ScoreResult.debuffed`), debuffs via the
    `state.debuff` flags (Club/Goad/Head/Window/Plant/Pillar/Verdant/Crimson),
    The Hook (enumerates every pair of discarded held cards incl. the discard
    triggers of Ramen/Castle/Hit the Road/Green Joker/Yorick → min/max/mean).
    Chicot ⇒ boss treated as disabled.
- Random effects → `exp` (each effect weighted by its probability; a
    certainty-equivalent, not the true mean), `min` (all fail), `max` (all
    succeed): Lucky cards, Misprint, Bloodstone, Space Joker, Business Card,
    Reserved Parking (money only), Lucky Cat growth; Oops! All 6s doubles odds.

### Known gaps (not yet modelled; all rare)

- Boss disabled by **selling Luchador** mid-round is invisible in the API.
- The Ox (money → 0 when playing the most played hand) only matters for
    Bull/Bootstraps; not modelled. Matador money likewise.
- DNA's copy enters the hand during `before` (affects held-card jokers) — not
    modelled. Midas/Vampire enhancement changes on Stone/Bonus cards are handled
    only for the chip bonus.
- Ties in `get_highest` / equal-length straights are broken by the hidden
    `unique_val`; we take the first card (only matters for identical duplicates).
- Amber Acorn flips/shuffles jokers: their identity is face-down for a player
    (the JSON still shows keys — mask if fairness requires, like hidden cards).
- `score_play` with hidden (masked) cards in the played set is meaningless;
    `best_play` only enumerates known cards (+ Cerulean Bell's forced card).

## Runtime setup (outside the repo; game files are copyrighted)

`~/.local/share/balatrobot-native/`:

- `game/` — `unzip Balatro.exe` from the Steam install.
- `love/` — `love-11.5-x86_64.AppImage --appimage-extract`.
- `lovely/liblovely.so` — lovely-injector **v0.9.0** linux build.
- `mods/smods` — Steamodded 26.1002.0 (copied from Proton prefix install).
- `mods/balatrobot` — **copy** of repo `balatrobot.json`, `balatrobot.lua`,
    `src/lua`. The runtime patches (gotchas 1, 16, 17) are in the repo since
    2026-12-19 (`start.lua`, `src/lua/utils/runtime.lua`), so a plain re-copy
    is enough when the repo Lua changes: `cp -r balatrobot.json balatrobot.lua src ~/.local/share/balatrobot-native/mods/balatrobot/`.
- `mods/lovely/dump/` — **the patched game sources as they actually run**
    (Lovely writes them at boot). This is the reference for game rules, not
    `game/`: Steamodded rewrites scoring (`SMODS.calculate_*`, `score_card`,
    `eval_card`), poker hands (`smods/src/overrides.lua`, `game_object.lua`),
    `get_flush`/`get_X_same`, etc.
- `profile/` — template save dir: `settings.jkr`, `1/meta.jkr` (all unlocked),
    `1/profile.jkr`. Copied into each instance's `XDG_DATA_HOME/love/game/`.
- `bb_unlock_all.off/` — tiny mod that produced the unlocked `meta.jkr`
    (disabled; not needed at runtime).
- `inst/<name>/` — per-instance data + `game.log`.

Proton route also installed (Lovely v0.9.0 `version.dll` in the Steam game
dir, smods + balatrobot symlink in the prefix Mods dir) — works for
`uv run balatrobot serve`, but not used for training.

### Gotchas found

1. **`start` after a game over fails** (`viewed_back` nil) in upstream
    `src/lua/endpoints/start.lua`: run-setup opens on the "New Run" tab which
    never creates `G.GAME.viewed_back`. Fixed in the repo's `start.lua`
    (creates `Back(deck_data)` if nil). Worth upstreaming.
2. `health` answers before the main menu is built; `start` within ~1s of
    the menu appearing fails. `Client.new_run` waits/retries; pool sleeps 1.5s
    after health.
3. The game's HTTP server closes each connection → TIME_WAIT on its port →
    restart on the same port fails to bind for ~60s. Pool rotates ports
    (14000–15999).
4. Lovely v0.10.0 renamed its Windows DLL to `winmm.dll`; the repo's Proton
    launcher hardcodes `version.dll` / `WINEDLLOVERRIDES=version=n,b`. Pinned
    v0.9.0.
5. The project hook runs `make quality` after every Edit/Write; from `bot/`
    it prints "No rule to make target"/lint errors — harmless noise. It also
    runs ruff format/fix repo-wide, which reflows our files (e.g. turns
    `"""a b""".split()` into list literals). Re-read before editing.
6. **Responses can predate queued game events.** E.g. Certificate adds a card
    to the hand and re-sorts it *after* `select` has returned, so indices taken
    from the `select` response point at the wrong cards. Always re-fetch
    `gamestate` before choosing hand indices — and even a re-fetch can be too
    early: on the first hand of a round with Certificate, poll until the hand
    holds more than `hand.limit` cards (the collector now does both; 1 race
    still slipped into the v2 log before the poll was added).
7. `sell` of a ready **Invisible Joker** hangs until the client timeout: the
    endpoint waits for the joker count to drop, but Invisible duplicates a
    joker. Don't sell it via the API (or expect a timeout + restart).
8. `round.chips` (= `G.GAME.chips`) is only reset by `cash_out`, so
    `post.round.chips - pre.round.chips` is the exact hand score also when the
    play ends the round (ROUND_EVAL) or the run (GAME_OVER). Verified on all
    logged plays.
9. Cerulean Bell: the forced card stays highlighted (`state.highlight` in the
    pre-play state) and is always played; `play` unhighlights everything else
    first. `PlayingCard.forced` marks it; `best_play` always includes it.
10. A background job started with `nohup ... &` ignores SIGINT (inherited
    SIG_IGN), so Ctrl-C/`kill -INT` does nothing. `collect_plays.py` stops
    cleanly on SIGTERM. Also: `pkill -f <pattern>` from an agent's shell kills
    the shell itself when the pattern appears in the command line — use
    `pkill -f "lov[e]"` style patterns or PIDs.
11. Boss `effect` strings are raw localization text: The Wheel shows
    "#1# in #2# cards get drawn face down" (placeholders not filled).
12. **`G.GAME.won` is set when the ante-8 boss round ends, even when it is
    lost** (`state_events.lua` end_round sets it before the game-over
    check). A win is `won and state != GAME_OVER` (runner handles it).
13. Actions right after an animated action can be ignored by the game
    (controller locked): `buy pack` right after `use` (High Priestess) or a
    reroll hung until the 60 s client timeout (2 of ~100 Celestial packs).
    The runner sleeps 0.15–0.3 s after `use`/`reroll`/`sell` and retries
    `use` on "cannot be used at this time".
14. Separate *processes* each have their own port cycle in `pool.py`: two
    workers picked the same free port and drove one game (identical
    trajectories, INVALID_STATE errors). `pool.set_port_range(lo, hi)` per
    worker fixes it (evaluate.py uses 250 ports per worker).
15. The buy/pack endpoints refuse a joker when slots are full even if it is
    Negative. The Fool needs a last-used tarot/planet; Aura cannot be
    used via `use` (no `max_highlighted`; it works from packs).
16. **Unseeded runs repeated seeds (fixed by runtime patch 2).** Vanilla
    `generate_starting_seed()` (`functions/misc_functions.lua`) seeds from
    the cursor position + `cursor_hover.time` (= `G.TIMERS.TOTAL`, which
    every main menu resets to 12). Headless fast mode never moves the cursor
    and steps a fixed dt, so v1/v2 (102 + 100 games) were played on only
    ~40 distinct seeds — **their win rates are biased**. Fix in
    `src/lua/utils/runtime.lua` (loaded by balatrobot.lua; was a runtime-only
    patch until 2026-12-19): `generate_starting_seed` is wrapped to
    add 6 bytes of `/dev/urandom` (fallback: timer + time + port) to
    `cursor_hover.time` during the original call — same `random_string`
    path, nothing passed via the API, the bot never learns the seed. The
    game log shows "generate_starting_seed patched with OS entropy".
    `Client.new_run` also waits a random 1–3.5 s after `menu`.
    `scripts/check_seeds.py` (infra diagnostic, the only code that reads
    `gamestate.seed`, never fed to a policy/logs) verified 32/32 distinct,
    and 24/24 from the repo copy on 2026-12-19.
17. **Idle game processes spin at ~95% CPU** (fast mode: FPS cap 500 in
    `love.run`, ~2-3 ms of `Game:update` per frame) and headless dt 4.99/60 >
    0.05 makes `game.lua` print "LONG DT" every frame into game.log and the
    lovely log (both GBs per day). In `src/lua/utils/runtime.lua`
    (env-gated, so old runs are unchanged):
    `BALATROBOT_QUIET_DT=1` filters that print; `BALATROBOT_IDLE_SLEEP=s`
    blocks in `socket.select` on the listening socket (wakes on connect)
    while no client is connected, no response was sent in the last 50 ms
    and no event is queued (the permanent cosmetic background-spin event,
    game.lua:2377, is ignored). `NativeInstance(quiet_dt=True, idle_sleep=0.03)` sets them. `BALATROBOT_IDLE_DEBUG=1` logs what keeps
    the game busy. Backup of the pre-patch file: none needed (patch is a
    self-contained block before the final "BalatroBot loaded" line).

## Throughput (measured)

- ~150 ms per game action per instance in fast+headless mode.
- 8 instances in parallel: ~2.0 vs 2.5 actions/s per instance on the toy
    benchmark (dominated by run-start overhead). RAM is the cap (~450 MB each,
    machine has ~6–10 GB free) → 8–10 instances.
- Greedy collector: ~400 logged plays/min with 8 instances.

## Layout / file map

- `bot/src/balatro_rl/` — package. `bot/tests/` — pytest. `bot/scripts/` —
    entry points. `bot/runs/`, `bot/data/` — gitignored outputs.
- Run things with `cd bot && uv run ...`.
- `src/balatro_rl/client.py` — keep-alive JSON-RPC client (`BalatroError`,
    `new_run`).
- `src/balatro_rl/pool.py` — `NativeInstance` / `make_pool` (start, stop,
    restart, port rotation).
- `src/balatro_rl/state.py` — `parse(gs, mask_hidden=True) -> Run`
    (PlayingCard, Joker, Consumable, ShopItem, HandLevel, BlindInfo, RoundInfo);
    deck as multiset, hidden masking, `Run.boss_name`, `Run.current_blind`.
    `PlayingCard.extra_chips` = ability.bonus + perma_bonus parsed from
    "+N extra chips" (Bonus +30, Stone +50, Hiker upgrades).
- `src/balatro_rl/poker.py` — `evaluate(cards, HandRules) -> HandEval(name, scoring indices, contains flags)`; `HandRules` = Four Fingers / Shortcut /
    Smeared / Splash; `all_subsets`.
- `src/balatro_rl/scoring.py` — `score_run(run, idx)`, `score_play(ScoreInput)`
    `-> ScoreResult(exp, min, max, exact, debuffed, hand_name, scoring)`,
    `best_play(run)`; joker tables `BEFORE/INDIVIDUAL/REPETITION/MAIN`;
    `parse_joker_value(key, effect_text)`; `NO_SCORE_EFFECT`.
- `src/balatro_rl/jokerdata.py` — static name/rarity/blueprint_compat/cost per
    joker key (from game.lua).
- `src/balatro_rl/validate.py` — replays `data/plays/*.jsonl`; report CLI.
- `scripts/collect_plays.py N TARGET [MINUTES] [DECKS]` — greedy collector
    (DECKS e.g. `RED,PLASMA,CHECKERED`; Plasma not yet validated on real
    plays). Stop it with SIGTERM. Its `pack` errors in the log are expected
    (it tries several target counts per tarot). Writes
    `data/plays/plays_<ts>_<k>.jsonl` and re-dumps shop/pack/round_eval samples
    into `data/samples/*_c<n>.json`.
- `scripts/bench_pool.py N SECS` — throughput benchmark.
- `scripts/explore.py N GAMES` — random-action explorer (early samples).
- `tests/test_poker.py`, `tests/test_scoring.py` — rules from the Lua source;
    `tests/test_scoring_real.py` — the real-play oracle; `tests/helpers.py` —
    card builders (`"KD+GLASS~FOIL#RED!"`).

## JSON facts (verified on real payloads)

- Empty Lua tables serialize as `[]` (e.g. `"modifier": []`, `"state": []`),
    non-empty as objects. Parse defensively (`state._obj`).
- Card: `{id, key:"D_A", set, label, value:{rank, suit, effect}, modifier:{seal, edition, enhancement, eternal, perishable, rental}, state:{debuff, hidden, highlight}, cost:{buy, sell}}`. Ranks `2-9,T,J,Q,K,A`; suits `H,D,C,S`.
    Enhancement strings: BONUS MULT WILD GLASS STEEL STONE GOLD LUCKY; editions
    FOIL HOLO POLYCHROME NEGATIVE; seals RED BLUE GOLD PURPLE. Debuffed playing
    cards' effect text is "Scores no chips and all abilities are disabled".
- Joker `value.effect` is the live tooltip text **including current values**.
    Formats that matter: most scaling jokers "(Currently +3 Mult)" /
    "(Currently X1.25 Mult)" / "(Currently +40 Chips)"; **Popcorn, Ramen, Ice
    Cream put the live value first** ("+12 Mult -4 Mult per round played",
    "X1.57 Mult, loses X0.01 ..."); Ancient/Castle use singular suit names
    ("Club suit", "per discarded Heart card"); Idol "Each played King of Clubs";
    Loyalty "N remaining" or "Active!"; Yorick "[N]" remaining; Misprint's text
    is junk ("  + "). Tooltip numbers are rounded (see float rebuild).
- `blinds.{small,big,boss}` with `status` (`CURRENT` marks the active one in
    SELECTING_HAND), `score` (chips required), `effect` text, `tag_name/effect`.
- `hands[name].{chips, mult, level, played, played_this_round}` — chips/mult
    already include planet levels.
- `round.{hands_left, discards_left, chips (scored so far), reroll_cost}`.
    In SHOP `round.chips` is 0 and `hand.count` 0; in ROUND_EVAL `money` does
    not yet include the payout (cash_out adds it).
- SHOP: `shop.cards` (jokers/consumables, `set` JOKER/TAROT/PLANET/...),
    `vouchers.cards` (set VOUCHER), `packs.cards` (set BOOSTER, keys like
    `p_buffoon_normal_1`, `p_arcana_jumbo_2`). SMODS_BOOSTER_OPENED adds
    `pack.cards`; for Arcana/Spectral packs the hand (8 cards) is dealt so
    `pack {card, targets}` can target hand cards.

## Game source for reference (exact rules — mirror these, don't guess)

Use `~/.local/share/balatrobot-native/mods/lovely/dump/` (patched) plus
`mods/smods/src/{utils,overrides,game_object}.lua`:
- `dump/functions/state_events.lua` `G.FUNCS.evaluate_play` (~616): hand info
    → `debuff_hand` (Arm/Psychic/Eye/Mouth) → `before` → base chips/mult →
    `modify_hand` (Flint) → `SMODS.calculate_main_scoring` for G.play then
    G.hand → per joker/consumable/voucher: edition pre_joker, joker_main,
    other_joker (Baseball, Observatory via `other_consumeable`), edition
    post_joker → `final_scoring_step` (Plasma) → floor(chips\*mult).
- `smods/src/utils.lua`: `SMODS.score_card` (repetitions only if the first
    pass calculated something), `calculate_repetitions`, `calculate_effect`
    (key order chips → mult → x_chips → x_mult → dollars), Scoring_Parameters
    in `game_object.lua` (x_mult does `mult = mult + mult*(x-1)`).
- `dump/card.lua` `Card:calculate_joker` (~2660), getters `get_chip_*`,
    `is_face` (Pareidolia, debuff), `is_suit` (flush_calc, Wild, Smeared).
- `dump/blind.lua` `press_play` (Hook, Tooth), `modify_hand`, `debuff_hand`,
    `debuff_card`.

## Design (agreed plan — follow unless evidence says otherwise)

Deck/stake: **WHITE stake**. Start with **RED deck**; once the expert exists,
compare RED vs CHECKERED (flush-friendly) vs PLASMA on ~200 games each and keep
the best (brief allows fixing the deck).

### Phase 1 — done (see above)

### Phase 2 — heuristic expert (`planner.py`, `shop.py`, `expert.py`, `runner.py`)

- Play phase: enumerate all 1–5 card subsets (≤ 218) and score them. If some
    play beats the remaining requirement, play the cheapest winning one
    (keep strong cards / prefer using fewer resources). Otherwise compare
    "play best" vs candidate discards via Monte Carlo over the unordered
    remaining deck (`Run.unseen`; draws are uniform from the multiset),
    maximizing P(clear blind with remaining hands/discards). Handle boss rules
    (Psychic 5 cards, Eye/Mouth via `ScoreResult.debuffed`, Needle, Water,
    Hook, Serpent, Pillar, Arm, Ox, Tooth).
- Shop: value each joker by Δ(expected score of the build's typical best
    hands) using sampled hands from the current deck + the scoring engine;
    economy rules (keep interest thresholds $5..$25), sell weakest joker when
    slots full and a better one is offered, buy planets for the main hand,
    Celestial/Buffoon packs, key vouchers (Grabber, Wasteful, Clearance,
    Overstock, Paint Brush, Antimatter...), reroll when rich. Tarot/spectral
    targeting rules. Joker ordering (+mult before xMult; Blueprint/Brainstorm).
- Blinds: never skip by default (maybe skip small blind for great tags early
    — learnable later).
- `runner.py`: one game loop per instance, robust to errors/timeouts
    (restart instance, abandon game, count as "infra failure" not a loss),
    logging every decision. Re-fetch `gamestate` before index-based actions
    (gotcha 6). Reuse `collect_plays.py`'s worker loop as a starting point.
- `scripts/evaluate.py --policy expert --games 300 --instances 8 --deck RED`
    → win rate + Wilson 95% CI + ante-of-death histogram, results appended to
    `runs/eval_log.jsonl`.
- Keep the oracle green: any new play logs can be appended to `data/plays/`
    and checked with `python -m balatro_rl.validate`.

### Phase 3 — RL (`policy.py`, `features.py`, `ppo.py`, `scripts/train.py`)

- Every decision point yields a variable-size candidate list (shop: buy i /
    sell j / reroll / use consumable / leave; pack: pick i / skip; blind:
    select / skip; play phase: top-K planner candidates incl. discards).
    Each candidate has a feature vector (incl. the expert's own value
    estimate). Network: global-state encoder + candidate encoder → logits
    (pointer-style) + value head. Small enough for CPU inference in workers;
    GPU for the learner.
- Warm start by behavior cloning on expert decisions, then PPO on the real
    game with 8 parallel instances (multiprocessing workers, one per instance;
    learner on GPU). Reward: +1 win, small shaping per blind cleared
    (e.g. 0.02), 0 otherwise; γ=1, GAE λ≈0.95. KL-to-BC penalty early on.
- Checkpoint to `runs/<name>/`; long runs launched with `setsid nohup ... &`
    writing `runs/<name>/train.log`; document running PIDs here.

### Phase 4 — evaluate (≥ 500 games) and iterate until > 60% wins.

## Handoff protocol

The user asked that work be handed to fresh agents once a context window
holds > 250k tokens. The orchestrating session dispatches phases to fresh
agents with this file as the brief. Each agent: read this file first, work,
keep it current (status, gotchas, running processes, results), and finish
with a short report: what changed, measured numbers, next step.
