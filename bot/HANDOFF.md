# HANDOFF: Balatro RL bot

Living document for whoever continues this work (human or agent). Update it at every milestone.

## Goal (from the user)

RL bot that plays **unseeded** Balatro (fixed deck + stake allowed) and wins **> 60%** of games over many
random runs. Must succeed in shop and play phases. **Don't cheat.**

Since 2026-12-30 (user): PyTorch and Rust for every model and data pipeline, training in
jackdaw, parity tests against balatrobot, configurable reward templates, strategy and tactics credited
separately, and **no heuristics**. ADRs 0004 to 0007 say why and what was rejected.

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
    - generate each seed with a CSPRNG (`balatro_rl/seeds.py`:
        `secrets.choice`, 8 chars of the vanilla alphabet `1-9` + `A-Z` minus
        `O`, matching `random_string` in misc_functions.lua);
    - never pick, filter or retry seeds based on outcomes; never let a policy
        see the seed. The observation (`rust/src/obs.rs`) doesn't hold it, and a
        test changes everything hidden (deck order, future rolls, face-down cards,
        what a Stone Card was) and checks that the observation, the play facts and
        the legal moves stay the same;
    - training and final evaluation always use fresh random seeds
        (`evaluate.py --seeds random`, the default). Evaluations during training
        use the dev set, in jackdaw. The fixed, logged dev set
        `bot/dev_seeds.txt` (1000 CSPRNG seeds, generated once; `--seeds dev`)
        is only for paired A/B comparisons while tuning. **The headline win rate
        must come from a fresh-seed run of ≥ 500 games in Balatro**
        (`evaluate.py --engine balatro`); win rates in jackdaw are for tuning, and the
        two are never pooled.
    - **Replay games (user, 2026-11-19/20, ADR 0001)**: a second training game
        on a seed, or one started from a saved state, is seeded experience: marked
        as a replay, never pooled with unseeded games, never in an evaluation.
        jackdaw can restore a state and redraw everything hidden in it
        (`VecEnv.restore(..., resample=...)`); no trainer uses that yet.
    - the seed is logged per game in `runs/eval/<name>.jsonl` (`seed`) so
        results are reproducible; not in decision logs.
    - Checked in game source: `G.GAME.seeded` (set when `args.seed` is given,
        game.lua:2227) only gates career stats, unlocks/achievements, high-score
        submission, deck/joker win stickers and run-setup UI (seed shown in red,
        restart keeps the seed); gameplay RNG (`pseudorandom` from the seed) is
        identical. So seeded runs play exactly like unseeded ones.
- `scripts/check_seeds.py` (infra diagnostic) is the only bot code that reads
    `gamestate.seed` besides jackdaw in `player.py`, which needs it to
    follow Balatro. The policy sees only jackdaw's observation.
- `gamestate.cards` is `G.deck` **in draw order**, and face-down cards still
    carry their rank and suit in the JSON. The observation counts the deck by
    rank and suit and hides face-down cards; `preview.rs` lists what else could
    give something away (The Hook's discards, Amber Acorn's joker order). So could
    the legal moves: a sort is offered whether or not it would move a hidden card.
- Profile is "Unlock All" (the in-game Options > Profile > Unlock All). That is
    the standard full card pool, not a cheat. Deck/stake are fixed per the brief.

## Status

- [x] Training environment in Rust (`rust/`), adapted from PRNT, on jackdaw v0.3.2.
- [x] Experiments as named templates (`src/balatro_rl/templates.py`, `configs/`).
- [x] PyTorch policy, PPO trainer, evaluation in jackdaw and in Balatro.
- [x] Parity: API contract, missing-move report, scripted cases, lockstep with Balatro.
- [x] BalatroBot takes every move a player can make (`engines.ADDED`), and its early `cash_out` and the
    Invisible Joker sale are fixed. **None of this has run in Balatro yet.**
- [ ] **A lockstep session with Balatro: `uv run scripts/parity.py lockstep`.** So far everything has run on
    jackdaw alone. The session plays a scripted case for every request added or fixed here, then 50 whole
    games, and compares both engines after every request. Do this before any long training run. If the added
    moves turn out wrong, `rules.legality = "balatrobot_1_5_2"` trains without them.
- [ ] A full training run on a GPU, then ≥ 500 fresh-seed games in Balatro. What exists is a
    learning check: 55,000 parameters on two CPU threads went from 0.02 to 8.3 blinds per game in
    200,000 decisions, starting from random play.
- [x] The default reward is `milestone`, PRNT's own. `milestone_fade`, the default before, stops paying for blinds
    half-way. In a learning check of 400,000 decisions the policy had not won by then and forgot what it knew:
    8 blinds a game at 240,000 decisions, 1 at the end. With `milestone` it reached 12. That is one run of each,
    with 55,000 parameters. Fade only once a policy wins.
- [ ] The studies at full size, on a GPU: `scripts/study.py rewards` first, then `previews`, `credit` and
    `moves`.

Known and left, because each is rare and the fix would cost more than it gives:

- With Four Fingers and several Wild Cards, Steamodded can score another of two possible flushes than jackdaw.
    jackdaw's catalogue knows it: in Balatro the bot is kept from such a play, while in training it can make it.
- A score preview leaves out what cards held face down would add, so it can be too low. The policy sees that the
    cards are face down.
- No Lua test covers `play` and `cash_out` in endless play, after the run is won. The bot stops at the win.
- Under Cerulean Bell, Cryptid waits. Its copies of the boss's card would carry the mark without being
    selected, which looks like any other card and which the engines ask for all the same. For the same reason
    training doesn't start from a saved state with several marked cards, also where Death made the second one and
    both are selected: a saved state doesn't tell. `restore(same_run=True)` takes such a state, for the game that
    jackdaw follows, in which no Cryptid is used under Cerulean Bell. jackdaw's API takes the first marked card for
    the selected one when a consumable is used, so with Cryptid's copies in front it shows another card than
    Balatro, Strength would change one card more, and Death with two cards given is refused as three. The policy
    never gets there; `scripts/parity.py` can, and would report it.
- A request to BalatroBot that waits for the game goes on waiting when its client disconnects or times out, and
    still does in the game what it was waiting to do. Its answer is dropped: the next client doesn't get it. After
    a timeout, read `gamestate` before the next move. A wait has no limit of its own when what it waits for never
    comes (someone closes the pack that was just bought). When someone leaves for the main menu, every request but
    `menu`, `start` and `load` is forgotten, without an answer.
- `free_move` counts for the first 300 free moves of a run (`reward.free_moves_charged`), so that every return
    stays in the critics' range. Later ones cost nothing.
- Checkpoints saved before `checkpoint.FORMAT` last changed can be neither resumed nor played.
- If Steamodded refills a hand after a hand-size joker is sold inside an Arcana or Spectral pack, Balatro and
    jackdaw differ there. The lockstep session would report it.

ppo1 to ppo4 and the hand-written expert are in `docs/history/heuristics-and-real-game-ppo.md`. Their code
is in git before `feat/simulator-core`; their checkpoints need that code.

## Layout

| Where                                             | What                                                                              |
| ------------------------------------------------- | --------------------------------------------------------------------------------- |
| `rust/src/env.rs`                                 | One game: moves on offer, targets chosen one at a time, forced steps, episode end |
| `rust/src/obs.rs`, `preview.rs`                   | What the policy sees: entity tokens, and what each set of cards would score       |
| `rust/src/constants.rs`, `moves.rs`               | The table of 1,377 moves                                                          |
| `rust/src/reward.rs`, `credit.rs`                 | What each event pays; how a result travels back to earlier decisions              |
| `src/balatro_rl/templates.py`, `config.py`        | Named templates; an experiment from a TOML file                                   |
| `src/balatro_rl/model.py`, `value.py`, `optim.py` | The network, its critics, Muon and AdamW                                          |
| `src/balatro_rl/studies.py`                       | The same experiment trained in a few ways, and compared                           |
| `src/balatro_rl/learner.py`, `trainer.py`         | One PPO update; the training loop, stages, resume                                 |
| `src/balatro_rl/engines.py`                       | jackdaw and Balatro behind one API; the requests added to BalatroBot; lockstep    |
| `src/balatro_rl/evaluate.py`, `player.py`         | Playing in jackdaw; playing in Balatro with jackdaw following along               |
| `src/balatro_rl/parity/`                          | Contract, missing moves, scripted cases, lockstep                                 |
| `src/balatro_rl/client.py`, `pool.py`             | JSON-RPC client; headless game instances                                          |
| `src/balatro_rl/dashboard/`                       | The training page (`scripts/dashboard.py`)                                        |

Commands are in `README.md`. `runs/` and `data/` are ignored by git.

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
    from the `select` response point at the wrong cards. `engines.Lockstep`
    catches this: it reads `gamestate` again until Balatro and jackdaw agree
    (`recheck`, 2 s). Any other client has to fetch `gamestate` again before
    choosing hand indices, and on the first hand of a round with Certificate
    poll until the hand holds more than `hand.limit` cards.

7. `sell` of a ready **Invisible Joker** hung in BalatroBot 1.5.2 until the
    client timed out: it waited for the joker count to drop, but Invisible
    leaves a copy of another joker. `sell.lua` here waits for the card itself to
    be gone. With `rules.legality = "balatrobot_1_5_2"` the sale isn't offered
    (`sale_never_ends` in `rust/src/env.rs`).

8. `round.chips` (= `G.GAME.chips`) is only reset by `cash_out`, so
    `post.round.chips - pre.round.chips` is the exact hand score also when the
    play ends the round (ROUND_EVAL) or the run (GAME_OVER). Verified on all
    logged plays.

9. Cerulean Bell: the forced card stays highlighted (`state.highlight` in the
    pre-play state) and is always played; `play` unhighlights everything else
    first. The mask offers only sets that hold it.

10. A background job started with `nohup ... &` ignores SIGINT (inherited
    SIG_IGN), so Ctrl-C/`kill -INT` does nothing. `collect_plays.py` stops
    cleanly on SIGTERM. Also: `pkill -f <pattern>` from an agent's shell kills
    the shell itself when the pattern appears in the command line — use
    `pkill -f "lov[e]"` style patterns or PIDs.

11. Boss `effect` strings are raw localization text: The Wheel shows
    "#1# in #2# cards get drawn face down" (placeholders not filled).

12. **`G.GAME.won` is set when the ante-8 boss round ends, even when it is
    lost** (`state_events.lua` end_round sets it before the game-over
    check). A win is `won and state != GAME_OVER` (`is_run_won` in
    `rust/src/env.rs`; PRNT's reward counts such a loss as a win).

13. Actions right after an animated action can be ignored by the game
    (controller locked): `buy pack` right after `use` (High Priestess) or a
    reroll hung until the 60 s client timeout (2 of ~100 Celestial packs).
    `engines.Lockstep` asks again for up to 2 s when a request is refused for its
    state; the old runner slept 0.15–0.3 s after `use`/`reroll`/`sell` and retries
    `use` on "cannot be used at this time".

14. Separate *processes* each have their own port cycle in `pool.py`: two
    workers picked the same free port and drove one game (identical
    trajectories, INVALID_STATE errors). `pool.set_port_range(lo, hi)` per
    worker fixes it (evaluate.py uses 250 ports per worker).

15. **Unseeded runs repeated seeds (fixed by runtime patch 2).** Vanilla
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

16. **Idle game processes spin at ~95% CPU** (fast mode: FPS cap 500 in
    `love.run`, ~2-3 ms of `Game:update` per frame) and headless dt 4.99/60

    > 0.05 makes `game.lua` print "LONG DT" every frame into game.log and the
    > lovely log (both GBs per day). In `src/lua/utils/runtime.lua`
    > (env-gated, so old runs are unchanged):
    > `BALATROBOT_QUIET_DT=1` filters that print; `BALATROBOT_IDLE_SLEEP=s`
    > blocks in `socket.select` on the listening socket (wakes on connect)
    > while no client is connected, no response was sent in the last 50 ms
    > and no event is queued (the permanent cosmetic background-spin event,
    > game.lua:2377, is ignored). `NativeInstance(quiet_dt=True,     idle_sleep=0.03)` sets them. `BALATROBOT_IDLE_DEBUG=1` logs what keeps
    > the game busy. Backup of the pre-patch file: none needed (patch is a
    > self-contained block before the final "BalatroBot loaded" line).

17. BalatroBot 1.5.2 refuses a Negative joker with full slots (`buy`, `pack`)
    and Aura through `use` (its config has no `max_highlighted`). Fixed here.
    The Fool needs a last-used tarot/planet.

18. **An immediate `cash_out` could pay the round before.** `cash_out` leaves
    its button behind, so from a run's second round on `play` found the old one
    and answered before this round's total was set. `play.lua` now waits for a
    button that wasn't there before the hand. If it ever happens again it is a
    new difference (`engines.FIXED_HERE`), and the game counts as not won.

19. **Requests that BalatroBot 1.5.2 doesn't take** are declared in
    `engines.ADDED` and given to jackdaw by `engines.Session`. A test compares
    them with the Lua source, so change both together. Ankh through `buy` with
    `use: true` is refused with full joker slots: the game would take the money
    and lose the card.

## JSON facts (verified on real payloads)

- Empty Lua tables serialize as `[]` (e.g. `"modifier": []`, `"state": []`),
    non-empty as objects. Parse defensively (`state._obj`).
- Card: `{id, key:"D_A", set, label, value:{rank, suit, effect}, modifier:{seal, edition, enhancement, eternal, perishable, rental}, state:{debuff, hidden, highlight}, cost:{buy, sell}}`. Ranks `2-9,T,J,Q,K,A`; suits `H,D,C,S`.
    Enhancement strings: BONUS MULT WILD GLASS STEEL STONE GOLD LUCKY; editions
    FOIL HOLO POLYCHROME NEGATIVE; seals RED BLUE GOLD PURPLE. Debuffed playing
    cards' effect text is "Scores no chips and all abilities are disabled".
- Joker `value.effect` is the tooltip text **including current values**.
    Formats that matter: most scaling jokers "(Currently +3 Mult)" /
    "(Currently X1.25 Mult)" / "(Currently +40 Chips)"; **Popcorn, Ramen, Ice
    Cream put the live value first** ("+12 Mult -4 Mult per round played",
    "X1.57 Mult, loses X0.01 ..."); Ancient/Castle use singular suit names
    ("Club suit", "per discarded Heart card"); Idol "Each played King of Clubs";
    Loyalty "N remaining" or "Active!"; Yorick "[N]" remaining; Misprint's text
    is junk (" + "). Tooltip numbers are rounded (see float rebuild).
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

## Handoff protocol

The user asked that work be handed to fresh agents once a context window
holds > 250k tokens. The orchestrating session dispatches phases to fresh
agents with this file as the brief. Each agent: read this file first, work,
keep it current (status, gotchas, running processes, results), and finish
with a short report: what changed, measured numbers, next step.
