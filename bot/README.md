# Balatro RL bot

A bot that learns to win Balatro runs. It trains in jackdaw, a Rust port of the game, chooses every move
with one PyTorch network, and is judged in Balatro itself through BalatroBot.

The rules it plays by, the setup of Balatro and its pitfalls are in [HANDOFF.md](HANDOFF.md). The words used
here are defined in [CONTEXT.md](CONTEXT.md), and the reasons for the design are in [docs/adr](docs/adr).

## Setup

You need [uv](https://docs.astral.sh/uv/) and Rust 1.88 or newer. You need the game itself only for
`--engine balatro`, `lockstep` and `watch.py`.

```bash
cd bot
uv sync                      # builds jackdaw (about two minutes the first time)
uv run pytest                # Python tests
cargo test --release --manifest-path rust/Cargo.toml
```

## Train

```bash
uv run scripts/train.py configs/checkered.toml
uv run scripts/train.py --name checkered --resume     # after Ctrl-C, or on another day
uv run scripts/dashboard.py                           # http://127.0.0.1:8765
```

An experiment is one choice from each **family** of templates, and any change to it:

```toml
decisions = 100_000_000

[reward]
template = "milestone"   # PRNT's
win = 6.0                # but winning pays more

[credit]
template = "two_timescale_blind"

[[stage]]                # Red deck first, then every deck
until = 20_000_000
setup = { template = "red_white" }

[[stage]]
setup = { template = "all_decks_white" }
```

`scripts/train.py --templates` lists all of them with their values, `--check` prints a config filled in, and
`--set reward.template=win_only` changes one value from the command line.

| Family        | Decides                                         | Templates                                                                    |
| ------------- | ----------------------------------------------- | ---------------------------------------------------------------------------- |
| `setup`       | Decks and stakes                                | `checkered_white` (default), `red_white`, `all_decks_white`, ...             |
| `rules`       | Moves on offer, facts shown, limits             | `balatrobot` (default), `balatrobot_1_5_2`, `vanilla`, `prnt`, `no_previews` |
| `reward`      | What each event pays, and when progress fades   | `milestone_fade` (default), `milestone`, `win_only`, ...                     |
| `credit`      | How a result reaches earlier decisions          | `two_timescale` (default), `two_timescale_blind`, `single_chain`             |
| `model`       | The network's size                              | `entity_base` (default), `entity_tiny` to `entity_large`, `prnt`             |
| `value`       | How the critics express an estimate             | `hl_gauss` (default), `scalar`                                               |
| `optimizer`   | Learning rates                                  | `muon_adamw` (default), `adam`                                               |
| `exploration` | The entropy bonus, for strategy and for tactics | `plain` (default), `late`, `normalised`                                      |
| `update`      | Batch sizes, clipping, weight averaging         | `large_batch` (default), `small_batch`, `smoke`                              |

To add a template, add an enum member and its row in `src/balatro_rl/templates.py`. A test checks that it works.

## Compare ways to train

```bash
uv run scripts/study.py --list
uv run scripts/study.py rewards configs/checkered.toml --decisions 20_000_000
uv run scripts/study.py previews configs/checkered.toml --hours 2
```

A study trains one experiment in a few ways, from the same training seeds, and plays every result on the same
fresh seeds in jackdaw. It can be stopped and started again, and writes a table to `runs/studies/`. With `--hours`,
learning rates and stages follow the time spent, so run the arms on a machine that does nothing else.

| Study      | Question                                                              | Every arm gets the same |
| ---------- | --------------------------------------------------------------------- | ----------------------- |
| `rewards`  | Does paying for progress lead to more wins than paying only for wins? | decisions               |
| `previews` | Are the score previews worth the practice they cost?                  | hours                   |
| `credit`   | How should a result travel back to the strategy decisions behind it?  | decisions               |
| `moves`    | What are the moves added to BalatroBot worth?                         | decisions               |

To add a study, add an enum member and its row in `src/balatro_rl/studies.py`.

## Evaluate

```bash
uv run scripts/evaluate.py runs/rl/checkered/best.pt --games 2000                  # jackdaw
uv run scripts/evaluate.py runs/rl/checkered/best.pt --engine balatro --games 500     # Balatro
uv run scripts/evaluate.py A.pt --against B.pt --seeds dev --games 1000            # paired, same seeds
uv run scripts/watch.py --run checkered                                            # one visible game
```

Results in jackdaw are for tuning. A headline win rate comes from at least 500 fresh seeds in Balatro.

## Parity

```bash
uv run scripts/parity.py report                 # no game needed
uv run scripts/parity.py lockstep               # Balatro and jackdaw, compared step by step
uv run scripts/parity.py replay <file>          # reproduce a difference it found, without the game
```

`report` checks that this repository's BalatroBot takes the requests jackdaw takes, and ranks the moves that
the game allows and the API can't make. `lockstep` plays a scripted case for every request that was added to
BalatroBot here, then 50 whole games. It compares both engines after every request and saves a file for each new
difference. It also lists requests that BalatroBot never answered, which cost an instance a restart, and answers
that came before the game had settled. Run it before a long training run and after every change to the mod.

## Credits

The environment, the network, the reward and Muon are adapted from [PRNT](https://github.com/njiedev/PRNT) (MIT,
see [rust/LICENSE-PRNT](rust/LICENSE-PRNT)). Training runs in
[jackdaw](https://github.com/TylerFlar/jackdaw-balatro) (MIT).
