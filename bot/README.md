# Balatro RL bot

A bot that learns to win Balatro runs. It trains in a Rust simulator, chooses every move with one PyTorch
network, and is judged in the real game through BalatroBot.

The rules it plays by, the setup of the real game and its pitfalls are in [HANDOFF.md](HANDOFF.md). The words used
here are defined in [CONTEXT.md](CONTEXT.md), and the reasons for the design are in [docs/adr](docs/adr).

## Setup

You need [uv](https://docs.astral.sh/uv/) and Rust 1.88 or newer. Everything but the real game works without
Balatro.

```bash
cd bot
uv sync                      # builds the simulator (about two minutes the first time)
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

| Family        | Decides                                         | Templates                                                        |
| ------------- | ----------------------------------------------- | ---------------------------------------------------------------- |
| `setup`       | Decks and stakes                                | `checkered_white` (default), `red_white`, `all_decks_white`, ... |
| `rules`       | Moves on offer, facts shown, limits             | `real_game` (default), `vanilla`, `prnt`, `no_previews`          |
| `reward`      | What each event pays, and when progress fades   | `milestone_fade` (default), `milestone`, `win_only`, ...         |
| `credit`      | How a result reaches earlier decisions          | `two_timescale` (default), `two_timescale_blind`, `single_chain` |
| `model`       | The network's size                              | `entity_base` (default), `entity_tiny` to `entity_large`, `prnt` |
| `value`       | How the critics express an estimate             | `hl_gauss` (default), `scalar`                                   |
| `optimizer`   | Learning rates                                  | `muon_adamw` (default), `adam`                                   |
| `exploration` | The entropy bonus, for strategy and for tactics | `plain` (default), `late`, `normalised`                          |
| `update`      | Batch sizes, clipping, weight averaging         | `large_batch` (default), `small_batch`, `smoke`                  |

To add a template, add an enum member and its row in `src/balatro_rl/templates.py`. A test checks that it works.

## Evaluate

```bash
uv run scripts/evaluate.py runs/rl/checkered/best.pt --games 2000                  # simulator
uv run scripts/evaluate.py runs/rl/checkered/best.pt --engine real --games 500     # the real game
uv run scripts/evaluate.py A.pt --against B.pt --seeds dev --games 1000            # paired, same seeds
uv run scripts/watch.py --run checkered                                            # one visible game
```

Simulator results are for tuning. A headline win rate comes from at least 500 fresh seeds in the real game.

## Parity

```bash
uv run scripts/parity.py report                 # no game needed
uv run scripts/parity.py lockstep --games 50    # the real game and the simulator, compared step by step
```

`report` checks that this repository's BalatroBot takes the requests the simulator takes, and ranks the moves that
the game allows and the API can't make. `lockstep` compares both engines after every request, and saves a file
that reproduces each new difference.

## Credits

The environment, the network, the reward and Muon are adapted from [PRNT](https://github.com/njiedev/PRNT) (MIT,
see [rust/LICENSE-PRNT](rust/LICENSE-PRNT)). The simulator is
[jackdaw](https://github.com/TylerFlar/jackdaw-balatro) (MIT).
