# Seed observability is part of the problem's formulation, declared per run

Balatro is a POMDP, and whether the seed is part of the observation changes the problem: with the seed observable,
a run is deterministic given the moves, so replaying it, restoring `save` / `load` snapshots and learning the best
policy for one seed are legitimate; with the seed unobservable, the agent must play well on deals it cannot
foresee. Both are worth solving. Instead of banning API calls (the original rule forbade `load` and `save` and any
seed chosen by hand or by outcome), every run, model and evaluation declares its formulation, **seeded** or
**unseeded**, and the seed and anything derived from it (deck order, RNG state, save files, outcomes of other games
on the same seed) reach an unseeded policy never. A seed's first training game stays unseeded even when the seed was
queued by hand, because nothing about it has been learned yet. Any further training game on a seed that training
has already played is a **replay game**: hand-queued seeds played more than once, hard cases (capped at 20% of
training) and replays of recorded human runs. Replay games are seeded experience; an unseeded policy may train on
them, since it never observes the seed, but they are recorded as replays, never pooled with unseeded games, and
unseeded win rates come only from evaluations on fresh random seeds. Results are never reported across
formulations.

## Consequences

- Records, checkpoints and dashboard curves carry their formulation; seeded and unseeded results are never pooled.
- Every training game is marked unseeded or replay; replay games (a seed's second and later training games, and
    games started from a saved state) are kept out of unseeded evaluations and learning curves, and a model's
    records state how much replay it trained on.
- `set` / `add` change the game itself, so games that use them belong to neither formulation.
    An unseeded policy may still *train* on them as replay games (amended by ADR 0002: staged starts are made
    with `set` / `add`), but they never count in an evaluation.
- A seeded policy is not evidence about the unseeded problem, but its replays can still teach an unseeded policy
    through the trainer.
