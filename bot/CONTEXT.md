# Balatro RL bot

An agent that plays unseeded Balatro on a fixed deck and stake and tries to win as many runs as possible, using
only information a human player could see.

## Agents and their parts

**Policy**:
The learned decision-maker. It chooses every move of a run, from the legal ones.
_Avoid_: network, model, agent (for the learned part alone)

**Critic**:
A learned estimate of what a state will still bring. Strategy and tactics have one each. It teaches the policy
and never plays.
_Avoid_: value function, heuristic value

**Fact**:
Something the policy is told that follows from the game's rules alone, such as what a set of cards would score.
It can't be wrong.
_Avoid_: feature (when the distinction matters), hint

**Heuristic**:
Any hand-written opinion about a decision (as an input, a prior, a reward for good-looking moves or a pruning
rule). There are none left: see ADR 0004.
_Avoid_: rule

**Engine**:
What a run is played in. There are two, **jackdaw** and **Balatro**, behind one API (BalatroBot's). Every
result names its engine.
_Avoid_: backend (in documents), environment

**jackdaw**:
The Rust port of the game that training runs in, and that follows every game played in Balatro. Tests run on it
too: nothing else ever plays the part of the game.
_Avoid_: simulator, twin, shadow, stand-in, fake or mock game

**Balatro**:
The game itself, played through BalatroBot. The only source of a headline win rate.
_Avoid_: real game, live game, production

**Parity**:
That jackdaw and Balatro answer every request the same way. A difference is **known** (jackdaw's
catalogue explains it) or **new** (a bug somewhere).
_Avoid_: sync, accuracy

## Levels of play

**Strategy**:
Decisions aimed at winning the run as a whole, made in the shop, in booster packs and at blind selection (what to
buy, how to use money, whether to skip a blind for its tag). Credited by its own chain (ADR 0006).
_Avoid_: macro

**Tactics**:
Decisions aimed at winning the current round: which cards to play or discard, and the order of the jokers.
_Avoid_: micro, hand play

**Build**:
What a run owns that shapes how it scores: its jokers, hand levels, deck composition, vouchers and held
consumables. Strategy decisions change the build; tactics use it.
_Avoid_: deck (for the whole build), loadout

**Synergy**:
Pieces of a build whose combined effect exceeds the sum of their separate effects, such as a joker that rewards
flushes together with levels of Flush. A property of the build, never of a single play.
_Avoid_: combo, archetype, commitment

**Run setup**:
The deck and stake a run is played on. Part of what every decision sees, so one agent can play any setup.
_Avoid_: config, mode

## Moves

**Legal move**:
One single-step action the game allows in the current state (buy one item, sell one card, reroll, use one
consumable, open or skip, leave). A sequence of moves is a series of legal moves, not one move.
_Avoid_: action combo, candidate

**Free move**:
A legal move that costs nothing and changes only an order: swapping jokers or hand cards, sorting the hand.
_Avoid_: reordering action, no-op

**Forced step**:
A step with one legal move, such as cashing out. The environment takes it, and the policy is not asked.
_Avoid_: automatic action

## Experiments

**Family**:
A part of an experiment that can be swapped, such as the reward or the critic: a spec, its templates and a
default.
_Avoid_: component, module

**Template**:
A named, fixed set of values for one family. A config picks one and may change single values.
_Avoid_: preset, profile

**Stage**:
A stretch of one training run with its own setup, reward, learning rates or exploration.
_Avoid_: phase, curriculum (for one stretch)

**Outcome and progress**:
The two parts of a reward: what winning and losing pay, and what everything else pays. Only progress can fade.
_Avoid_: sparse and dense reward, shaping

## Formulations

**Formulation**:
Which information the agent's observation includes, chiefly whether the seed is observable. Every run, model and
evaluation belongs to exactly one, and results are never reported across them.
_Avoid_: mode, setting

**Unseeded formulation**:
The seed is not observable: the policy plays deals it cannot foresee and never sees the seed or anything derived
from it. The main problem.
_Avoid_: fair mode, random mode

**Seeded formulation**:
The seed is observable, so a run is deterministic given the moves and can be replayed, restored and solved for
that seed.
_Avoid_: cheating mode, fixed-seed mode

**Replay game**:
A training game on a seed that training has already played, or one started from a saved state. Seeded experience,
even when the policy training on it is unseeded. A seed's first training game is not a replay game.
_Avoid_: repeat, seeded game (for one game)

## Data

**Evaluation**:
Games whose results count in a reported win rate, always within one formulation. An unseeded evaluation uses
fresh random seeds only.
_Avoid_: test, benchmark (for a single seed)

**Start state**:
Where a training game begins: a fresh deal, a hard case or a staged start. Any start but a fresh deal makes the
game a replay game.
_Avoid_: checkpoint (that is a saved policy), save (for the concept)

**Staged start**:
A start state made by hand, holding part or all of a deep build, so the policy experiences builds it would rarely
reach by chance. A person chooses where the game starts, never how it is played.
_Avoid_: scenario, puzzle, curriculum (for one state)

**Hard case**:
An unfavourable state from a lost run, kept so training can replay it and learn the right moves when the run is
going badly. In the unseeded formulation the trainer replays it but the policy never observes its seed, and it
never counts in an evaluation.
_Avoid_: hard seed (the case is the situation, not only the seed), pivot point

**Human trajectory**:
A run played by a person, recorded move by move with the raw game state around each move. Only the fair part of
that state reaches the policy.
_Avoid_: demo, human data (when one run is meant)
