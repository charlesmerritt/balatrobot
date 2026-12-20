# Balatro RL bot

An agent that plays unseeded Balatro on a fixed deck and stake and tries to win as many runs as possible, using
only information a human player could see.

## Agents and their parts

**Expert**:
The hand-written baseline agent: the candidate generator, the heuristic value and the planner together. Its win
rate is the baseline every learned agent is measured against.
_Avoid_: teacher, bot (for this part alone)

**Candidate generator**:
The part that proposes the moves a decision may choose from. Whatever it never proposes cannot be chosen.
_Avoid_: action generator, move list

**Heuristic value**:
A hand-written score of a candidate move, comparable only among the candidates of one decision.
_Avoid_: expert value, reward

**Planner**:
The search over plays and discards within a round that uses the exact scoring engine. A heuristic for tactics:
it advises the policy's plays and discards, and does not make them.
_Avoid_: solver, play policy

**Heuristic**:
Any hand-written rule that advises a decision (as an input, a prior, a shaping bonus or a pruning rule) without
making it.
_Avoid_: rule (when it still decides), expert

**Policy**:
The learned decision-maker.
_Avoid_: network, model, agent (for the learned part alone)

**Anchor**:
A reference the policy is pulled toward during training, never when it plays. The snapshot anchor is a recent
past policy and applies to every decision; the planner anchor applies to tactics only and fades with ante and with
training.
_Avoid_: teacher, prior (when only training is meant)

## Levels of play

**Strategy**:
Decisions aimed at winning the run as a whole, made in the shop, in booster packs and at blind selection (what to
buy, how to use money, whether to skip a blind for its tag). Learned from experience rather than written as rules.
_Avoid_: macro

**Tactics**:
Decisions aimed at winning the current round: which cards to play or discard, and the order of the jokers. Made
by the policy, which follows the planner closely early in a run and less so as the run goes on.
_Avoid_: micro, hand play

**Intent**:
The learned, unnamed state the strategy level carries through a run and updates at each strategy decision;
every move is chosen conditioned on it.
_Avoid_: plan, goal, archetype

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
_Avoid_: action combo, candidate (for the full set)

**Candidate**:
A move the candidate generator proposed for a decision. Every legal move is a candidate, in strategy and tactics
alike; the expert scores only some of them.

**Scored candidate**:
A candidate the expert gave a heuristic value. Every other candidate is unscored, and the policy must judge it
from what it is rather than from what the expert thinks of it.
_Avoid_: expert candidate, proposed move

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
