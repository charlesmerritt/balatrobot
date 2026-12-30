# The policy gets facts and no ratings, and every heuristic is gone

Until ppo4, a hand-written expert proposed and rated moves, a planner made or advised the plays, and the policy
learned on top. The expert set the ceiling: ppo3 agreed with it on most decisions and fell apart without its
ratings, and every feature had to be written, tuned and kept in step with the game. PRNT showed that a network
starting from random play, given enough games, needs none of it.

So the expert, the planner, the Python scoring engine, the ratings, the anchors to them and behaviour cloning are
removed. The policy chooses among the legal moves. What it is told are **facts**: what is on the table, and what
the game's own engine says each set of cards would score. The line between the two is whether a thing could be
wrong. "This hand scores 1,240" is a rule of the game worked out. "This joker is worth 0.4" is an opinion.

This supersedes ADR 0002 (deep builds are found by exploring, so nothing scores them at all now) and ADR 0003.

## Consequences

- ppo1 to ppo4 can't be continued, played or compared in the simulator. Their code is in git before this change.
- Early training is slow to look at: the policy starts by losing to the first blind.
- The score facts cost most of the simulator's time (5,000 decisions a second with them on 4 cores, 79,000
    without). `rules.template = "no_previews"` turns them off, to find out what they are worth.

## Considered options

- Keep the expert as an opponent or a baseline in the code: rejected, because it would have to be kept working.
    Its results stay in the records.
- Keep the Python scoring engine to check the simulator's: rejected. The real game is the better judge, and
    lockstep parity compares every score with it.
