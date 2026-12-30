# The heuristic value reaches the policy only for scored candidates, and is dropped out in training

> Superseded by [ADR 0004](0004-the-policy-gets-facts-and-no-ratings.md).

Every legal move is now a candidate, but the expert gives a heuristic value to only a few of them (the **scored
candidates**). The research found that ppo3 leans hard on that value: with value, gap and rank zeroed, its agreement
with the expert's choice falls from 76% to 19% in the shop and from 96% to 9% at blind select
(`research/legal-move-candidates`). Fed as before, an unscored candidate would look like "rated 0", the same as
leave or skip, and the policy would never learn to judge a move the expert didn't score. So the value, gap and rank
columns are filled in only for scored candidates, with a **scored** flag; gap and rank are computed among scored
candidates only. In training, a decision's value columns are sometimes blanked at random so that every candidate
looks unscored (**heuristic dropout**). The policy has to learn to choose from what each move is, and the heuristic
can fade later without retraining from scratch. In practice, this is what "heuristics advise, never decide" means
for the heuristic value. The rate and schedule are set with the anchor and entropy schedules (issue #12).

## Considered options

- Keep the value columns as they are, with unscored candidates at 0: rejected, because unscored moves look like
    "rated 0" and the policy keeps deferring to the expert.
- Scored flag without dropout: rejected, because the policy can still learn "pick the expert's best" and never
    stand on its own on scored decisions.
- Drop the value columns entirely: rejected for ppo4, because it would discard ppo3's starting strength (ppo4
    warm-starts from ppo3 and is distilled from it) and all at once remove the signal ppo3 leans on.
- Give every candidate a value (P(clear) for every play, a value for every tarot target set): rejected; P(clear)
    for every play is too slow (~0.75 s at 8 samples), and no heuristic value exists for an arbitrary target set.
