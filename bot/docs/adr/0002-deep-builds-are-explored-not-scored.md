# Deep builds are reached by exploration levers, not by a hand-written synergy score

> Superseded by [ADR 0004](0004-the-policy-gets-facts-and-no-ratings.md).

The strongest Balatro lines take many coordinated moves across a run: thinning the deck to one suit with tarots,
copying upgraded cards, finding the xMult jokers and ordering them correctly. Their first steps look useless, so a
policy exploring at random almost never finds them. We first planned to shape exploration with a hand-written
**synergy score**: an interaction term from the build simulator, plus a hand / LLM-written map of what scoring
can't see. We dropped it for two reasons. First, the research showed that simulator synergy does not predict
winning beyond build strength, and at antes 5-8 the link is negative (`research/synergy-simulator`). Second, a
hand-written map caps the policy at what people already know, and the long-term aim is play better than that. The
problem is now one of exploration: the policy has to experience deep builds often enough to learn them. Two
levers serve that aim. **Staged starts** are training games that begin from hand-made states holding part or all
of a deep build; a person chooses where a game starts, never how it is played. A potential-based reward on the
build's projected strength against the blinds ahead pays the steps of a line that raise strength gradually.

## Considered options

- Hand-written synergy score (interaction term + synergy map): rejected for the reasons above.
- Strength potential alone: rejected, because it pays only the steps of a line that raise strength gradually, and
    the simulator can't see progress toward a synergy or what scaling jokers depend on.
- Novelty bonus (random network distillation over builds): dropped; exploration is promoted by other means (entropy
    and anchor schedules).
- Staged starts harvested automatically or sampled at random: not now; staged starts are made by hand.
