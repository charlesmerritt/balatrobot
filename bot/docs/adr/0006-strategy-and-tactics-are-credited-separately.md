# Strategy and tactics are credited separately

One run holds hundreds of decisions: a few dozen in shops, packs and at blind select (**strategy**), the rest
plays, discards and reorderings (**tactics**). With one chain of credit, a purchase in ante 2 is some hundred
small steps from the result, and at λ = 0.95 per step almost nothing is left of it (0.95^30 = 21% after thirty).

As in PRNT and AlphaDefect, the two kinds of decision get their own chains, critics and advantage scaling:

- a strategy decision's next step is the next strategy decision, and what the plays in between earned is its
    reward, so thirty plays cost it no credit;
- a tactics decision's chain ends with the round, and hands over to the strategy critic there.

One network serves both, because the shop has to know how hands are played. This is separate credit, not two
policies.

## Considered options

`credit.template` chooses between them, so each can be measured:

- `single_chain`: one chain and λ for everything. The baseline.
- `two_timescale`: PRNT's, the default.
- `two_timescale_blind`: strategy credit fades per blind instead of per choice. A shop with ten small decisions
    then costs an earlier purchase no more credit than a shop with one. Ours, untested.
