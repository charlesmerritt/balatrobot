# Training runs in jackdaw, and wins count only in Balatro

A Balatro instance makes a few decisions a second and eight of them fill a machine. PRNT trained on hundreds of
millions of decisions. Training therefore moves to jackdaw, a Rust port of Balatro's rules that also answers
BalatroBot's requests, through a Rust environment adapted from PRNT's (`rust/`, MIT, with its licence).

jackdaw can be wrong, and a policy will find out where. Three things keep it honest:

1. **Only moves BalatroBot can make.** The policy trains on the moves the API accepts
    (`rules.legality = "balatrobot"`), so nothing it learns is lost at the door. PRNT trains on all of the game's.
    Rather than train on less, this repository's BalatroBot was taught the moves it lacked, and jackdaw's API
    with it (`engines.py`).
2. **Parity is tested.** `scripts/parity.py` compares the API's contract on every pull request, counts moves the
    API can't make, plays a scripted case for every added request, and plays whole games in both engines at
    once, comparing the state after every request.
3. **A win is a win in Balatro.** `evaluate.py --engine balatro` plays there with jackdaw following along. Every
    record names its engine, the two are never pooled, and a headline number is from Balatro.

## Consequences

- There are two engines and no third. Tests play on jackdaw, with faults put into it where a test needs a
    connection to break or an answer to be wrong. Nothing is written to play the part of the game.
- When jackdaw and Balatro disagree in a way nobody has explained, the game stops and counts as **not
    won**, and is reported. Leaving such games out could flatter the policy.
- jackdaw and its Python package are pinned to one version, and move together.
- A change to a BalatroBot endpoint's parameters or states fails a test until jackdaw follows.

## Considered options

- Train on in Balatro: rejected as thousands of times too slow.
- Reward or evaluate as PRNT does: rejected. The game sets its "won" flag when the ante 8 boss round ends, even
    when it is lost, and PRNT's code reads that flag. Here a loss to the last boss is a loss, with a test.
