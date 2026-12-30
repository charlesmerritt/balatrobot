# Training runs in a simulator, and wins count only in the real game

A real game instance makes a few decisions a second and eight of them fill a machine. PRNT trained on hundreds of
millions of decisions. Training therefore moves to jackdaw, a Rust port of Balatro's rules that also answers
BalatroBot's requests, through a Rust environment adapted from PRNT's (`rust/`, MIT, with its licence).

A simulator can be wrong, and a policy will find out where. Three things keep it honest:

1. **Only moves BalatroBot can make.** The policy trains on the moves the real game's API accepts
    (`rules.legality = "balatrobot"`), so nothing it learns is lost at the door. PRNT trains on all of vanilla's.
2. **Parity is tested.** `scripts/parity.py` compares the API's contract on every pull request, counts moves the
    API can't make, and plays whole games in both engines at once, comparing the state after every request.
3. **A real win is a win in the real game.** `evaluate.py --engine real` plays there with a simulated twin. Every
    record names its engine, the two are never pooled, and a headline number is a real one.

## Consequences

- When the twin and the real game disagree in a way nobody has explained, the game stops and counts as **not
    won**, and is reported. Leaving such games out could flatter the policy.
- The simulator and its Python package are pinned to one version, and move together.
- A change to a BalatroBot endpoint's parameters or states fails a test until the simulator follows.

## Considered options

- Train on in the real game: rejected as thousands of times too slow.
- Reward or evaluate as PRNT does: rejected. The game sets its "won" flag when the ante 8 boss round ends, even
    when it is lost, and PRNT's code reads that flag. Here a loss to the last boss is a loss, with a test.
