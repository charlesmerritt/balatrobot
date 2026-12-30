"""Where the simulator, the real game and BalatroBot's API differ, and what that costs the bot.

- `contract`: this repository's API against the version the simulator implements
- `coverage`: moves the game allows and the API can't make, ranked
- `lockstep`: whole games in both engines at once, compared after every request

`scripts/parity.py` runs them and writes a ranked list of improvement points for balatrobot.
"""
