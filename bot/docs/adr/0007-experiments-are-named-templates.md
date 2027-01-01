# An experiment is a choice of named templates

Trying a reward, a critic or an optimizer used to mean new flags in `train.py` and conditions through the code.
Now every part worth varying is a **family**: a frozen spec, an enum of named templates and a table that gives each
name its values (`src/balatro_rl/templates.py`). A config picks a name per family and changes what it wants. There
are nine: setup, rules, reward, credit, model, value, optimizer, exploration and update. Stages may change the
setup, the reward, the learning rates and the exploration during a run, never the network.

- Every value is checked when the config is read. An unknown name, a wrong type or an impossible value is an error
    that says which key; nothing is ignored or silently defaulted.
- A run directory and a checkpoint hold the whole experiment, so a checkpoint file alone can be played.
- A template's values never change once a run has used them: add a member instead, so a name keeps its meaning.

The reward is a sum of named events with weights, computed in Rust, so a new mix needs no new code. It is kept in
two parts, **outcome** (winning, losing) and **progress** (everything else). The progress part can fade to nothing,
because a policy that is paid for beating blinds learns to beat blinds, and 3.6 of the 7.6 points PRNT pays can be
earned without ever winning.

## Considered options

- Python classes registered by name (Hydra-style): rejected. A config could then name any code, and a typo would
    be found only when the run gets there.
- One flat list of hyperparameters: rejected, because it can't say that a set of values belongs together.
