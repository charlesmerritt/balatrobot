"""Named, swappable parts of an experiment.

Every part of an experiment that is worth varying (the setup, the reward, how credit is assigned, the
network, ...) is a frozen spec, and its known-good versions are the members of an enum. A config names a
member and overrides what it wants:

    [reward]
    template = "milestone"
    win = 6.0

To add a version, add an enum member and its row in the family's table: a test checks that every member
has one. To add a new kind of part, add a spec, an enum and a `Family`, and a field in `config.Experiment`.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, ClassVar, get_args, get_origin, get_type_hints


class ConfigError(ValueError):
    """An experiment config that cannot be used, and why."""


# ---- Where a run is played ---------------------------------------------------------------------------


class Engine(StrEnum):
    """Where a game was played. Only Balatro gives a headline win rate."""

    JACKDAW = "jackdaw"
    BALATRO = "balatro"


# ---- What a run is played on -------------------------------------------------------------------------


class Deck(StrEnum):
    """Decks by BalatroBot's names; `key` is the game's own."""

    RED = "RED"
    BLUE = "BLUE"
    YELLOW = "YELLOW"
    GREEN = "GREEN"
    BLACK = "BLACK"
    MAGIC = "MAGIC"
    NEBULA = "NEBULA"
    GHOST = "GHOST"
    ABANDONED = "ABANDONED"
    CHECKERED = "CHECKERED"
    ZODIAC = "ZODIAC"
    PAINTED = "PAINTED"
    ANAGLYPH = "ANAGLYPH"
    PLASMA = "PLASMA"
    ERRATIC = "ERRATIC"

    @property
    def key(self) -> str:
        return f"b_{self.value.lower()}"


class Stake(StrEnum):
    WHITE = "WHITE"
    RED = "RED"
    GREEN = "GREEN"
    BLACK = "BLACK"
    BLUE = "BLUE"
    PURPLE = "PURPLE"
    ORANGE = "ORANGE"
    GOLD = "GOLD"

    @property
    def level(self) -> int:
        return list(Stake).index(self) + 1


@dataclass(frozen=True)
class SetupSpec:
    """The run setups an environment draws from, evenly. Repeat an entry to draw it more often."""

    decks: tuple[Deck, ...]
    stakes: tuple[Stake, ...]

    def validate(self) -> None:
        if not self.decks or not self.stakes:
            raise ConfigError("setup needs at least one deck and one stake")


class SetupTemplate(StrEnum):
    CHECKERED_WHITE = "checkered_white"
    RED_WHITE = "red_white"
    ALL_DECKS_WHITE = "all_decks_white"
    ALL_DECKS_GOLD = "all_decks_gold"
    ALL_DECKS_ALL_STAKES = "all_decks_all_stakes"


# ---- What the policy may do and see ------------------------------------------------------------------


class Legality(StrEnum):
    # every move the game allows; the same as BALATROBOT but for the choices after a round
    VANILLA = "vanilla"
    # the moves this repository's BalatroBot can make in Balatro
    BALATROBOT = "balatrobot"
    # the moves BalatroBot 1.5.2 can make
    BALATROBOT_1_5_2 = "balatrobot_1_5_2"


@dataclass(frozen=True)
class RulesSpec:
    """The moves on offer, and the exact facts computed for the policy. Never a rating of a move."""

    # `balatrobot` offers only the moves the API can make in Balatro, so nothing learned is lost there
    legality: Legality
    # take a step with one legal move without asking the policy (cashing out, the boss blind)
    skip_forced: bool
    # what every playable set of cards would score, from the engine
    previews: bool
    # reorderings between two real moves
    max_free_moves: int
    # a run longer than this counts as lost
    max_steps: int

    def validate(self) -> None:
        if self.max_steps < 1:
            raise ConfigError("rules.max_steps must be at least 1")
        if not 0 <= self.max_free_moves <= 255:
            raise ConfigError("rules.max_free_moves must be 0 to 255")


class RulesTemplate(StrEnum):
    BALATROBOT = "balatrobot"
    BALATROBOT_1_5_2 = "balatrobot_1_5_2"
    VANILLA = "vanilla"
    PRNT = "prnt"
    NO_PREVIEWS = "no_previews"


# ---- What is rewarded --------------------------------------------------------------------------------


@dataclass(frozen=True)
class RewardSpec:
    """What each event pays (`rust/src/reward.rs`), and when the progress part fades out."""

    win: float = 0.0
    loss: float = 0.0
    blind: float = 0.0
    boss_bonus: float = 0.0
    loss_progress: float = 0.0
    free_move: float = 0.0
    # the most free moves of a run that count, about as many as a long one makes
    free_moves_charged: int = 300
    # c * blinds passed / 24, taken back when the run ends: never changes which strategy is best, as long
    # as it neither fades nor is discounted
    potential: float = 0.0
    # shares of training between which everything but winning and losing fades to nothing;
    # fade_end = 0 keeps it for good
    fade_start: float = 0.0
    fade_end: float = 0.0

    _TRAINING_ONLY: ClassVar[tuple[str, ...]] = ("fade_start", "fade_end")

    def validate(self) -> None:
        if self.win <= self.loss:
            raise ConfigError("reward.win must be more than reward.loss")
        amounts = [v for v in dataclasses.asdict(self).values() if isinstance(v, float)]
        if max(map(abs, amounts)) > 1e6:
            raise ConfigError("reward: no part can be more than a million")
        if not 0 <= self.free_moves_charged <= 10_000:
            raise ConfigError("reward.free_moves_charged must be 0 to 10,000")
        if self.fade_end and not 0 <= self.fade_start < self.fade_end <= 1:
            raise ConfigError("reward needs 0 <= fade_start < fade_end <= 1")
        if self.fade_start and not self.fade_end:
            raise ConfigError("reward.fade_start needs a fade_end")
        if self.potential and self.fade_end:
            raise ConfigError(
                "reward.potential is taken back at the end, which works only if it doesn't fade"
            )

    def engine(self) -> dict[str, float | int]:
        """The part the environment computes."""
        d = dataclasses.asdict(self)
        return {k: v for k, v in d.items() if k not in self._TRAINING_ONLY}

    def progress_scale(self, share: float) -> float:
        """How much of the progress part is paid after `share` (0 to 1) of training."""
        if not self.fade_end or share <= self.fade_start:
            return 1.0
        return max(0.0, (self.fade_end - share) / (self.fade_end - self.fade_start))


def return_bounds(rewards: list[RewardSpec]) -> tuple[float, float]:
    """The range of every return where the reward changes from one of these to another, also within a
    run: each part at its worst, and each at its best."""

    def ends(part: Callable[[RewardSpec], float]) -> tuple[float, float]:
        # a part that isn't paid adds nothing
        values = [0.0, *map(part, rewards)]
        return min(values), max(values)

    # the n-th free move costs something only under a reward that charges that many
    free, counted = [], 0
    for n in sorted({r.free_moves_charged for r in rewards}):
        pays = ends(lambda r, n=n: r.free_move if r.free_moves_charged >= n else 0.0)
        free.append((n - counted, pays))
        counted = n

    # Hieroglyph and Petroglyph each repeat an ante: 10 antes at most
    # each of the three blinds of an ante adds its part to one end of the range
    parts = [
        (20, ends(lambda r: r.blind)),
        (10, ends(lambda r: r.blind + r.boss_bonus)),
        *free,
    ]
    swing = max(abs(r.potential) for r in rewards)
    last = [v for r in rewards for v in (r.win, r.loss, r.loss + r.loss_progress)]
    lo = min(0.0, *last) + sum(n * worst for n, (worst, _) in parts) - swing
    hi = max(0.0, *last) + sum(n * best for n, (_, best) in parts) + swing
    pad = 0.05 * (hi - lo)
    return lo - pad, hi + pad


class RewardTemplate(StrEnum):
    WIN_ONLY = "win_only"
    WIN_LOSS = "win_loss"
    MILESTONE = "milestone"
    MILESTONE_FADE = "milestone_fade"
    BLIND_POTENTIAL = "blind_potential"


# ---- Who gets the credit -----------------------------------------------------------------------------


class CreditMode(StrEnum):
    SINGLE = "single"
    TWO_TIMESCALE = "two_timescale"
    TWO_TIMESCALE_BLIND = "two_timescale_blind"


@dataclass(frozen=True)
class CreditSpec:
    """How a result travels back to earlier decisions (`rust/src/credit.rs`)."""

    mode: CreditMode
    gamma: float = 1.0
    lam_tactics: float = 0.95
    lam_strategy: float = 0.95
    lam_blind: float = 1.0

    def validate(self) -> None:
        for f in ("gamma", "lam_tactics", "lam_strategy", "lam_blind"):
            if not 0 <= getattr(self, f) <= 1:
                raise ConfigError(f"credit.{f} must be 0 to 1")
        if self.gamma < 1 and self.mode is not CreditMode.SINGLE:
            # A strategy decision collects a whole round's rewards. Discounted per decision, its target
            # would depend on where a batch happens to end.
            raise ConfigError(
                "credit.gamma below 1 needs the single_chain template; the others fade credit with "
                "lam_tactics, lam_strategy and lam_blind"
            )


class CreditTemplate(StrEnum):
    SINGLE_CHAIN = "single_chain"
    TWO_TIMESCALE = "two_timescale"
    TWO_TIMESCALE_BLIND = "two_timescale_blind"


# ---- The network -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    """A transformer over one token per card, joker and shop item (`model.py`)."""

    width: int
    layers: int
    heads: int
    ff_width: int
    subset_width: int = 64
    # starting logit of reordering moves; 0 prefers nothing
    free_move_bias: float = 0.0
    bf16: bool = True

    def validate(self) -> None:
        sizes = (self.width, self.layers, self.heads, self.ff_width, self.subset_width)
        if min(sizes) < 1:
            raise ConfigError("model sizes must be at least 1")
        if self.width % self.heads:
            raise ConfigError("model.width must be a multiple of model.heads")


class ModelTemplate(StrEnum):
    ENTITY_TINY = "entity_tiny"
    ENTITY_SMALL = "entity_small"
    ENTITY_BASE = "entity_base"
    ENTITY_LARGE = "entity_large"
    PRNT = "prnt"


class ValueKind(StrEnum):
    SCALAR = "scalar"
    HL_GAUSS = "hl_gauss"


@dataclass(frozen=True)
class ValueSpec:
    """How the critics (one for strategy, one for tactics) express an estimate (`value.py`)."""

    kind: ValueKind
    bins: int = 64
    # width of a target's bump, in bins
    sigma: float = 0.75

    def validate(self) -> None:
        # an estimate lies between the middles of the outer bins: with few, far from the ends of the range
        # a narrow bump is the same for every return inside a bin, and a wide one for all
        if self.bins < 16 or not 0.25 <= self.sigma <= 8:
            raise ConfigError("value needs at least 16 bins and a sigma from 0.25 to 8")


class ValueTemplate(StrEnum):
    SCALAR = "scalar"
    HL_GAUSS = "hl_gauss"


# ---- Learning ----------------------------------------------------------------------------------------


class OptimizerKind(StrEnum):
    ADAM = "adam"
    MUON_ADAMW = "muon_adamw"


@dataclass(frozen=True)
class OptimizerSpec:
    kind: OptimizerKind
    # Adam or AdamW; with Muon, only for what isn't a hidden matrix
    lr: float
    # Muon, for the transformer's matrices
    lr_muon: float = 1e-3
    # the rates fall in a straight line to this share of themselves
    final_lr_share: float = 1.0
    max_grad_norm: float = 1.0

    def validate(self) -> None:
        if self.lr <= 0 or self.lr_muon <= 0 or self.max_grad_norm <= 0:
            raise ConfigError("optimizer rates and max_grad_norm must be above 0")
        if not 0 < self.final_lr_share <= 1:
            raise ConfigError("optimizer.final_lr_share must be above 0, up to 1")


class OptimizerTemplate(StrEnum):
    ADAM = "adam"
    MUON_ADAMW = "muon_adamw"


@dataclass(frozen=True)
class ExplorationSpec:
    """The entropy bonus, separately for strategy and tactics."""

    strategy: float
    tactics: float
    # divide the entropy by its largest value, log(legal moves), so one weight suits a two-way
    # choice and a hand with hundreds of plays
    normalised: bool = False
    # the weights fall in a straight line to this share of themselves
    final_share: float = 1.0

    def validate(self) -> None:
        if min(self.strategy, self.tactics) < 0 or not 0 <= self.final_share <= 1:
            raise ConfigError(
                "exploration weights must be 0 or more, final_share 0 to 1"
            )


class ExplorationTemplate(StrEnum):
    PLAIN = "plain"
    LATE = "late"
    NORMALISED = "normalised"


@dataclass(frozen=True)
class UpdateSpec:
    """One PPO update: how much is played, and how it is learned from."""

    envs: int
    steps: int
    epochs: int
    minibatch: int
    # rows per backward pass (memory only; the update is the same)
    microbatch: int = 512
    clip: float = 0.2
    # an update stops before a step whose KL is above 1.5 times this (0 = never)
    target_kl: float = 0.03
    value_weight: float = 1.0
    # moving average of the weights, for playing (0 = off)
    ema_decay: float = 0.995

    @property
    def decisions(self) -> int:
        return self.envs * self.steps

    def validate(self) -> None:
        if min(self.envs, self.steps, self.epochs, self.minibatch, self.microbatch) < 1:
            raise ConfigError("update sizes must be at least 1")
        if self.minibatch > self.decisions:
            raise ConfigError("update.minibatch is larger than one update's decisions")
        if not 0 <= self.ema_decay < 1:
            raise ConfigError("update.ema_decay must be 0 or more, below 1")
        if self.clip <= 0 or self.target_kl < 0 or self.value_weight < 0:
            raise ConfigError(
                "update.clip must be above 0, target_kl and value_weight 0 or more"
            )


class UpdateTemplate(StrEnum):
    LARGE_BATCH = "large_batch"
    SMALL_BATCH = "small_batch"
    SMOKE = "smoke"


# ---- Families ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Family[E: StrEnum, S]:
    """An enum of templates, and the spec each member stands for."""

    enum: type[E]
    spec: type[S]
    table: Mapping[E, S]
    default: E

    def __getitem__(self, member: E | str) -> S:
        try:
            return self.table[self.enum(member)]
        except ValueError:
            known = ", ".join(self.enum)
            raise ConfigError(f"no template {member!r}; there are {known}") from None

    def resolve(self, section: str, values: Mapping[str, Any] | None = None) -> S:
        """The spec of `values["template"]` (or the default) with the other values put over it."""
        values = dict(values or {})
        try:
            base = self[values.pop("template", self.default)]
        except ConfigError as e:
            raise ConfigError(f"[{section}] {e}") from None
        return override(section, base, values)


def override[S](section: str, base: S, values: Mapping[str, Any]) -> S:
    """`base` with `values` put over it, checked: unknown names and wrong types are errors."""
    hints = get_type_hints(type(base))
    names = {f.name for f in dataclasses.fields(base)}  # ty: ignore[invalid-argument-type]
    unknown = sorted(set(values) - names)
    if unknown:
        raise ConfigError(
            f"[{section}] has no {', '.join(unknown)}; it has {', '.join(sorted(names))}"
        )
    typed = {k: _coerce(f"{section}.{k}", v, hints[k]) for k, v in values.items()}
    spec = dataclasses.replace(base, **typed)  # ty: ignore[invalid-argument-type]
    spec.validate()  # ty: ignore[unresolved-attribute]
    return spec


def _coerce(name: str, value: Any, want: Any) -> Any:
    if get_origin(want) is tuple:
        if isinstance(value, str) or not isinstance(value, (list, tuple)):
            raise ConfigError(f"{name} must be a list")
        return tuple(_coerce(name, v, get_args(want)[0]) for v in value)
    if isinstance(want, type) and issubclass(want, StrEnum):
        try:
            return want(value)
        except ValueError:
            raise ConfigError(
                f"{name}: {value!r} is not one of {', '.join(want)}"
            ) from None
    if want is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if type(value) is not want:
        raise ConfigError(f"{name} must be {want.__name__}, got {value!r}")
    if want is float and value != value or value in (float("inf"), float("-inf")):
        raise ConfigError(f"{name} must be a finite number")
    return value


def to_plain(spec: Any) -> dict[str, Any]:
    """A spec as plain JSON values."""
    return json.loads(json.dumps(dataclasses.asdict(spec)))


_ALL_DECKS = tuple(Deck)

SETUPS = Family(
    SetupTemplate,
    SetupSpec,
    {
        SetupTemplate.CHECKERED_WHITE: SetupSpec((Deck.CHECKERED,), (Stake.WHITE,)),
        SetupTemplate.RED_WHITE: SetupSpec((Deck.RED,), (Stake.WHITE,)),
        SetupTemplate.ALL_DECKS_WHITE: SetupSpec(_ALL_DECKS, (Stake.WHITE,)),
        SetupTemplate.ALL_DECKS_GOLD: SetupSpec(_ALL_DECKS, (Stake.GOLD,)),
        SetupTemplate.ALL_DECKS_ALL_STAKES: SetupSpec(_ALL_DECKS, tuple(Stake)),
    },
    SetupTemplate.CHECKERED_WHITE,
)

_BALATROBOT = RulesSpec(
    legality=Legality.BALATROBOT,
    skip_forced=True,
    previews=True,
    max_free_moves=6,
    max_steps=2500,
)

RULES = Family(
    RulesTemplate,
    RulesSpec,
    {
        RulesTemplate.BALATROBOT: _BALATROBOT,
        # for a BalatroBot other than this repository's
        RulesTemplate.BALATROBOT_1_5_2: dataclasses.replace(
            _BALATROBOT, legality=Legality.BALATROBOT_1_5_2
        ),
        RulesTemplate.VANILLA: dataclasses.replace(
            _BALATROBOT, legality=Legality.VANILLA
        ),
        RulesTemplate.PRNT: dataclasses.replace(
            _BALATROBOT, legality=Legality.VANILLA, skip_forced=False
        ),
        # ablation: the policy works scores out for itself
        RulesTemplate.NO_PREVIEWS: dataclasses.replace(_BALATROBOT, previews=False),
    },
    RulesTemplate.BALATROBOT,
)

_MILESTONE = RewardSpec(
    win=4.0, blind=0.10, boss_bonus=0.15, loss_progress=0.02, free_move=-0.001
)

REWARDS = Family(
    RewardTemplate,
    RewardSpec,
    {
        RewardTemplate.WIN_ONLY: RewardSpec(win=1.0),
        RewardTemplate.WIN_LOSS: RewardSpec(win=1.0, loss=-1.0),
        # PRNT's: 3.6 of 7.6 points can be earned without winning
        RewardTemplate.MILESTONE: _MILESTONE,
        # the same, gone by half-way. Only for a policy that wins by then: one that doesn't is paid
        # nothing any more, and forgets how to beat blinds
        RewardTemplate.MILESTONE_FADE: dataclasses.replace(_MILESTONE, fade_end=0.5),
        RewardTemplate.BLIND_POTENTIAL: RewardSpec(win=1.0, potential=0.5),
    },
    RewardTemplate.MILESTONE,
)

CREDITS = Family(
    CreditTemplate,
    CreditSpec,
    {
        CreditTemplate.SINGLE_CHAIN: CreditSpec(CreditMode.SINGLE),
        # PRNT's and AlphaDefect's
        CreditTemplate.TWO_TIMESCALE: CreditSpec(CreditMode.TWO_TIMESCALE),
        # strategy credit fades per blind and not per choice: 0.95^23 = 31% reaches the first shop
        CreditTemplate.TWO_TIMESCALE_BLIND: CreditSpec(
            CreditMode.TWO_TIMESCALE_BLIND, lam_strategy=1.0, lam_blind=0.95
        ),
    },
    CreditTemplate.TWO_TIMESCALE,
)

MODELS = Family(
    ModelTemplate,
    ModelSpec,
    {
        ModelTemplate.ENTITY_TINY: ModelSpec(32, 1, 2, 64, subset_width=16),
        ModelTemplate.ENTITY_SMALL: ModelSpec(128, 2, 4, 512),
        ModelTemplate.ENTITY_BASE: ModelSpec(256, 4, 8, 1024),
        ModelTemplate.ENTITY_LARGE: ModelSpec(384, 6, 8, 1536, subset_width=96),
        ModelTemplate.PRNT: ModelSpec(256, 4, 8, 1024, free_move_bias=-2.0),
    },
    ModelTemplate.ENTITY_BASE,
)

VALUES = Family(
    ValueTemplate,
    ValueSpec,
    {
        ValueTemplate.SCALAR: ValueSpec(ValueKind.SCALAR),
        ValueTemplate.HL_GAUSS: ValueSpec(ValueKind.HL_GAUSS),
    },
    ValueTemplate.HL_GAUSS,
)

OPTIMIZERS = Family(
    OptimizerTemplate,
    OptimizerSpec,
    {
        OptimizerTemplate.ADAM: OptimizerSpec(OptimizerKind.ADAM, lr=3e-4),
        OptimizerTemplate.MUON_ADAMW: OptimizerSpec(
            OptimizerKind.MUON_ADAMW, lr=5e-4, lr_muon=1e-3
        ),
    },
    OptimizerTemplate.MUON_ADAMW,
)

EXPLORATIONS = Family(
    ExplorationTemplate,
    ExplorationSpec,
    {
        ExplorationTemplate.PLAIN: ExplorationSpec(strategy=0.005, tactics=0.003),
        # PRNT's later stages
        ExplorationTemplate.LATE: ExplorationSpec(strategy=0.0015, tactics=0.0015),
        ExplorationTemplate.NORMALISED: ExplorationSpec(
            strategy=0.01, tactics=0.01, normalised=True, final_share=0.2
        ),
    },
    ExplorationTemplate.PLAIN,
)

UPDATES = Family(
    UpdateTemplate,
    UpdateSpec,
    {
        UpdateTemplate.LARGE_BATCH: UpdateSpec(
            envs=512, steps=128, epochs=1, minibatch=4096
        ),
        UpdateTemplate.SMALL_BATCH: UpdateSpec(
            envs=128, steps=128, epochs=3, minibatch=2048
        ),
        UpdateTemplate.SMOKE: UpdateSpec(
            envs=8, steps=16, epochs=1, minibatch=64, microbatch=64
        ),
    },
    UpdateTemplate.LARGE_BATCH,
)

FAMILIES: dict[str, Family] = {
    "setup": SETUPS,
    "rules": RULES,
    "reward": REWARDS,
    "credit": CREDITS,
    "model": MODELS,
    "value": VALUES,
    "optimizer": OPTIMIZERS,
    "exploration": EXPLORATIONS,
    "update": UPDATES,
}
