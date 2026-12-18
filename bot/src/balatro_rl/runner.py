"""Single-game loop: one game per call on one instance, any policy.

Every decision point goes through `candidates -> policy.choose -> execute`:
the candidate generator (the expert) builds a `Decision` with an explicit
`list[Action]`, the policy returns an index, the runner executes the
action's API calls and logs `{state summary, candidates, chosen}` to JSONL.

Robustness:
- re-fetch `gamestate` before every decision (responses can predate queued
  events, gotcha 6), poll for Certificate's extra card on the first hand and
  for the dealt hand of Arcana/Spectral packs;
- a JSON-RPC error bans that action for the current state and re-decides; a
  run of errors falls back to a safe action;
- transport failures / timeouts / stuck states / too many steps raise
  `InfraError`: the caller restarts the instance and records the game as an
  infra failure (not a loss).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field

from balatro_rl.actions import Action, Decision, Policy
from balatro_rl.client import BalatroError, Client

DECISION_PHASES = (
    "BLIND_SELECT",
    "SELECTING_HAND",
    "SHOP",
    "SMODS_BOOSTER_OPENED",
    "ROUND_EVAL",
)


class InfraError(Exception):
    """The game/instance misbehaved; the game does not count."""


class Aborted(Exception):
    """Stop requested (SIGTERM)."""


@dataclass
class GameResult:
    game_id: str
    deck: str
    stake: str
    policy: str
    seed: str | None = None  # logged here only (never in decision logs / features)
    won: bool = False
    ante: int = 0
    round: int = 0
    infra: bool = False
    reason: str = ""
    steps: int = 0
    decisions: int = 0
    errors: int = 0
    seconds: float = 0.0
    decide_seconds: float = 0.0
    money: int = 0
    jokers: list = field(default_factory=list)
    levels: dict = field(default_factory=dict)
    death: dict = field(default_factory=dict)
    error_log: list = field(default_factory=list)

    def to_json(self) -> dict:
        return asdict(self)


def _hand_size_ready(gs: dict) -> bool:
    hand = gs.get("hand") if isinstance(gs.get("hand"), dict) else {}
    cards = hand.get("cards") if isinstance(hand.get("cards"), list) else []
    limit = int(hand.get("limit", 8) or 8)
    deck = gs.get("cards") if isinstance(gs.get("cards"), dict) else {}
    deck_n = len(deck.get("cards") or []) if isinstance(deck.get("cards"), list) else 0
    return len(cards) >= min(limit, len(cards) + deck_n)


class GameRunner:
    def __init__(
        self,
        client: Client,
        generator,  # Expert-like: decide(gs) -> Decision
        policy: Policy,
        log_file=None,
        step_limit: int = 3000,
        time_limit: float = 2400.0,
        stop=lambda: False,
    ):
        self.client = client
        self.gen = generator
        self.policy = policy
        self.log_file = log_file
        self.step_limit = step_limit
        self.time_limit = time_limit
        self.stop = stop

    # ------------------------------------------------------------------
    def call(self, method: str, params: dict | None = None) -> dict:
        try:
            return self.client.call(method, params)
        except ConnectionError as e:
            raise InfraError(str(e)) from e

    def fresh(self, gs: dict) -> dict:
        """Re-fetch the state before deciding; wait for queued draws. The
        run seed is stripped: deciders never see it."""
        return {k: v for k, v in self._fresh().items() if k != "seed"}

    def _fresh(self) -> dict:
        gs = self.call("gamestate")
        st = gs.get("state")
        if st == "SELECTING_HAND":
            rnd = gs.get("round") if isinstance(gs.get("round"), dict) else {}
            first = (
                int(rnd.get("hands_played", 0) or 0) == 0
                and int(rnd.get("discards_used", 0) or 0) == 0
            )
            jokers = (
                (gs.get("jokers") or {}).get("cards")
                if isinstance(gs.get("jokers"), dict)
                else []
            )
            cert = any((j or {}).get("key") == "j_certificate" for j in (jokers or []))
            if first:
                deadline = time.monotonic() + (2.0 if cert else 0.6)
                while time.monotonic() < deadline:
                    hand = gs.get("hand") if isinstance(gs.get("hand"), dict) else {}
                    n = (
                        len(hand.get("cards") or [])
                        if isinstance(hand.get("cards"), list)
                        else 0
                    )
                    limit = int(hand.get("limit", 8) or 8)
                    if (cert and n > limit) or (not cert and _hand_size_ready(gs)):
                        break
                    time.sleep(0.1)
                    gs = self.call("gamestate")
                    if gs.get("state") != "SELECTING_HAND":
                        break
        elif st == "SMODS_BOOSTER_OPENED":
            pack = gs.get("pack") if isinstance(gs.get("pack"), dict) else {}
            cards = pack.get("cards") if isinstance(pack.get("cards"), list) else []
            if cards and cards[0].get("set") in ("TAROT", "SPECTRAL"):
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and not _hand_size_ready(gs):
                    time.sleep(0.1)
                    gs = self.call("gamestate")
                    if gs.get("state") != "SMODS_BOOSTER_OPENED":
                        break
        return gs

    # actions that start animations; the game's controller is locked for a
    # moment afterwards and e.g. opening a pack right then never completes
    SETTLE = {"use": 0.3, "reroll": 0.25, "sell": 0.15, "rearrange": 0.1}

    def execute(self, act: Action) -> dict:
        gs = None
        for i, (method, params) in enumerate(act.calls):
            for attempt in range(3):
                try:
                    gs = self.call(method, params)
                    break
                except BalatroError as e:
                    # "cannot be used at this time": controller still locked
                    if (
                        method == "use"
                        and e.name == "NOT_ALLOWED"
                        and "at this time" in e.message
                        and attempt < 2
                    ):
                        time.sleep(0.4)
                        continue
                    raise
            d = self.SETTLE.get(method)
            if d:
                time.sleep(d)
        return gs if gs is not None else self.call("gamestate")

    @staticmethod
    def revisits(act: Action, order: tuple[int, ...], seen: set[tuple[int, ...]]) -> bool:
        """Whether a rearrange would put the jokers back in an order already visited."""
        if act.kind != "rearrange":
            return False
        perm = act.calls[0][1].get("jokers") or []
        if sorted(perm) != list(range(len(order))):
            return False  # malformed: let the game refuse it
        return tuple(order[i] for i in perm) in seen

    @staticmethod
    def fallback(phase: str, gs: dict) -> Action:
        if phase == "SHOP":
            return Action("leave", [("next_round", {})], "fallback leave", {"value": 0})
        if phase == "SMODS_BOOSTER_OPENED":
            return Action(
                "skip_pack", [("pack", {"skip": True})], "fallback skip", {"value": 0}
            )
        if phase == "BLIND_SELECT":
            return Action("select", [("select", {})], "fallback select", {"value": 0})
        if phase == "ROUND_EVAL":
            return Action(
                "cash_out", [("cash_out", {})], "fallback cash_out", {"value": 0}
            )
        hand = (
            (gs.get("hand") or {}).get("cards")
            if isinstance(gs.get("hand"), dict)
            else []
        )
        n = max(1, min(5, len(hand or [])))
        return Action(
            "play", [("play", {"cards": list(range(n))})], "fallback play", {"value": 0}
        )

    def log(self, rec: dict) -> None:
        if self.log_file is not None:
            self.log_file.write(json.dumps(rec, separators=(",", ":")) + "\n")

    # ------------------------------------------------------------------
    def play(
        self, deck: str, stake: str, game_id: str, seed: str | None = None
    ) -> GameResult:
        """Play one game. `seed`: a CSPRNG seed from seeds.py (or None for
        the game's own unseeded start). It is never shown to the generator,
        the policy or the decision log."""
        res = GameResult(
            game_id=game_id,
            deck=deck,
            stake=stake,
            policy=getattr(self.policy, "name", "?"),
            seed=seed,
        )
        t0 = time.monotonic()
        try:
            gs = self.client.new_run(deck, stake, seed=seed)
        except ConnectionError as e:
            raise InfraError(f"new_run: {e}") from e
        except RuntimeError as e:
            raise InfraError(str(e)) from e
        banned: set[str] = set()
        # joker orders visited since the last action that was not a rearrange: a
        # rearrange back to one of them is not offered, so a policy cannot swap
        # two jokers back and forth until the step limit (pilot B, #14)
        orders_seen: set[tuple[int, ...]] = set()
        step_limited = False
        consecutive_err = 0
        waits = 0
        last_hand_state: dict | None = None
        while True:
            if self.stop():
                raise Aborted()
            if res.steps > self.step_limit:
                # the policy's own failure (it never finished the run), not the
                # game's: a loss, so evaluations do not replay it and training
                # learns from it
                step_limited = True
                break
            if time.monotonic() - t0 > self.time_limit:
                raise InfraError("time limit")
            st = gs.get("state")
            if st == "GAME_OVER":
                break
            if gs.get("won"):
                # G.GAME.won is also set when the ante-8 boss round is *lost*
                # (state_events.lua end_round sets it before the game-over
                # check), so a win needs won and a non-GAME_OVER state.
                time.sleep(0.5)
                gs = self.call("gamestate")
                if gs.get("state") != "GAME_OVER" and gs.get("won"):
                    break
                continue
            if st not in DECISION_PHASES:
                waits += 1
                if waits > 400:
                    raise InfraError(f"stuck in {st}")
                time.sleep(0.1)
                gs = self.call("gamestate")
                continue
            waits = 0
            gs = self.fresh(gs)
            st = gs.get("state")
            if st not in DECISION_PHASES:
                continue
            td = time.perf_counter()
            # heuristic dropout drawn before generating: a decision whose
            # candidates will all be shown unscored skips the expert's valuations
            light = (
                getattr(self.gen, "supports_light", False)
                and hasattr(self.policy, "predraw_drop")
                and self.policy.predraw_drop(st)
            )
            dec: Decision = self.gen.decide(gs, light=True) if light else self.gen.decide(gs)
            dec_s = time.perf_counter() - td
            res.decide_seconds += dec_s
            order = tuple(j.id for j in dec.run.jokers)
            orders_seen.add(order)
            cands = [
                a
                for a in dec.candidates
                if a.label not in banned and not self.revisits(a, order, orders_seen)
            ]
            if not cands or consecutive_err >= 6:
                cands = [self.fallback(st, gs)]
                dec.candidates = cands
            else:
                dec.candidates = cands
            idx = self.policy.choose(dec)
            act = dec.candidates[idx]
            if st == "SELECTING_HAND":
                last_hand_state = {
                    "ante": dec.run.ante,
                    "blind": dec.run.current_blind.name
                    if dec.run.current_blind
                    else None,
                    "score": dec.run.current_blind.score
                    if dec.run.current_blind
                    else 0,
                    "chips": dec.run.round.chips,
                    "hands_left": dec.run.round.hands_left,
                    "discards_left": dec.run.round.discards_left,
                    "action": act.label,
                    "p_clear": act.features.get("p_clear"),
                }
            self.log(
                {
                    "g": game_id,
                    "t": res.decisions,
                    "phase": st,
                    "s": dec.summary,
                    "c": [a.to_json() for a in dec.candidates],
                    "i": idx,
                    "ms": round(dec_s * 1000, 1),
                    "info": dec.info,
                }
            )
            res.decisions += 1
            res.steps += 1
            try:
                gs = self.execute(act)
                consecutive_err = 0
                banned.clear()
                if act.kind != "rearrange":
                    orders_seen.clear()
            except BalatroError as e:
                res.errors += 1
                consecutive_err += 1
                banned.add(act.label)
                if len(res.error_log) < 30:
                    res.error_log.append(f"{st}:{act.label}:{e.name}:{e.message[:80]}")
                gs = self.call("gamestate")
        res.seconds = time.monotonic() - t0
        res.won = bool(gs.get("won")) and gs.get("state") != "GAME_OVER" and not step_limited
        res.ante = int(gs.get("ante_num", 0) or 0)
        res.round = int(gs.get("round_num", 0) or 0)
        res.money = int(gs.get("money", 0) or 0)
        jk = gs.get("jokers") if isinstance(gs.get("jokers"), dict) else {}
        res.jokers = (
            [c.get("key") for c in (jk.get("cards") or [])]
            if isinstance(jk.get("cards"), list)
            else []
        )
        hands = gs.get("hands") if isinstance(gs.get("hands"), dict) else {}
        res.levels = {
            k: v.get("level")
            for k, v in hands.items()
            if isinstance(v, dict) and v.get("level", 1) > 1
        }
        rnd = gs.get("round") if isinstance(gs.get("round"), dict) else {}
        res.death = dict(last_hand_state or {})
        res.death["final_chips"] = rnd.get("chips")
        res.reason = "won" if res.won else "step limit" if step_limited else "lost"
        return res
