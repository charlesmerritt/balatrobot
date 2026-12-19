"""Every legal move as a candidate (ADR 0003, issue #16).

`WideGenerator(expert).decide(gs)` returns a `Decision` whose candidates are
every legal single-call move of the phase, with the expert's own candidates
merged in as **scored candidates**:

- a scored candidate keeps the expert's features (`value` and the rest) and
  gets `scored: True`; every other legal move has no `value` and
  `scored: False`, so the network can tell "not rated" from "rated 0";
- the expert's two-call sequences are split (ADR 0003, point 2): a swap
  (sell, buy) and a buy+use become their first call, which inherits the best
  value of the sequences starting with it. The next decision values the
  second call on its own;
- plays carry the planner's exact root score (`score`, `hand`); discards
  carry the best exact score still playable from the cards they keep;
  planner proposals keep P(clear) and are flagged `planner: True`;
- targeted uses (in the hand and in packs) get one candidate per target set;
- joker rearranges: one candidate per distinct order score (the expert's
  order evaluation), the current order winning ties;
- K is capped at `K_CAP`: every scored candidate is kept, the rest are
  filled by exact score.

Legal-move rules follow the research note `bot/docs/research/
legal-move-candidates.md` (branch research/legal-move-candidates), section 1.
Moves the game would refuse in a corner case (Credit Card debt, Judgement
with full slots, ...) are harmless: the runner bans a refused move and
decides again.
"""

from __future__ import annotations

import itertools
from itertools import combinations

from balatro_rl.actions import Action, Decision
from balatro_rl.consumables import TARGETED

K_CAP = 1024

# (min, max) highlighted hand cards per targeted consumable (game.lua P_CENTERS)
TARGET_LIMITS = {
    "c_magician": (1, 2),
    "c_empress": (1, 2),
    "c_heirophant": (1, 2),
    "c_strength": (1, 2),
    "c_hanged_man": (1, 2),
    "c_death": (2, 2),
    "c_star": (1, 3),
    "c_moon": (1, 3),
    "c_sun": (1, 3),
    "c_world": (1, 3),
    "c_lovers": (1, 1),
    "c_chariot": (1, 1),
    "c_justice": (1, 1),
    "c_devil": (1, 1),
    "c_tower": (1, 1),
    "c_talisman": (1, 1),
    "c_deja_vu": (1, 1),
    "c_trance": (1, 1),
    "c_medium": (1, 1),
    "c_cryptid": (1, 1),
    "c_aura": (1, 1),
}


def call_key(method: str, params: dict) -> tuple:
    """Canonical identity of one API call (card lists as sorted tuples)."""
    items = []
    for k, v in sorted((params or {}).items()):
        if isinstance(v, list):
            v = tuple(v) if k == "jokers" else tuple(sorted(v))
        items.append((k, v))
    return (method, tuple(items))


def target_sets(key: str, n_hand: int) -> list[tuple[int, ...]]:
    lo, hi = TARGET_LIMITS.get(key, (1, 1))
    out: list[tuple[int, ...]] = []
    for k in range(lo, min(hi, n_hand) + 1):
        out.extend(combinations(range(n_hand), k))
    return out


class WideGenerator:
    """Candidate generator offering every legal move; the expert scores some."""

    def __init__(self, expert, k_cap: int = K_CAP):
        self.expert = expert
        self.k_cap = k_cap
        self._orders: dict = {}
        self.last_stats: dict = {}
        self.last_scored: list[Action] = []

    # expose what GameRunner / the trainer read from a generator
    def __getattr__(self, name):
        return getattr(self.expert, name)

    supports_light = True  # GameRunner may ask for decide(gs, light=True)

    def decide(self, gs: dict, light: bool = False) -> Decision:
        """light (heuristic dropout): the expert values nothing (Expert.decide),
        so the candidates are the legal moves alone, every one unscored."""
        dec = self.expert.decide(gs, light=light)
        self.last_scored = list(dec.candidates)  # the expert's own (narrow) set
        run = dec.run
        ph = dec.phase
        if ph == "SELECTING_HAND":
            legal = self.hand_moves(run)
        elif ph == "SHOP":
            legal = self.shop_moves(run)
        elif ph == "SMODS_BOOSTER_OPENED":
            legal = self.pack_moves(run)
        else:  # BLIND_SELECT, ROUND_EVAL: the expert's set is already complete
            legal = []
        cands = self.merge(dec.candidates, legal)
        cands = self.cap(cands)
        dec.candidates = cands
        dec.info["n_legal"] = len(cands)
        dec.info["n_scored"] = sum(1 for a in cands if a.features.get("scored"))
        return dec

    # ------------------------------------------------------------------
    def merge(self, scored: list[Action], legal: list[Action]) -> list[Action]:
        by_key: dict[tuple, Action] = {}
        out: list[Action] = []
        for a in legal:
            k = call_key(*a.calls[0])
            if k in by_key:
                continue
            by_key[k] = a
            out.append(a)
        for e in scored:
            m, p = e.calls[0]
            k = call_key(m, p)
            seq = len(e.calls) > 1
            f = dict(e.features)
            f["scored"] = True
            if e.kind in ("play", "discard"):
                f["planner"] = True  # P(clear) was evaluated for it
            if seq:
                f["seq"] = e.kind  # the expert valued the whole sequence
            tgt = by_key.get(k)
            if tgt is None:
                # not enumerated (fallback, forced-card play, ...): keep it as a one-call move
                kind = e.kind if not seq else _kind_of(m, p, e.kind)
                a = Action(
                    kind, [(m, p)], e.label if not seq else f"{m} (from {e.label})", f
                )
                by_key[k] = a
                out.append(a)
                continue
            if tgt.features.get("scored") and float(
                tgt.features.get("value", 0.0)
            ) >= float(f.get("value", 0.0)):
                continue  # a better-valued sequence already starts with this call
            keep = {
                kk: tgt.features[kk]
                for kk in ("score", "hand", "n_cards", "score_min")
                if kk in tgt.features and kk not in f
            }
            tgt.features = {**keep, **f}
            if not seq:
                tgt.label = e.label
        return out

    def cap(self, cands: list[Action]) -> list[Action]:
        if len(cands) <= self.k_cap:
            return cands
        sc = [a for a in cands if a.features.get("scored")]
        rest = [a for a in cands if not a.features.get("scored")]
        rest.sort(key=lambda a: -float(a.features.get("score") or 0.0))
        return sc + rest[: max(0, self.k_cap - len(sc))]

    # ---- SELECTING_HAND --------------------------------------------------
    def hand_moves(self, run) -> list[Action]:
        out: list[Action] = []
        hand = run.hand
        n = len(hand)
        forced = [i for i, c in enumerate(hand) if c.forced]
        limit = max(1, run.highlighted_limit)
        root = getattr(self.expert.planner, "last_root", None) or {}
        # exact score of each subset's known (+ forced) part
        known = {i for i, c in enumerate(hand) if c.known}
        best_by_mask: dict[int, float] = {}
        for full, pc in root.items():
            mask = 0
            for i in full:
                mask |= 1 << i
            best_by_mask[mask] = max(best_by_mask.get(mask, 0.0), pc.score)
        free = [i for i in range(n) if i not in forced]
        room = limit - len(forced)
        for k in range(1, max(0, room) + 1):
            for sub in combinations(free, k):
                full = tuple(sorted(sub + tuple(forced)))
                pc = root.get(full)
                if pc is None:
                    kn = tuple(i for i in full if i in known)
                    pc = root.get(kn)
                f = {"n_cards": len(full)}
                if pc is not None:
                    f["score"] = round(pc.score, 1)
                    f["hand"] = pc.hand_name
                out.append(
                    Action(
                        "play", [("play", {"cards": list(sub)})], f"play {list(sub)}", f
                    )
                )
        if forced and room <= 0:
            out.append(
                Action(
                    "play",
                    [("play", {"cards": []})],
                    "play forced",
                    {"n_cards": len(forced)},
                )
            )
        if run.round.discards_left > 0:
            full_mask = (1 << n) - 1
            masks = list(best_by_mask.items())
            for k in range(1, min(limit, len(free)) + 1):
                for sub in combinations(free, k):
                    dm = 0
                    for i in sub:
                        dm |= 1 << i
                    keep = full_mask & ~dm
                    best = 0.0
                    for m, s in masks:
                        if s > best and not (m & ~keep):
                            best = s
                    out.append(
                        Action(
                            "discard",
                            [("discard", {"cards": list(sub)})],
                            f"discard {list(sub)}",
                            {"n_cards": k, "score": round(best, 1)},
                        )
                    )
        for k, c in enumerate(run.consumables):
            if c.key in TARGETED:
                for tg in target_sets(c.key, n):
                    out.append(
                        Action(
                            "use",
                            [("use", {"consumable": k, "cards": list(tg)})],
                            f"use {c.key} {list(tg)}",
                            {"key": c.key, "n_cards": len(tg)},
                        )
                    )
            else:
                out.append(
                    Action(
                        "use",
                        [("use", {"consumable": k})],
                        f"use {c.key}",
                        {"key": c.key},
                    )
                )
            out.append(
                Action(
                    "sell",
                    [("sell", {"consumable": k})],
                    f"sell {c.key}",
                    {"key": c.key},
                )
            )
        out += self.joker_sells(run)
        out += self.rearranges(run)
        return out

    # ---- SHOP --------------------------------------------------------------
    def shop_moves(self, run) -> list[Action]:
        money = run.money
        out = [Action("leave", [("next_round", {})], "leave shop", {})]
        free_j = run.joker_limit - len(run.jokers)
        free_c = run.consumable_limit - len(run.consumables)
        for it in run.shop:
            cost = (
                0 if (it.set == "PLANET" and run.has_joker("j_astronomer")) else it.cost
            )
            if cost > money:
                continue
            if it.set == "JOKER" and free_j <= 0 and it.edition != "NEGATIVE":
                continue
            if it.set in ("PLANET", "TAROT", "SPECTRAL") and free_c <= 0:
                continue
            out.append(
                Action(
                    "buy",
                    [("buy", {"card": it.index})],
                    f"buy {it.key} ${it.cost}",
                    {"item": it.key, "set": it.set, "cost": it.cost},
                )
            )
        for it in run.vouchers:
            if it.cost <= money:
                out.append(
                    Action(
                        "buy",
                        [("buy", {"voucher": it.index})],
                        f"voucher {it.key} ${it.cost}",
                        {"item": it.key, "set": "VOUCHER", "cost": it.cost},
                    )
                )
        for it in run.packs:
            if it.cost <= money:
                out.append(
                    Action(
                        "buy",
                        [("buy", {"pack": it.index})],
                        f"pack {it.key} ${it.cost}",
                        {"item": it.key, "set": "BOOSTER", "cost": it.cost},
                    )
                )
        rc = run.round.reroll_cost
        if money >= rc >= 0:
            out.append(
                Action("reroll", [("reroll", {})], f"reroll ${rc}", {"cost": rc})
            )
        for k, c in enumerate(run.consumables):
            if c.key not in TARGETED:  # targeted uses need the hand (use.lua)
                out.append(
                    Action(
                        "use",
                        [("use", {"consumable": k})],
                        f"use {c.key}",
                        {"key": c.key},
                    )
                )
            out.append(
                Action(
                    "sell",
                    [("sell", {"consumable": k})],
                    f"sell {c.key}",
                    {"key": c.key},
                )
            )
        out += self.joker_sells(run)
        out += self.rearranges(run)
        return out

    # ---- SMODS_BOOSTER_OPENED --------------------------------------------
    def pack_moves(self, run) -> list[Action]:
        out = [Action("skip_pack", [("pack", {"skip": True})], "skip pack", {})]
        free_j = run.joker_limit - len(run.jokers)
        n = len(run.hand)
        for i, it in enumerate(run.pack):
            f = {"item": it.key, "set": it.set}
            if it.set == "JOKER":
                if free_j <= 0 and it.edition != "NEGATIVE":
                    continue
                out.append(Action("pack", [("pack", {"card": i})], f"take {it.key}", f))
            elif it.set in ("TAROT", "SPECTRAL") and it.key in TARGETED:
                for tg in target_sets(it.key, n):
                    out.append(
                        Action(
                            "pack",
                            [("pack", {"card": i, "targets": list(tg)})],
                            f"take {it.key} {list(tg)}",
                            {**f, "n_cards": len(tg)},
                        )
                    )
            else:
                out.append(Action("pack", [("pack", {"card": i})], f"take {it.key}", f))
        return out

    # ---- shared ------------------------------------------------------------
    @staticmethod
    def joker_sells(run) -> list[Action]:
        return [
            Action("sell", [("sell", {"joker": k})], f"sell {j.key}", {"key": j.key})
            for k, j in enumerate(run.jokers)
            if not j.eternal
        ]

    def rearranges(self, run) -> list[Action]:
        """One candidate per distinct order score; the current order wins ties."""
        jokers = run.jokers
        n = len(jokers)
        if n < 2 or run.boss_name == "Amber Acorn":
            return []
        sig = tuple((j.key, j.effect, j.edition) for j in jokers)
        res = self._orders.get(sig)
        if res is None:
            res = self._distinct_orders(run)
            if len(self._orders) > 64:
                self._orders.clear()
            self._orders[sig] = res
        return [
            Action(
                "rearrange",
                [("rearrange", {"jokers": list(perm)})],
                f"rearrange jokers {perm}",
                {"gain": round(g, 4)},
            )
            for perm, g in res
        ]

    def _distinct_orders(self, run) -> list[tuple[tuple[int, ...], float]]:
        V = self.expert.valuer(run)
        n = len(run.jokers)
        total = self.expert.order_total(run, V)  # shared with the expert's order_gain

        cur = tuple(range(n))
        if n <= 5:
            perms = list(itertools.permutations(range(n)))
        else:  # 6+ jokers (Negative): pairwise swaps only
            perms = [cur]
            for a, b in combinations(range(n), 2):
                q = list(cur)
                q[a], q[b] = q[b], q[a]
                perms.append(tuple(q))
        base = total(cur)
        seen = {round(base, 6)}
        out = []
        for perm in perms:
            if perm == cur:
                continue
            v = total(perm)
            r = round(v, 6)
            if r in seen:
                continue
            seen.add(r)
            out.append((perm, v - base))
        return out


def _kind_of(method: str, params: dict, kind: str) -> str:
    if method == "sell":
        return "sell"
    if method == "buy":
        return "buy"
    if method == "use":
        return "use"
    return kind
