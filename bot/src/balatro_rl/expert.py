"""Heuristic expert: candidate generation + values for every decision point.

`Expert.decide(gs)` parses the (fair, masked) state and returns a
`Decision` whose candidates carry the expert's value in `features["value"]`
(comparable within one decision). `ExpertPolicy` takes the argmax; an RL
policy can pick any index instead.

Phases:
- BLIND_SELECT: select (default) / skip (Small/Big only, valued 0).
- SELECTING_HAND: consumable uses with targets, selling useless
  consumables, joker rearrangement, Verdant Leaf sell, then the planner's
  play/discard candidates (value = estimated P(clear blind) + tie-breaks).
- SHOP: buy joker (or sell-weakest-then-buy swap), planets (buy + use),
  tarots/spectrals, vouchers, packs, reroll, use held consumables,
  rearrange, sell harmful jokers, leave (value 0).
- SMODS_BOOSTER_OPENED: pick card i (with hand targets) / skip.
- ROUND_EVAL: cash_out.
"""

from __future__ import annotations

import itertools
import math
import random

from balatro_rl.actions import Action, Decision, summarize
from balatro_rl.consumables import NEEDS_HAND, TARGETED, hold_value, use_plan
from balatro_rl.planner import Planner, PlayCand, main_suit
from balatro_rl.scoring import PLANET_HAND
from balatro_rl.shop import UTILITY, BuildEval, Valuer, deck_of, joker_from_item
from balatro_rl.sim import Ctx
from balatro_rl.state import _canon_key, parse

FLUSH_TYPES = ("Flush", "Straight Flush", "Flush House", "Flush Five")
HAND_PLANET = {v: k for k, v in PLANET_HAND.items()}
X_KEYS = frozenset(
    [
        "j_duo",
        "j_trio",
        "j_family",
        "j_order",
        "j_tribe",
        "j_constellation",
        "j_madness",
        "j_vampire",
        "j_hologram",
        "j_obelisk",
        "j_lucky_cat",
        "j_campfire",
        "j_glass",
        "j_throwback",
        "j_hit_the_road",
        "j_ramen",
        "j_yorick",
        "j_stencil",
        "j_steel_joker",
        "j_caino",
        "j_cavendish",
        "j_card_sharp",
        "j_loyalty_card",
        "j_flower_pot",
        "j_seeing_double",
        "j_blackboard",
        "j_acrobat",
        "j_drivers_license",
        "j_blueprint",
        "j_brainstorm",
        "j_baseball",
        "j_ancient",
        "j_idol",
        "j_photograph",
        "j_triboulet",
        "j_bloodstone",
        "j_baron",
    ]
)


class Expert:
    def __init__(
        self,
        seed: int | None = None,
        plan_budget: float = 0.8,
        n_build: int = 24,
        prior_bonus: float | None = None,
        hl_weight: float = 0.003,
        shop_cfg: dict | None = None,
        strength: bool = True,
    ):
        self.rng = random.Random(seed)
        # shop valuation switches (shop.Valuer cfg); {} = the v3/v4 expert
        self.shop_cfg = dict(shop_cfg or {})
        # info["st"] = build-strength summary at shop / pack / blind-select
        # decisions (network features v2; costs one build evaluation)
        self.strength = strength
        self.planner = Planner(
            budget=plan_budget,
            seed=self.rng.randrange(1 << 30),
            prior_bonus=prior_bonus,
            hl_weight=hl_weight,
        )
        self.n_build = n_build
        self._ev = None
        self._ev_key = None
        self.full_deck = None
        self._order_cache: dict = {}
        self._contrib_cache: dict = {}
        self._oe_ev = None  # order_total's evaluator, key and memo (see there)
        self._oe_key: tuple = ()
        self._oe_memo: dict = {}

    # ------------------------------------------------------------------
    # phases a light decision skips the valuations of (decide(light=True))
    LIGHT_PHASES = ("SHOP", "SMODS_BOOSTER_OPENED", "SELECTING_HAND")

    def decide(self, gs: dict, light: bool = False) -> Decision:
        """light: the caller will show every candidate unscored (heuristic
        dropout, feature v3), so in LIGHT_PHASES skip the candidate valuations
        and the planner's search and return no candidates; still compute what
        the features read regardless (info base / main in the shop; the
        planner's exact root scores in the hand, for legal.WideGenerator)."""
        run = parse(gs)
        ph = run.state
        info: dict = {}
        if (
            ph in ("SHOP", "BLIND_SELECT")
            or (
                ph == "SELECTING_HAND"
                and run.round.hands_played == 0
                and run.round.discards_used == 0
            )
            or ph == "SMODS_BOOSTER_OPENED"
        ):
            self.full_deck = deck_of(run)
        if light and ph in self.LIGHT_PHASES:
            if ph == "SHOP":
                V = self.valuer(run)
                info["base"] = round(V.base, 4)
                info["main"] = V.main_type()
            elif ph == "SELECTING_HAND":
                self.planner.root(run)
            return Decision(ph, run, [], summarize(run), info)
        if ph == "BLIND_SELECT":
            cands = self.blind(run)
        elif ph == "SELECTING_HAND":
            cands = self.hand(run, info)
        elif ph == "SHOP":
            cands = self.shop(run, info)
        elif ph == "SMODS_BOOSTER_OPENED":
            cands = self.pack(run, info)
        elif ph == "ROUND_EVAL":
            cands = [Action("cash_out", [("cash_out", {})], "cash out", {"value": 1.0})]
        else:
            cands = []
        if (
            self.strength
            and ph in ("SHOP", "BLIND_SELECT", "SMODS_BOOSTER_OPENED")
            and len(cands) > 1
        ):
            try:
                V = self.valuer(run)
                info["st"] = self.strength_info(run, V)
                info["st_main"] = V.main_type()  # not "main": v1 features read that key
            except Exception:  # noqa: BLE001 - a feature, never worth a crash
                pass
        return Decision(ph, run, cands, summarize(run), info)

    @staticmethod
    def strength_info(run, V: Valuer) -> list[float]:
        """Build strength of the current build (expert's round simulation):
        [mlog - log q] for q = next blind, this ante's boss, next ante's boss,
        ante-8 boss; P(round total >= q) for those + Violet Vessel (x6); sd
        of log totals; log(median best hand) - log(this ante's boss)."""
        from balatro_rl.shop import ANTE_BASE

        st = V.base_stats()
        a = max(1, run.ante)
        pending = [
            b
            for k in ("small", "big", "boss")
            if (b := run.blinds.get(k)) is not None
            and b.status in ("SELECT", "UPCOMING", "CURRENT")
        ]
        if pending:
            q_next = float(pending[0].score)
            boss = run.blinds.get("boss")
            q_boss = (
                float(boss.score)
                if boss is not None
                else ANTE_BASE[min(7, a - 1)] * 2.0
            )
            q_na = ANTE_BASE[min(7, a)] * 2.0
        else:  # boss beaten, next ante not shown yet
            q_next = ANTE_BASE[min(7, a)] * 1.0
            q_boss = ANTE_BASE[min(7, a)] * 2.0
            q_na = ANTE_BASE[min(7, a + 1)] * 2.0
        q8 = ANTE_BASE[7] * 2.0
        logs = [math.log1p(t) for t in st.totals] or [0.0]
        m = sum(logs) / len(logs)
        sd = math.sqrt(sum((x - m) ** 2 for x in logs) / len(logs))
        best = sorted(st.best) or [0.0]
        qs = (q_next, q_boss, q_na, q8)
        out = (
            [m - math.log(q) for q in qs]
            + [st.p(q) for q in qs]
            + [st.p(q8 * 3.0), sd, math.log1p(best[len(best) // 2]) - math.log(q_boss)]
        )
        return [round(x, 4) for x in out]

    # ---- shared helpers --------------------------------------------------
    def valuer(self, run) -> Valuer:
        deck = self.full_deck if self.full_deck is not None else deck_of(run)
        key = (run.ante, run.round_num, tuple(_canon_key(c) for c in deck))
        if self._ev is None or self._ev_key != key:
            self._ev = BuildEval(deck, n=self.n_build, seed=self.rng.randrange(1 << 30))
            self._ev_key = key
        return Valuer(run, self._ev, self.shop_cfg)

    @staticmethod
    def flushy(run, V: Valuer) -> tuple[str, bool]:
        ms = main_suit(run)
        mt = V.main_type()
        deck = V.deck
        n = sum(1 for c in deck if c.known and not c.is_stone)
        same = sum(
            1
            for c in deck
            if c.known and (c.suit == ms or c.is_wild) and not c.is_stone
        )
        fl = (
            mt in FLUSH_TYPES
            or (n > 0 and same / n >= 0.36)
            or run.has_joker("j_smeared")
        )
        return ms, fl

    # ---- BLIND_SELECT ------------------------------------------------------
    def blind(self, run) -> list[Action]:
        cands = [Action("select", [("select", {})], "select blind", {"value": 1.0})]
        nxt = None
        for k in ("small", "big", "boss"):
            b = run.blinds.get(k)
            if b is not None and b.status == "SELECT":
                nxt = b
                break
        if nxt is not None and nxt.type != "BOSS":
            cands.append(
                Action(
                    "skip",
                    [("skip", {})],
                    f"skip for {nxt.tag_name}",
                    {"value": 0.0, "tag": nxt.tag_name},
                )
            )
        return cands

    # ---- SELECTING_HAND ----------------------------------------------------------
    def hand(self, run, info) -> list[Action]:
        cands: list[Action] = []
        V = self.valuer(run)
        ms, fl = self.flushy(run, V)
        for k, c in enumerate(run.consumables):
            plan = use_plan(c.key, run, ms, fl, V)
            if c.key in PLANET_HAND or c.key == "c_black_hole":
                plan = (None, max(0.005, plan[1] if plan else 0.0))
            if plan is not None and plan[1] > 0.004:
                tg, val = plan
                params = {"consumable": k}
                if tg is not None:
                    params["cards"] = tg
                cands.append(
                    Action(
                        "use",
                        [("use", params)],
                        f"use {c.key} {tg or ''}",
                        {"value": 5 + val, "use_value": round(val, 4), "key": c.key},
                    )
                )
            elif (
                plan is None
                and c.key not in PLANET_HAND
                and hold_value(c.key, fl, ms) <= 0.004
            ):
                cands.append(
                    Action(
                        "sell",
                        [("sell", {"consumable": k})],
                        f"sell {c.key}",
                        {"value": 4 + V.dmoney(c.sell), "key": c.key},
                    )
                )
        boss = run.boss_name
        if (
            boss == "Verdant Leaf"
            and run.jokers
            and all(c.debuff for c in run.hand if c.known)
        ):
            contrib = self.contrib(run, V)
            k = min(
                (
                    i
                    for i, j in enumerate(run.jokers)
                    if j.key != "j_invisible" and not j.eternal
                ),
                key=lambda i: contrib[i],
                default=None,
            )
            if k is not None:
                cands.append(
                    Action(
                        "sell",
                        [("sell", {"joker": k})],
                        f"sell {run.jokers[k].key} (Verdant Leaf)",
                        {"value": 4.5},
                    )
                )
        order = self.order_gain(run, V)
        if order is not None:
            perm, gain = order
            cands.append(
                Action(
                    "rearrange",
                    [("rearrange", {"jokers": list(perm)})],
                    f"rearrange jokers {perm}",
                    {"value": 4.2 + gain, "gain": round(gain, 4)},
                )
            )
        forced = [i for i, c in enumerate(run.hand) if c.forced]
        try:
            planned = self.planner.plan(run)
        except Exception:  # noqa: BLE001 - never lose a game to a planner bug
            import traceback

            info["planner_error"] = traceback.format_exc()[-2000:]
            from balatro_rl.scoring import best_play

            idx, res = best_play(run)
            planned = [
                PlayCand(
                    "play",
                    tuple(i for i in idx if i not in forced),
                    f"play {res.hand_name} (fallback)",
                    score=float(res.exp),
                    hand_name=res.hand_name,
                )
            ]
        for p in planned:
            idx = list(p.idx)
            if not idx and forced:
                idx = forced[:1]
            if not idx:
                continue
            cands.append(
                Action(p.kind, [(p.kind, {"cards": idx})], p.label, p.features())
            )
        info["planner"] = self.planner.last_stats
        if not cands:
            cands.append(
                Action(
                    "play", [("play", {"cards": [0]})], "fallback play", {"value": 0.0}
                )
            )
        return cands

    # ---- SHOP ----------------------------------------------------------------------------
    def shop(self, run, info) -> list[Action]:
        V = self.valuer(run)
        ms, fl = self.flushy(run, V)
        money = run.money
        cands = [Action("leave", [("next_round", {})], "leave shop", {"value": 0.0})]
        free_c = run.consumable_limit - len(run.consumables)
        info["base"] = round(V.base, 4)
        info["main"] = V.main_type()
        jfix = bool(self.shop_cfg.get("jfix"))
        for it in run.shop:
            if it.cost > money:
                continue
            if it.set == "JOKER":
                j = joker_from_item(it)
                for val, k, f in V.joker_options(j, it.cost):
                    if k is None:
                        calls = [("buy", {"card": it.index})]
                        cands.append(
                            Action(
                                "buy",
                                calls,
                                f"buy {it.key} ${it.cost}",
                                {
                                    "value": val,
                                    "item": it.key,
                                    "set": "JOKER",
                                    "cost": it.cost,
                                    **f,
                                },
                            )
                        )
                    else:
                        if run.jokers[k].key in ("j_invisible",):
                            continue
                        calls = [("sell", {"joker": k}), ("buy", {"card": it.index})]
                        cands.append(
                            Action(
                                "swap",
                                calls,
                                f"sell {run.jokers[k].key} buy {it.key} ${it.cost}",
                                {
                                    "value": val,
                                    "item": it.key,
                                    "set": "JOKER",
                                    "cost": it.cost,
                                    **f,
                                },
                            )
                        )
            elif it.set == "PLANET":
                if free_c <= 0:
                    continue
                cost = 0 if run.has_joker("j_astronomer") else it.cost
                val = V.planet_value(it.key) + V.dmoney(-cost)
                calls = [
                    ("buy", {"card": it.index}),
                    ("use", {"consumable": len(run.consumables)}),
                ]
                cands.append(
                    Action(
                        "buy",
                        calls,
                        f"buy+use {it.key} ${it.cost}",
                        {
                            "value": val,
                            "item": it.key,
                            "set": "PLANET",
                            "cost": it.cost,
                        },
                    )
                )
            elif it.set in ("TAROT", "SPECTRAL"):
                if free_c <= 0:
                    continue
                if (
                    jfix
                    and it.key in ("c_judgement", "c_wraith")
                    and len(run.jokers) >= run.joker_limit
                ):
                    continue  # would only clog a consumable slot (the joker slots are full)
                plan = use_plan(it.key, run, ms, fl, V, hand=[], in_consumables=False)
                if (
                    it.key not in NEEDS_HAND
                    and it.key not in TARGETED
                    and plan is not None
                ):
                    val = plan[1] + V.dmoney(-it.cost)
                    calls = [
                        ("buy", {"card": it.index}),
                        ("use", {"consumable": len(run.consumables)}),
                    ]
                    cands.append(
                        Action(
                            "buy",
                            calls,
                            f"buy+use {it.key} ${it.cost}",
                            {
                                "value": val,
                                "item": it.key,
                                "set": it.set,
                                "cost": it.cost,
                            },
                        )
                    )
                else:
                    val = hold_value(it.key, fl, ms) + V.dmoney(-it.cost)
                    cands.append(
                        Action(
                            "buy",
                            [("buy", {"card": it.index})],
                            f"buy {it.key} ${it.cost}",
                            {
                                "value": val,
                                "item": it.key,
                                "set": it.set,
                                "cost": it.cost,
                            },
                        )
                    )
            else:
                val = self.playing_card_value(it, ms, fl) + V.dmoney(-it.cost)
                cands.append(
                    Action(
                        "buy",
                        [("buy", {"card": it.index})],
                        f"buy card {it.label} ${it.cost}",
                        {"value": val, "item": it.key, "set": it.set, "cost": it.cost},
                    )
                )
        for it in run.vouchers:
            if it.cost > money:
                continue
            val = V.voucher_value(it.key) + V.dmoney(-it.cost)
            cands.append(
                Action(
                    "buy",
                    [("buy", {"voucher": it.index})],
                    f"voucher {it.key} ${it.cost}",
                    {"value": val, "item": it.key, "set": "VOUCHER", "cost": it.cost},
                )
            )
        for it in run.packs:
            if it.cost > money:
                continue
            val = self.pack_value(it.key, run, V) + V.dmoney(-it.cost)
            cands.append(
                Action(
                    "buy",
                    [("buy", {"pack": it.index})],
                    f"pack {it.key} ${it.cost}",
                    {"value": val, "item": it.key, "set": "BOOSTER", "cost": it.cost},
                )
            )
            if (
                self.shop_cfg.get("buffoon_swap")
                and "buffoon" in it.key
                and len(run.jokers) >= run.joker_limit
            ):
                sw = self.buffoon_swap(run, V, it)
                if sw is not None:
                    cands.append(sw)
        rc = run.round.reroll_cost
        if money >= rc >= 0:
            slots = 3 if "v_overstock_norm" in run.used_vouchers else 2
            slots += 1 if "v_overstock_plus" in run.used_vouchers else 0
            g = V.reroll_value(slots, budget=money - rc)
            val = g + V.dmoney(-rc)
            cands.append(
                Action(
                    "reroll",
                    [("reroll", {})],
                    f"reroll ${rc}",
                    {"value": val, "cost": rc, "ev": round(g, 4)},
                )
            )
        for k, c in enumerate(run.consumables):
            if (
                jfix
                and c.key in ("c_judgement", "c_wraith", "c_soul")
                and len(run.jokers) >= run.joker_limit
            ):
                cands.extend(self.joker_maker_full(run, V, k, c))
                continue
            if (
                c.key not in PLANET_HAND
                and hold_value(c.key, fl, ms) <= 0.004
                and (c.key in TARGETED or c.key in NEEDS_HAND)
            ):
                cands.append(
                    Action(
                        "sell",
                        [("sell", {"consumable": k})],
                        f"sell {c.key}",
                        {"value": V.dmoney(c.sell) + 0.001, "key": c.key},
                    )
                )
                continue
            if c.key in TARGETED or c.key in NEEDS_HAND:
                continue
            plan = use_plan(c.key, run, ms, fl, V, hand=[])
            if c.key in PLANET_HAND or c.key == "c_black_hole":
                # a level-up never hurts; don't let planets clog the slots
                v = max(plan[1] if plan else 0.0, 0.0) + 0.01
                cands.append(
                    Action(
                        "use",
                        [("use", {"consumable": k})],
                        f"use {c.key}",
                        {"value": v, "key": c.key},
                    )
                )
            elif plan is not None and plan[1] > 0.002:
                cands.append(
                    Action(
                        "use",
                        [("use", {"consumable": k})],
                        f"use {c.key}",
                        {"value": plan[1] + 0.01, "key": c.key},
                    )
                )
        # sell jokers that hurt (Madness, Ceremonial...) when their contribution is negative
        if any(UTILITY.get(j.key, 0) < 0 for j in run.jokers):
            contrib = self.contrib(run, V)
            for k, j in enumerate(run.jokers):
                if j.eternal or j.key == "j_invisible":
                    continue
                if contrib[k] < 0:
                    cands.append(
                        Action(
                            "sell",
                            [("sell", {"joker": k})],
                            f"sell {j.key}",
                            {"value": -contrib[k] + V.dmoney(j.sell)},
                        )
                    )
        order = self.order_gain(run, V)
        if order is not None:
            perm, gain = order
            cands.append(
                Action(
                    "rearrange",
                    [("rearrange", {"jokers": list(perm)})],
                    f"rearrange jokers {perm}",
                    {"value": max(0.001, gain), "gain": round(gain, 4)},
                )
            )
        return cands

    def weakest_joker(self, run, V: Valuer) -> int | None:
        contrib = self.contrib(run, V)
        ks = [
            k
            for k, j in enumerate(run.jokers)
            if not j.eternal and j.key != "j_invisible"
        ]
        return min(ks, key=lambda k: contrib[k]) if ks else None

    def joker_maker_full(self, run, V: Valuer, k: int, c) -> list[Action]:
        """Held Judgement / Wraith / The Soul with full joker slots: sell the
        weakest joker and use it (value = expected swap), or sell the card."""
        out = [
            Action(
                "sell",
                [("sell", {"consumable": k})],
                f"sell {c.key}",
                {"value": V.dmoney(c.sell) + 0.001, "key": c.key},
            )
        ]
        w = self.weakest_joker(run, V)
        if w is None:
            return out
        old = run.jokers[w]
        if c.key == "c_soul":
            ev = 0.5 - self.contrib(run, V)[w] + V.dmoney(old.sell)
        else:
            vals = [
                v for v, _ in V.random_jokers()
            ]  # full slots: value of replacing the weakest
            ev = sum(vals) / len(vals) if vals else -1.0
            if c.key == "c_wraith":
                ev = 1.3 * ev + V.dmoney(-run.money)
        if ev > 0.01:
            out.append(
                Action(
                    "use",
                    [("sell", {"joker": w}), ("use", {"consumable": k})],
                    f"sell {old.key} use {c.key}",
                    {"value": ev, "key": c.key, "sell": old.key},
                )
            )
        return out

    def buffoon_swap(self, run, V: Valuer, it) -> Action | None:
        """Full joker slots: sell the weakest joker, then open a Buffoon pack
        (value = E[best pack joker added to the reduced build] - its loss)."""
        from dataclasses import replace as _replace

        from balatro_rl.shop import _expected_top

        w = self.weakest_joker(run, V)
        if w is None:
            return None
        old = run.jokers[w]
        run2 = _replace(run, jokers=run.jokers[:w] + run.jokers[w + 1 :])
        V2 = Valuer(run2, V.ev, self.shop_cfg)
        vals = V2.random_joker_values()
        if not vals:
            return None
        size = (
            "mega" if "mega" in it.key else "jumbo" if "jumbo" in it.key else "normal"
        )
        n = 2 if size == "normal" else 4
        top = _expected_top(vals, n, 1, with_replacement=True)
        val = top - self.contrib(run, V)[w] + V.dmoney(old.sell - it.cost)
        return Action(
            "swap",
            [("sell", {"joker": w}), ("buy", {"pack": it.index})],
            f"sell {old.key} buy pack {it.key} ${it.cost}",
            {
                "value": val,
                "item": it.key,
                "set": "BOOSTER",
                "cost": it.cost,
                "sell": old.key,
            },
        )

    def pack_value(self, key: str, run, V: Valuer) -> float:
        v = V.pack_value(key)
        if "buffoon" in key and run.ante <= 2:
            v *= 1.2  # early jokers compound
        return v

    @staticmethod
    def playing_card_value(it, ms: str, fl: bool) -> float:
        raw = it.raw or {}
        val = raw.get("value") if isinstance(raw.get("value"), dict) else {}
        mod = raw.get("modifier") if isinstance(raw.get("modifier"), dict) else {}
        v = -0.004
        suit = val.get("suit")
        enh = mod.get("enhancement")
        if fl and suit == ms:
            v += 0.02
        if enh in ("GLASS", "STEEL"):
            v += 0.05
        elif enh in ("MULT", "LUCKY", "GOLD"):
            v += 0.025
        elif enh == "WILD":
            v += 0.03 if fl else 0.01
        elif enh == "STONE":
            v -= 0.01
        elif enh == "BONUS":
            v += 0.01
        if mod.get("edition"):
            v += 0.03
        if mod.get("seal") in ("RED", "GOLD"):
            v += 0.02
        return v

    # ---- SMODS_BOOSTER_OPENED ---------------------------------------------------------
    def pack(self, run, info) -> list[Action]:
        V = self.valuer(run)
        ms, fl = self.flushy(run, V)
        skip_v = 0.0 + (0.02 if run.has_joker("j_red_card") else 0.0)
        cands = [
            Action(
                "skip_pack", [("pack", {"skip": True})], "skip pack", {"value": skip_v}
            )
        ]
        free_j = run.joker_limit - len(run.jokers)
        for i, it in enumerate(run.pack):
            if it.set == "JOKER":
                j = joker_from_item(it)
                if free_j <= 0:
                    continue
                opts = V.joker_options(j, 0)
                if not opts:
                    continue
                val = opts[0][0]
                cands.append(
                    Action(
                        "pack",
                        [("pack", {"card": i})],
                        f"take {it.key}",
                        {"value": val, "item": it.key, "set": "JOKER"},
                    )
                )
            elif it.set == "PLANET":
                val = V.planet_value(it.key)
                cands.append(
                    Action(
                        "pack",
                        [("pack", {"card": i})],
                        f"take {it.key}",
                        {"value": val, "item": it.key, "set": "PLANET"},
                    )
                )
            elif it.set in ("TAROT", "SPECTRAL"):
                plan = use_plan(
                    it.key, run, ms, fl, V, hand=run.hand, in_consumables=False
                )
                if plan is None:
                    continue
                tg, val = plan
                params = {"card": i}
                if tg:
                    params["targets"] = tg
                cands.append(
                    Action(
                        "pack",
                        [("pack", params)],
                        f"take {it.key} {tg or ''}",
                        {"value": val, "item": it.key, "set": it.set},
                    )
                )
            else:
                val = self.playing_card_value(it, ms, fl)
                cands.append(
                    Action(
                        "pack",
                        [("pack", {"card": i})],
                        f"take card {it.label} {it.key}",
                        {"value": val, "item": it.key, "set": it.set},
                    )
                )
        return cands

    # ---- jokers: contribution and order ---------------------------------------------------
    def contrib(self, run, V: Valuer) -> list[float]:
        key = tuple((j.key, j.effect) for j in run.jokers)
        c = self._contrib_cache.get(key)
        if c is None:
            c = V.joker_contrib()
            self._contrib_cache = {key: c}
        return c

    def order_total(self, run, V: Valuer):
        """perm -> mean log1p score of the current jokers in that order, over the
        best plays of 10 sampled hands. Memoised per evaluator and run context, so
        order_gain and the wide generator's rearranges (legal.py) score each order
        once per decision instead of once each."""
        jokers = run.jokers
        hs = max(1, V.base_hs)
        key = (
            hs,
            repr(list(jokers)),
            repr(sorted(run.hands.items())),
            run.joker_limit,
            tuple(sorted(run.used_vouchers)),
            run.money,
            run.deck_name,
        )
        if self._oe_ev is not V.ev or self._oe_key != key:
            ctx0 = Ctx(
                jokers=list(jokers),
                hands=run.hands,
                joker_limit=run.joker_limit,
                used_vouchers=run.used_vouchers,
                money=run.money,
                deck_name=run.deck_name,
            )
            plays = []
            for pile in V.ev.piles[:10]:
                cards = list(pile[:hs])
                b = ctx0.best_fast(cards, 2, 1, 40)
                sel = set(b.idx)
                plays.append(
                    (
                        [cards[i] for i in b.idx],
                        [c for i, c in enumerate(cards) if i not in sel],
                    )
                )
            self._oe_ev, self._oe_key = V.ev, key
            self._oe_memo = {"plays": plays}
        memo = self._oe_memo
        plays = memo["plays"]

        def total(perm) -> float:
            perm = tuple(perm)
            v = memo.get(perm)
            if v is None:
                ctx = Ctx(
                    jokers=[jokers[i] for i in perm],
                    hands=run.hands,
                    joker_limit=run.joker_limit,
                    used_vouchers=run.used_vouchers,
                    money=run.money,
                    deck_name=run.deck_name,
                )
                v = sum(
                    math.log1p(ctx.score(p, h, 2, 1, 40)[0]) for p, h in plays
                ) / max(1, len(plays))
                memo[perm] = v
            return v

        return total

    def order_gain(self, run, V: Valuer) -> tuple[tuple[int, ...], float] | None:
        jokers = run.jokers
        n = len(jokers)
        if n < 2 or run.boss_name == "Amber Acorn":
            return None
        keys = [j.key for j in jokers]
        if not (set(keys) & X_KEYS) and not any(
            j.edition == "POLYCHROME" for j in jokers
        ):
            return None
        sig = tuple((j.key, j.effect, j.edition) for j in jokers)
        if sig in self._order_cache:
            res = self._order_cache[sig]
            return res
        total = self.order_total(run, V)

        cur = tuple(range(n))
        base = total(cur)
        best, bv = cur, base
        if n <= 5:
            for perm in itertools.permutations(range(n)):
                v = total(perm)
                if v > bv + 1e-9:
                    best, bv = perm, v
        else:
            improved = True
            perm = list(cur)
            while improved:
                improved = False
                for a in range(n):
                    for b in range(a + 1, n):
                        q = list(perm)
                        q[a], q[b] = q[b], q[a]
                        v = total(q)
                        if v > bv + 1e-9:
                            perm, bv, improved = q, v, True
            best = tuple(perm)
        gain = bv - base
        res = (best, gain) if best != cur and gain > 0.01 else None
        self._order_cache = {sig: res}
        if res is not None:
            # after rearranging, the new signature is optimal
            new_sig = tuple(sig[i] for i in best)
            self._order_cache[new_sig] = None
        return res
