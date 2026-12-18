"""Play-phase planner: choose play/discard to maximize P(clearing the blind).

1. Score every legal play at the root with the exact engine. If one clears
   the remaining requirement for sure, play it (tie-break on money: Gold
   cards / Blue seals kept in hand, Gold seals scored, Tooth/Ox penalties).
2. Otherwise generate candidates — the top plays (and "dump" variants that
   also cycle junk) and discard keep-sets (flush/straight draws, rank groups,
   top-play scoring cards, high cards) — and estimate P(clear) for each by
   Monte Carlo: our own shuffles of the unordered unseen multiset, common
   random numbers across candidates, successive halving under a time budget,
   and `sim.rollout` for the rest of the round.

Boss rules: Psychic (5 cards), Eye/Mouth (hand-type bans via the engine's
`debuffed` + rollout type sets), Needle/Water/Manacle (through the counts),
Hook (2 random held cards discarded after each play), Serpent (always draw 3),
Pillar/Club/Goad/Head/Window/Plant/Verdant (debuff flags of hand and deck
cards), Arm (penalty on levelled hands), Ox (money penalty), Tooth ($1/card),
face-down cards (masked; treated as unknown at the root).
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

from balatro_rl.poker import all_subsets
from balatro_rl.scoring import score_run
from balatro_rl.sim import (
    SUITS,
    Ctx,
    RoundState,
    UnseenStats,
    cval,
    default_action,
    hold_value,
    keep_options,
    rollout,
)
from balatro_rl.state import PlayingCard, Run

PRIOR_BONUS = 0.0  # P(clear) units; 0.01 lost the paired A/B (ab_prior_*), so off

SUIT_JOKERS = {
    "j_lusty_joker": "H",
    "j_greedy_joker": "D",
    "j_wrathful_joker": "S",
    "j_gluttenous_joker": "C",
    "j_bloodstone": "H",
    "j_arrowhead": "S",
    "j_onyx_agate": "C",
    "j_rough_gem": "D",
}


@dataclass
class PlayCand:
    kind: str  # 'play' | 'discard'
    idx: tuple[int, ...]  # hand indices to send (forced card excluded)
    label: str
    score: float = 0.0  # expected immediate score (plays)
    score_min: float = 0.0
    hand_name: str = ""
    certain: bool = False  # clears the blind for sure
    money: float = 0.0  # money tie-break ($)
    value: float = 0.0
    p_clear: float = 0.0
    progress: float = 0.0
    n: int = 0
    _wins: list = field(default_factory=list, repr=False)
    _hl: list = field(default_factory=list, repr=False)
    _prog: list = field(default_factory=list, repr=False)
    _scores: list = field(default_factory=list, repr=False)

    def features(self) -> dict:
        return {
            "kind": self.kind,
            "n_cards": len(self.idx),
            "score": round(self.score, 1),
            "hand": self.hand_name,
            "certain": self.certain,
            "p_clear": round(self.p_clear, 4),
            "progress": round(self.progress, 4),
            "money": round(self.money, 2),
            "n_mc": self.n,
            "value": round(self.value, 5),
            "mode": getattr(
                self, "mode", "mc" if self.n else ("win" if self.certain else "")
            ),
            "prior": bool(getattr(self, "prior", False)),
        }


def ctx_from_run(run: Run) -> Ctx:
    boss = run.boss_name
    if boss is not None and run.has_joker("j_chicot"):
        boss = None
    steel = any(c.enhancement == "STEEL" for c in run.hand) or any(
        c.enhancement == "STEEL" for c in run.unseen_cards
    )
    return Ctx(
        jokers=list(run.jokers),
        hands=run.hands,
        joker_limit=run.joker_limit,
        consumables=list(run.consumables),
        used_vouchers=run.used_vouchers,
        boss=boss,
        money=run.money,
        deck_name=run.deck_name,
        hand_size=run.hand_limit,
        held_steel_possible=steel,
    )


def main_suit(run: Run) -> str:
    cnt = {s: 0.0 for s in SUITS}
    for c in list(run.hand) + list(run.unseen_cards):
        if c.known and not c.is_stone and not c.is_wild and c.suit in cnt:
            cnt[c.suit] += 1
    for j in run.jokers:
        s = SUIT_JOKERS.get(j.key)
        if s:
            cnt[s] += 6
    return max(cnt, key=lambda s: cnt[s])


def most_played_hands(run: Run) -> set[str]:
    best = -1
    names: set[str] = set()
    for name, h in run.hands.items():
        p = h.played - h.played_this_round
        if p > best:
            best, names = p, {name}
        elif p == best:
            names.add(name)
    return names


class Planner:
    def __init__(
        self,
        budget: float = 0.8,
        seed: int | None = None,
        prior_bonus: float | None = None,
        hl_weight: float = 0.003,
    ):
        self.budget = budget
        self.prior_bonus = PRIOR_BONUS if prior_bonus is None else prior_bonus
        self.hl_weight = hl_weight
        self.rng = random.Random(seed)
        self.last_stats: dict = {}

    # ------------------------------------------------------------------
    def root(self, run: Run) -> dict[tuple[int, ...], PlayCand]:
        """Only step 1 of plan: every legal play scored exactly, keyed by full
        hand indices, in last_root (what legal.WideGenerator reads), without the
        budgeted search. For decisions whose planner values are never shown
        (heuristic dropout)."""
        self.last_root = {}
        self._root_plays(run, ctx_from_run(run))
        return self.last_root

    def plan(self, run: Run) -> list[PlayCand]:
        t0 = time.perf_counter()
        # every legal play scored exactly at the root, keyed by full hand
        # indices (forced card included); read by legal.WideGenerator
        self.last_root: dict[tuple[int, ...], PlayCand] = {}
        ctx = ctx_from_run(run)
        plays = self._root_plays(run, ctx)
        if not plays:
            return []
        return self._search(run, ctx, plays, t0)

    def _root_plays(self, run: Run, ctx) -> dict[tuple[int, ...], PlayCand]:
        """Step 1: exact root plays (sets last_root)."""
        hand = run.hand
        n = len(hand)
        forced = [i for i, c in enumerate(hand) if c.forced]
        known = [i for i, c in enumerate(hand) if c.known]
        hidden = [i for i, c in enumerate(hand) if not c.known]
        limit = max(1, run.highlighted_limit)
        boss = ctx.boss
        ox_names = most_played_hands(run) if boss == "The Ox" else set()

        # ---- 1. exact root plays ----------------------------------------
        plays: dict[tuple[int, ...], PlayCand] = {}
        subsets = []
        for sub in all_subsets(len(known), limit):
            idx = tuple(sorted({known[i] for i in sub} | set(forced)))
            if len(idx) <= limit:
                subsets.append(idx)
        if ctx.psychic:
            padded = []
            for idx in subsets:
                if len(idx) < 5 and len(idx) + len(hidden) >= 5:
                    idx = tuple(sorted(idx + tuple(hidden[: 5 - len(idx)])))
                padded.append(idx)
            subsets = padded
        if not subsets:
            subsets = (
                [tuple(range(min(n, limit if not ctx.psychic else 5)))] if n else []
            )
        for idx in set(subsets):
            r = score_run(run, list(idx))
            pc = PlayCand(
                kind="play",
                idx=tuple(i for i in idx if i not in forced),
                label="",
                score=float(r.exp) if not r.debuffed else 0.0,
                score_min=float(r.min) if not r.debuffed else 0.0,
                hand_name=r.hand_name,
            )
            pc._full = idx  # type: ignore[attr-defined]
            if any(not hand[i].known for i in idx):
                pc.blind = True  # type: ignore[attr-defined]  # scored per sample
            pc.money = self._play_money(run, idx, r, ox_names)
            pc.label = f"play {r.hand_name} {int(pc.score)}"
            plays[idx] = pc
        self.last_root = plays
        return plays

    def _search(self, run: Run, ctx, plays: dict, t0: float) -> list[PlayCand]:
        """Steps 2 on: immediate wins, then the budgeted search."""
        blind = run.current_blind
        need = float((blind.score if blind else 0) - run.round.chips)
        hand = run.hand
        n = len(hand)
        forced = [i for i, c in enumerate(hand) if c.forced]
        known = [i for i, c in enumerate(hand) if c.known]
        hidden = [i for i, c in enumerate(hand) if not c.known]
        limit = max(1, run.highlighted_limit)
        boss = ctx.boss
        ranked = sorted(plays.values(), key=lambda p: -p.score)
        best = ranked[0]

        # ---- 2. immediate win ---------------------------------------------
        winners = [
            p for p in ranked if p.score_min >= need and not getattr(p, "blind", False)
        ]
        likely = [
            p for p in ranked if p.score >= need and not getattr(p, "blind", False)
        ]
        if winners or (
            likely and (run.round.hands_left <= 1 or run.round.discards_left == 0)
        ):
            pool = winners or likely
            for p in pool:
                p.certain = bool(winners)
                p.p_clear = 1.0 if winners else 0.7
                # prefer money, then fewer cards played, then score
                p.value = (
                    p.p_clear + 0.004 * p.money - 0.0001 * len(p.idx) + 1e-9 * p.score
                )
            others = [p for p in ranked if p not in pool][:3]
            for p in others:
                p.value = 0.5 * min(1.0, p.score / max(need, 1)) * 0.9
                p.p_clear = 0.0
            out = sorted(pool, key=lambda p: -p.value)[:6] + others
            self.last_stats = {"mode": "win", "ms": (time.perf_counter() - t0) * 1000}
            return out

        hands_left = run.round.hands_left
        discards_left = run.round.discards_left

        # ---- 3. candidates --------------------------------------------------
        cands: list[PlayCand] = []
        seen_play_types = {}
        for p in ranked:
            key = (p.hand_name, round(p.score))
            if key in seen_play_types:
                continue
            seen_play_types[key] = p
            cands.append(p)
            if len(cands) >= 5:
                break
        # dump variants: same scoring core, also cycle the weakest cards
        if not ctx.psychic:
            for p in list(cands[:3]):
                full = p._full  # type: ignore[attr-defined]
                if len(full) >= limit:
                    continue
                rest = [i for i in range(n) if i not in full]
                rest.sort(
                    key=lambda i: (hand[i].known, cval(hand[i]) + hold_value(hand[i]))
                )
                add = rest[: limit - len(full)]
                idx = tuple(sorted(full + tuple(add)))
                q = plays.get(idx)
                if q is None and not any(not hand[i].known for i in add):
                    continue
                if q is None:
                    # padded with face-down cards: scored per Monte Carlo
                    # sample once their identity is drawn
                    q = PlayCand(
                        "play",
                        tuple(i for i in idx if i not in forced),
                        "",
                        p.score,
                        p.score_min,
                        p.hand_name,
                    )
                    q._full = idx  # type: ignore[attr-defined]
                    q.money = p.money
                    q.blind = True  # type: ignore[attr-defined]
                if q.score + 1e-9 >= p.score and q not in cands:
                    q.label = f"play {q.hand_name} {int(q.score)} +dump{len(add)}"
                    cands.append(q)
        if hidden and not ctx.psychic:
            # blind plays: face-down cards may complete hands (The Mark only
            # flips face cards, so they are J/Q/K there)
            seen_full = {getattr(c, "_full", None) for c in cands}
            bases = [c._full for c in cands[:2] if getattr(c, "_full", None)]  # type: ignore[attr-defined]
            bases.append(tuple(forced))
            for full in bases:
                room = limit - len(full)
                if room <= 0:
                    continue
                idx = tuple(sorted(tuple(full) + tuple(hidden[:room])))
                if idx in seen_full:
                    continue
                seen_full.add(idx)
                base = plays.get(tuple(full))
                q = PlayCand(
                    "play",
                    tuple(i for i in idx if i not in forced),
                    "",
                    base.score if base else 0.0,
                    0.0,
                    base.hand_name if base else "High Card",
                )
                q._full = idx  # type: ignore[attr-defined]
                q.blind = True  # type: ignore[attr-defined]
                q.label = f"blind play {len(idx) - len(full)} face-down + {len(full)}"
                cands.append(q)
        msuit = main_suit(run)
        if discards_left > 0 and n > 0:
            unseen = run.unseen_cards
            us = UnseenStats.of(unseen)
            max_disc = limit - (1 if forced else 0)
            keeps = keep_options(
                hand,
                ctx,
                us,
                discards_left,
                msuit,
                max_discard=max_disc,
                made_score=best.score,
                exhaustive=True,
            )
            keep_sets = [(tuple(k.keep), k.label) for k in keeps]
            for p in cands[:3]:
                full = p._full  # type: ignore[attr-defined]
                r = score_run(run, list(full))
                core = tuple(full[i] for i in r.scoring) if r.scoring else full
                keep_sets.append((tuple(sorted(core)), f"keep_{p.hand_name}"))
            seen_d = set()
            for keep, lab in keep_sets:
                disc = self._discard_for(hand, set(keep), forced, max_disc)
                if not disc or disc in seen_d:
                    continue
                seen_d.add(disc)
                cands.append(PlayCand("discard", disc, f"discard {len(disc)} ({lab})"))

        # the rollout policy's own action gets a prior bonus: the MC can't
        # resolve small risks near P=1, and tie-breaks (hands left = $) must
        # not push it into burning discards on long-shot draws
        prior = None
        if ctx.psychic is False and not hidden:
            kind, pidx = default_action(
                ctx,
                list(hand),
                run.unseen_cards,
                hands_left,
                discards_left,
                need,
                msuit,
                run.deck_size,
            )
            full_idx = (
                tuple(sorted(set(pidx) | set(forced)))
                if kind == "play"
                else tuple(sorted(pidx))
            )
            for p in cands:
                if p.kind == kind and (
                    getattr(p, "_full", None) == full_idx
                    if kind == "play"
                    else p.idx == tuple(i for i in full_idx if i not in forced)
                ):
                    prior = p
                    break
            if prior is None and kind == "discard":
                disc = tuple(i for i in full_idx if i not in forced)
                if disc:
                    prior = PlayCand(
                        "discard", disc, f"discard {len(disc)} (rollout policy)"
                    )
                    cands.append(prior)
            elif prior is None and kind == "play":
                q = plays.get(full_idx)
                if q is not None:
                    prior = q
                    cands.append(q)

        # ---- 4. Monte Carlo ----------------------------------------------------
        for p in cands:
            if p.kind == "play":
                p.p_clear = 0.0
        if len(cands) == 1:
            cands[0].value = 0.0
            return cands
        if best.score * hands_left >= 2.5 * need and hands_left >= 2:
            # comfortable: just play the best hand
            for p in cands:
                p.p_clear = 0.99 if p is best else 0.5
                p.value = p.p_clear + 0.004 * p.money
                p.mode = "comfortable"  # type: ignore[attr-defined]
            self.last_stats = {
                "mode": "comfortable",
                "ms": (time.perf_counter() - t0) * 1000,
            }
            return sorted(cands, key=lambda p: -p.value)
        deadline = t0 + self.budget
        unseen = list(run.unseen_cards)
        piles = []
        alive = list(cands)
        schedule = [8, 16, 24, 48]
        done_n = 0
        for stage, add in enumerate(schedule):
            target = done_n + add
            while len(piles) < target:
                pile = list(unseen)
                self.rng.shuffle(pile)
                piles.append(pile)
            for p in alive:
                for k in range(p.n, target):
                    self._simulate(run, ctx, p, piles[k], need, forced, msuit)
                    p.n += 1
                    if time.perf_counter() > deadline and p.n >= 4:
                        break
            done_n = target
            for p in alive:
                self._value(p, need)
            alive.sort(key=lambda p: -p.value)
            if time.perf_counter() > deadline:
                break
            keep_n = max(2, len(alive) // 2) if stage == 0 else max(2, len(alive) // 2)
            # stop early when the leader is clear
            if (
                len(alive) >= 2
                and alive[0].n >= 8
                and alive[0].value - alive[1].value > 0.25
            ):
                alive = alive[:1]
                break
            alive = alive[:keep_n]
            if len(alive) == 1:
                break
        for p in cands:
            self._value(p, need)
            # candidates eliminated early keep their (noisier) estimate but
            # rank below the survivors
            if p not in alive:
                p.value -= 1e-3
            if p is prior and self.prior_bonus:
                p.value += self.prior_bonus
                p.prior = True  # type: ignore[attr-defined]
        self.last_stats = {
            "mode": "mc",
            "ms": (time.perf_counter() - t0) * 1000,
            "cands": len(cands),
            "samples": sum(p.n for p in cands),
            "engine_calls": ctx.calls,
            "cache_hits": ctx.hits,
        }
        return sorted(cands, key=lambda p: -p.value)

    # ------------------------------------------------------------------
    @staticmethod
    def _discard_for(
        hand, keep: set[int], forced: list[int], max_disc: int
    ) -> tuple[int, ...]:
        rest = [i for i in range(len(hand)) if i not in keep and i not in forced]
        # discard face-down / low cards first, keep Steel/Gold if possible
        rest.sort(key=lambda i: (hand[i].known, cval(hand[i]) + hold_value(hand[i])))
        return tuple(sorted(rest[:max_disc]))

    @staticmethod
    def _play_money(run: Run, idx, r, ox_names) -> float:
        sel = set(idx)
        m = 0.0
        for i, c in enumerate(run.hand):
            if i in sel:
                continue
            if c.enhancement == "GOLD" and not c.debuff:
                m += 3
            if c.seal == "BLUE" and not c.debuff:
                m += 2
        for k in r.scoring:
            c = run.hand[sorted(idx)[k]] if k < len(idx) else None
            if c is not None and c.seal == "GOLD" and not c.debuff:
                m += 3
        boss = run.boss_name
        if boss == "The Tooth" and not run.has_joker("j_chicot"):
            m -= len(idx)
        if (
            boss == "The Ox"
            and r.hand_name in ox_names
            and not run.has_joker("j_chicot")
        ):
            m -= min(run.money, 30)
        if boss == "The Arm" and not run.has_joker("j_chicot"):
            lv = run.hands.get(r.hand_name)
            if lv is not None and lv.level > 1:
                m -= 4
        return m

    def _simulate(self, run, ctx: Ctx, p: PlayCand, pile0, need, forced, msuit) -> None:
        pile = list(pile0)
        hand = list(run.hand)
        # resolve face-down hand cards from this sample (The Mark only flips
        # face cards, so draw those from the faces among the unseen)
        mark = run.boss_name == "The Mark" and not run.has_joker("j_pareidolia")
        for i, c in enumerate(hand):
            if not c.known:
                j = len(pile) - 1
                if mark:
                    while j >= 0 and not (
                        pile[j].rank in ("J", "Q", "K") and not pile[j].is_stone
                    ):
                        j -= 1
                    if j < 0:
                        j = len(pile) - 1
                hand[i] = pile.pop(j)
        boss = ctx.boss
        serpent = boss == "The Serpent"
        hook = boss == "The Hook"
        h = run.round.hands_left
        d = run.round.discards_left
        ptr = ctx.base_ptr
        removed = set(p.idx) | set(forced)
        rest = [c for i, c in enumerate(hand) if i not in removed]
        prog = 0.0
        if p.kind == "play":
            score = p.score
            name = p.hand_name
            if getattr(p, "blind", False):
                full = p._full  # type: ignore[attr-defined]
                sel = set(full)
                played = [hand[i] for i in sorted(full)]
                held = [c for i, c in enumerate(hand) if i not in sel]
                score, name, deb, _ = ctx.score(played, held, h, d, run.deck_size, ptr)
                if deb:
                    score = 0.0
                p._scores.append(score)  # type: ignore[attr-defined]
            prog = score
            need2 = need - score
            h -= 1
            ptr = ptr | {name}
            if need2 <= 0:
                p._wins.append(1.0)
                p._hl.append(h)
                p._prog.append(1.0)
                return
            if h <= 0:
                p._wins.append(0.0)
                p._hl.append(0)
                p._prog.append(min(1.0, prog / max(need, 1)))
                return
            if hook and rest:
                k = min(2, len(rest))
                gone = set(self.rng.sample(range(len(rest)), k))
                rest = [c for i, c in enumerate(rest) if i not in gone]
                n_draw = len(removed) + k
            else:
                n_draw = len(removed)
        else:
            need2 = need
            d -= 1
            n_draw = len(removed)
        if serpent:
            n_draw = 3
        st = RoundState(
            hand=rest + pile[:n_draw],
            pile=pile[n_draw:],
            hands_left=h,
            discards_left=d,
            need=need2,
            ptr=ptr,
            hand_size=run.hand_limit,
        )
        ok, hl, tot = rollout(ctx, st, self.rng, msuit, serpent=serpent, hook=hook)
        p._wins.append(1.0 if ok else 0.0)
        p._hl.append(hl if ok else 0)
        p._prog.append(min(1.0, (prog + tot) / max(need, 1)))

    def _value(self, p: PlayCand, need: float) -> None:
        if not p._wins:
            p.value = -1.0
            return
        k = len(p._wins)
        if p._scores:
            p.score = sum(p._scores) / len(p._scores)
        p.p_clear = sum(p._wins) / k
        p.progress = sum(p._prog) / k
        hl = sum(p._hl) / k
        p.value = p.p_clear + self.hl_weight * hl + 0.02 * p.progress + 0.004 * p.money


def simple_unseen(run: Run) -> list[PlayingCard]:
    return list(run.unseen_cards)
