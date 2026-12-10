"""Fair feature encoding of a decision for the policy network.

Input is exactly what the decision logs store (so behaviour cloning on old
logs and online play use the same code): the phase, the state summary
`actions.summarize(run)` (deck as unordered counts, hidden cards masked as
"??", no seed), the candidate list in `Action.to_json()` form and the
decision `info` (expert diagnostics such as the shop's build strength).

`featurize(...) -> dict` of numpy arrays for one decision:

- g    float32[G_DIM]          global state (phase, ante, money, blinds,
                               hand levels, vouchers, deck composition, ...)
- gid  int64[4]                tokens: boss, small-blind tag, big-blind tag,
                               current blind
- jid  int64[J], jx f32[J, JX] owned jokers (key token + edition, sell value,
                               parsed live effect values, position)
- sid  int64[S]                held consumables (tokens)
- cid  int64[K, 2], cx f32[K, CX]  candidates: item token, secondary token
                               (sold joker / used consumable), numeric
                               features incl. the expert's value and its gap
                               to the best candidate of this decision

`collate(list_of_feats)` pads into a batch (masks for J, S, K).
"""

from __future__ import annotations

import math
import re

import numpy as np

from balatro_rl.scoring import PLANET_HAND, parse_joker_value
from balatro_rl.state import HAND_NAMES, RANKS, SUITS
from balatro_rl.vocab import INDEX, blind_tok, tag_tok, tok

PHASES = (
    "BLIND_SELECT",
    "SELECTING_HAND",
    "SHOP",
    "SMODS_BOOSTER_OPENED",
    "ROUND_EVAL",
)
KINDS = (
    "play",
    "discard",
    "use",
    "sell",
    "buy",
    "swap",
    "reroll",
    "leave",
    "pack",
    "skip_pack",
    "select",
    "skip",
    "cash_out",
    "rearrange",
)
SETS = (
    "JOKER",
    "PLANET",
    "TAROT",
    "SPECTRAL",
    "VOUCHER",
    "BOOSTER",
    "DEFAULT",
    "ENHANCED",
)
STATUSES = ("SELECT", "CURRENT", "UPCOMING", "DEFEATED", "SKIPPED")
BLIND_TYPES = ("SMALL", "BIG", "BOSS")
ENHANCEMENTS = ("BONUS", "MULT", "WILD", "GLASS", "STEEL", "STONE", "GOLD", "LUCKY")
EDITIONS = ("FOIL", "HOLO", "POLYCHROME", "NEGATIVE")
SEALS = ("RED", "BLUE", "GOLD", "PURPLE")
DECKS = (
    "RED",
    "BLUE",
    "YELLOW",
    "GREEN",
    "BLACK",
    "MAGIC",
    "NEBULA",
    "GHOST",
    "ABANDONED",
    "CHECKERED",
    "ZODIAC",
    "PAINTED",
    "ANAGLYPH",
    "PLASMA",
    "ERRATIC",
)
VOUCHERS = tuple(k for k in INDEX if k.startswith("v_"))
HAND_IDX = {h: i for i, h in enumerate(HAND_NAMES)}
RANK_IDX = {r: i for i, r in enumerate(RANKS)}
SUIT_IDX = {s: i for i, s in enumerate(SUITS)}

_CARD_RE = re.compile(
    r"^(?P<r>[2-9TJQKA])(?P<s>[HDCS])(?:\+(?P<e>[A-Z]+))?(?:~(?P<ed>[A-Z]+))?(?:#(?P<se>[A-Z]+))?(?P<d>!)?$"
)


def _onehot(n: int, i: int | None) -> list[float]:
    v = [0.0] * n
    if i is not None and 0 <= i < n:
        v[i] = 1.0
    return v


def _idx(seq, x) -> int | None:
    try:
        return seq.index(x)
    except ValueError:
        return None


def _l(x: float, scale: float = 1.0) -> float:
    """Signed log1p, scaled."""
    x = float(x or 0.0)
    return math.copysign(math.log1p(abs(x)), x) / scale


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else min(x, hi)


# ---------------------------------------------------------------------------
# deck / hand composition from card strings ("KD+GLASS~FOIL#RED!", "??")
# ---------------------------------------------------------------------------

COMP_DIM = (
    13 + 4 + 8 + 4 + 4 + 3
)  # ranks, suits, enh, editions, seals, (debuff, unknown, total)


def composition(cards: dict[str, int] | list[str]) -> list[float]:
    items = cards.items() if isinstance(cards, dict) else ((c, 1) for c in cards)
    rank = [0.0] * 13
    suit = [0.0] * 4
    enh = [0.0] * 8
    ed = [0.0] * 4
    seal = [0.0] * 4
    debuff = unknown = total = 0.0
    for s, n in items:
        total += n
        m = _CARD_RE.match(s)
        if not m:
            unknown += n
            continue
        e = m.group("e")
        if e != "STONE":
            rank[RANK_IDX[m.group("r")]] += n
            if e == "WILD":
                for k in range(4):
                    suit[k] += n
            else:
                suit[SUIT_IDX[m.group("s")]] += n
        if e in ENHANCEMENTS:
            enh[ENHANCEMENTS.index(e)] += n
        if m.group("ed") in EDITIONS:
            ed[EDITIONS.index(m.group("ed"))] += n
        if m.group("se") in SEALS:
            seal[SEALS.index(m.group("se"))] += n
        if m.group("d"):
            debuff += n
    return (
        [x / 4.0 for x in rank]
        + [x / 13.0 for x in suit]
        + [x / 4.0 for x in enh]
        + [x / 2.0 for x in ed]
        + [x / 2.0 for x in seal]
        + [debuff / 26.0, unknown / 4.0, total / 52.0]
    )


# ---------------------------------------------------------------------------
# global state
# ---------------------------------------------------------------------------


def _passed_blinds(s: dict) -> int:
    """Blinds already behind us (beaten or skipped): progress in [0, 24]."""
    ante = int(s.get("ante") or 1)
    done = 0
    for k in ("small", "big", "boss"):
        b = (s.get("blinds") or {}).get(k) or {}
        if b.get("status") in ("DEFEATED", "SKIPPED"):
            done += 1
    if done == 3:  # boss beaten: the next ante's blinds are not shown yet
        done = 0
        ante += 1
    return max(0, (ante - 1) * 3 + done)


def progress(s: dict) -> float:
    return min(24, _passed_blinds(s)) / 24.0


def global_features(phase: str, s: dict, info: dict) -> list[float]:
    f: list[float] = []
    f += _onehot(len(PHASES), _idx(PHASES, phase))
    ante = int(s.get("ante") or 0)
    money = float(s.get("money") or 0)
    f += [
        ante / 8.0,
        float(s.get("round") or 0) / 24.0,
        progress(s),
        _clip(money / 25.0, -1.0, 4.0),
        _l(max(money, 0.0), 4.0),
        min(money, 25.0) / 25.0,
        float(s.get("hands_left") or 0) / 4.0,
        float(s.get("discards_left") or 0) / 4.0,
        float(s.get("hand_limit") or 8) / 8.0,
        len(s.get("jokers") or []) / 5.0,
        float(s.get("joker_limit") or 5) / 5.0,
        len(s.get("consumables") or []) / 2.0,
        float(s.get("consumable_limit") or 2) / 2.0,
        float(s.get("reroll_cost") or 5) / 10.0,
    ]
    blinds = s.get("blinds") or {}
    for k in ("small", "big", "boss"):
        b = blinds.get(k) or {}
        f += [_l(b.get("score") or 0, 12.0)]
        f += _onehot(len(STATUSES), _idx(STATUSES, b.get("status")))
    cur = s.get("blind") or {}
    score = float(cur.get("score") or 0)
    chips = float(s.get("chips") or 0)
    f += _onehot(len(BLIND_TYPES), _idx(BLIND_TYPES, cur.get("type")))
    f += [
        _l(score, 12.0),
        _clip(chips / score, 0.0, 2.0) if score > 0 else 0.0,
        _l(max(score - chips, 0.0), 12.0),
    ]
    levels = s.get("levels") or {}
    for h in HAND_NAMES:
        lv = levels.get(h) or [1, 0, 0, 0, 0]
        f += [
            (float(lv[0]) - 1.0) / 5.0,
            _l(lv[1], 6.0),
            _l(lv[2], 4.0),
            _l(lv[3], 3.0),
            float(lv[4] or 0) / 2.0,
        ]
    used = set(s.get("vouchers") or [])
    f += [1.0 if v in used else 0.0 for v in VOUCHERS]
    f += composition(s.get("unseen") or {})
    f += composition(s.get("hand") or [])
    base = info.get("base") if isinstance(info, dict) else None
    f += [1.0 if base is not None else 0.0, _clip(float(base or 0.0) / 5.0, -2.0, 4.0)]
    main = info.get("main") if isinstance(info, dict) else None
    f += _onehot(len(HAND_NAMES), HAND_IDX.get(main))
    f += _onehot(len(DECKS), _idx(DECKS, s.get("deck_name")))
    return f


G_DIM = len(global_features("SHOP", {}, {}))

# ---------------------------------------------------------------------------
# feature version 2: build strength (expert's simulated round totals vs the
# upcoming requirements) + candidate structure flags
# ---------------------------------------------------------------------------

STRENGTH_DIM = 12


def strength_features(info: dict) -> list[float]:
    """From info["st"] (Expert.strength_info): [mlog - log q] x4 (next blind,
    this ante's boss, next ante's boss, ante-8 boss), P(total >= q) x5 (+ x6
    Violet Vessel), sd of log totals, log best hand - log boss."""
    st = info.get("st") if isinstance(info, dict) else None
    if not isinstance(st, (list, tuple)) or len(st) != STRENGTH_DIM - 1:
        return [0.0] * STRENGTH_DIM
    rel = [_clip(float(x) / 3.0, -3.0, 3.0) for x in st[:4]]
    ps = [_clip(float(x), 0.0, 1.0) for x in st[4:9]]
    return (
        [1.0]
        + rel
        + ps
        + [_clip(float(st[9]), 0.0, 3.0), _clip(float(st[10]) / 3.0, -3.0, 3.0)]
    )


G_DIM_V = {1: G_DIM, 2: G_DIM + STRENGTH_DIM, 3: G_DIM}


def global_tokens(s: dict) -> list[int]:
    blinds = s.get("blinds") or {}
    cur = s.get("blind") or {}
    return [
        blind_tok((blinds.get("boss") or {}).get("name")),
        tag_tok((blinds.get("small") or {}).get("tag")),
        tag_tok((blinds.get("big") or {}).get("tag")),
        blind_tok(cur.get("name")),
    ]


# ---------------------------------------------------------------------------
# jokers / consumables
# ---------------------------------------------------------------------------

JX_DIM = 4 + 4 + 6


def joker_features(s: dict) -> tuple[list[int], list[list[float]]]:
    ids, xs = [], []
    jokers = s.get("jokers") or []
    for pos, j in enumerate(jokers):
        key = j.get("key") or ""
        ids.append(tok(key))
        val = parse_joker_value(key, j.get("effect") or "")
        mult = val.get("mult")
        chips = val.get("chips")
        x = val.get("x")
        other = [
            v
            for k, v in val.items()
            if k not in ("mult", "chips", "x") and isinstance(v, (int, float))
        ]
        xs.append(
            _onehot(4, _idx(EDITIONS, j.get("edition")))
            + [
                float(j.get("sell") or 0) / 5.0,
                1.0 if j.get("eternal") else 0.0,
                1.0 if j.get("debuff") else 0.0,
                pos / 5.0,
            ]
            + [
                1.0 if val else 0.0,
                _l(mult, 4.0) if mult is not None else 0.0,
                _l(chips, 6.0) if chips is not None else 0.0,
                _clip(float(x) - 1.0, -1.0, 8.0) / 2.0 if x is not None else 0.0,
                _l(other[0], 4.0) if other else 0.0,
                len(val) / 3.0,
            ]
        )
    return ids, xs


def consumable_tokens(s: dict) -> list[int]:
    return [tok(c.get("key")) for c in (s.get("consumables") or [])]


# ---------------------------------------------------------------------------
# candidates
# ---------------------------------------------------------------------------

CX_DIM = len(KINDS) + len(SETS) + 1 + 13 + 12 + len(HAND_NAMES)
CAND2_DIM = 4
# v3 (ADR 0003): v1 columns + scored / planner-evaluated flags, number of
# scored candidates, card-set summaries of the chosen and the remaining hand
# cards (composition() each)
CAND3_DIM = 3 + 2 * COMP_DIM
CX_DIM_V = {1: CX_DIM, 2: CX_DIM + CAND2_DIM, 3: CX_DIM + CAND3_DIM}
_X_JOKERS = frozenset(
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
        "j_baseball",
        "j_ancient",
        "j_idol",
        "j_photograph",
        "j_triboulet",
        "j_bloodstone",
        "j_baron",
    ]
)
_SCALING = frozenset(
    [
        "j_green_joker",
        "j_ride_the_bus",
        "j_runner",
        "j_square",
        "j_wee",
        "j_constellation",
        "j_hologram",
        "j_vampire",
        "j_obelisk",
        "j_lucky_cat",
        "j_campfire",
        "j_yorick",
        "j_flash",
        "j_red_card",
        "j_fortune_teller",
        "j_trousers",
        "j_madness",
        "j_castle",
        "j_hiker",
        "j_glass",
        "j_throwback",
        "j_caino",
    ]
)


def candidate_extra(c: dict, main: str | None) -> list[float]:
    """v2 candidate flags: xMult joker, scaling joker (bought; -1 if sold by a
    swap), planet of the main hand, any planet."""
    f = c.get("f") or {}
    item = f.get("item") or f.get("key") or ""
    sold = f.get("sell") if isinstance(f.get("sell"), str) else ""
    x = (1.0 if item in _X_JOKERS else 0.0) - (1.0 if sold in _X_JOKERS else 0.0)
    sc = (1.0 if item in _SCALING else 0.0) - (1.0 if sold in _SCALING else 0.0)
    hand = PLANET_HAND.get(item)
    return [
        x,
        sc,
        1.0 if hand is not None and hand == main else 0.0,
        1.0 if hand is not None else 0.0,
    ]


_SELL_RE = re.compile(r"^sell ([a-z]_[a-z0-9_]+)")
_USE_RE = re.compile(r"^use ([a-z]_[a-z0-9_]+)")


def candidate_tokens(c: dict) -> tuple[int, int]:
    kind = c.get("kind")
    f = c.get("f") or {}
    label = c.get("label") or ""
    item = f.get("item")
    st = f.get("set")
    if st in ("DEFAULT", "ENHANCED"):
        t1 = INDEX["card"]
    elif item:
        t1 = tok(item)
    elif f.get("key"):
        t1 = tok(f.get("key"))
    elif kind in ("sell", "use"):
        m = (_SELL_RE if kind == "sell" else _USE_RE).match(label)
        t1 = tok(m.group(1)) if m else INDEX["none"]
    else:
        t1 = INDEX["none"]
    t2 = INDEX["none"]
    if kind == "swap":
        t2 = tok(f.get("sell")) if isinstance(f.get("sell"), str) else INDEX["none"]
        if t2 == INDEX["none"]:
            m = _SELL_RE.match(label)
            t2 = tok(m.group(1)) if m else INDEX["none"]
    elif kind == "skip":
        t1 = tag_tok(f.get("tag"))
    return t1, t2


def candidate_features(cands: list[dict]) -> tuple[list[list[int]], list[list[float]]]:
    vals = [float((c.get("f") or {}).get("value", 0.0) or 0.0) for c in cands]
    vmax = max(vals) if vals else 0.0
    order = sorted(range(len(cands)), key=lambda i: -vals[i])
    rank = [0] * len(cands)
    for r, i in enumerate(order):
        rank[i] = r
    n = len(cands)
    ids, xs = [], []
    for i, c in enumerate(cands):
        f = c.get("f") or {}
        gap = vals[i] - vmax
        ids.append(list(candidate_tokens(c)))
        x = _onehot(len(KINDS), _idx(KINDS, c.get("kind")))
        x += _onehot(len(SETS), _idx(SETS, f.get("set")))
        x += [1.0 if f.get("set") is None else 0.0]
        x += [
            _clip(vals[i], -3.0, 8.0) / 2.0,
            _clip(gap, -3.0, 0.0),
            _clip(10.0 * gap, -5.0, 0.0),
            _clip(100.0 * gap, -5.0, 0.0),
            1.0 if gap >= 0.0 else 0.0,
            rank[i] / max(1, n - 1),
            n / 20.0,
            float(f.get("cost") or 0) / 10.0,
            _clip(float(f.get("dv") or 0.0), -3.0, 3.0),
            _clip(float(f.get("util") or 0.0), -3.0, 3.0),
            _clip(float(f.get("ev") or 0.0), -3.0, 3.0),
            _clip(float(f.get("gain") or 0.0) * 10.0, -3.0, 3.0),
            _clip(float(f.get("use_value") or 0.0) * 10.0, -3.0, 3.0),
        ]
        is_pd = c.get("kind") in ("play", "discard")
        x += [
            float(f.get("p_clear") or 0.0) if is_pd else 0.0,
            _l(f.get("score") or 0.0, 12.0) if is_pd else 0.0,
            float(f.get("n_cards") or 0) / 5.0,
            float(f.get("progress") or 0.0) if is_pd else 0.0,
            float(f.get("money") or 0.0) / 10.0 if is_pd else 0.0,
            min(float(f.get("n_mc") or 0), 200.0) / 100.0,
            1.0 if f.get("certain") else 0.0,
            1.0 if f.get("prior") else 0.0,
            1.0 if f.get("mode") == "mc" else 0.0,
            1.0 if f.get("mode") == "exact" else 0.0,
            1.0 if "dump" in (c.get("label") or "") else 0.0,
            1.0 if "fallback" in (c.get("label") or "") else 0.0,
        ]
        x += _onehot(len(HAND_NAMES), HAND_IDX.get(f.get("hand")))
        xs.append(x)
    return ids, xs


# ---------------------------------------------------------------------------
# feature version 3: every legal move a candidate (ADR 0003)
# ---------------------------------------------------------------------------

# expert numbers a candidate only has when the expert scored it; blanked for
# unscored candidates and by heuristic dropout. The exact score (plays,
# discards), the hand type and a rearrange's order gain are not: every
# candidate of that kind has them.
EXPERT_KEYS = (
    "value",
    "dv",
    "util",
    "ev",
    "use_value",
    "p_clear",
    "progress",
    "money",
    "n_mc",
    "certain",
    "prior",
    "mode",
    "planner",
)
_CARD_PARAMS = {"play": "cards", "discard": "cards", "use": "cards", "pack": "targets"}


def card_sets(c: dict, hand: list[str]) -> tuple[list[str], list[str]] | None:
    """(chosen cards, cards left in hand) of a card-set move, else None."""
    calls = c.get("calls") or []
    if not calls:
        return None
    m, p = calls[0][0], (calls[0][1] or {})
    key = _CARD_PARAMS.get(m)
    idx = p.get(key) if key else None
    if not isinstance(idx, list) or not idx:
        return None
    sel = set(idx)
    chosen = [hand[i] for i in idx if 0 <= i < len(hand)]
    rest = [h for i, h in enumerate(hand) if i not in sel]
    return chosen, rest


def context_tokens(phase: str, s: dict) -> list[int]:
    """Shop items the policy can't buy now (too expensive, no slot): context
    for selling or saving (ADR 0003, point 2)."""
    if phase != "SHOP":
        return []
    money = float(s.get("money") or 0)
    free_j = int(s.get("joker_limit") or 5) - len(s.get("jokers") or [])
    free_c = int(s.get("consumable_limit") or 2) - len(s.get("consumables") or [])
    astro = any((j or {}).get("key") == "j_astronomer" for j in s.get("jokers") or [])
    out = []
    for it in s.get("shop") or []:
        st = it.get("set")
        cost = 0 if (st == "PLANET" and astro) else float(it.get("cost") or 0)
        blocked = cost > money
        if st == "JOKER" and free_j <= 0 and it.get("edition") != "NEGATIVE":
            blocked = True
        if st in ("PLANET", "TAROT", "SPECTRAL") and free_c <= 0:
            blocked = True
        if blocked:
            out.append(tok(it.get("key")))
    for k in ("shop_vouchers", "shop_packs"):
        for it in s.get(k) or []:
            if float(it.get("cost") or 0) > money:
                out.append(tok(it.get("key")))
    return out


def candidate_features_v3(
    cands: list[dict], s: dict, drop: bool = False
) -> tuple[list[list[int]], list[list[float]]]:
    """v1 columns with value / gap / rank among scored candidates only and
    log(1+K)/log(1000) in place of K/20, then [scored, planner-evaluated,
    n_scored/20] and the card-set summaries (chosen, rest of hand)."""
    eff = []
    flags = []
    for c in cands:
        f = dict(c.get("f") or {})
        sc = bool(f.get("scored")) and not drop
        pl = sc and bool(f.get("planner"))
        if not sc:
            for k in EXPERT_KEYS:
                f.pop(k, None)
        eff.append({**c, "f": f})
        flags.append((sc, pl))
    n_sc = sum(1 for sc, _ in flags if sc)
    scored_vals = [
        float(e["f"].get("value", 0.0) or 0.0) for e, (sc, _) in zip(eff, flags) if sc
    ]
    vmax = max(scored_vals) if scored_vals else 0.0
    order = sorted(scored_vals, reverse=True)
    ids, xs = candidate_features(eff)
    hand = list(s.get("hand") or [])
    n = len(cands)
    zero = [0.0] * COMP_DIM
    lk = math.log1p(n) / math.log(1000.0)
    base = len(KINDS) + len(SETS) + 1  # first value column
    for i, (e, (sc, pl)) in enumerate(zip(eff, flags)):
        x = xs[i]
        if sc:
            v = float(e["f"].get("value", 0.0) or 0.0)
            gap = v - vmax
            r = order.index(v)
            x[base + 1] = _clip(gap, -3.0, 0.0)
            x[base + 2] = _clip(10.0 * gap, -5.0, 0.0)
            x[base + 3] = _clip(100.0 * gap, -5.0, 0.0)
            x[base + 4] = 1.0 if gap >= 0.0 else 0.0
            x[base + 5] = r / max(1, n_sc - 1)
        else:
            for j in range(6):
                x[base + j] = 0.0
        x[base + 6] = lk
        cs = card_sets(e, hand)
        x += [1.0 if sc else 0.0, 1.0 if pl else 0.0, n_sc / 20.0]
        x += (composition(cs[0]) + composition(cs[1])) if cs else (zero + zero)
    return ids, xs


def featurize(
    phase: str,
    s: dict,
    cands: list[dict],
    info: dict | None = None,
    version: int = 1,
    drop: bool = False,
) -> dict:
    """version 1: the Phase 3 inputs; version 2 adds build strength (global)
    and candidate structure flags (see strength_features / candidate_extra);
    version 3 (every legal move a candidate, ADR 0003) adds the scored flag,
    card-set summaries and context tokens (see candidate_features_v3).
    `drop` (v3 only): heuristic dropout, every candidate looks unscored."""
    info = info or {}
    jid, jx = joker_features(s)
    if version >= 3:
        cid, cx = candidate_features_v3(cands, s, drop)
    else:
        cid, cx = candidate_features(cands)
    g = global_features(phase, s, info)
    if version == 2:
        g = g + strength_features(info)
        main = (
            (info.get("main") or info.get("st_main"))
            if isinstance(info, dict)
            else None
        )
        cx = [x + candidate_extra(c, main) for x, c in zip(cx, cands)]
    cxd = CX_DIM_V[min(version, 3)]
    out = {
        "g": np.asarray(g, dtype=np.float32),
        "gid": np.asarray(global_tokens(s), dtype=np.int64),
        "jid": np.asarray(jid, dtype=np.int64).reshape(-1),
        "jx": np.asarray(jx, dtype=np.float32).reshape(-1, JX_DIM),
        "sid": np.asarray(consumable_tokens(s), dtype=np.int64).reshape(-1),
        "cid": np.asarray(cid, dtype=np.int64).reshape(-1, 2),
        "cx": np.asarray(cx, dtype=np.float32).reshape(-1, cxd),
    }
    if version >= 3:
        out["xid"] = np.asarray(
            context_tokens(phase, s), dtype=np.int64
        ).reshape(-1)
    return out


def collate(feats: list[dict]) -> dict:
    """Pad a list of featurize() outputs into batch arrays + masks."""
    B = len(feats)
    J = max(1, max(len(f["jid"]) for f in feats))
    S = max(1, max(len(f["sid"]) for f in feats))
    K = max(1, max(len(f["cid"]) for f in feats))
    pad = INDEX["<pad>"]
    cxd = feats[0]["cx"].shape[1]
    has_x = "xid" in feats[0]
    X = max(1, max(len(f["xid"]) for f in feats)) if has_x else 0
    out = {
        "g": np.stack([f["g"] for f in feats]),
        "gid": np.stack([f["gid"] for f in feats]),
        "jid": np.full((B, J), pad, dtype=np.int64),
        "jx": np.zeros((B, J, JX_DIM), dtype=np.float32),
        "jm": np.zeros((B, J), dtype=np.float32),
        "sid": np.full((B, S), pad, dtype=np.int64),
        "sm": np.zeros((B, S), dtype=np.float32),
        "cid": np.full((B, K, 2), pad, dtype=np.int64),
        "cx": np.zeros((B, K, cxd), dtype=np.float32),
        "cm": np.zeros((B, K), dtype=np.float32),
    }
    if has_x:
        out["xid"] = np.full((B, X), pad, dtype=np.int64)
        out["xm"] = np.zeros((B, X), dtype=np.float32)
    for b, f in enumerate(feats):
        if has_x and len(f["xid"]):
            out["xid"][b, : len(f["xid"])] = f["xid"]
            out["xm"][b, : len(f["xid"])] = 1.0
        nj, ns, nk = len(f["jid"]), len(f["sid"]), len(f["cid"])
        if nj:
            out["jid"][b, :nj] = f["jid"]
            out["jx"][b, :nj] = f["jx"]
            out["jm"][b, :nj] = 1.0
        if ns:
            out["sid"][b, :ns] = f["sid"]
            out["sm"][b, :ns] = 1.0
        out["cid"][b, :nk] = f["cid"]
        out["cx"][b, :nk] = f["cx"]
        out["cm"][b, :nk] = 1.0
    return out
