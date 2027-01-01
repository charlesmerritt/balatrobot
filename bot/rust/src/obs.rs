//! The observation: what a player can see, as global features and one token per entity.
//!
//! Ported from PRNT (commit e10c2ec, MIT, see LICENSE-PRNT). Changed here: one-hot boss and tag
//! identities, and the card whose targets are being chosen is marked on its own token.
//!
//! Writes fixed-shape packed arrays:
//! - `global_feats[D_GLOBAL]`
//! - `token_valid[MAX_TOKENS]` (54 bools)
//! - `token_kind[MAX_TOKENS]` (54 i16)
//! - `token_center_id[MAX_TOKENS]` (54 i16; 0 = pad or face-down)
//! - `token_slot_pos[MAX_TOKENS]` (54 i16; 0..15 for ordered zones Hand/Joker, -1 for unordered)
//! - `token_feats[MAX_TOKENS * D_TOKEN]` (54 * 32 floats)

use jackdaw_core::area::AreaId;
use jackdaw_core::card::{Card, EditionKind, Extra, ExtraVal, Facing, Seal, Suit};
use jackdaw_core::game::Game;
use jackdaw_core::legal::can_sell;
use jackdaw_core::state::{BlindSlot, Phase};
use jackdaw_data::{BLINDS, CenterId, TAGS, centers};

use crate::constants::{
    D_GLOBAL, D_TOKEN, G_BIG_TAG_START, G_BOSS_START, G_SMALL_TAG_START, KIND_BOOSTER,
    KIND_CONSUMABLE, KIND_HAND, KIND_JOKER, KIND_PACK_CARD, KIND_PAD, KIND_SHOP_CARD, KIND_VOUCHER,
    MAX_BOOSTER_TOKENS, MAX_CONSUMABLE_TOKENS, MAX_HAND_TOKENS, MAX_JOKER_TOKENS, MAX_PACK_TOKENS,
    MAX_SHOP_CARD_TOKENS, MAX_TOKENS, MAX_VOUCHER_TOKENS, TOK_BOOSTER_START, TOK_CONSUMABLE_START,
    TOK_HAND_START, TOK_JOKER_START, TOK_PACK_START, TOK_SHOP_CARD_START, TOK_VOUCHER_START,
    symlog,
};

/// Optional active consumable-targeting context (when in `TargetSelect` sub-phase).
#[derive(Clone, Copy, Debug, Default)]
pub struct TargetSelectView {
    pub active: bool,
    pub selected_mask: u32,
    pub min_cards: usize,
    pub max_cards: usize,
    pub source_center: Option<CenterId>,
    /// Where the card being used sits, so its token can be marked.
    pub source: Option<(AreaId, usize)>,
}

impl TargetSelectView {
    fn is_source(&self, area: AreaId, index: usize) -> bool {
        self.active && self.source == Some((area, index))
    }
}

/// Output slices for one env's observation.
pub struct ObsOut<'a> {
    pub global: &'a mut [f32],
    pub tok_valid: &'a mut [u8],
    pub tok_kind: &'a mut [i16],
    pub tok_center: &'a mut [i16],
    pub tok_slot: &'a mut [i16],
    pub tok_feats: &'a mut [f32],
}

fn boss_can_deal_face_down(game: &Game) -> bool {
    if let Some(b) = &game.gs.blind
        && let Some(key) = b.key
    {
        return matches!(key.key(), "bl_wheel" | "bl_house" | "bl_mark" | "bl_fish");
    }
    false
}

fn extra_numeric_summary(card: &Card) -> (f32, f32, f32) {
    match card.ability.extra {
        Extra::Nil | Extra::Str(_) => (0.0, 0.0, 0.0),
        Extra::Num(x) => (symlog(x as f32), 0.0, 0.0),
        Extra::Table(t) => {
            let mut vals = [0.0f32; 3];
            for (k, (_, v)) in t.entries().enumerate() {
                if k >= 3 {
                    break;
                }
                vals[k] = match *v {
                    ExtraVal::Num(x) => symlog(x as f32),
                    ExtraVal::Bool(b) => {
                        if b {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    ExtraVal::Str(_) => 0.0,
                };
            }
            (vals[0], vals[1], vals[2])
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "one call site per area")]
fn encode_card_token(
    card: &Card,
    area: AreaId,
    kind: i16,
    slot_pos: i16,
    spendable: f64,
    dollars: f64,
    selected_for_target: bool,
    tok_valid: &mut u8,
    tok_kind: &mut i16,
    tok_center: &mut i16,
    tok_slot: &mut i16,
    feats: &mut [f32],
) {
    *tok_valid = 1;
    *tok_kind = kind;
    *tok_slot = slot_pos;
    feats.fill(0.0);

    let face_down = card.facing == Facing::Back;
    // Publicly visible even when face down (matches jackdaw_core::player_view):
    feats[0] = if face_down { 1.0 } else { 0.0 };
    // feats[1]: a hand card that is in every play (`encode_obs`)
    feats[2] = if can_sell(card, area) { 1.0 } else { 0.0 };
    feats[3] = if card.juice { 1.0 } else { 0.0 };
    feats[4] = if selected_for_target { 1.0 } else { 0.0 };
    // Four jokers have distinct card shapes visible even face down (Amber Acorn).
    feats[5] = match card.center {
        centers::J_HALF => 0.25,
        centers::J_PHOTOGRAPH => 0.5,
        centers::J_SQUARE => 0.75,
        centers::J_WEE => 1.0,
        _ => 0.0,
    };

    if face_down {
        *tok_center = 0;
        return;
    }

    *tok_center = (card.center.0 as i16) + 1;

    // Playing-card front (Stone cards show no rank/suit in Balatro UI).
    if let Some(base) = &card.base
        && !card.is_stone()
    {
        feats[6] = (f32::from(base.value.id()) - 1.0) / 13.0; // rank 2..14 -> 1/13..1
        feats[7] = match base.suit {
            Suit::Hearts => 0.25,
            Suit::Diamonds => 0.50,
            Suit::Clubs => 0.75,
            Suit::Spades => 1.00,
        };
        feats[8] = (base.value.nominal() as f32) / 11.0;
        feats[9] = if matches!(base.value.id(), 11..=13) {
            1.0
        } else {
            0.0
        };
    }

    // Enhancement / edition / seal / debuff.
    feats[10] = if card.is_stone() { 1.0 } else { 0.0 };
    feats[11] = match card.center {
        centers::M_BONUS => 1.0 / 8.0,
        centers::M_MULT => 2.0 / 8.0,
        centers::M_WILD => 3.0 / 8.0,
        centers::M_GLASS => 4.0 / 8.0,
        centers::M_STEEL => 5.0 / 8.0,
        centers::M_STONE => 6.0 / 8.0,
        centers::M_GOLD => 7.0 / 8.0,
        centers::M_LUCKY => 1.0,
        _ => 0.0,
    };
    if let Some(ed) = card.edition {
        match ed.kind {
            EditionKind::Foil => feats[12] = 1.0,
            EditionKind::Holo => feats[13] = 1.0,
            EditionKind::Polychrome => feats[14] = 1.0,
            EditionKind::Negative => feats[15] = 1.0,
        }
    }
    if let Some(seal) = card.seal {
        feats[16] = match seal {
            Seal::Gold => 0.25,
            Seal::Red => 0.50,
            Seal::Blue => 0.75,
            Seal::Purple => 1.00,
        };
    }
    feats[17] = if card.debuff { 1.0 } else { 0.0 };

    // Stickers (Stakes / Challenges).
    feats[18] = if card.ability.eternal { 1.0 } else { 0.0 };
    feats[19] = if card.ability.perishable {
        card.ability.perish_tally.unwrap_or(5.0) as f32 / 5.0
    } else {
        0.0
    };
    feats[20] = if card.ability.rental { 1.0 } else { 0.0 };
    feats[21] = if card.pinned { 1.0 } else { 0.0 };

    // Economy & affordability.
    feats[22] = (card.cost as f32) / 10.0;
    feats[23] = (card.sell_cost as f32) / 10.0;
    feats[24] = if card.cost <= spendable { 1.0 } else { 0.0 };
    feats[25] = if dollars - card.cost >= 25.0 {
        1.0
    } else {
        0.0
    };

    // Live runtime scaling / ability values .
    let a = &card.ability;
    feats[26] = symlog((a.mult + a.t_mult + a.h_mult) as f32);
    feats[27] = symlog((a.t_chips + a.bonus + a.perma_bonus) as f32);
    let xmult = if a.caino_xmult.is_some() {
        a.caino_xmult.unwrap_or(1.0)
    } else if a.h_x_mult > 1.0 {
        a.h_x_mult
    } else {
        a.x_mult
    };
    feats[28] = symlog((xmult - 1.0) as f32);
    let (e0, e1, e2) = extra_numeric_summary(card);
    feats[29] = e0;
    feats[30] = if a.tally.is_some() {
        symlog(a.tally.unwrap_or(0.0) as f32)
    } else if a.invis_rounds.is_some() {
        a.invis_rounds.unwrap_or(0.0) as f32 / 2.0
    } else if a.yorick_discards.is_some() {
        a.yorick_discards.unwrap_or(0.0) as f32 / 23.0
    } else if a.loyalty_remaining.is_some() {
        a.loyalty_remaining.unwrap_or(0.0) as f32 / 6.0
    } else {
        e1
    };
    feats[31] = if a.extra_value != 0.0 {
        symlog(a.extra_value as f32)
    } else {
        e2
    };
}

/// Encode the current player-view state into `out`.
pub fn encode_obs(
    game: &Game,
    target_view: TargetSelectView,
    forced_cards: &[usize],
    free_moves_used: u8,
    max_free_moves: u8,
    out: &mut ObsOut<'_>,
) {
    debug_assert_eq!(out.global.len(), D_GLOBAL);
    debug_assert_eq!(out.tok_valid.len(), MAX_TOKENS);
    debug_assert_eq!(out.tok_kind.len(), MAX_TOKENS);
    debug_assert_eq!(out.tok_center.len(), MAX_TOKENS);
    debug_assert_eq!(out.tok_slot.len(), MAX_TOKENS);
    debug_assert_eq!(out.tok_feats.len(), MAX_TOKENS * D_TOKEN);

    out.global.fill(0.0);
    out.tok_valid.fill(0);
    out.tok_kind.fill(KIND_PAD);
    out.tok_center.fill(0);
    out.tok_slot.fill(-1);
    out.tok_feats.fill(0.0);

    let gs = &game.gs;
    let g = &mut out.global;

    // [0..7]: Phase one-hot (6 game phases + TargetSelect override).
    let phase_idx = if target_view.active {
        6
    } else {
        match gs.phase {
            Phase::BlindSelect => 0,
            Phase::SelectingHand => 1,
            Phase::RoundEval => 2,
            Phase::Shop => 3,
            Phase::PackOpening => 4,
            Phase::GameOver => 5,
        }
    };
    g[phase_idx] = 1.0;

    // [7]: is_tactical flag (1.0 in a round, 0.0 in strategy phases).
    let is_tactical = gs.phase == Phase::SelectingHand;
    g[7] = if is_tactical { 1.0 } else { 0.0 };

    // [8..22]: Run / blind progress & core resources.
    g[8] = (gs.round_resets.ante as f32) / 8.0;
    g[9] = (gs.round as f32) / 24.0;
    g[10] = (gs.skips as f32) / 16.0;
    let slot_idx = gs.blind_on_deck.unwrap_or(BlindSlot::Small).index();
    g[11 + slot_idx] = 1.0; // [11..14]: Small / Big / Boss

    let target_chips = gs.blind.as_ref().map_or(0.0, |b| b.chips.max(0.0));
    let remaining_chips = (target_chips - gs.chips).max(0.0);
    g[14] = (1.0 + target_chips).ln() as f32 / 15.0;
    g[15] = (1.0 + gs.chips.max(0.0)).ln() as f32 / 15.0;
    g[16] = if target_chips > 0.0 {
        (gs.chips / target_chips).clamp(0.0, 2.0) as f32
    } else {
        0.0
    };
    g[17] = (1.0 + remaining_chips).ln() as f32 / 15.0;
    g[18] = (gs.current_round.hands_left as f32) / 6.0;
    g[19] = (gs.current_round.discards_left as f32) / 6.0;
    g[20] = (gs.current_round.hands_played as f32) / 6.0;
    g[21] = (gs.current_round.discards_used as f32) / 6.0;

    // [22..38]: Slots, economy, interest tiers & reroll costs.
    g[22] = (gs.hand_size as f32) / 12.0;
    g[23] = (gs.areas.jokers().len() as f32) / 8.0;
    g[24] = (gs.joker_slots as f32) / 8.0;
    g[25] = (gs.areas.consumables().len() as f32) / 4.0;
    g[26] = (gs.consumable_slots as f32) / 4.0;

    let spendable = gs.dollars - gs.bankrupt_at;
    g[27] = symlog(gs.dollars as f32) / 5.0;
    g[28] = (gs.dollars as f32 / 25.0).clamp(-1.0, 4.0);
    g[29] = (spendable as f32 / 25.0).clamp(-1.0, 4.0);
    g[30] = (gs.interest_cap as f32) / 100.0;
    // Exact normalized distance to key interest thresholds ($5, $10, $15, $20, $25, $50).
    for (ti, &thresh) in [5.0, 10.0, 15.0, 20.0, 25.0, 50.0].iter().enumerate() {
        g[31 + ti] = if gs.dollars >= thresh { 1.0 } else { 0.0 };
    }
    g[37] = (gs.current_round.reroll_cost as f32) / 15.0;

    // [38..48]: Free rerolls, cashout, anti-loop budget, target-select context, Fool & Boss ID.
    g[38] = (gs.current_round.free_rerolls as f32).min(4.0) / 4.0;
    g[39] = (gs.sim.pending_cashout as f32) / 25.0;
    g[40] = if max_free_moves > 0 {
        f32::from(max_free_moves.saturating_sub(free_moves_used)) / f32::from(max_free_moves)
    } else {
        1.0
    };
    g[41] = if target_view.active {
        target_view.min_cards as f32 / 5.0
    } else {
        0.0
    };
    g[42] = if target_view.active {
        target_view.max_cards as f32 / 5.0
    } else {
        0.0
    };
    g[43] = if target_view.active {
        target_view.selected_mask.count_ones() as f32 / 5.0
    } else {
        0.0
    };
    g[44] = target_view
        .source_center
        .map_or(0.0, |c| (f32::from(c.0) + 1.0) / 320.0);
    g[45] = gs
        .last_tarot_planet
        .map_or(0.0, |c| (f32::from(c.0) + 1.0) / 320.0);
    // Current ante's Boss Blind ID (always publicly visible in BlindSelect / Run Info).
    let boss_id = gs
        .blind
        .as_ref()
        .filter(|b| b.boss)
        .and_then(|b| b.key)
        .or_else(|| gs.round_resets.blind_choice(BlindSlot::Boss));
    g[46] = boss_id.map_or(0.0, |b| (f32::from(b.0) + 1.0) / (BLINDS.len() as f32));
    if let Some(b) = boss_id {
        g[G_BOSS_START + usize::from(b.0)] = 1.0;
    }
    g[47] = if gs.blind.as_ref().is_some_and(|b| b.disabled) {
        1.0
    } else {
        0.0
    };

    // [48..108]: All 12 poker hands × 5 features (level, log_chips, log_mult, played, played_round).
    for (hi, h) in gs.hands.iter().enumerate() {
        let base = 48 + hi * 5;
        g[base] = (h.level as f32) / 15.0;
        g[base + 1] = (1.0 + h.chips.max(0.0)).ln() as f32 / 8.0;
        g[base + 2] = (1.0 + h.mult.max(0.0)).ln() as f32 / 6.0;
        g[base + 3] = (h.played as f32 / 10.0).min(3.0);
        g[base + 4] = if h.played_this_round > 0.0 { 1.0 } else { 0.0 };
    }

    // [108..132]: The Eye played hands (12) + The Mouth locked hand (12).
    if let Some(b) = &gs.blind {
        for &ht in &b.eye_hands {
            g[108 + ht.index()] = 1.0;
        }
        if let Some(ht) = b.mouth_hand {
            g[120 + ht.index()] = 1.0;
        }
    }

    // [132..164]: 32 binary owned Vouchers (in jackdaw_data CenterSet::Voucher order).
    let mut v_slot = 0usize;
    for (cid, center) in jackdaw_data::CENTERS.iter().enumerate() {
        if center.set == jackdaw_data::CenterSet::Voucher && v_slot < 32 {
            if gs.sets.used_vouchers.contains(CenterId(cid as u16)) {
                g[132 + v_slot] = 1.0;
            }
            v_slot += 1;
        }
    }

    // [164..188]: 24 held Tag counts (capped).
    for held in &gs.tags {
        let ti = usize::from(held.id.0);
        if ti < 24 {
            g[164 + ti] = (g[164 + ti] + 0.5).min(2.0);
        }
    }

    // [188..190]: Previewed Small & Big Blind skip tags (visible on BlindSelect).
    if let Some(tags) = gs.round_resets.blind_tags {
        if let Some(t0) = tags[0] {
            g[188] = (f32::from(t0.0) + 1.0) / (TAGS.len() as f32);
            g[G_SMALL_TAG_START + usize::from(t0.0)] = 1.0;
        }
        if let Some(t1) = tags[1] {
            g[189] = (f32::from(t1.0) + 1.0) / (TAGS.len() as f32);
            g[G_BIG_TAG_START + usize::from(t1.0)] = 1.0;
        }
    }

    // [190..226]: Zero-leak unseen deck multiset summary (deck U wheel_flipped face-down hand cards;
    // plus discard pile if boss can deal face-down so exchanging unseen cards never leaks).
    let include_discard = boss_can_deal_face_down(game);
    let mut unseen_total = 0.0f32;
    let mut count_card = |c: &Card, g: &mut [f32]| {
        unseen_total += 1.0;
        if let Some(base) = &c.base
            && !c.is_stone()
        {
            let r_i = usize::from(base.value.id().saturating_sub(2)).min(12);
            g[190 + r_i] += 1.0; // [190..203]: 13 ranks
            let s_i = match base.suit {
                Suit::Hearts => 0,
                Suit::Diamonds => 1,
                Suit::Clubs => 2,
                Suit::Spades => 3,
            };
            g[203 + s_i] += 1.0; // [203..207]: 4 suits
        }
        // [207..215]: 8 enhancements
        let enh_i = match c.center {
            centers::M_BONUS => Some(0),
            centers::M_MULT => Some(1),
            centers::M_WILD => Some(2),
            centers::M_GLASS => Some(3),
            centers::M_STEEL => Some(4),
            centers::M_STONE => Some(5),
            centers::M_GOLD => Some(6),
            centers::M_LUCKY => Some(7),
            _ => None,
        };
        if let Some(ei) = enh_i {
            g[207 + ei] += 1.0;
        }
        // [215..219]: 4 editions
        if let Some(ed) = c.edition {
            let ed_i = match ed.kind {
                EditionKind::Foil => 0,
                EditionKind::Holo => 1,
                EditionKind::Polychrome => 2,
                EditionKind::Negative => 3,
            };
            g[215 + ed_i] += 1.0;
        }
        // [219..223]: 4 seals
        if let Some(seal) = c.seal {
            let sl_i = match seal {
                Seal::Gold => 0,
                Seal::Red => 1,
                Seal::Blue => 2,
                Seal::Purple => 3,
            };
            g[219 + sl_i] += 1.0;
        }
    };
    for c in gs.areas.deck().iter() {
        count_card(c, g);
    }
    for c in gs.areas.hand().iter() {
        if c.wheel_flipped || c.facing == Facing::Back {
            count_card(c, g);
        }
    }
    if include_discard {
        for c in gs.areas.discard().iter() {
            count_card(c, g);
        }
    }
    let denom = unseen_total.max(1.0);
    for slot in &mut g[190..223] {
        *slot /= denom;
    }
    g[223] = unseen_total / 52.0;
    g[224] = (gs.areas.hand().len() as f32) / 12.0;
    g[225] = (gs.areas.discard().len() as f32) / 52.0;

    // [226..240]: Dynamic Joker round targets (Idol, Mail-In, Ancient, Castle), pack info, stake.
    let cr = &gs.current_round;
    g[226] = (f32::from(cr.idol_card.1.id()) - 1.0) / 13.0;
    g[227] = match cr.idol_card.0 {
        Suit::Hearts => 0.25,
        Suit::Diamonds => 0.50,
        Suit::Clubs => 0.75,
        Suit::Spades => 1.00,
    };
    g[228] = (f32::from(cr.mail_card.id()) - 1.0) / 13.0;
    g[229] = match cr.ancient_card {
        Some(Suit::Hearts) => 0.25,
        Some(Suit::Diamonds) => 0.50,
        Some(Suit::Clubs) => 0.75,
        Some(Suit::Spades) => 1.00,
        None => 0.0,
    };
    g[230] = match cr.castle_card {
        Suit::Hearts => 0.25,
        Suit::Diamonds => 0.50,
        Suit::Clubs => 0.75,
        Suit::Spades => 1.00,
    };
    g[231] = (cr.most_played_poker_hand.index() as f32 + 1.0) / 12.0;
    g[232] = gs
        .pack
        .as_ref()
        .map_or(0.0, |p| (p.choices_remaining as f32) / 2.0);
    g[233] = (gs.stake as f32) / 8.0;
    g[234] = (gs.probabilities_normal as f32) / 4.0;
    g[235] = if gs.sim.shop_free { 1.0 } else { 0.0 };
    // [236..244]: Quick flags for rule-bending Jokers owned (visible face-up only).
    for j in gs.areas.jokers().iter() {
        if j.debuff || j.facing == Facing::Back {
            continue;
        }
        match j.center {
            centers::J_FOUR_FINGERS => g[236] = 1.0,
            centers::J_SHORTCUT => g[237] = 1.0,
            centers::J_SMEARED => g[238] = 1.0,
            centers::J_SPLASH => g[239] = 1.0,
            centers::J_PAREIDOLIA => g[240] = 1.0,
            centers::J_BLUEPRINT => g[241] = 1.0,
            centers::J_BRAINSTORM => g[242] = 1.0,
            centers::J_CEREMONIAL => g[243] = 1.0,
            _ => {}
        }
    }
    // [244..256]: Boss rule indicators (active non-disabled boss).
    if let Some(b) = &gs.blind
        && !b.disabled
        && let Some(key) = b.key
    {
        match key.key() {
            "bl_psychic" => g[244] = 1.0,
            "bl_eye" => g[245] = 1.0,
            "bl_mouth" => g[246] = 1.0,
            "bl_flint" => g[247] = 1.0,
            "bl_hook" => g[248] = 1.0,
            "bl_water" => g[249] = 1.0,
            "bl_needle" => g[250] = 1.0,
            "bl_arm" => g[251] = 1.0,
            "bl_ox" => g[252] = 1.0,
            "bl_final_bell" => g[253] = 1.0,
            "bl_final_acorn" => g[254] = 1.0,
            "bl_final_leaf" => g[255] = 1.0,
            _ => {}
        }
    }

    // [256..272]: 15-deck one-hot identity + fallback slot for other/challenge backs.
    let back_idx = match gs.back.key() {
        "b_red" => 0,
        "b_blue" => 1,
        "b_yellow" => 2,
        "b_green" => 3,
        "b_black" => 4,
        "b_magic" => 5,
        "b_nebula" => 6,
        "b_ghost" => 7,
        "b_abandoned" => 8,
        "b_checkered" => 9,
        "b_zodiac" => 10,
        "b_painted" => 11,
        "b_anaglyph" => 12,
        "b_plasma" => 13,
        "b_erratic" => 14,
        _ => 15,
    };
    g[256 + back_idx] = 1.0;

    // ---- Encode fixed-slice Entity Tokens ----
    // 1) Hand cards [0..16] — ORDERED zone (slot_pos = 0..15).
    for (i, card) in gs.areas.hand().iter().take(MAX_HAND_TOKENS).enumerate() {
        let t = TOK_HAND_START + i;
        let sel = target_view.active && ((target_view.selected_mask & (1u32 << i)) != 0);
        encode_card_token(
            card,
            AreaId::Hand,
            KIND_HAND,
            i as i16,
            spendable,
            gs.dollars,
            sel,
            &mut out.tok_valid[t],
            &mut out.tok_kind[t],
            &mut out.tok_center[t],
            &mut out.tok_slot[t],
            &mut out.tok_feats[t * D_TOKEN..(t + 1) * D_TOKEN],
        );
        out.tok_feats[t * D_TOKEN + 1] = f32::from(u8::from(forced_cards.contains(&i)));
    }

    // 2) Jokers [16..28] — ORDERED zone (slot_pos = 0..11).
    for (i, card) in gs.areas.jokers().iter().take(MAX_JOKER_TOKENS).enumerate() {
        let t = TOK_JOKER_START + i;
        encode_card_token(
            card,
            AreaId::Jokers,
            KIND_JOKER,
            i as i16,
            spendable,
            gs.dollars,
            false,
            &mut out.tok_valid[t],
            &mut out.tok_kind[t],
            &mut out.tok_center[t],
            &mut out.tok_slot[t],
            &mut out.tok_feats[t * D_TOKEN..(t + 1) * D_TOKEN],
        );
    }

    // 3) Consumables [28..34] — UNORDERED zone (slot_pos = -1).
    for (i, card) in gs
        .areas
        .consumables()
        .iter()
        .take(MAX_CONSUMABLE_TOKENS)
        .enumerate()
    {
        let t = TOK_CONSUMABLE_START + i;
        encode_card_token(
            card,
            AreaId::Consumables,
            KIND_CONSUMABLE,
            -1,
            spendable,
            gs.dollars,
            target_view.is_source(AreaId::Consumables, i),
            &mut out.tok_valid[t],
            &mut out.tok_kind[t],
            &mut out.tok_center[t],
            &mut out.tok_slot[t],
            &mut out.tok_feats[t * D_TOKEN..(t + 1) * D_TOKEN],
        );
    }

    // 4) Shop cards [34..40] — UNORDERED zone.
    for (i, card) in gs
        .areas
        .shop_jokers()
        .iter()
        .take(MAX_SHOP_CARD_TOKENS)
        .enumerate()
    {
        let t = TOK_SHOP_CARD_START + i;
        encode_card_token(
            card,
            AreaId::ShopJokers,
            KIND_SHOP_CARD,
            -1,
            spendable,
            gs.dollars,
            target_view.is_source(AreaId::ShopJokers, i),
            &mut out.tok_valid[t],
            &mut out.tok_kind[t],
            &mut out.tok_center[t],
            &mut out.tok_slot[t],
            &mut out.tok_feats[t * D_TOKEN..(t + 1) * D_TOKEN],
        );
    }

    // 5) Shop vouchers [40..44] — UNORDERED zone.
    for (i, card) in gs
        .areas
        .shop_vouchers()
        .iter()
        .take(MAX_VOUCHER_TOKENS)
        .enumerate()
    {
        let t = TOK_VOUCHER_START + i;
        encode_card_token(
            card,
            AreaId::ShopVouchers,
            KIND_VOUCHER,
            -1,
            spendable,
            gs.dollars,
            false,
            &mut out.tok_valid[t],
            &mut out.tok_kind[t],
            &mut out.tok_center[t],
            &mut out.tok_slot[t],
            &mut out.tok_feats[t * D_TOKEN..(t + 1) * D_TOKEN],
        );
    }

    // 6) Shop boosters [44..48] — UNORDERED zone.
    for (i, card) in gs
        .areas
        .shop_booster()
        .iter()
        .take(MAX_BOOSTER_TOKENS)
        .enumerate()
    {
        let t = TOK_BOOSTER_START + i;
        encode_card_token(
            card,
            AreaId::ShopBooster,
            KIND_BOOSTER,
            -1,
            spendable,
            gs.dollars,
            false,
            &mut out.tok_valid[t],
            &mut out.tok_kind[t],
            &mut out.tok_center[t],
            &mut out.tok_slot[t],
            &mut out.tok_feats[t * D_TOKEN..(t + 1) * D_TOKEN],
        );
    }

    // 7) Pack cards [48..54] — UNORDERED zone.
    for (i, card) in gs
        .areas
        .pack_cards()
        .iter()
        .take(MAX_PACK_TOKENS)
        .enumerate()
    {
        let t = TOK_PACK_START + i;
        encode_card_token(
            card,
            AreaId::PackCards,
            KIND_PACK_CARD,
            -1,
            spendable,
            gs.dollars,
            target_view.is_source(AreaId::PackCards, i),
            &mut out.tok_valid[t],
            &mut out.tok_kind[t],
            &mut out.tok_center[t],
            &mut out.tok_slot[t],
            &mut out.tok_feats[t * D_TOKEN..(t + 1) * D_TOKEN],
        );
    }
}
