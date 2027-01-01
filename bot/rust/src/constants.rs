//! Layout of the observation and action spaces, the 637 card subsets and the static content table.
//!
//! Ported from PRNT (https://github.com/njiedev/PRNT, commit e10c2ec, MIT, see LICENSE-PRNT), with
//! one-hot boss and tag identities added to the global features.

use std::sync::LazyLock;

use jackdaw_data::{BLINDS, CENTERS, CenterSet, TAGS, Value};

/// Maximum hand cards directly addressable by the single-step subset head.
/// Hands larger than 10 cards can still reorder via SwapHandRight to bring cards into the window.
pub const HAND_WINDOW: usize = 10;

/// C(10,1) + C(10,2) + C(10,3) + C(10,4) + C(10,5) = 10 + 45 + 120 + 210 + 252 = 637.
pub const NUM_SUBSETS: usize = 637;

/// Per-subset play preview feature width.
pub const D_PREVIEW: usize = 16;

/// Blinds in the game's catalog (Small, Big and every boss).
pub const NUM_BLINDS: usize = BLINDS.len();
/// Skip tags in the game's catalog.
pub const NUM_TAGS: usize = TAGS.len();

/// Start of the current ante's boss, one-hot. PRNT encodes it (and the two tags below) as one
/// scalar, `id / count`, which makes unrelated bosses look alike.
pub const G_BOSS_START: usize = 272;
/// Start of the tag offered for skipping the Small Blind, one-hot.
pub const G_SMALL_TAG_START: usize = G_BOSS_START + NUM_BLINDS;
/// Start of the tag offered for skipping the Big Blind, one-hot.
pub const G_BIG_TAG_START: usize = G_SMALL_TAG_START + NUM_TAGS;

/// Global observation vector width.
pub const D_GLOBAL: usize = G_BIG_TAG_START + NUM_TAGS;

/// Per-entity dynamic feature width.
pub const D_TOKEN: usize = 32;

/// Static content-table descriptor width per center ID.
pub const D_CONTENT: usize = 32;

/// Number of Balatro center catalog entries (plus 1 for pad/unknown at index 0).
pub const NUM_CENTERS: usize = CENTERS.len();
pub const CONTENT_ROWS: usize = NUM_CENTERS + 1;

// Fixed token zone slices inside MAX_TOKENS = 54.
pub const MAX_HAND_TOKENS: usize = 16;
/// Swaps of neighbours among them.
pub const MAX_HAND_SWAPS: usize = MAX_HAND_TOKENS - 1;
pub const MAX_JOKER_TOKENS: usize = 12;
pub const MAX_CONSUMABLE_TOKENS: usize = 6;
pub const MAX_SHOP_CARD_TOKENS: usize = 6;
pub const MAX_VOUCHER_TOKENS: usize = 4;
pub const MAX_BOOSTER_TOKENS: usize = 4;
pub const MAX_PACK_TOKENS: usize = 6;

pub const TOK_HAND_START: usize = 0;
pub const TOK_JOKER_START: usize = TOK_HAND_START + MAX_HAND_TOKENS; // 16
pub const TOK_CONSUMABLE_START: usize = TOK_JOKER_START + MAX_JOKER_TOKENS; // 28
pub const TOK_SHOP_CARD_START: usize = TOK_CONSUMABLE_START + MAX_CONSUMABLE_TOKENS; // 34
pub const TOK_VOUCHER_START: usize = TOK_SHOP_CARD_START + MAX_SHOP_CARD_TOKENS; // 40
pub const TOK_BOOSTER_START: usize = TOK_VOUCHER_START + MAX_VOUCHER_TOKENS; // 44
pub const TOK_PACK_START: usize = TOK_BOOSTER_START + MAX_BOOSTER_TOKENS; // 48
pub const MAX_TOKENS: usize = TOK_PACK_START + MAX_PACK_TOKENS; // 54

// Token kind IDs.
pub const KIND_PAD: i16 = 0;
pub const KIND_HAND: i16 = 1;
pub const KIND_JOKER: i16 = 2;
pub const KIND_CONSUMABLE: i16 = 3;
pub const KIND_SHOP_CARD: i16 = 4;
pub const KIND_VOUCHER: i16 = 5;
pub const KIND_BOOSTER: i16 = 6;
pub const KIND_PACK_CARD: i16 = 7;

// Fixed semantic action space offsets (total = 1377).
pub const ACT_PLAY_START: usize = 0;
pub const ACT_DISCARD_START: usize = ACT_PLAY_START + NUM_SUBSETS; // 637

// Global / meta actions (9).
pub const ACT_META_START: usize = ACT_DISCARD_START + NUM_SUBSETS; // 1274
pub const ACT_SELECT_BLIND: usize = ACT_META_START; // 1274
pub const ACT_SKIP_BLIND: usize = ACT_META_START + 1; // 1275
pub const ACT_REROLL_BOSS: usize = ACT_META_START + 2; // 1276
pub const ACT_CASH_OUT: usize = ACT_META_START + 3; // 1277
pub const ACT_REROLL_SHOP: usize = ACT_META_START + 4; // 1278
pub const ACT_NEXT_ROUND: usize = ACT_META_START + 5; // 1279
pub const ACT_SKIP_PACK: usize = ACT_META_START + 6; // 1280
pub const ACT_SORT_HAND_RANK: usize = ACT_META_START + 7; // 1281
pub const ACT_SORT_HAND_SUIT: usize = ACT_META_START + 8; // 1282

// Shop / pack / inventory entity-targeted actions (50).
pub const ACT_BUY_SHOP_START: usize = ACT_META_START + 9; // 1283 (+6)
pub const ACT_BUY_AND_USE_START: usize = ACT_BUY_SHOP_START + MAX_SHOP_CARD_TOKENS; // 1289 (+6)
pub const ACT_REDEEM_VOUCHER_START: usize = ACT_BUY_AND_USE_START + MAX_SHOP_CARD_TOKENS; // 1295 (+4)
pub const ACT_OPEN_BOOSTER_START: usize = ACT_REDEEM_VOUCHER_START + MAX_VOUCHER_TOKENS; // 1299 (+4)
pub const ACT_PICK_PACK_START: usize = ACT_OPEN_BOOSTER_START + MAX_BOOSTER_TOKENS; // 1303 (+6)
pub const ACT_SELL_JOKER_START: usize = ACT_PICK_PACK_START + MAX_PACK_TOKENS; // 1309 (+12)
pub const ACT_SELL_CONSUMABLE_START: usize = ACT_SELL_JOKER_START + MAX_JOKER_TOKENS; // 1321 (+6)
pub const ACT_USE_CONSUMABLE_START: usize = ACT_SELL_CONSUMABLE_START + MAX_CONSUMABLE_TOKENS; // 1327 (+6)

// Learned ordering actions (26): adjacent swaps cover all permutations.
pub const ACT_SWAP_JOKER_RIGHT_START: usize = ACT_USE_CONSUMABLE_START + MAX_CONSUMABLE_TOKENS; // 1333 (+11)
pub const ACT_SWAP_HAND_RIGHT_START: usize = ACT_SWAP_JOKER_RIGHT_START + (MAX_JOKER_TOKENS - 1); // 1344 (+15)

// Consumable / pack card-targeting sub-phase (18).
pub const ACT_TARGET_CARD_START: usize = ACT_SWAP_HAND_RIGHT_START + MAX_HAND_SWAPS; // 1359 (+16)
pub const ACT_CONFIRM_TARGET: usize = ACT_TARGET_CARD_START + MAX_HAND_TOKENS; // 1375
pub const ACT_CANCEL_TARGET: usize = ACT_CONFIRM_TARGET + 1; // 1376

pub const ACTION_DIM: usize = ACT_CANCEL_TARGET + 1; // 1377

const _: () = assert!(MAX_TOKENS == 54);
const _: () = assert!(ACTION_DIM == 1377);

/// One canonical 1..=5 card subset within `0..HAND_WINDOW`.
#[derive(Clone, Copy, Debug)]
pub struct SubsetEntry {
    pub cards: [u8; 5],
    pub len: u8,
    pub bitmask: u16,
    pub max_idx: u8,
}

/// Canonical table of all 637 subsets of `0..10` of size `1..=5`, ordered by size then lexicographically.
pub static SUBSETS: LazyLock<[SubsetEntry; NUM_SUBSETS]> = LazyLock::new(|| {
    let mut out = Vec::with_capacity(NUM_SUBSETS);
    for k in 1..=5usize {
        let mut idx = [0usize; 5];
        for (j, slot) in idx.iter_mut().take(k).enumerate() {
            *slot = j;
        }
        loop {
            let mut cards = [0u8; 5];
            let mut mask = 0u16;
            for j in 0..k {
                let c = idx[j] as u8;
                cards[j] = c;
                mask |= 1u16 << c;
            }
            out.push(SubsetEntry {
                cards,
                len: k as u8,
                bitmask: mask,
                max_idx: idx[k - 1] as u8,
            });
            let mut i = k;
            while i > 0 && idx[i - 1] == i - 1 + HAND_WINDOW - k {
                i -= 1;
            }
            if i == 0 {
                break;
            }
            idx[i - 1] += 1;
            for j in i..k {
                idx[j] = idx[j - 1] + 1;
            }
        }
    }
    assert_eq!(out.len(), NUM_SUBSETS);
    out.try_into().expect("exact 637 subsets")
});

/// Static content table `[CONTENT_ROWS, D_CONTENT]` built once from `jackdaw_data::CENTERS`.
/// Row 0 is all zeros (padding / face-down / unknown). Row `center_id.0 + 1` describes `CENTERS[center_id.0]`.
pub static CONTENT_TABLE: LazyLock<Vec<f32>> = LazyLock::new(|| {
    let mut table = vec![0.0f32; CONTENT_ROWS * D_CONTENT];
    for (idx, c) in CENTERS.iter().enumerate() {
        let row = &mut table[(idx + 1) * D_CONTENT..(idx + 2) * D_CONTENT];
        // [0..10]: CenterSet one-hot (Joker..Default).
        let set_i = match c.set {
            CenterSet::Joker => Some(0),
            CenterSet::Tarot => Some(1),
            CenterSet::Planet => Some(2),
            CenterSet::Spectral => Some(3),
            CenterSet::Voucher => Some(4),
            CenterSet::Booster => Some(5),
            CenterSet::Enhanced => Some(6),
            CenterSet::Edition => Some(7),
            CenterSet::Back => Some(8),
            CenterSet::Default => Some(9),
            CenterSet::None => None,
        };
        if let Some(si) = set_i {
            row[si] = 1.0;
        }
        // [10..18]: Core metadata flags & cost/rarity.
        row[10] = (c.cost.unwrap_or(0.0) as f32) / 10.0;
        row[11] = (c.rarity.unwrap_or(0) as f32) / 4.0;
        row[12] = if c.consumeable { 1.0 } else { 0.0 };
        row[13] = if c.blueprint_compat { 1.0 } else { 0.0 };
        row[14] = if c.eternal_compat { 1.0 } else { 0.0 };
        row[15] = if c.perishable_compat { 1.0 } else { 0.0 };
        row[16] = if c.config("hand_type").is_some() {
            1.0
        } else {
            0.0
        };
        row[17] = if c.config("suit_conv").is_some() || c.config("mod_conv").is_some() {
            1.0
        } else {
            0.0
        };
        // [18..28]: Static numeric config attributes (symlog / scaled).
        let cfg = |k: &str| c.config_num(k).unwrap_or(0.0) as f32;
        row[18] = symlog(cfg("mult"));
        row[19] = symlog(cfg("t_mult"));
        row[20] = symlog(cfg("t_chips"));
        row[21] = symlog(
            cfg("Xmult")
                - if c.config_num("Xmult").is_some() {
                    1.0
                } else {
                    0.0
                },
        );
        row[22] = symlog(cfg("chips") + cfg("bonus"));
        row[23] = cfg("h_size") / 4.0;
        row[24] = cfg("d_size") / 4.0;
        row[25] = cfg("max_highlighted") / 5.0;
        row[26] = cfg("min_highlighted") / 5.0;
        row[27] = match c.config("extra") {
            Some(Value::Num(x)) => symlog(*x as f32),
            Some(Value::Table(entries)) => {
                let sum: f64 = entries.iter().filter_map(|(_, v)| v.as_num()).sum();
                symlog(sum as f32)
            }
            _ => 0.0,
        };
        // [28..32]: Booster kind / effect signature flags.
        row[28] = match c.kind {
            Some("Arcana") => 0.2,
            Some("Celestial") => 0.4,
            Some("Spectral") => 0.6,
            Some("Standard") => 0.8,
            Some("Buffoon") => 1.0,
            _ => 0.0,
        };
        row[29] = cfg("choose") / 2.0;
        row[30] = if c.enhancement_gate.is_some() {
            1.0
        } else {
            0.0
        };
        row[31] = if c.config_num("odds").is_some() {
            1.0
        } else {
            0.0
        };
    }
    table
});

#[inline]
pub fn symlog(x: f32) -> f32 {
    x.signum() * (1.0 + x.abs()).ln()
}
