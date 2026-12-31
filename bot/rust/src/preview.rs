//! Exact facts about every playable set of cards, from the engine itself.
//!
//! Ported from PRNT (commit e10c2ec, MIT, see LICENSE-PRNT). These are rules of the game worked
//! out, never a rating of a move.
//!
//! Zero-leak guarantees:
//! 1. Subsets containing any face-down card (`Facing::Back`) are NOT scored; their preview
//!    features stay zero except `contains_unknown = 1.0`.
//! 2. `RollBound::Low` and `RollBound::High` never read from the run's PRNG for chance checks,
//!    and every other roll (which cards The Hook takes) comes from a fixed generator that has
//!    nothing to do with the run. PRNT's previews used the run's own there, and so showed what
//!    The Hook would take.
//! 3. Face-down HELD cards are removed from the scratch hand before scoring, so held-card
//!    effects (Steel, Baron, Shoot the Moon, Raised Fist, Blackboard, Mime...) cannot reveal
//!    their identity through the preview score.
//! 4. Face-down jokers (Amber Acorn turns them over and shuffles them) are scored in the order
//!    they were made and not in the order they lie in, which the player can't see either.
//! 5. A Stone Card shows no rank or suit, but scores them once Vampire has taken the stone away.
//!    Sets with one are not scored then, like sets with a face-down card.
//!
//! What is not in the scores: anything a face-down card held in hand would add.

use std::sync::LazyLock;

use jackdaw_core::action::Action;
use jackdaw_core::area::AreaId;
use jackdaw_core::card::Facing;
use jackdaw_core::game::Game;
use jackdaw_core::hand_eval::HandType;
use jackdaw_core::rng::{Rng, RollBound};
use jackdaw_core::state::{LastScore, Phase};
use jackdaw_data::{blinds, centers};

use crate::constants::{D_PREVIEW, HAND_WINDOW, NUM_SUBSETS, SUBSETS};

/// True if the current hand/jokers can produce a different score between RollBound::Low and High.
fn has_stochastic_scoring(game: &Game) -> bool {
    let hand = game.gs.areas.hand();
    for c in hand.iter() {
        if c.facing == Facing::Front && c.center == centers::M_LUCKY {
            return true;
        }
    }
    for j in game.gs.areas.jokers().iter() {
        if j.debuff {
            continue;
        }
        if matches!(
            j.center,
            centers::J_BLOODSTONE
                | centers::J_SPACE
                | centers::J_MISPRINT
                | centers::J_BUSINESS
                | centers::J_RESERVED_PARKING
                | centers::J_8_BALL
                | centers::J_GROS_MICHEL
                | centers::J_CAVENDISH
        ) {
            return true;
        }
    }
    false
}

/// The boss discards cards at random before the hand is scored, and cards held in hand can score.
fn boss_takes_cards(game: &Game) -> bool {
    game.gs
        .blind
        .as_ref()
        .is_some_and(|b| !b.disabled && b.key == Some(blinds::BL_HOOK))
}

/// The two generators the scratch runs roll with: any fixed ones will do.
static ROLLS: LazyLock<[Rng; 2]> = LazyLock::new(|| [Rng::new("PREVIEW1"), Rng::new("PREVIEW2")]);

/// Two games the previews are worked out in, kept to reuse their memory.
pub struct Scratch {
    /// The run as the player knows it, copied once for each observation.
    known: Game,
    /// `known`, copied again and played on for each set of cards.
    played: Game,
}

impl Scratch {
    pub fn new(game: &Game) -> Self {
        Scratch {
            known: game.clone(),
            played: game.clone(),
        }
    }

    /// Turn the order of the face-down jokers around: another one that they may lie in.
    fn reorder_hidden_jokers(&mut self) {
        let areas = &mut self.known.gs.areas;
        let mut order: Vec<usize> = (0..areas.jokers().len()).collect();
        let hidden: Vec<usize> = order
            .iter()
            .copied()
            .filter(|&i| areas.jokers().at(i).facing == Facing::Back)
            .collect();
        for (&to, &from) in hidden.iter().zip(hidden.iter().rev()) {
            order[to] = from;
        }
        areas.reorder(AreaId::Jokers, &order);
    }

    /// Copy the run without anything the player can't see.
    fn know(&mut self, game: &Game) {
        self.known.clone_from(game);
        let areas = &mut self.known.gs.areas;
        // Aside, where nothing scores them but jokers that count the whole deck still do.
        for i in (0..areas.hand().len()).rev() {
            if areas.hand().at(i).facing == Facing::Back {
                let card = areas.remove(AreaId::Hand, i);
                areas.push(AreaId::Discard, card);
            }
        }
        let jokers = areas.jokers();
        if jokers.iter().any(|c| c.facing == Facing::Back) {
            let hidden: Vec<usize> = (0..jokers.len())
                .filter(|&i| jokers[i].facing == Facing::Back)
                .collect();
            let mut by_age = hidden.clone();
            by_age.sort_by_key(|&i| jokers[i].sort_id);
            let mut order: Vec<usize> = (0..jokers.len()).collect();
            for (&to, &from) in hidden.iter().zip(&by_age) {
                order[to] = from;
            }
            areas.reorder(AreaId::Jokers, &order);
        }
    }

    /// Play the cards, with every chance check at `bound` and the other rolls from `rolls`.
    fn play(&mut self, action: &Action, bound: RollBound) -> Option<LastScore> {
        self.played.clone_from(&self.known);
        self.played.set_roll_bound(Some(bound));
        self.played.step_in_place(action).ok()?;
        self.played.gs.sim.last_score
    }

    fn roll_with(&mut self, rolls: &Rng) {
        self.known.gs.rng.clone_from(rolls);
    }
}

/// Compute leak-free exact play previews for all legal subsets in `0..NUM_SUBSETS`.
///
/// Writes `NUM_SUBSETS * D_PREVIEW` floats into `out` (zero-initialized first).
/// Only active in `Phase::SelectingHand` when `hands_left > 0` and `enabled`.
pub fn compute_play_previews(
    game: &Game,
    scratch: &mut Scratch,
    forced_card: Option<usize>,
    enabled: bool,
    out: &mut [f32],
) {
    debug_assert_eq!(out.len(), NUM_SUBSETS * D_PREVIEW);
    out.fill(0.0);

    if !enabled || game.gs.phase != Phase::SelectingHand || game.gs.current_round.hands_left <= 0.0
    {
        return;
    }

    let hand = game.gs.areas.hand();
    let n_hand = hand.len().min(HAND_WINDOW);
    if n_hand == 0 {
        return;
    }

    // The cards in the 10-card window that can't be scored without telling what they are. Vampire
    // takes a stone off before the card scores, and so does Midas Mask when every card is a face.
    let active = |center| game.has_joker_center(center);
    let drains = active(centers::J_VAMPIRE)
        || (active(centers::J_MIDAS_MASK) && active(centers::J_PAREIDOLIA));
    let mut unknown_mask: u16 = 0;
    for i in 0..n_hand {
        if hand[i].facing == Facing::Back || (drains && hand[i].is_stone()) {
            unknown_mask |= 1u16 << i;
        }
    }

    // Any face-down card anywhere in hand (also beyond the window) must be hidden from scoring.
    // Scratch-hand positions after removing them: `remap[i]` for face-up card `i`.
    let any_face_down = hand.iter().any(|c| c.facing == Facing::Back);
    let mut remap = [0usize; HAND_WINDOW];
    {
        let mut k = 0usize;
        for i in 0..n_hand {
            remap[i] = k;
            if hand[i].facing != Facing::Back {
                k += 1;
            }
        }
    }

    let forced_bit: u16 = match forced_card {
        Some(f) if f < HAND_WINDOW => 1u16 << f,
        Some(_) => return, // Forced card is outside window; no window play is legal.
        None => 0,
    };

    let target = game.gs.blind.as_ref().map_or(1.0, |b| b.chips.max(1.0));
    let remaining = (target - game.gs.chips).max(1.0);
    let jokers = game.gs.areas.jokers();
    let hidden_order = jokers.iter().filter(|c| c.facing == Facing::Back).count() > 1;
    // Two samples of what may happen, not its bounds: they can't promise a win.
    let sampled = boss_takes_cards(game) || hidden_order;
    // Nor can a score that a face-down card in hand could lower.
    let held_matters = hand.iter().any(|c| c.facing == Facing::Back)
        && jokers.iter().any(|j| {
            !j.debuff && matches!(j.center, centers::J_BLACKBOARD | centers::J_RAISED_FIST)
        });
    let certain = !sampled && !held_matters;
    let check_high = has_stochastic_scoring(game) || sampled;
    let start_dollars = game.gs.dollars;

    scratch.know(game);
    let mut sel_buf: Vec<usize> = Vec::with_capacity(5);
    let mut scores_lo = [f64::NEG_INFINITY; NUM_SUBSETS];
    let mut valid_scored_count = 0usize;
    let mut max_score_lo = f64::NEG_INFINITY;

    let subsets = &*SUBSETS;
    for (s_idx, entry) in subsets.iter().enumerate() {
        if usize::from(entry.max_idx) >= n_hand {
            continue;
        }
        if forced_bit != 0 && (entry.bitmask & forced_bit) == 0 {
            continue;
        }

        let row = &mut out[s_idx * D_PREVIEW..(s_idx + 1) * D_PREVIEW];
        row[11] = f32::from(entry.len) / 5.0;

        // Strictly refuse to preview any subset containing an unknown card (zero-leak guarantee).
        if (entry.bitmask & unknown_mask) != 0 {
            row[13] = 1.0; // contains_unknown
            continue;
        }

        sel_buf.clear();
        for &c in &entry.cards[..usize::from(entry.len)] {
            let c = usize::from(c);
            sel_buf.push(if any_face_down { remap[c] } else { c });
        }
        // Low roll bound (deterministic floor, zero reads of the run's rolls).
        let action = Action::PlayHand(sel_buf.clone());
        scratch.roll_with(&ROLLS[0]);
        let Some(mut lo) = scratch.play(&action, RollBound::Low) else {
            continue;
        };
        let mut dollars = scratch.played.gs.dollars;
        let mut score_hi = lo.total.max(0.0);
        if check_high {
            scratch.roll_with(&ROLLS[1]);
            if hidden_order {
                scratch.reorder_hidden_jokers();
            }
            let high = scratch.play(&action, RollBound::High);
            if hidden_order {
                scratch.reorder_hidden_jokers(); // and back
            }
            if let Some(hi) = high {
                score_hi = score_hi.max(hi.total);
                // the second sample can be the worse one
                if hi.total < lo.total {
                    lo = hi;
                    dollars = scratch.played.gs.dollars;
                }
            }
        }
        let score_lo = lo.total.max(0.0);
        let chips_lo = lo.chips.max(0.0);
        let mult_lo = lo.mult.max(0.0);
        let delta_dollars_lo = (dollars - start_dollars) as f32;
        let hand_type_i = lo.hand_type.index() as f32;
        let debuffed_play = if lo.debuffed { 1.0 } else { 0.0 };

        scores_lo[s_idx] = score_lo;
        valid_scored_count += 1;
        if score_lo > max_score_lo {
            max_score_lo = score_lo;
        }

        let ratio = (score_lo / remaining).clamp(0.0, 4.0) as f32;
        row[0] = (1.0 + score_lo).ln() as f32 / 15.0; // scaled log score_lo
        row[1] = (1.0 + score_hi).ln() as f32 / 15.0; // scaled log score_hi
        row[2] = ratio; // fraction of remaining blind cleared (capped at 4.0)
        row[3] = if certain && score_lo >= remaining {
            1.0
        } else {
            0.0
        }; // guaranteed clear
        row[4] = if score_hi >= remaining { 1.0 } else { 0.0 }; // possible clear on high roll
        row[5] = (1.0 + chips_lo).ln() as f32 / 10.0;
        row[6] = (1.0 + mult_lo).ln() as f32 / 10.0;
        row[7] = (delta_dollars_lo / 10.0).clamp(-2.0, 5.0);
        row[8] = if score_hi > score_lo + 0.5 { 1.0 } else { 0.0 }; // has_rng_spread
        row[9] = debuffed_play;
        row[10] = (hand_type_i + 1.0) / (HandType::ALL.len() as f32);
        // row[11] already set to len / 5.0
        row[12] = if score_lo > 0.0 {
            ((score_lo / target.max(1.0)).ln_1p() as f32).clamp(0.0, 5.0) / 5.0
        } else {
            0.0
        };
        // row[13] = 0.0 (no unknown card)
    }

    // Second pass: relative rank & max-score indicator across legal scored subsets.
    if valid_scored_count > 0 && max_score_lo >= 0.0 {
        let log_max = (1.0 + max_score_lo).ln().max(1e-6);
        for (s_idx, &sc) in scores_lo.iter().enumerate() {
            if sc.is_finite() {
                let row = &mut out[s_idx * D_PREVIEW..(s_idx + 1) * D_PREVIEW];
                row[14] = ((1.0 + sc).ln() / log_max) as f32; // relative log-score vs best play
                row[15] = if (sc - max_score_lo).abs() <= 1e-3 {
                    1.0
                } else {
                    0.0
                };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jackdaw_core::card::set_base;
    use jackdaw_core::run::RunSpec;
    use jackdaw_data::{CardId, center_by_key};

    fn selecting_hand_game() -> Game {
        let mut g = Game::new_run(&RunSpec {
            back: center_by_key("b_red").unwrap(),
            stake: 1,
            seed: "LEAKTEST".to_string(),
            challenge: None,
        })
        .unwrap();
        g.step_in_place(&Action::SelectBlind).unwrap();
        assert_eq!(g.gs.phase, Phase::SelectingHand);
        g
    }

    fn previews(game: &Game) -> Vec<f32> {
        let mut scratch = Scratch::new(game);
        let mut out = vec![0.0f32; NUM_SUBSETS * D_PREVIEW];
        compute_play_previews(game, &mut scratch, None, true, &mut out);
        out
    }

    /// A face-down held card's enhancement must not change any preview row.
    #[test]
    fn face_down_held_steel_does_not_leak() {
        let mut plain = selecting_hand_game();
        let last = plain.gs.areas.hand().len() - 1;
        plain
            .gs
            .areas
            .get_mut(AreaId::Hand)
            .get_mut(last)
            .unwrap()
            .facing = Facing::Back;
        let mut steel = plain.clone();
        steel
            .gs
            .areas
            .get_mut(AreaId::Hand)
            .get_mut(last)
            .unwrap()
            .set_ability(centers::M_STEEL, 0.0);

        // Sanity: face-up, the Steel card does change scores of plays that hold it.
        let mut steel_up = steel.clone();
        steel_up
            .gs
            .areas
            .get_mut(AreaId::Hand)
            .get_mut(last)
            .unwrap()
            .facing = Facing::Front;
        let mut plain_up = plain.clone();
        plain_up
            .gs
            .areas
            .get_mut(AreaId::Hand)
            .get_mut(last)
            .unwrap()
            .facing = Facing::Front;
        assert_ne!(
            previews(&steel_up),
            previews(&plain_up),
            "Steel should matter face up"
        );

        let (a, b) = (previews(&plain), previews(&steel));
        assert!(
            a.iter().any(|&x| x > 0.0),
            "some face-up subsets are scored"
        );
        assert_eq!(a, b, "face-down held Steel leaked into previews");
    }

    /// The Hook's discards are drawn when the hand is played: previews must not know them.
    #[test]
    fn the_hooks_discards_do_not_leak() {
        let mut g = selecting_hand_game();
        g.gs.blind.as_mut().unwrap().key = Some(blinds::BL_HOOK);
        let last = g.gs.areas.hand().len() - 1;
        g.gs.areas
            .get_mut(AreaId::Hand)
            .get_mut(last)
            .unwrap()
            .set_ability(centers::M_STEEL, 0.0);
        let first = previews(&g);
        let mut spread = false;
        for seed in ["A", "B", "C", "D", "E"] {
            g.gs.rng = Rng::new(seed);
            assert_eq!(first, previews(&g), "the previews read the run's rolls");
        }
        for row in first.chunks(D_PREVIEW) {
            assert!(row[0] <= row[1], "the low score is above the high one");
            spread |= row[8] != 0.0;
        }
        assert!(
            spread,
            "nothing says that The Hook makes the score uncertain"
        );
    }

    /// Erosion counts the cards missing from the full deck. A face-down card isn't missing.
    #[test]
    fn face_down_cards_still_count_as_in_the_deck() {
        let mut g = selecting_hand_game();
        g.apply_setup_op(&serde_json::json!({"op": "add", "key": "j_erosion"}))
            .unwrap();
        let up = previews(&g);
        for i in [6, 7] {
            let hand = &mut g.gs.areas.get_mut(AreaId::Hand);
            hand.get_mut(i).unwrap().facing = Facing::Back;
        }
        let down = previews(&g);
        // the first card alone: no face-down card in it, and nothing held scores
        assert!(up[0] > 0.0);
        assert_eq!(up[..11], down[..11]);
    }

    /// Blackboard pays when every held card is black: a face-down one may not be.
    #[test]
    fn nothing_is_guaranteed_when_a_hidden_card_could_lower_it() {
        let mut g = selecting_hand_game();
        g.gs.blind.as_mut().unwrap().chips = 1.0;
        let sure = |g: &Game| previews(g).chunks(D_PREVIEW).any(|r| r[3] != 0.0);
        g.gs.areas.get_mut(AreaId::Hand).get_mut(7).unwrap().facing = Facing::Back;
        assert!(sure(&g));
        g.apply_setup_op(&serde_json::json!({"op": "add", "key": "j_blackboard"}))
            .unwrap();
        assert!(!sure(&g));
        g.gs.areas.get_mut(AreaId::Hand).get_mut(7).unwrap().facing = Facing::Front;
        assert!(sure(&g));
        g.gs.blind.as_mut().unwrap().key = Some(blinds::BL_HOOK);
        assert!(!sure(&g), "The Hook's discards are not known");
    }

    /// Vampire turns a Stone Card back into a card with a rank, which the player hasn't seen.
    #[test]
    fn a_stone_cards_rank_does_not_leak_through_vampire() {
        let mut g = selecting_hand_game();
        g.apply_setup_op(&serde_json::json!({"op": "add", "key": "j_vampire"}))
            .unwrap();
        g.gs.blind.as_mut().unwrap().chips = 1.0;
        let with = |front: u8, center| {
            let mut g = g.clone();
            let card = g.gs.areas.hand_mut().into_at(0);
            card.set_ability(center, 0.0);
            card.base = Some(set_base(None, CardId(front), true));
            previews(&g)
        };
        let (two, ace) = (with(0, centers::M_STONE), with(12, centers::M_STONE));
        assert_eq!(two, ace, "the previews show a Stone Card's rank");
        assert_ne!(with(0, centers::M_BONUS), with(12, centers::M_BONUS));
        assert_eq!((two[0], two[13]), (0.0, 1.0), "the Stone Card alone");
        assert!(two[D_PREVIEW] > 0.0, "the next card alone");
    }

    /// Amber Acorn turns a single joker over too, and the player knows which one they own.
    #[test]
    fn a_face_down_misprint_keeps_its_range() {
        let mut g = selecting_hand_game();
        g.apply_setup_op(&serde_json::json!({"op": "add", "key": "j_misprint"}))
            .unwrap();
        g.gs.areas.jokers_mut().into_at(0).facing = Facing::Back;
        let row = &previews(&g)[..D_PREVIEW];
        assert!(row[1] > row[0] && row[8] == 1.0);
    }

    /// Jokers that Amber Acorn turned over: their order must not change any preview.
    #[test]
    fn the_order_of_face_down_jokers_does_not_leak() {
        let mut g = selecting_hand_game();
        for key in ["j_joker", "j_cavendish"] {
            g.apply_setup_op(&serde_json::json!({"op": "add", "key": key}))
                .unwrap();
        }
        let shuffled = |face: Facing| {
            let mut out = Vec::new();
            for order in [[0, 1], [1, 0]] {
                let mut h = g.clone();
                h.gs.areas.reorder(AreaId::Jokers, &order);
                for i in 0..2 {
                    h.gs.areas
                        .get_mut(AreaId::Jokers)
                        .get_mut(i)
                        .unwrap()
                        .facing = face;
                }
                out.push(previews(&h));
            }
            out
        };
        let up = shuffled(Facing::Front);
        assert_ne!(up[0], up[1], "+4 before or after x3 should matter");
        let down = shuffled(Facing::Back);
        assert_eq!(down[0], down[1], "the order of face-down jokers shows");
        for (i, row) in down[0].chunks(D_PREVIEW).enumerate() {
            let real = [&up[0], &up[1]].map(|p| p[i * D_PREVIEW]);
            assert!((row[0] - real[0].min(real[1])).abs() < 1e-6);
            assert!((row[1] - real[0].max(real[1])).abs() < 1e-6);
        }
    }
}
