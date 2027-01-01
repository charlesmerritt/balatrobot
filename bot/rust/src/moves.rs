//! The fixed table of moves as a typed enum: what each of the `ACTION_DIM` ids means.

use jackdaw_core::action::Action;
use jackdaw_core::area::AreaId;
use jackdaw_core::state::HandSort;

use crate::constants::*;

/// A move that needs hand cards chosen first, or can be made at once if it takes none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CardUse {
    UseConsumable(usize),
    BuyAndUse(usize),
    PickPackCard(usize),
}

impl CardUse {
    pub fn source(self) -> (AreaId, usize) {
        match self {
            CardUse::UseConsumable(i) => (AreaId::Consumables, i),
            CardUse::BuyAndUse(i) => (AreaId::ShopJokers, i),
            CardUse::PickPackCard(i) => (AreaId::PackCards, i),
        }
    }

    pub fn action(self, targets: Option<Vec<usize>>) -> Action {
        match self {
            CardUse::UseConsumable(index) => Action::UseConsumable { index, targets },
            CardUse::BuyAndUse(index) => Action::BuyAndUse { index, targets },
            CardUse::PickPackCard(index) => Action::PickPackCard { index, targets },
        }
    }
}

/// One entry of the move table.
#[derive(Clone, Debug, PartialEq)]
pub enum Move {
    /// An engine action as it stands.
    Engine(Action),
    /// Reordering cards or jokers: free, but limited per turn.
    Reorder(Action),
    /// Using a card, perhaps after choosing its targets.
    Card(CardUse),
    TargetCard(usize),
    ConfirmTarget,
    CancelTarget,
}

fn subset(index: usize) -> Vec<usize> {
    let e = &SUBSETS[index];
    e.cards[..usize::from(e.len)]
        .iter()
        .map(|&c| usize::from(c))
        .collect()
}

/// What move `id` means, or `None` past the end of the table.
pub fn decode(id: usize) -> Option<Move> {
    let engine = |a| Some(Move::Engine(a));
    match id {
        _ if id < ACT_DISCARD_START => engine(Action::PlayHand(subset(id - ACT_PLAY_START))),
        _ if id < ACT_META_START => engine(Action::Discard(subset(id - ACT_DISCARD_START))),
        ACT_SELECT_BLIND => engine(Action::SelectBlind),
        ACT_SKIP_BLIND => engine(Action::SkipBlind),
        ACT_REROLL_BOSS => engine(Action::RerollBoss),
        ACT_CASH_OUT => engine(Action::CashOut),
        ACT_REROLL_SHOP => engine(Action::Reroll),
        ACT_NEXT_ROUND => engine(Action::NextRound),
        ACT_SKIP_PACK => engine(Action::SkipPack),
        ACT_SORT_HAND_RANK => Some(Move::Reorder(Action::SortHand(HandSort::Desc))),
        ACT_SORT_HAND_SUIT => Some(Move::Reorder(Action::SortHand(HandSort::SuitDesc))),
        _ if id < ACT_BUY_AND_USE_START => engine(Action::BuyCard(id - ACT_BUY_SHOP_START)),
        _ if id < ACT_REDEEM_VOUCHER_START => {
            Some(Move::Card(CardUse::BuyAndUse(id - ACT_BUY_AND_USE_START)))
        }
        _ if id < ACT_OPEN_BOOSTER_START => {
            engine(Action::RedeemVoucher(id - ACT_REDEEM_VOUCHER_START))
        }
        _ if id < ACT_PICK_PACK_START => engine(Action::OpenBooster(id - ACT_OPEN_BOOSTER_START)),
        _ if id < ACT_SELL_JOKER_START => {
            Some(Move::Card(CardUse::PickPackCard(id - ACT_PICK_PACK_START)))
        }
        _ if id < ACT_SELL_CONSUMABLE_START => engine(Action::SellCard {
            area: AreaId::Jokers,
            index: id - ACT_SELL_JOKER_START,
        }),
        _ if id < ACT_USE_CONSUMABLE_START => engine(Action::SellCard {
            area: AreaId::Consumables,
            index: id - ACT_SELL_CONSUMABLE_START,
        }),
        _ if id < ACT_SWAP_JOKER_RIGHT_START => Some(Move::Card(CardUse::UseConsumable(
            id - ACT_USE_CONSUMABLE_START,
        ))),
        _ if id < ACT_SWAP_HAND_RIGHT_START => Some(Move::Reorder(Action::SwapJokersRight(
            id - ACT_SWAP_JOKER_RIGHT_START,
        ))),
        _ if id < ACT_TARGET_CARD_START => Some(Move::Reorder(Action::SwapHandRight(
            id - ACT_SWAP_HAND_RIGHT_START,
        ))),
        _ if id < ACT_CONFIRM_TARGET => Some(Move::TargetCard(id - ACT_TARGET_CARD_START)),
        ACT_CONFIRM_TARGET => Some(Move::ConfirmTarget),
        ACT_CANCEL_TARGET => Some(Move::CancelTarget),
        _ => None,
    }
}

/// A short name for logs and reports, e.g. `play[0,2,4]` or `buy_card 1`.
pub fn label(id: usize) -> String {
    fn list(cards: &[usize]) -> String {
        let s: Vec<String> = cards.iter().map(ToString::to_string).collect();
        format!("[{}]", s.join(","))
    }
    let Some(m) = decode(id) else {
        return format!("invalid {id}");
    };
    match m {
        Move::TargetCard(i) => format!("target {i}"),
        Move::ConfirmTarget => "confirm_target".into(),
        Move::CancelTarget => "cancel_target".into(),
        Move::Card(CardUse::UseConsumable(i)) => format!("use {i}"),
        Move::Card(CardUse::BuyAndUse(i)) => format!("buy_and_use {i}"),
        Move::Card(CardUse::PickPackCard(i)) => format!("pick {i}"),
        Move::Engine(a) | Move::Reorder(a) => match a {
            Action::PlayHand(c) => format!("play{}", list(&c)),
            Action::Discard(c) => format!("discard{}", list(&c)),
            Action::SelectBlind => "select_blind".into(),
            Action::SkipBlind => "skip_blind".into(),
            Action::RerollBoss => "reroll_boss".into(),
            Action::CashOut => "cash_out".into(),
            Action::Reroll => "reroll".into(),
            Action::NextRound => "next_round".into(),
            Action::SkipPack => "skip_pack".into(),
            Action::BuyCard(i) => format!("buy_card {i}"),
            Action::RedeemVoucher(i) => format!("buy_voucher {i}"),
            Action::OpenBooster(i) => format!("buy_pack {i}"),
            Action::SellCard {
                area: AreaId::Jokers,
                index,
            } => format!("sell_joker {index}"),
            Action::SellCard { index, .. } => format!("sell_consumable {index}"),
            Action::SortHand(HandSort::SuitDesc) => "sort_suit".into(),
            Action::SortHand(_) => "sort_rank".into(),
            Action::SwapJokersRight(i) => format!("swap_jokers {i}"),
            Action::SwapHandRight(i) => format!("swap_hand {i}"),
            other => format!("{other:?}"),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_id_has_one_meaning_and_nothing_follows_the_table() {
        let mut seen = std::collections::HashSet::new();
        for id in 0..ACTION_DIM {
            assert!(decode(id).is_some(), "id {id}");
            assert!(seen.insert(label(id)), "id {id} repeats {}", label(id));
        }
        assert_eq!(decode(ACTION_DIM), None);
    }

    #[test]
    fn table_boundaries() {
        assert_eq!(decode(0), Some(Move::Engine(Action::PlayHand(vec![0]))));
        assert_eq!(
            decode(ACT_DISCARD_START),
            Some(Move::Engine(Action::Discard(vec![0])))
        );
        assert_eq!(
            decode(ACT_META_START - 1),
            Some(Move::Engine(Action::Discard(vec![5, 6, 7, 8, 9])))
        );
        assert_eq!(decode(ACT_TARGET_CARD_START), Some(Move::TargetCard(0)));
        assert_eq!(label(ACT_SELL_CONSUMABLE_START + 1), "sell_consumable 1");
    }
}
