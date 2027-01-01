//! One Balatro run as an environment: legal moves, steps, rewards and observations.
//!
//! The move table, target choice, free-move budget and order guard come from PRNT (commit
//! e10c2ec, MIT, see LICENSE-PRNT). Changed here: rewards are data (`reward.rs`), the moves can be
//! limited to those BalatroBot can make in Balatro, and steps with a single legal move are
//! taken without asking the policy.

use jackdaw_core::action::Action;
use jackdaw_core::area::AreaId;
use jackdaw_core::card::{Card, EditionKind, Facing, set_base};
use jackdaw_core::game::{Game, LuaState};
use jackdaw_core::rng::Rng;
use jackdaw_core::run::RunSpec;
use jackdaw_core::state::{BlindSlot, GameState, HandSort, Phase};
use jackdaw_data::{CardId, CenterId, CenterSet, blinds, center_by_key, centers};
use serde::Deserialize;

use crate::constants::*;
use crate::moves::{CardUse, Move, decode};
use crate::obs::{ObsOut, TargetSelectView, encode_obs};
use crate::preview::{Scratch, compute_play_previews};
use crate::reward::{Outcome, Reward, RewardSpec, StepEvents, reward};

/// Vanilla's seed alphabet: digits 1-9 and A-Z without O.
const SEED_ALPHABET: &[u8] = b"123456789ABCDEFGHIJKLMNPQRSTUVWXYZ";

/// Forced steps taken in a row at most. Each one changes the phase, uses a card up or brings Cerulean
/// Bell's card one place nearer, so no run gets near this.
const MAX_FORCED_STEPS: usize = 1000;

/// Which moves count as legal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Legality {
    /// Every move the game allows a player.
    Vanilla,
    /// Only the moves this repository's BalatroBot can make in Balatro.
    Balatrobot,
    /// Only the moves BalatroBot 1.5.2 can make, the version jackdaw implements.
    #[serde(rename = "balatrobot_1_5_2")]
    Balatrobot152,
}

/// What an environment plays and pays, from the experiment's config.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EnvSpec {
    /// Deck keys such as `b_checkered`. A run draws its deck and stake at random from the lists.
    pub decks: Vec<String>,
    /// Stakes, 1 (White) to 8 (Gold).
    pub stakes: Vec<u8>,
    /// Steps after which a run counts as lost.
    pub max_steps: u32,
    /// Free moves allowed between two real moves.
    pub max_free_moves: u8,
    pub legality: Legality,
    /// Compute the exact facts about every playable set of cards.
    pub previews: bool,
    /// Take a step with a single legal move without asking the policy.
    pub skip_forced: bool,
    pub reward: RewardSpec,
}

impl EnvSpec {
    pub fn from_json(s: &str) -> Result<EnvSpec, String> {
        let spec: EnvSpec = serde_json::from_str(s).map_err(|e| format!("env spec: {e}"))?;
        spec.backs()?;
        if spec.stakes.is_empty() || spec.stakes.iter().any(|s| !(1..=8).contains(s)) {
            return Err(format!("stakes must be 1 to 8, got {:?}", spec.stakes));
        }
        if spec.max_steps == 0 {
            return Err("max_steps must be at least 1".into());
        }
        spec.reward.validate()?;
        Ok(spec)
    }

    pub fn backs(&self) -> Result<Vec<CenterId>, String> {
        if self.decks.is_empty() {
            return Err("at least one deck is needed".into());
        }
        self.decks
            .iter()
            .map(|k| match center_by_key(k) {
                Some(c) if k.starts_with("b_") => Ok(c),
                _ => Err(format!("unknown deck {k:?}")),
            })
            .collect()
    }
}

fn is_aura(center: CenterId) -> bool {
    center.get().name == "Aura"
}

/// Exchange what is printed on two cards, and leave what the player sees of a face-down one.
fn swap_faces(a: &mut Card, b: &mut Card) {
    let forced = [a.ability.forced_selection, b.ability.forced_selection];
    std::mem::swap(a, b);
    std::mem::swap(&mut a.sort_id, &mut b.sort_id);
    std::mem::swap(&mut a.facing, &mut b.facing);
    std::mem::swap(&mut a.wheel_flipped, &mut b.wheel_flipped);
    std::mem::swap(&mut a.view_epoch, &mut b.view_epoch);
    std::mem::swap(&mut a.juice, &mut b.juice);
    [a.ability.forced_selection, b.ability.forced_selection] = forced;
}

/// A card waiting for its hand targets to be chosen.
#[derive(Clone, Copy, Debug)]
struct PendingTarget {
    kind: CardUse,
    card_sort_id: u32,
    center: CenterId,
    check_use: bool,
    min_cards: usize,
    max_cards: usize,
    selected_mask: u32,
}

/// What a step did. The `ep_*` fields describe the run that just ended, if one did.
#[derive(Clone, Copy, Debug, Default)]
pub struct StepResult {
    pub reward: Reward,
    /// The run was won or lost.
    pub terminated: bool,
    /// The run was stopped at the step limit. It counts as lost.
    pub truncated: bool,
    /// The move was not legal and nothing happened. Never true for a masked policy.
    pub refused: bool,
    pub ep_won: bool,
    pub ep_ante: f32,
    pub ep_blinds: f32,
    /// Blinds behind the run: cleared or skipped.
    pub ep_passed: f32,
    pub ep_steps: u32,
}

/// What a move id does in the current state.
enum Resolved {
    Engine { action: Action, free: bool },
    BeginTarget(PendingTarget),
    AddTarget(PendingTarget),
    Cancel,
    Refused,
}

#[inline]
pub fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn random_seed(state: &mut u64) -> String {
    // One draw per character: 34^8 seeds, all equally likely (up to 2^-59).
    (0..8)
        .map(|_| {
            let k = splitmix64(state) % SEED_ALPHABET.len() as u64;
            char::from(SEED_ALPHABET[k as usize])
        })
        .collect()
}

/// Hash the current (joker sort_ids, hand sort_ids) order for exact cycle prevention.
fn order_hash(joker_ids: &[u32], hand_names: &[u64]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |x: u64| {
        h ^= x;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(joker_ids.len() as u64);
    joker_ids.iter().for_each(|&id| mix(u64::from(id)));
    mix(0xffff_ffff);
    hand_names.iter().for_each(|&name| mix(name));
    h
}

/// What the player sees of a playing card. Two cards with the same look can't be told apart: any two
/// face-down cards, Stone Cards whatever they were before, or a card and its copy.
fn look(c: &Card) -> u64 {
    let forced = u64::from(c.ability.forced_selection);
    if c.facing == Facing::Back {
        return forced;
    }
    let front = face(c).map_or(0, |f| 1 + u64::from(f.0));
    let edition = c.edition.map_or(0, |e| 1 + e.kind as u64);
    let seal = c.seal.map_or(0, |s| 1 + s as u64);
    let bonus = u64::from(c.ability.perma_bonus as u16);
    2 | forced
        | u64::from(c.debuff) << 2
        | edition << 3
        | seal << 6
        | front << 9
        | u64::from(c.center.0) << 16
        | bonus << 32
}

/// The suit and rank a card shows. A Stone Card shows none.
fn face(c: &Card) -> Option<CardId> {
    c.base.filter(|_| !c.is_stone()).map(|b| b.front)
}

/// Whether the run counts as won.
///
/// Balatro sets `G.GAME.won` before its game-over test at the boss of the winning ante, so a loss
/// to that boss also leaves `won == true`. It is not a win. A loss later, in endless mode, keeps
/// the win.
#[inline]
pub fn is_run_won(gs: &GameState) -> bool {
    gs.won && !(gs.phase == Phase::GameOver && gs.round_resets.ante == gs.win_ante)
}

/// The set bits of a hand-card mask, in ascending order.
fn mask_to_indices(mask: u32) -> Vec<usize> {
    (0..32).filter(|i| mask & (1 << i) != 0).collect()
}

pub struct SingleEnv {
    pub game: Game,
    scratch: Scratch,
    backs: Vec<CenterId>,
    spec: EnvSpec,
    /// Start a new run when one ends.
    pub auto_reset: bool,

    rng_state: u64,
    step_count: u32,
    free_moves_used: u8,
    /// Free moves in this run that the reward counted.
    free_moves_charged: u32,
    target_cancels: u8,
    visited_orders: Vec<u64>,
    /// The hand cards by their sort id, under the names that the player can give them.
    names: Vec<(u32, u64)>,
    /// The sorts used since then: by rank, by suit.
    sorted: [bool; 2],
    pending: Option<PendingTarget>,
    blinds_cleared: u32,
    blinds_passed: u32,
}

impl SingleEnv {
    pub fn new(env_idx: usize, base_seed: u64, spec: EnvSpec, auto_reset: bool) -> Self {
        let backs = spec.backs().expect("spec was validated");
        let mut rng_state = base_seed
            .wrapping_add((env_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ 0xA076_1D64_78BD_642F;
        let game = Self::start(backs[0], spec.stakes[0], random_seed(&mut rng_state));
        let mut env = SingleEnv {
            scratch: Scratch::new(&game),
            game,
            backs,
            spec,
            auto_reset,
            rng_state,
            step_count: 0,
            free_moves_used: 0,
            free_moves_charged: 0,
            target_cancels: 0,
            visited_orders: Vec::with_capacity(16),
            names: Vec::with_capacity(16),
            sorted: [false; 2],
            pending: None,
            blinds_cleared: 0,
            blinds_passed: 0,
        };
        env.reset(None, None, None);
        env
    }

    fn start(back: CenterId, stake: u8, seed: String) -> Game {
        Game::new_run(&RunSpec {
            back,
            stake,
            seed,
            challenge: None,
        })
        .expect("a valid run")
    }

    pub fn set_reward(&mut self, r: RewardSpec) {
        self.spec.reward = r;
    }

    /// Start a new run on `seed`, `deck` and `stake`, or on random ones.
    pub fn reset(&mut self, seed: Option<&str>, deck: Option<CenterId>, stake: Option<u8>) {
        let back = deck.unwrap_or_else(|| {
            self.backs[(splitmix64(&mut self.rng_state) as usize) % self.backs.len()]
        });
        let stake = stake.unwrap_or_else(|| {
            let k = (splitmix64(&mut self.rng_state) as usize) % self.spec.stakes.len();
            self.spec.stakes[k]
        });
        let seed = seed.map_or_else(|| random_seed(&mut self.rng_state), ToOwned::to_owned);
        self.game = Self::start(back, stake, seed);
        self.begin_episode();
    }

    fn begin_episode(&mut self) {
        self.step_count = 0;
        self.free_moves_charged = 0;
        self.pending = None;
        self.blinds_cleared = 0;
        self.blinds_passed = Self::blinds_before(&self.game.gs);
        self.clear_free_moves();
    }

    /// Blinds already behind a run that starts from this state (0 for a new run).
    fn blinds_before(gs: &GameState) -> u32 {
        let slot = gs.blind_on_deck.unwrap_or(BlindSlot::Small).index() as f64;
        ((gs.round_resets.ante - 1.0) * 3.0 + slot).max(0.0) as u32
    }

    pub fn snapshot_json(&self) -> String {
        self.game.snapshot().to_string()
    }

    /// Take the run over from a snapshot. `resample` replaces everything hidden (deck order,
    /// future rolls) so that a saved state teaches a situation and not one seed. `same_run` keeps
    /// the counters: the snapshot is this run, as Balatro reports it.
    pub fn restore(
        &mut self,
        json: &str,
        resample: Option<u64>,
        same_run: bool,
    ) -> Result<(), String> {
        let val: serde_json::Value =
            serde_json::from_str(json).map_err(|e| format!("invalid snapshot: {e}"))?;
        let mut game = Game::from_snapshot(&val).map_err(|e| format!("invalid snapshot: {e}"))?;
        let hand = game.gs.areas.hand();
        if !same_run && hand.iter().filter(|c| c.ability.forced_selection).count() > 1 {
            return Err(
                "several cards marked by Cerulean Bell: which are selected isn't saved".into(),
            );
        }
        if same_run {
            // Snapshots leave out that a joker shakes because it is ready, which the player sees.
            let before = &self.game.gs.areas;
            game.gs.areas.jokers_mut().for_each(|c| {
                c.juice = before.card(c.sort_id).is_some_and(|b| b.juice);
            });
        }
        if !same_run {
            let mut fresh = Self::new(0, 0, self.spec.clone(), false);
            fresh.game = Game::from_snapshot(&val).map_err(|e| format!("invalid snapshot: {e}"))?;
            fresh.begin_episode();
            if !fresh.has_move() {
                return Err("no move is left in this state".into());
            }
        }
        self.game = game;
        if let Some(seed) = resample {
            self.resample_hidden(seed);
        }
        if !same_run {
            self.begin_episode();
        }
        Ok(())
    }

    /// Replace what the player cannot see: the draw pile's order, every future roll, which cards
    /// lie face down in the hand, the order of face-down jokers and what a Stone Card was before.
    pub fn resample_hidden(&mut self, seed: u64) {
        let mut state = seed ^ 0xD1B5_4A32_D192_ED03;
        let areas = &mut self.game.gs.areas;
        for i in 0..areas.hand().len() {
            let n = areas.deck().len();
            if n == 0 || areas.hand().at(i).facing == Facing::Front {
                continue;
            }
            let j = (splitmix64(&mut state) as usize) % n;
            // The Mark turns over face cards only, and a stone is none
            let mark = self.game.gs.blind.as_ref().and_then(|b| b.key) == Some(blinds::BL_MARK);
            let faces = [areas.hand().at(i), areas.deck().at(j)]
                .map(|c| !c.is_stone() && c.base.is_some_and(|b| matches!(b.value.id(), 11..=13)));
            if mark && faces[0] != faces[1] {
                continue;
            }
            let (mut held, mut drawn) = (*areas.hand().at(i), *areas.deck().at(j));
            // the face is exchanged, the card on the table stays where the player saw it
            swap_faces(&mut held, &mut drawn);
            *areas.hand_mut().into_at(i) = held;
            *areas.deck_mut().into_at(j) = drawn;
        }
        areas.for_each_card_mut(|_, c| {
            if c.is_stone() && c.base.is_some() {
                let front = CardId((splitmix64(&mut state) % 52) as u8);
                c.base = Some(set_base(None, front, true));
            }
        });
        // Jokers whose backs look alike. Orders tried before are known by the cards' ids.
        let look = |c: &Card| {
            let size = match c.center().name {
                "Half Joker" => 1,
                "Photograph" => 2,
                "Square Joker" => 3,
                "Wee Joker" => 4,
                _ => 0,
            };
            (
                jackdaw_core::legal::can_sell(c, AreaId::Jokers),
                c.juice,
                size,
            )
        };
        if self.visited_orders.len() <= 1 {
            let jokers = areas.jokers();
            let mut order: Vec<usize> = (0..jokers.len()).collect();
            for i in (1..order.len()).rev() {
                let j = (splitmix64(&mut state) as usize) % (i + 1);
                let alike = [i, j].map(|k| jokers.at(k)).map(|c| (c.facing, look(c)));
                if alike[0].0 == Facing::Back && alike[0] == alike[1] {
                    order.swap(i, j);
                }
            }
            areas.reorder(AreaId::Jokers, &order);
            let (j, h) = self.order_ids();
            self.visited_orders = vec![order_hash(&j, &h)];
        }
        let n = self.game.gs.areas.deck().len();
        let mut order: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            order.swap(i, (splitmix64(&mut state) as usize) % (i + 1));
        }
        self.game.gs.areas.reorder(AreaId::Deck, &order);
        let bound = self.game.roll_bound();
        self.game.gs.rng = Rng::new(&random_seed(&mut state));
        self.game.set_roll_bound(bound);
    }

    /// A decision between rounds (strategy), as opposed to one inside a round (tactics).
    pub fn is_strategy(&self) -> bool {
        self.game.gs.phase != Phase::SelectingHand
    }

    /// Blinds cleared or skipped so far.
    pub fn blinds_passed(&self) -> u32 {
        self.blinds_passed
    }

    // ---- Free moves -------------------------------------------------------------------------

    /// Name the hand cards by their looks. Those that look alike are numbered from the left, so the names
    /// hold no more than the player sees. It can follow a card that it moves itself, but not through a
    /// sort, which knows more of a card than it shows: the names are given again then.
    fn name_hand(&mut self) {
        let hand = self.game.gs.areas.hand();
        self.names.clear();
        for c in hand.iter() {
            let before = hand.iter().take(self.names.len());
            let number = before.filter(|&b| look(b) == look(c)).count() as u64;
            self.names.push((c.sort_id, look(c) << 8 | number));
        }
    }

    fn name_of(&self, c: &Card) -> u64 {
        let known = self.names.iter().find(|(id, _)| *id == c.sort_id);
        known.map_or(look(c) << 8, |&(_, name)| name)
    }

    /// The order of the jokers and of the hand, as far as the player can tell the cards apart.
    fn order_ids(&self) -> (Vec<u32>, Vec<u64>) {
        let areas = &self.game.gs.areas;
        (
            areas.ids(AreaId::Jokers).to_vec(),
            areas.hand().iter().map(|c| self.name_of(c)).collect(),
        )
    }

    fn clear_free_moves(&mut self) {
        self.free_moves_used = 0;
        self.target_cancels = 0;
        self.visited_orders.clear();
        self.sorted = [false; 2];
        self.name_hand();
        let (j, h) = self.order_ids();
        self.visited_orders.push(order_hash(&j, &h));
    }

    fn record_order(&mut self) {
        let (j, h) = self.order_ids();
        let hash = order_hash(&j, &h);
        if !self.visited_orders.contains(&hash) {
            self.visited_orders.push(hash);
        }
    }

    fn mark_joker_swaps(&self, mask: &mut [u8]) {
        let jokers = self.game.gs.areas.jokers();
        let (mut ids, hand) = self.order_ids();
        for i in 1..jokers.len().min(MAX_JOKER_TOKENS) {
            if jokers[i - 1].pinned || jokers[i].pinned {
                continue;
            }
            ids.swap(i - 1, i);
            if !self.visited_orders.contains(&order_hash(&ids, &hand)) {
                mask[ACT_SWAP_JOKER_RIGHT_START + i - 1] = 1;
            }
            ids.swap(i - 1, i);
        }
    }

    fn mark_hand_swaps(&self, mask: &mut [u8]) {
        let (jokers, mut ids) = self.order_ids();
        for i in 0..ids.len().saturating_sub(1).min(MAX_HAND_SWAPS) {
            mask[ACT_SWAP_HAND_RIGHT_START + i] = u8::from(self.can_swap(&jokers, &mut ids, i));
        }
    }

    /// Whether the card at `i` of this hand and the next one can change places: in an order not tried yet.
    fn can_swap(&self, jokers: &[u32], ids: &mut [u64], i: usize) -> bool {
        ids.swap(i, i + 1);
        let new = !self.visited_orders.contains(&order_hash(jokers, ids));
        ids.swap(i, i + 1);
        new
    }

    /// Cerulean Bell's card past the window blocks every play, so its way back is always open, one place
    /// at a time. It can't go round in circles: moving it out takes one of the free moves. Beyond the
    /// cards that swaps reach, the last swap brings it nearer wherever it isn't on offer as itself.
    fn mark_way_back(&self, mask: &mut [u8]) {
        if let Some(i) = self.way_back() {
            mask[ACT_SWAP_HAND_RIGHT_START + i.min(MAX_HAND_SWAPS - 1)] = 1;
        }
    }

    /// The swap that brings the first forced card past the window one place nearer to it. Forced cards
    /// right before it are not in its way: the card before them goes past them all.
    fn way_back(&self) -> Option<usize> {
        let forced = self.forced_cards();
        let far = *forced.iter().find(|&&f| f >= HAND_WINDOW)?;
        let free = (0..far).rev().find(|i| !forced.contains(i));
        Some(free.expect("fewer forced cards than the window holds"))
    }

    /// Whether sorting is worth offering: once for each order. Whether it would move a face-down
    /// card is not for the player to know, nor in which order it puts two Stone Cards or two cards
    /// of the same suit and rank: that hangs on the suit they had first. With such cards in hand each
    /// sort is offered once.
    fn can_sort(&self, mode: HandSort) -> bool {
        let hand = self.game.gs.areas.hand();
        let mut faces: Vec<Option<CardId>> = hand.iter().map(face).collect();
        faces.sort_by_key(|f| f.map(|f| f.0));
        let same = faces.windows(2).any(|w| w[0] == w[1]);
        if same || hand.iter().any(|c| c.facing == Facing::Back) {
            return !self.sorted[usize::from(mode == HandSort::SuitDesc)];
        }
        let mut keyed: Vec<(f64, u64)> = hand
            .iter()
            .map(|c| (c.get_nominal(mode == HandSort::SuitDesc), self.name_of(c)))
            .collect();
        keyed.sort_by(|a, b| b.0.total_cmp(&a.0));
        let sorted: Vec<u64> = keyed.into_iter().map(|(_, id)| id).collect();
        let (jokers, _) = self.order_ids();
        !self.visited_orders.contains(&order_hash(&jokers, &sorted))
    }

    // ---- Legal moves ------------------------------------------------------------------------

    /// The cards that are in every play and discard, and among the targets of every consumable: the one
    /// that Cerulean Bell holds selected, and the copies that Death makes of it, which stay selected
    /// too. No more than a play holds.
    fn forced_cards(&self) -> Vec<usize> {
        let hand = self.game.gs.areas.hand().iter().enumerate();
        let forced = hand.filter(|(_, c)| c.ability.forced_selection);
        forced.map(|(i, _)| i).take(5).collect()
    }

    fn has_free_move(&self) -> bool {
        self.free_moves_used < self.spec.max_free_moves
    }

    /// Whether the API takes a move that the game itself allows.
    fn bot_can(&self, m: &Action) -> bool {
        match self.spec.legality {
            Legality::Vanilla => true,
            Legality::Balatrobot => self.our_bot_can(m),
            Legality::Balatrobot152 => self.bot_1_5_2_can(m),
        }
    }

    /// This repository's BalatroBot takes every move but two: Ankh bought and used with full joker
    /// slots, which the game charges for and then doesn't use, and a Negative joker from a pack
    /// with more jokers than slots, which Steamodded gives no button. `balatro_rl.engines` adds the
    /// same requests to jackdaw's API.
    ///
    /// After a round only the cash-out is offered, and Wraith, which takes all money and so costs
    /// less before it, with a sale where it needs a free slot. Anything else can wait for the shop,
    /// one step later, and every round would otherwise end with a decision that isn't one.
    fn our_bot_can(&self, m: &Action) -> bool {
        let gs = &self.game.gs;
        let jokers = gs.areas.jokers().len() as f64;
        let is_wraith = |c: &Card| c.center().name == "Wraith";
        match m {
            Action::SwapJokersRight(_) if gs.phase == Phase::RoundEval => false,
            Action::SellCard { area, .. } if gs.phase == Phase::RoundEval => {
                *area == AreaId::Jokers
                    && jokers >= gs.joker_slots
                    && gs.areas.consumables().iter().any(is_wraith)
            }
            Action::UseConsumable { index, .. } if gs.phase == Phase::RoundEval => {
                gs.areas.consumables().get(*index).is_some_and(is_wraith)
            }
            Action::BuyAndUse { index, .. } => {
                let card = gs.areas.shop_jokers().get(*index);
                !(jokers >= gs.joker_slots && card.is_some_and(|c| c.center().name == "Ankh"))
            }
            Action::PickPackCard { index, .. } => {
                let card = gs.areas.get(AreaId::PackCards).get(*index);
                let is_joker = card.is_some_and(|c| c.center().set == CenterSet::Joker);
                !(is_joker && jokers > gs.joker_slots)
            }
            _ => true,
        }
    }

    /// The rules of `jackdaw_bot::bot_accepts`, checked against it in the tests, without its copy
    /// of the whole game for every question.
    fn bot_1_5_2_can(&self, m: &Action) -> bool {
        let gs = &self.game.gs;
        let in_round_or_shop = matches!(gs.phase, Phase::SelectingHand | Phase::Shop);
        // The API compares the number of jokers with the slots and makes no exception for a
        // Negative joker, which brings its own slot.
        let jokers_full = gs.areas.jokers().len() as f64 >= gs.joker_slots;
        let is_negative = |c: &jackdaw_core::card::Card| {
            c.edition.is_some_and(|e| e.kind == EditionKind::Negative)
        };
        match m {
            Action::RerollBoss | Action::BuyAndUse { .. } => false,
            Action::SellCard { area, index } => {
                in_round_or_shop && !(*area == AreaId::Jokers && self.sale_never_ends(*index))
            }
            Action::SwapJokersRight(_) => in_round_or_shop || gs.phase == Phase::PackOpening,
            Action::BuyCard(_) | Action::PickPackCard { .. } | Action::UseConsumable { .. } => {
                let joker = match m {
                    Action::BuyCard(i) => gs.areas.shop_jokers().get(*i),
                    Action::PickPackCard { index, .. } => gs.areas.pack_cards().get(*index),
                    _ => None,
                };
                if jokers_full && joker.is_some_and(is_negative) {
                    return false;
                }
                if matches!(m, Action::UseConsumable { .. }) {
                    return in_round_or_shop && jackdaw_bot::bot_accepts(&self.game, m);
                }
                true
            }
            _ => true,
        }
    }

    /// BalatroBot 1.5.2 waits for good for the number of jokers to go down after a sale, and a
    /// ready Invisible Joker leaves a copy of another joker in its place. Which of the face-down
    /// jokers it is, the player can't see: while one of them is, none of them is for sale.
    fn sale_never_ends(&self, joker: usize) -> bool {
        let jokers = self.game.gs.areas.jokers();
        // a debuffed one is sold without a copy
        let ready = |c: &Card| {
            !c.debuff
                && c.center == jackdaw_data::centers::J_INVISIBLE
                && c.ability.invis_rounds.unwrap_or(0.0) >= 2.0
        };
        jokers.len() > 1
            && jokers.get(joker).is_some_and(|c| match c.facing {
                Facing::Front => ready(c),
                Facing::Back => jokers.iter().any(|c| c.facing == Facing::Back && ready(c)),
            })
    }

    /// The first selection a consumable could be used with, for asking the API about it.
    fn probe_use(&self, index: usize, sort_id: u32) -> Option<Action> {
        let targets = self.game.consumable_use(sort_id, true)?;
        Some(Action::UseConsumable { index, targets })
    }

    /// Write 1 for every legal move, 0 for the rest.
    pub fn write_action_mask(&self, mask: &mut [u8]) {
        debug_assert_eq!(mask.len(), ACTION_DIM);
        mask.fill(0);
        let gs = &self.game.gs;
        if gs.phase == Phase::GameOver {
            return;
        }
        if let Some(pt) = self.pending {
            self.mark_targets(&pt, mask);
            return;
        }
        let free = self.has_free_move();
        match gs.phase {
            Phase::BlindSelect => {
                mask[ACT_SELECT_BLIND] = 1;
                let slot = gs.blind_on_deck.unwrap_or(BlindSlot::Small);
                mask[ACT_SKIP_BLIND] = u8::from(slot != BlindSlot::Boss);
                mask[ACT_REROLL_BOSS] =
                    u8::from(self.game.boss_reroll_allowed() && self.bot_can(&Action::RerollBoss));
            }
            Phase::SelectingHand => self.mark_round(free, mask),
            Phase::RoundEval => {
                mask[ACT_CASH_OUT] = 1;
            }
            Phase::Shop | Phase::PackOpening => {
                for a in self.game.legal_actions() {
                    let id = match &a {
                        Action::BuyCard(i) if *i < MAX_SHOP_CARD_TOKENS => ACT_BUY_SHOP_START + i,
                        Action::BuyAndUse { index: i, .. } if *i < MAX_SHOP_CARD_TOKENS => {
                            ACT_BUY_AND_USE_START + i
                        }
                        Action::RedeemVoucher(i) if *i < MAX_VOUCHER_TOKENS => {
                            ACT_REDEEM_VOUCHER_START + i
                        }
                        Action::OpenBooster(i) if *i < MAX_BOOSTER_TOKENS => {
                            ACT_OPEN_BOOSTER_START + i
                        }
                        Action::PickPackCard { index: i, .. } if *i < MAX_PACK_TOKENS => {
                            ACT_PICK_PACK_START + i
                        }
                        Action::Reroll => ACT_REROLL_SHOP,
                        Action::NextRound => ACT_NEXT_ROUND,
                        Action::SkipPack => ACT_SKIP_PACK,
                        _ => continue,
                    };
                    let aims = match &a {
                        Action::PickPackCard { index, .. } => gs
                            .areas
                            .pack_cards()
                            .get(*index)
                            .is_none_or(|c| self.can_aim(c)),
                        _ => true,
                    };
                    if aims && self.bot_can(&a) {
                        mask[id] = 1;
                    }
                }
                if self.skips_without_hand() {
                    mask[ACT_SKIP_PACK] = 1;
                }
                if free && gs.phase == Phase::PackOpening {
                    self.mark_hand_swaps(mask);
                }
            }
            Phase::GameOver => {}
        }
        self.mark_inventory(free, mask);
    }

    /// Choosing 1 to 3 hand cards for a consumable. Cards are only added, so choosing cannot loop.
    fn mark_targets(&self, pt: &PendingTarget, mask: &mut [u8]) {
        let hand = self.game.gs.areas.hand();
        let hand_len = hand.len().min(MAX_HAND_TOKENS);
        let count = pt.selected_mask.count_ones() as usize;
        let usable = |m: u32| {
            self.game
                .usable_with(pt.card_sort_id, &mask_to_indices(m), pt.check_use)
        };
        let mut any = false;
        if count < pt.max_cards {
            for i in 0..hand_len {
                let bit = 1u32 << i;
                if pt.selected_mask & bit != 0 {
                    continue;
                }
                // Aura refuses a card with an edition. A face-down card may have one: the player
                // would only be told by trying, so it is never offered.
                if is_aura(pt.center) && hand.at(i).facing == Facing::Back {
                    continue;
                }
                // The last card must leave a usable set.
                if count + 1 == pt.max_cards && !usable(pt.selected_mask | bit) {
                    continue;
                }
                mask[ACT_TARGET_CARD_START + i] = 1;
                any = true;
            }
        }
        if (pt.min_cards..=pt.max_cards).contains(&count) && usable(pt.selected_mask) {
            mask[ACT_CONFIRM_TARGET] = 1;
            any = true;
        }
        // One change of mind per turn, and always a way out of a dead end.
        if self.target_cancels == 0 || !any {
            mask[ACT_CANCEL_TARGET] = 1;
        }
    }

    fn mark_round(&self, free: bool, mask: &mut [u8]) {
        let gs = &self.game.gs;
        let n_hand = gs.areas.hand().len();
        let window = n_hand.min(HAND_WINDOW);
        let forced = self.forced_cards();
        let can_play = u8::from(gs.current_round.hands_left > 0.0);
        let can_discard = u8::from(gs.current_round.discards_left > 0.0);
        if forced.iter().all(|&f| f < HAND_WINDOW) {
            let forced = forced.iter().fold(0u16, |bits, f| bits | 1 << f);
            for (s, e) in SUBSETS.iter().enumerate() {
                if usize::from(e.max_idx) < window && e.bitmask & forced == forced {
                    mask[ACT_PLAY_START + s] = can_play;
                    mask[ACT_DISCARD_START + s] = can_discard;
                }
            }
        }
        if free && n_hand > 1 {
            mask[ACT_SORT_HAND_RANK] = u8::from(self.can_sort(HandSort::Desc));
            mask[ACT_SORT_HAND_SUIT] = u8::from(self.can_sort(HandSort::SuitDesc));
        }
        if free {
            self.mark_hand_swaps(mask);
        }
        self.mark_way_back(mask);
    }

    /// What can be done with the jokers and consumables at any time.
    fn mark_inventory(&self, free: bool, mask: &mut [u8]) {
        let areas = &self.game.gs.areas;
        let sell = |area, index| self.bot_can(&Action::SellCard { area, index });
        for (i, j) in areas.jokers().iter().take(MAX_JOKER_TOKENS).enumerate() {
            if jackdaw_core::legal::can_sell(j, AreaId::Jokers) && sell(AreaId::Jokers, i) {
                mask[ACT_SELL_JOKER_START + i] = 1;
            }
        }
        for (i, c) in areas
            .consumables()
            .iter()
            .take(MAX_CONSUMABLE_TOKENS)
            .enumerate()
        {
            if jackdaw_core::legal::can_sell(c, AreaId::Consumables) && sell(AreaId::Consumables, i)
            {
                mask[ACT_SELL_CONSUMABLE_START + i] = 1;
            }
            if self.can_aim(c)
                && self.game.consumable_usable(c.sort_id, true)
                && self
                    .probe_use(i, c.sort_id)
                    .is_some_and(|a| self.bot_can(&a))
            {
                mask[ACT_USE_CONSUMABLE_START + i] = 1;
            }
        }
        if free && self.bot_can(&Action::SwapJokersRight(0)) {
            self.mark_joker_swaps(mask);
        }
    }

    /// Whether a consumable that needs hand cards can be given some that the player knows it takes.
    /// The forced cards are always among them. Past the last card that can be chosen, they have to come
    /// back first. Cryptid would copy Cerulean Bell's card with its mark, but not selected: nothing on
    /// the table tells that copy from another card, yet the engines ask for it. So it has to wait.
    fn can_aim(&self, c: &Card) -> bool {
        let hand = self.game.gs.areas.hand();
        let takes = |h: &Card| h.facing == Facing::Front && h.edition.is_none();
        let Some((_, most)) = self.targets_of(c) else {
            return true;
        };
        let forced = self.forced_cards();
        if forced.is_empty() {
            return !is_aura(c.center) || hand.iter().take(MAX_HAND_TOKENS).any(takes);
        }
        let fits = |&f: &usize| f < MAX_HAND_TOKENS && (!is_aura(c.center) || takes(hand.at(f)));
        c.center != centers::C_CRYPTID && forced.len() <= most && forced.iter().all(fits)
    }

    /// How many hand cards a consumable takes, at least and at most. None if it takes none.
    fn targets_of(&self, c: &Card) -> Option<(usize, usize)> {
        if !c.center().consumeable {
            return None;
        }
        let least = self.game.selection_size(c.sort_id)?;
        let most = match c.center().config_num("max_highlighted") {
            _ if is_aura(c.center) => 1,
            Some(v) => v as usize,
            None => least,
        };
        Some((least, most.max(least)))
    }

    // ---- Observations -----------------------------------------------------------------------

    /// Write the observation, the play facts and the legal moves into the caller's buffers.
    pub fn write_state(&mut self, obs: &mut ObsOut<'_>, previews: &mut [f32], mask: &mut [u8]) {
        let view = self
            .pending
            .map_or_else(TargetSelectView::default, |pt| TargetSelectView {
                active: true,
                selected_mask: pt.selected_mask,
                min_cards: pt.min_cards,
                max_cards: pt.max_cards,
                source_center: Some(pt.center),
                source: Some(pt.kind.source()),
            });
        encode_obs(
            &self.game,
            view,
            self.free_moves_used,
            self.spec.max_free_moves,
            obs,
        );
        let forced = self.forced_cards();
        compute_play_previews(
            &self.game,
            &mut self.scratch,
            &forced,
            self.spec.previews && self.pending.is_none(),
            previews,
        );
        self.write_action_mask(mask);
    }

    // ---- Steps ------------------------------------------------------------------------------

    /// Start choosing targets for a card that needs them, or use it as it is.
    fn use_card(&self, kind: CardUse) -> Resolved {
        let (area, index) = kind.source();
        let areas = &self.game.gs.areas;
        let card = match area {
            AreaId::Consumables => areas.consumables().get(index),
            AreaId::ShopJokers => areas.shop_jokers().get(index),
            _ => areas.pack_cards().get(index),
        };
        let Some(card) = card else {
            return Resolved::Refused;
        };
        let Some((min_cards, max_cards)) = self.targets_of(card) else {
            return Resolved::Engine {
                action: kind.action(None),
                free: false,
            };
        };
        let forced = self.forced_cards().into_iter();
        let selected_mask = forced
            .filter(|&f| f < MAX_HAND_TOKENS)
            .fold(0, |bits, f| bits | 1u32 << f);
        Resolved::BeginTarget(PendingTarget {
            kind,
            card_sort_id: card.sort_id,
            center: card.center,
            check_use: !matches!(kind, CardUse::BuyAndUse(_)),
            min_cards,
            max_cards,
            selected_mask,
        })
    }

    fn resolve(&self, id: usize) -> Resolved {
        let Some(m) = decode(id) else {
            return Resolved::Refused;
        };
        match (self.pending, m) {
            (Some(mut pt), Move::TargetCard(i)) => {
                pt.selected_mask |= 1 << i;
                Resolved::AddTarget(pt)
            }
            (Some(pt), Move::ConfirmTarget) => Resolved::Engine {
                action: pt.kind.action(Some(mask_to_indices(pt.selected_mask))),
                free: false,
            },
            (Some(_), Move::CancelTarget) => Resolved::Cancel,
            (Some(_), _) => Resolved::Refused,
            (None, Move::Engine(action)) => Resolved::Engine {
                action,
                free: false,
            },
            (None, Move::Reorder(Action::SwapHandRight(i))) => {
                let far = self.way_back().filter(|&far| {
                    let (jokers, mut ids) = self.order_ids();
                    i == MAX_HAND_SWAPS - 1
                        && far > i
                        && !(self.has_free_move() && self.can_swap(&jokers, &mut ids, i))
                });
                let at = far.unwrap_or(i);
                Resolved::Engine {
                    action: Action::SwapHandRight(at),
                    free: true,
                }
            }
            (None, Move::Reorder(action)) => Resolved::Engine { action, free: true },
            (None, Move::Card(kind)) => self.use_card(kind),
            (None, _) => Resolved::Refused,
        }
    }

    /// The BalatroBot request a move sends: `None` if it sends nothing (choosing a target).
    pub fn bot_request(&self, id: usize) -> Result<Option<(String, String)>, String> {
        match self.resolve(id) {
            Resolved::Refused => Err(format!("move {id} means nothing here")),
            Resolved::Engine { action, .. } => {
                // the two moves BalatroBot 1.5.2 has no request for
                match action {
                    Action::RerollBoss => return Ok(Some(("reroll".into(), "{}".into()))),
                    Action::BuyAndUse { index, .. } => {
                        let params = format!(r#"{{"card":{index},"use":true}}"#);
                        return Ok(Some(("buy".into(), params)));
                    }
                    _ => {}
                }
                let (method, params) = jackdaw_bot::translate(&self.game, &action)
                    .ok_or_else(|| format!("BalatroBot has no request for {action:?}"))?;
                let json = jackdaw_bot::json::from_value(&jackdaw_bot::lua::Value::Table(params))
                    .and_then(|v| jackdaw_bot::json::encode(&v))
                    .map_err(|e| format!("{method}: {e:?}"))?;
                // an empty Lua table encodes as []
                let json = if json == "[]" { "{}".into() } else { json };
                Ok(Some((method.to_owned(), json)))
            }
            _ => Ok(None),
        }
    }

    /// Take one move. An illegal one changes nothing and is reported as refused.
    /// `asked`: the policy chose it, so it counts as a step.
    fn advance(&mut self, id: usize, asked: bool) -> StepResult {
        let phase_before = self.game.gs.phase;
        let was_boss = self.game.gs.blind.as_ref().is_some_and(|b| b.boss);
        let passed_before = self.blinds_passed;
        let mut mask = [0u8; ACTION_DIM];
        self.write_action_mask(&mut mask);
        if mask.get(id) != Some(&1) {
            return StepResult {
                refused: true,
                ..Default::default()
            };
        }
        self.step_count += u32::from(asked);
        let mut free_move = false;
        match self.resolve(id) {
            Resolved::Engine { action, free } => {
                self.pending = None;
                free_move = free;
                let hand_sort = self.game.gs.hand_sort;
                if action == Action::SkipPack && self.skips_without_hand() {
                    self.game.rt.state = LuaState::BuffoonPack; // one that deals no hand
                }
                if let Err(e) = self.game.step(&action) {
                    // A legal move the engine then refuses is a bug here or in the engine: fail
                    // loudly instead of training on it.
                    panic!("legal move {id} ({action:?}) refused: {e}");
                }
                if let Action::SortHand(mode) = action {
                    self.sorted[usize::from(mode == HandSort::SuitDesc)] = true;
                    self.name_hand();
                    // where cards look alike, the orders tried before now go by other names
                    if self.names.iter().any(|(_, name)| name & 0xff != 0) {
                        self.visited_orders.clear();
                    }
                }
                // BalatroBot sorts by rearranging the cards once: the game goes on dealing them in
                // the order it had, so it must here too.
                if self.spec.legality != Legality::Vanilla && matches!(action, Action::SortHand(_))
                {
                    self.game.gs.hand_sort = hand_sort;
                }
            }
            Resolved::BeginTarget(pt) | Resolved::AddTarget(pt) => self.pending = Some(pt),
            Resolved::Cancel => {
                self.pending = None;
                self.target_cancels = self.target_cancels.saturating_add(1);
                free_move = true;
            }
            Resolved::Refused => unreachable!("legal move {id} means nothing"),
        }
        let charged = free_move && self.free_moves_charged < self.spec.reward.free_moves_charged;
        if free_move {
            self.free_moves_charged += u32::from(charged);
            self.free_moves_used = self.free_moves_used.saturating_add(1);
            self.record_order();
        } else if self.pending.is_none() {
            self.clear_free_moves();
        }

        let gs = &self.game.gs;
        let won = is_run_won(gs);
        let over = won || self.stuck() || gs.phase == Phase::GameOver;
        let cleared = phase_before == Phase::SelectingHand && (gs.phase == Phase::RoundEval || won);
        let skipped = phase_before == Phase::BlindSelect && id == ACT_SKIP_BLIND;
        self.blinds_cleared += u32::from(cleared);
        self.blinds_passed += u32::from(cleared || skipped);
        let target = gs.blind.as_ref().map_or(1.0, |b| b.chips.max(1.0));
        let truncated = !over && self.step_count >= self.spec.max_steps;
        let outcome = match (won, over || truncated) {
            (true, _) => Outcome::Won,
            (false, true) => Outcome::Lost,
            _ => Outcome::Running,
        };
        let reward = reward(
            &self.spec.reward,
            &StepEvents {
                blind_cleared: cleared,
                boss_cleared: cleared && was_boss,
                free_move: charged,
                outcome,
                round_progress: gs.chips / target,
                passed_before,
                passed_after: self.blinds_passed,
            },
        );
        StepResult {
            reward,
            terminated: over,
            truncated,
            refused: false,
            ep_won: won,
            ep_ante: gs.round_resets.ante as f32,
            ep_blinds: self.blinds_cleared as f32,
            ep_passed: self.blinds_passed as f32,
            ep_steps: self.step_count,
        }
    }

    /// Whether an open pack can be skipped though the hand it dealt is gone: Steamodded lets the player,
    /// Balatro alone and jackdaw don't.
    fn skips_without_hand(&self) -> bool {
        let areas = &self.game.gs.areas;
        self.spec.legality != Legality::Vanilla
            && matches!(
                self.game.rt.state,
                LuaState::TarotPack | LuaState::SpectralPack
            )
            && areas.hand().is_empty()
            && !areas.pack_cards().is_empty()
    }

    /// Immolate can destroy the hand of a Spectral pack and leave only cards that need one. Without
    /// Steamodded, Balatro hangs there: the run is lost.
    fn stuck(&self) -> bool {
        self.game.gs.phase == Phase::PackOpening
            && self.game.gs.areas.hand().is_empty()
            && self.pending.is_none()
            && !self.has_move()
    }

    fn has_move(&self) -> bool {
        let mut mask = [0u8; ACTION_DIM];
        self.write_action_mask(&mut mask);
        mask.contains(&1)
    }

    /// The only legal move, if there is exactly one.
    pub fn forced_move(&self) -> Option<usize> {
        let mut mask = [0u8; ACTION_DIM];
        self.write_action_mask(&mut mask);
        let mut legal = mask.iter().enumerate().filter(|(_, m)| **m != 0);
        match (legal.next(), legal.next()) {
            (Some((id, _)), None) => Some(id),
            _ => None,
        }
    }

    /// Take the policy's move, then every forced one, and start a new run if this one ended.
    pub fn step(&mut self, id: usize) -> StepResult {
        let mut res = self.advance(id, true);
        if self.spec.skip_forced && !res.refused {
            for _ in 0..MAX_FORCED_STEPS {
                if res.terminated || res.truncated {
                    break;
                }
                let Some(forced) = self.forced_move() else {
                    break;
                };
                let mut next = self.advance(forced, false);
                next.reward += res.reward;
                res = next;
            }
        }
        if (res.terminated || res.truncated) && self.auto_reset {
            self.reset(None, None, None);
        }
        res
    }
}

#[cfg(test)]
#[path = "env_tests.rs"]
mod tests;
