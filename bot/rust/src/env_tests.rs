use super::*;
use jackdaw_bot::bot_accepts;
use jackdaw_core::card::Suit;

const REWARD: RewardSpec = RewardSpec {
    win: 4.0,
    loss: 0.0,
    blind: 0.1,
    boss_bonus: 0.15,
    loss_progress: 0.02,
    free_move: -0.001,
    free_moves_charged: 300,
    potential: 0.0,
};

/// Cerulean Bell's hold on a hand card: marked and selected.
fn force(env: &mut SingleEnv, i: usize) {
    let card = env.game.gs.areas.hand_mut().into_at(i);
    card.ability.forced_selection = true;
    let id = card.sort_id;
    env.game.rt.highlighted.push(id);
}

/// Deal from the top of the draw pile until the hand holds `n` cards.
fn deal_up_to(env: &mut SingleEnv, n: usize) {
    while env.game.gs.areas.hand().len() < n {
        let card = env.game.gs.areas.remove(AreaId::Deck, 0);
        env.game.gs.areas.push(AreaId::Hand, card);
    }
}

fn spec(legality: Legality, skip_forced: bool) -> EnvSpec {
    EnvSpec {
        decks: vec!["b_checkered".into(), "b_ghost".into(), "b_red".into()],
        stakes: vec![1, 8],
        max_steps: 400,
        max_free_moves: 4,
        legality,
        previews: false,
        skip_forced,
        reward: REWARD,
    }
}

struct Buffers {
    global: Vec<f32>,
    valid: Vec<u8>,
    kind: Vec<i16>,
    center: Vec<i16>,
    slot: Vec<i16>,
    feats: Vec<f32>,
    previews: Vec<f32>,
    mask: Vec<u8>,
}

impl Buffers {
    fn new() -> Self {
        Buffers {
            global: vec![0.0; D_GLOBAL],
            valid: vec![0; MAX_TOKENS],
            kind: vec![0; MAX_TOKENS],
            center: vec![0; MAX_TOKENS],
            slot: vec![0; MAX_TOKENS],
            feats: vec![0.0; MAX_TOKENS * D_TOKEN],
            previews: vec![0.0; NUM_SUBSETS * D_PREVIEW],
            mask: vec![0; ACTION_DIM],
        }
    }

    fn write(&mut self, env: &mut SingleEnv) {
        let mut obs = ObsOut {
            global: &mut self.global,
            tok_valid: &mut self.valid,
            tok_kind: &mut self.kind,
            tok_center: &mut self.center,
            tok_slot: &mut self.slot,
            tok_feats: &mut self.feats,
        };
        env.write_state(&mut obs, &mut self.previews, &mut self.mask);
    }

    fn all(&self) -> (Vec<f32>, Vec<i16>, Vec<u8>) {
        (
            [&self.global[..], &self.feats, &self.previews].concat(),
            [&self.kind[..], &self.center, &self.slot].concat(),
            [&self.valid[..], &self.mask].concat(),
        )
    }
}

/// A legal move that reaches shops: any strategy move, and the best-scoring play of a few.
fn pick(env: &SingleEnv, mask: &[u8], rng: &mut u64) -> usize {
    let legal: Vec<usize> = (0..ACTION_DIM).filter(|&i| mask[i] != 0).collect();
    assert!(
        !legal.is_empty(),
        "no legal move in {:?}",
        env.game.gs.phase
    );
    let plays: Vec<usize> = legal
        .iter()
        .copied()
        .filter(|&i| i < ACT_DISCARD_START)
        .collect();
    if !plays.is_empty() && !splitmix64(rng).is_multiple_of(4) {
        let score = |id: usize| {
            let mut g = env.game.clone();
            let Some(Move::Engine(a)) = decode(id) else {
                unreachable!()
            };
            g.step(&a)
                .map_or(-1.0, |_| g.gs.sim.last_score.map_or(0.0, |s| s.total))
        };
        return (0..40)
            .map(|_| plays[(splitmix64(rng) as usize) % plays.len()])
            .max_by(|&a, &b| score(a).total_cmp(&score(b)))
            .unwrap();
    }
    legal[(splitmix64(rng) as usize) % legal.len()]
}

fn walk(spec: EnvSpec, seed: u64, steps: usize, mut visit: impl FnMut(&mut SingleEnv, &[u8])) {
    let mut env = SingleEnv::new(0, seed, spec, true);
    let mut rng = seed;
    let mut mask = vec![0u8; ACTION_DIM];
    for _ in 0..steps {
        env.write_action_mask(&mut mask);
        visit(&mut env, &mask);
        let id = pick(&env, &mask, &mut rng);
        assert!(!env.step(id).refused);
    }
}

#[test]
fn a_loss_to_the_last_boss_is_not_a_win() {
    let mut env = SingleEnv::new(0, 1, spec(Legality::Vanilla, false), false);
    let gs = &mut env.game.gs;
    (gs.won, gs.win_ante) = (true, 8.0);
    for (phase, ante, won) in [
        (Phase::GameOver, 8.0, false),
        (Phase::RoundEval, 8.0, true),
        (Phase::GameOver, 9.0, true), // lost later, in endless mode
    ] {
        gs.phase = phase;
        gs.round_resets.ante = ante;
        assert_eq!(is_run_won(gs), won, "{phase:?} at ante {ante}");
    }
}

/// Play the ante 8 boss with one hand left, and win or lose it.
fn last_boss(chips: f64) -> StepResult {
    let mut env = SingleEnv::new(0, 7, spec(Legality::Vanilla, false), false);
    let gs = &mut env.game.gs;
    gs.round_resets.ante = 8.0;
    gs.blind_on_deck = Some(BlindSlot::Boss);
    assert!(!env.step(ACT_SELECT_BLIND).refused);
    let gs = &mut env.game.gs;
    gs.current_round.hands_left = 1.0;
    let blind = gs.blind.as_mut().expect("a blind");
    assert!(blind.boss);
    blind.chips = chips;
    let mut mask = vec![0u8; ACTION_DIM];
    env.write_action_mask(&mut mask);
    let play = (0..ACT_DISCARD_START).rfind(|&i| mask[i] != 0).unwrap();
    env.step(play)
}

#[test]
fn the_win_reward_needs_the_last_boss_beaten() {
    let lost = last_boss(1e12);
    assert!(lost.terminated && !lost.ep_won, "{lost:?}");
    assert_eq!(lost.reward.outcome, 0.0);
    assert!(lost.reward.progress < 0.03);
    let won = last_boss(1.0);
    assert!(won.terminated && won.ep_won, "{won:?}");
    assert_eq!(won.reward.outcome, 4.0);
    assert!((won.reward.progress - 0.25).abs() < 1e-6);
}

#[test]
fn random_play_never_gets_stuck_and_rewards_add_up() {
    let mut env = SingleEnv::new(0, 3, spec(Legality::Balatrobot, true), true);
    let (mut rng, mut runs, mut sum) = (3u64, 0, Reward::default());
    let mut mask = vec![0u8; ACTION_DIM];
    for _ in 0..6000 {
        env.write_action_mask(&mut mask);
        let res = {
            let id = pick(&env, &mask, &mut rng);
            env.step(id)
        };
        assert!(!res.refused);
        sum += res.reward;
        if res.terminated || res.truncated {
            let blinds = 0.1 * res.ep_blinds;
            assert!(
                sum.progress >= blinds - 1.0 && sum.progress <= blinds + 1.3,
                "{sum:?}"
            );
            (runs, sum) = (runs + 1, Reward::default());
        }
    }
    assert!(runs >= 10, "only {runs} runs ended");
}

#[test]
fn moves_of_1_5_2_are_the_ones_its_api_takes() {
    let (mut shop, mut dropped, mut packs) = (0, 0, 0);
    for seed in 0..12 {
        walk(
            spec(Legality::Balatrobot152, false),
            seed,
            700,
            |env, mask| {
                if env.pending.is_some() {
                    return;
                }
                let mut vanilla = vec![0u8; ACTION_DIM];
                env.spec.legality = Legality::Vanilla;
                env.write_action_mask(&mut vanilla);
                env.spec.legality = Legality::Balatrobot152;
                shop += usize::from(env.game.gs.phase == Phase::Shop);
                packs += usize::from(env.game.gs.phase == Phase::PackOpening);
                // plays and discards are many and always taken: check a few
                for id in (0..ACTION_DIM).filter(|&i| i >= ACT_META_START || i % 97 == 0) {
                    if vanilla[id] == 0 {
                        assert_eq!(mask[id], 0, "{}", crate::moves::label(id));
                        continue;
                    }
                    let action = match env.resolve(id) {
                        Resolved::Engine { action, .. } => action,
                        Resolved::BeginTarget(pt) => match pt.kind {
                            CardUse::UseConsumable(i) => env.probe_use(i, pt.card_sort_id).unwrap(),
                            // any target will do: the API checks the pick itself
                            CardUse::PickPackCard(_) => continue,
                            kind => kind.action(None),
                        },
                        _ => unreachable!(),
                    };
                    let api = bot_accepts(&env.game, &action);
                    assert_eq!(mask[id] != 0, api, "{action:?} in {:?}", env.game.gs.phase);
                    dropped += usize::from(!api);
                }
            },
        );
    }
    assert!(
        shop > 50 && packs > 20 && dropped > 50,
        "{shop} {packs} {dropped}"
    );
}

#[test]
fn nothing_hidden_reaches_the_observation() {
    let mut s = spec(Legality::Balatrobot, true);
    s.previews = true;
    let (mut a, mut b) = (Buffers::new(), Buffers::new());
    let mut hidden = 0;
    for seed in 20..60 {
        let mut k = 0;
        walk(s.clone(), seed, 250, |env, _| {
            k += 1;
            if k % 5 != 0 {
                return;
            }
            a.write(env);
            let game = env.game.clone();
            env.resample_hidden(seed * 1000 + k);
            b.write(env);
            env.game = game;
            assert!(
                a.all() == b.all(),
                "hidden state shows in {:?}",
                env.game.gs.phase
            );
            hidden += usize::from(
                env.game
                    .gs
                    .areas
                    .hand()
                    .iter()
                    .any(|c| c.facing == Facing::Back),
            );
        });
    }
    assert!(hidden > 0, "no state had a face-down card");
}

/// Take the same sorts and swaps with the hidden parts as they are and drawn again. As long as both hands
/// look the same, the same moves must be on offer. Returns how many states were compared.
fn sorted_alike(env: &mut SingleEnv, seed: u64) -> usize {
    let kept = (env.game.clone(), env.visited_orders.clone());
    let rest = (env.names.clone(), env.sorted, env.free_moves_used);
    let counts = (env.step_count, env.free_moves_charged);
    let sorts = [ACT_SORT_HAND_SUIT, ACT_SORT_HAND_RANK];
    let (mut seen, mut compared) = (Vec::new(), 0);
    for again in 0..4 {
        if again > 0 {
            env.resample_hidden(seed ^ again);
        }
        let (mut moves, mut states) = (seed, Vec::new());
        for _ in 0..6 {
            let mut b = Buffers::new();
            b.write(env);
            let at = splitmix64(&mut moves) as usize;
            let id = match at % 9 {
                k @ (7 | 8) => sorts[k - 7],
                k => ACT_SWAP_HAND_RIGHT_START + k,
            };
            // one that isn't offered changes nothing
            let taken = !env.step(id).refused;
            states.push((b, taken, taken && sorts.contains(&id)));
        }
        if again == 0 {
            seen = states;
        } else {
            let mut sorted = false;
            for ((x, taken, sorts), (y, ..)) in seen.iter().zip(&states) {
                let (x, y) = (x.all(), y.all());
                if x.0 != y.0 || x.1 != y.1 {
                    break;
                }
                assert!(x.2 == y.2, "the moves tell what a sort did");
                compared += usize::from(sorted && *taken);
                sorted |= sorts;
            }
        }
        env.game = kept.0.clone();
        env.visited_orders = kept.1.clone();
        (env.names, env.sorted, env.free_moves_used) = (rest.0.clone(), rest.1, rest.2);
        (env.step_count, env.free_moves_charged) = counts;
    }
    compared
}

/// The bosses that turn cards over, met with stones, a joker that takes them off and a ready
/// Invisible Joker.
#[test]
fn what_a_boss_turns_over_stays_hidden() {
    let (mut a, mut b) = (Buffers::new(), Buffers::new());
    let (mut cards, mut jokers, mut aimed, mut followed) = (0, 0, 0, 0);
    let bosses = [
        "bl_house",
        "bl_wheel",
        "bl_fish",
        "bl_mark",
        "bl_final_acorn",
    ];
    let foil = Some(jackdaw_core::card::Edition::new(EditionKind::Foil));
    for (k, boss) in bosses.into_iter().enumerate() {
        for seed in 0..6 {
            let legality = [Legality::Balatrobot, Legality::Balatrobot152][seed as usize % 2];
            let mut s = spec(legality, false);
            s.previews = true;
            let mut env = SingleEnv::new(0, seed, s, false);
            let held: &[&str] = if seed < 4 {
                &["j_vampire", "j_invisible", "j_cavendish", "j_joker"]
            } else {
                &["j_midas_mask", "j_invisible", "j_pareidolia", "j_cavendish"]
            };
            for key in held {
                let op = serde_json::json!({"op": "add", "key": key});
                env.game.apply_setup_op(&op).unwrap();
            }
            let op = serde_json::json!({"op": "add", "key": "c_aura"});
            env.game.apply_setup_op(&op).unwrap();
            let gs = &mut env.game.gs;
            gs.areas.jokers_mut().into_at(1).ability.invis_rounds = 2.0.into();
            for i in 0..gs.areas.deck().len() / 4 {
                let card = gs.areas.deck_mut().into_at(i * 4);
                card.set_ability(jackdaw_data::centers::M_STONE, 0.0);
                gs.areas.deck_mut().into_at(i * 4 + 1).edition = foil;
            }
            gs.blind_on_deck = Some(BlindSlot::Boss);
            gs.round_resets.blind_choices[BlindSlot::Boss.index()] =
                jackdaw_data::blind_by_key(boss);
            assert!(!env.step(ACT_SELECT_BLIND).refused);
            let mut rng = seed + 100 * k as u64;
            while env.game.gs.phase == Phase::SelectingHand {
                // in reach, so that the previews say which plays win
                let gs = &mut env.game.gs;
                gs.blind.as_mut().unwrap().chips = gs.chips + 40.0;
                a.write(&mut env);
                let (game, visited) = (env.game.clone(), env.visited_orders.clone());
                for again in 0..4 {
                    env.resample_hidden(rng ^ again);
                    b.write(&mut env);
                    assert!(a.all() == b.all(), "{boss} shows something hidden");
                    env.game = game.clone();
                }
                env.visited_orders = visited;
                followed += sorted_alike(&mut env, rng);
                let down = |id| {
                    let mut cards = env.game.gs.areas.get(id).iter();
                    usize::from(cards.any(|c| c.facing == Facing::Back))
                };
                cards += down(AreaId::Hand);
                jokers += down(AreaId::Jokers);
                aimed += usize::from(env.pending.is_some());
                env.game.gs.blind.as_mut().unwrap().chips = 1e9;
                let aura = ACT_USE_CONSUMABLE_START;
                let id = if a.mask[aura] != 0 && splitmix64(&mut rng).is_multiple_of(3) {
                    aura
                } else {
                    pick(&env, &a.mask, &mut rng)
                };
                env.step(id);
            }
        }
    }
    assert!(followed > 200, "{followed} moves after a sort");
    assert!(aimed > 5, "Aura was chosen {aimed} times");
    assert!(cards > 40 && jokers > 10, "{cards} {jokers}");
}

#[test]
fn forced_steps_are_taken_for_the_policy() {
    walk(spec(Legality::Balatrobot, true), 5, 1500, |env, mask| {
        assert!(mask.iter().filter(|&&m| m != 0).count() > 1);
        if env.game.gs.phase == Phase::RoundEval {
            assert_eq!(mask[ACT_CASH_OUT], 1); // or Wraith first
        }
    });
}

#[test]
fn joker_and_card_orders_never_repeat_within_a_turn() {
    walk(spec(Legality::Vanilla, false), 9, 1500, |env, mask| {
        if env.free_moves_used >= env.spec.max_free_moves {
            let swaps = &mask[ACT_SWAP_JOKER_RIGHT_START..ACT_SWAP_HAND_RIGHT_START];
            assert!(swaps.iter().all(|&m| m == 0));
        }
    });
}

#[test]
fn an_illegal_move_changes_nothing() {
    let mut env = SingleEnv::new(0, 2, spec(Legality::Vanilla, true), true);
    let before = env.snapshot_json();
    for id in [ACT_CASH_OUT, 0, ACT_CONFIRM_TARGET, ACTION_DIM, usize::MAX] {
        assert!(env.step(id).refused);
        assert_eq!(env.snapshot_json(), before);
        assert_eq!(env.step_count, 0);
    }
}

#[test]
fn the_step_limit_is_a_loss() {
    let mut s = spec(Legality::Vanilla, false);
    s.max_steps = 1;
    s.reward.loss = -1.0;
    let mut env = SingleEnv::new(0, 2, s, false);
    let res = env.step(ACT_SELECT_BLIND);
    assert!(res.truncated && !res.terminated && !res.ep_won);
    assert_eq!(res.reward.outcome, -1.0);
}

#[test]
fn a_restored_run_plays_on_as_the_original() {
    let mut env = SingleEnv::new(0, 11, spec(Legality::Vanilla, false), false);
    env.step(ACT_SELECT_BLIND);
    let json = env.snapshot_json();
    let mut copy = SingleEnv::new(1, 99, spec(Legality::Vanilla, false), false);
    copy.restore(&json, None, false).unwrap();
    for id in [0, ACT_DISCARD_START + 3] {
        env.step(id);
        copy.step(id);
        assert_eq!(env.snapshot_json(), copy.snapshot_json());
    }
    assert!(copy.restore("{}", None, false).is_err());
}

#[test]
fn bad_specs_are_refused() {
    let good = r#"{"decks":["b_red"],"stakes":[1],"max_steps":10,"max_free_moves":1,
        "legality":"balatrobot","previews":true,"skip_forced":true,
        "reward":{"win":1,"loss":0,"blind":0,"boss_bonus":0,"loss_progress":0,"free_move":0,"free_moves_charged":300,"potential":0}}"#;
    assert!(EnvSpec::from_json(good).is_ok());
    for (from, to) in [
        ("b_red", "j_joker"),
        ("[1]", "[9]"),
        ("[1]", "[]"),
        ("\"balatrobot\"", "\"anything\""),
        ("\"max_steps\":10", "\"max_steps\":0"),
        ("\"previews\"", "\"preview\""),
    ] {
        assert!(EnvSpec::from_json(&good.replace(from, to)).is_err(), "{to}");
    }
}

/// BalatroBot 1.5.2 never answers the sale of a ready Invisible Joker beside another joker.
#[test]
fn a_ready_invisible_joker_is_not_for_sale_through_1_5_2() {
    for (legality, for_sale) in [(Legality::Balatrobot152, 0), (Legality::Balatrobot, 1)] {
        let mut env = SingleEnv::new(0, 1, spec(legality, false), true);
        env.game.step(&Action::SelectBlind).unwrap();
        for key in ["j_invisible", "j_joker"] {
            let op = serde_json::json!({"op": "add", "key": key});
            env.game.apply_setup_op(&op).unwrap();
        }
        let mut mask = [0u8; ACTION_DIM];
        env.write_action_mask(&mut mask);
        assert_eq!(mask[ACT_SELL_JOKER_START], 1, "it isn't ready yet");
        let jokers = &mut env.game.gs.areas.jokers_mut();
        jokers.get_mut(0).unwrap().ability.invis_rounds = jackdaw_core::card::OptF64::some(2.0);
        env.write_action_mask(&mut mask);
        assert_eq!(mask[ACT_SELL_JOKER_START], for_sale);
        assert_eq!(mask[ACT_SELL_JOKER_START + 1], 1);
        // a debuffed one is sold without a copy
        env.game.gs.areas.jokers_mut().get_mut(0).unwrap().debuff = true;
        env.write_action_mask(&mut mask);
        assert_eq!(mask[ACT_SELL_JOKER_START], 1);
    }
}

/// In a game in Balatro, jackdaw's copy of the run is restored after every move: what a snapshot leaves
/// out must survive.
#[test]
fn a_ready_joker_still_shakes_after_the_run_is_restored() {
    let mut env = SingleEnv::new(0, 1, spec(Legality::Balatrobot, false), true);
    let op = serde_json::json!({"op": "add", "key": "j_dna"});
    env.game.step(&Action::SelectBlind).unwrap();
    env.game.apply_setup_op(&op).unwrap();
    env.game.gs.areas.jokers_mut().get_mut(0).unwrap().juice = true;
    let snapshot = env.snapshot_json();
    env.restore(&snapshot, None, true).unwrap();
    assert!(env.game.gs.areas.jokers().at(0).juice);
    env.restore(&snapshot, None, false).unwrap();
    assert!(!env.game.gs.areas.jokers().at(0).juice);
}

/// Which moves this repository's BalatroBot adds to 1.5.2's, and the one it leaves out.
#[test]
fn our_api_takes_what_1_5_2_cannot() {
    let mask_of = |env: &SingleEnv| {
        let mut mask = [0u8; ACTION_DIM];
        env.write_action_mask(&mut mask);
        mask
    };
    let add = |env: &mut SingleEnv, key: &str| {
        let op = serde_json::json!({"op": "add", "key": key});
        env.game.apply_setup_op(&op).unwrap();
    };
    let mut env = SingleEnv::new(0, 1, spec(Legality::Balatrobot, false), true);
    for key in ["j_joker", "j_greedy_joker", "c_hermit"] {
        add(&mut env, key);
    }
    let new = [
        ACT_SELL_JOKER_START,
        ACT_SELL_CONSUMABLE_START,
        ACT_USE_CONSUMABLE_START,
        ACT_SWAP_JOKER_RIGHT_START,
    ];
    for (legality, takes) in [(Legality::Balatrobot, 1), (Legality::Balatrobot152, 0)] {
        env.spec.legality = legality;
        assert_eq!(new.map(|id| mask_of(&env)[id]), [takes; 4], "{legality:?}");
    }
    env.spec.legality = Legality::Balatrobot;
    assert_eq!(mask_of(&env)[ACT_REROLL_BOSS], 0, "it takes a voucher");
    env.game
        .gs
        .sets
        .used_vouchers
        .insert(jackdaw_data::centers::V_RETCON);
    env.game.gs.dollars = 10.0;
    assert_eq!(mask_of(&env)[ACT_REROLL_BOSS], 1);
    let request = env.bot_request(ACT_REROLL_BOSS).unwrap().unwrap();
    assert_eq!(request, ("reroll".into(), "{}".into()));
}

/// Aura takes a card that the player can see and that has no edition: with none, it isn't offered.
#[test]
fn aura_needs_a_card_it_can_take() {
    let mut env = SingleEnv::new(0, 1, spec(Legality::Balatrobot, false), true);
    env.game.step(&Action::SelectBlind).unwrap();
    let op = serde_json::json!({"op": "add", "key": "c_aura"});
    env.game.apply_setup_op(&op).unwrap();
    // some decks begin with consumables
    let aura = ACT_USE_CONSUMABLE_START + env.game.gs.areas.consumables().len() - 1;
    let mut mask = [0u8; ACTION_DIM];
    env.write_action_mask(&mut mask);
    assert_eq!(mask[aura], 1);
    let foil = Some(jackdaw_core::card::Edition::new(EditionKind::Foil));
    let hand = env.game.gs.areas.hand().len();
    for i in 0..hand {
        let card = env.game.gs.areas.hand_mut().into_at(i);
        if i == 0 {
            card.facing = Facing::Back;
        } else {
            card.edition = foil;
        }
    }
    env.write_action_mask(&mut mask);
    assert_eq!(mask[aura], 0);
}

/// Ankh used with full joker slots is charged for and lost: the mod refuses it.
#[test]
fn ankh_is_not_bought_and_used_with_full_slots() {
    let mut env = SingleEnv::new(0, 7, spec(Legality::Balatrobot, false), false);
    for key in ["j_joker"; 4] {
        let op = serde_json::json!({"op": "add", "key": key});
        env.game.apply_setup_op(&op).unwrap();
    }
    let gs = &mut env.game.gs;
    gs.phase = Phase::Shop;
    let ankh = gs.areas.jokers().at(0);
    let mut ankh = *ankh;
    ankh.set_ability(center_by_key("c_ankh").unwrap(), 0.0);
    ankh.sort_id = 9999;
    gs.areas.push(AreaId::ShopJokers, ankh);
    let action = Action::BuyAndUse {
        index: 0,
        targets: None,
    };
    assert!(env.bot_can(&action));
    let joker = *env.game.gs.areas.jokers().at(0);
    env.game.gs.areas.push(
        AreaId::Jokers,
        Card {
            sort_id: 9998,
            ..joker
        },
    );
    assert!(!env.bot_can(&action));
}

/// Wraith takes all money, so it is worth using before the round is paid out.
#[test]
fn wraith_can_be_used_before_the_cash_out() {
    let mut env = SingleEnv::new(0, 7, spec(Legality::Balatrobot, true), false);
    env.step(ACT_SELECT_BLIND);
    for key in ["c_wraith", "c_hermit"] {
        let op = serde_json::json!({"op": "add", "key": key});
        env.game.apply_setup_op(&op).unwrap();
    }
    env.game.gs.blind.as_mut().unwrap().chips = 1.0;
    env.step(0);
    assert_eq!(env.game.gs.phase, Phase::RoundEval);
    let mut mask = vec![0u8; ACTION_DIM];
    env.write_action_mask(&mut mask);
    let legal: Vec<usize> = (0..ACTION_DIM).filter(|&i| mask[i] != 0).collect();
    let wraith = ACT_USE_CONSUMABLE_START;
    assert_eq!(legal.len(), 2, "{legal:?}");
    assert!(legal.contains(&ACT_CASH_OUT) && legal.contains(&wraith));
    env.step(wraith); // and the cash-out follows by itself
    let gs = &env.game.gs;
    assert_eq!((gs.phase, gs.areas.jokers().len()), (Phase::Shop, 1));
    assert!(gs.dollars > 0.0);
}

/// After a round only the cash-out is offered, so that it stays a forced step.
#[test]
fn a_round_s_end_is_no_decision() {
    let (mut ends, mut bought) = (0, 0);
    walk(spec(Legality::Balatrobot, false), 3, 4000, |env, mask| {
        if env.game.gs.phase == Phase::RoundEval {
            let held = env.game.gs.areas.consumables();
            if !held.iter().any(|c| c.center().name == "Wraith") {
                assert_eq!(env.forced_move(), Some(ACT_CASH_OUT));
            }
            ends += 1;
        }
        bought += mask[ACT_BUY_AND_USE_START..ACT_REDEEM_VOUCHER_START]
            .iter()
            .filter(|&&m| m != 0)
            .count();
    });
    assert!(ends > 3 && bought > 3, "{ends} {bought}");
}

/// Two hands that look the same, sorted by suit: which of two face-down cards went first is not to be
/// read off the moves that are offered next.
#[test]
fn a_sort_does_not_tell_what_lies_face_down() {
    let seen = |first: (i64, Suit), stones: bool| {
        let mut env = SingleEnv::new(0, 1, spec(Legality::Balatrobot, false), false);
        env.step(ACT_SELECT_BLIND);
        let front = |id: i64, suit: Suit| {
            (0..52)
                .map(|k| set_base(None, CardId(k), true))
                .find(|b| i64::from(b.value.id()) == id && b.suit == suit)
                .unwrap()
        };
        let hand = env.game.gs.areas.hand().len();
        for i in 0..hand {
            let card = env.game.gs.areas.hand_mut().into_at(i);
            // stones are sorted to the end
            let secret = if stones { hand - 2 } else { 0 };
            let (id, suit) = match i {
                _ if i == secret => first,
                _ if i == secret + 1 => (13, Suit::Hearts),
                _ => (11 - i as i64, Suit::Diamonds),
            };
            card.base = Some(front(id, suit));
            if (secret..secret + 2).contains(&i) && stones {
                card.set_ability(jackdaw_data::centers::M_STONE, 0.0);
            } else if i < 2 && !stones {
                card.facing = Facing::Back;
            }
        }
        // the other black ace is in the draw pile, so what is still unseen is the same
        let other = [Suit::Spades, Suit::Clubs]
            .into_iter()
            .find(|&s| s != first.1);
        if !stones {
            env.game.gs.areas.deck_mut().into_at(0).base = Some(front(14, other.unwrap()));
        }
        env.clear_free_moves();
        assert!(!env.step(ACT_SORT_HAND_SUIT).refused);
        let mut b = Buffers::new();
        b.write(&mut env);
        assert!(b.mask[ACT_SWAP_HAND_RIGHT_START + 2] != 0);
        b.all()
    };
    for stones in [false, true] {
        assert!(seen((14, Suit::Spades), stones) == seen((14, Suit::Clubs), stones));
    }
}

/// Death makes two forced Stone Cards out of Cerulean Bell's: they look alike, and only what the left one
/// was before says in which order a sort puts them.
#[test]
fn a_sort_does_not_tell_forced_stones_apart() {
    let seen = |suit: Suit| {
        let mut env = SingleEnv::new(0, 1, spec(Legality::Balatrobot, false), false);
        env.step(ACT_SELECT_BLIND);
        let front = |suit: Suit| {
            (0..52)
                .map(|k| set_base(None, CardId(k), true))
                .find(|b| b.value.id() == 14 && b.suit == suit)
                .unwrap()
        };
        let n = env.game.gs.areas.hand().len();
        for i in n - 2..n {
            let card = env.game.gs.areas.hand_mut().into_at(i);
            let mut base = front(suit);
            if i == n - 2 {
                base.suit_nominal_original = front(Suit::Hearts).suit_nominal_original;
            }
            card.base = Some(base);
            card.set_ability(jackdaw_data::centers::M_STONE, 0.0);
            force(&mut env, i);
        }
        env.clear_free_moves();
        let ids = env.game.gs.areas.ids(AreaId::Hand).to_vec();
        assert!(!env.step(ACT_SORT_HAND_SUIT).refused);
        let turned = env.game.gs.areas.ids(AreaId::Hand)[n - 1] != ids[n - 1];
        let mut b = Buffers::new();
        b.write(&mut env);
        (b.all(), turned)
    };
    let (clubs, spades) = (seen(Suit::Clubs), seen(Suit::Spades));
    assert!(clubs.1 != spades.1, "the sort did the same to both");
    assert!(clubs.0 == spades.0);
}

/// The player can follow a face-down card that it moves itself.
#[test]
fn face_down_cards_can_be_swapped() {
    let mut env = SingleEnv::new(0, 1, spec(Legality::Balatrobot, false), false);
    env.step(ACT_SELECT_BLIND);
    for i in 0..env.game.gs.areas.hand().len() {
        env.game.gs.areas.hand_mut().into_at(i).facing = Facing::Back;
    }
    env.clear_free_moves();
    let mut mask = vec![0u8; ACTION_DIM];
    env.write_action_mask(&mut mask);
    assert_eq!(mask[ACT_SWAP_HAND_RIGHT_START], 1);
    env.step(ACT_SWAP_HAND_RIGHT_START);
    env.write_action_mask(&mut mask);
    assert_eq!(mask[ACT_SWAP_HAND_RIGHT_START], 0, "that would undo it");
    assert_eq!(mask[ACT_SWAP_HAND_RIGHT_START + 1], 1);
}

/// Cerulean Bell's card among Stone Cards that look alike, moved out of the window with the last free
/// move: every other order counts as tried, and nothing can be played without it.
#[test]
fn a_forced_card_can_always_come_back() {
    let stones = |n: usize, forced: usize| {
        let mut env = SingleEnv::new(0, 1, spec(Legality::Balatrobot, false), false);
        env.step(ACT_SELECT_BLIND);
        deal_up_to(&mut env, n);
        for i in 0..n {
            let card = env.game.gs.areas.hand_mut().into_at(i);
            card.set_ability(jackdaw_data::centers::M_STONE, 0.0);
        }
        force(&mut env, forced);
        env.clear_free_moves();
        env
    };
    let forced = 10 - usize::from(spec(Legality::Balatrobot, false).max_free_moves);
    let mut env = stones(11, forced);
    for i in forced..10 {
        assert!(!env.step(ACT_SWAP_HAND_RIGHT_START + i).refused);
    }
    assert_eq!(env.forced_cards(), [10]);
    let mut mask = vec![0u8; ACTION_DIM];
    env.write_action_mask(&mut mask);
    assert_eq!(mask[ACT_SWAP_HAND_RIGHT_START + 9], 1);
    assert!(!env.step(ACT_SWAP_HAND_RIGHT_START + 9).refused);
    env.write_action_mask(&mut mask);
    assert!(mask[..2 * NUM_SUBSETS].iter().any(|&m| m != 0));

    // past every card that a swap reaches, with no free move left
    let mut env = stones(18, 17);
    env.free_moves_used = env.spec.max_free_moves;
    let back = ACT_SWAP_HAND_RIGHT_START + MAX_HAND_TOKENS - 2;
    for at in (HAND_WINDOW..18).rev() {
        assert_eq!(env.forced_cards(), [at]);
        env.write_action_mask(&mut mask);
        let swaps = ACT_SWAP_HAND_RIGHT_START..ACT_SWAP_HAND_RIGHT_START + MAX_HAND_TOKENS;
        let legal: Vec<usize> = swaps.filter(|&i| mask[i] != 0).collect();
        let id = if at > 15 { back } else { back + at - 15 };
        assert_eq!(legal, [id], "only its way back");
        let (method, _) = env.bot_request(id).unwrap().unwrap();
        assert_eq!(method, "rearrange");
        assert!(!env.step(id).refused);
    }
    env.write_action_mask(&mut mask);
    assert!(mask[..2 * NUM_SUBSETS].iter().any(|&m| m != 0));
}

/// Cerulean Bell's card is one of those that a consumable takes, so it has to be within reach.
#[test]
fn a_forced_card_is_always_among_the_targets() {
    let mut env = SingleEnv::new(0, 1, spec(Legality::Balatrobot, false), false);
    env.step(ACT_SELECT_BLIND);
    let op = serde_json::json!({"op": "add", "key": "c_strength"});
    env.game.apply_setup_op(&op).unwrap();
    deal_up_to(&mut env, 17);
    force(&mut env, 16);
    env.clear_free_moves();
    let used = env.game.gs.areas.consumables().len() - 1;
    env.free_moves_used = env.spec.max_free_moves;
    let mut mask = [0u8; ACTION_DIM];
    env.write_action_mask(&mut mask);
    assert_eq!(mask[ACT_USE_CONSUMABLE_START + used], 0);
    assert!(!env.step(ACT_SWAP_HAND_RIGHT_START + 14).refused);
    assert!(!env.step(ACT_USE_CONSUMABLE_START + used).refused);
    assert!(!env.step(ACT_TARGET_CARD_START).refused);
    let (method, params) = env.bot_request(ACT_CONFIRM_TARGET).unwrap().unwrap();
    assert_eq!(method, "use");
    let params: serde_json::Value = serde_json::from_str(&params).unwrap();
    assert_eq!(params["cards"], serde_json::json!([0, 15]));
}

/// Aura takes no card with an edition: with such a card forced, choosing would never get anywhere.
#[test]
fn aura_is_not_offered_for_a_forced_card_it_refuses() {
    let mut env = SingleEnv::new(0, 1, spec(Legality::Balatrobot, false), false);
    env.step(ACT_SELECT_BLIND);
    let op = serde_json::json!({"op": "add", "key": "c_aura"});
    env.game.apply_setup_op(&op).unwrap();
    let aura = ACT_USE_CONSUMABLE_START + env.game.gs.areas.consumables().len() - 1;
    let mut mask = [0u8; ACTION_DIM];
    let foil = Some(jackdaw_core::card::Edition::new(EditionKind::Foil));
    for (edition, facing, offered) in [
        (None, Facing::Front, 1),
        (foil, Facing::Front, 0),
        (None, Facing::Back, 0),
    ] {
        force(&mut env, 2);
        let card = env.game.gs.areas.hand_mut().into_at(2);
        (card.edition, card.facing) = (edition, facing);
        env.clear_free_moves();
        env.write_action_mask(&mut mask);
        assert_eq!(mask[aura], offered);
    }
}

/// A run can make more free moves than the critic's range has room for.
#[test]
fn only_so_many_free_moves_are_charged() {
    let mut env = SingleEnv::new(0, 1, spec(Legality::Balatrobot, false), false);
    env.step(ACT_SELECT_BLIND);
    env.free_moves_charged = REWARD.free_moves_charged - 1;
    let paid = |r: StepResult| r.reward.progress;
    assert_eq!(paid(env.step(ACT_SWAP_HAND_RIGHT_START)), -0.001);
    assert_eq!(paid(env.step(ACT_SWAP_HAND_RIGHT_START + 1)), 0.0);
    env.reset(None, None, None);
    env.step(ACT_SELECT_BLIND);
    assert_eq!(paid(env.step(ACT_SWAP_HAND_RIGHT_START)), -0.001);
}

/// A copy sorts by the suit it had before, which the player can't see on it.
#[test]
fn a_sort_does_not_tell_copies_apart() {
    let seen = |before: Suit, mode: usize| {
        let mut env = SingleEnv::new(0, 1, spec(Legality::Balatrobot, false), false);
        env.step(ACT_SELECT_BLIND);
        env.step(ACT_SORT_HAND_SUIT);
        let hand = env.game.gs.areas.hand_mut();
        let mut base = hand.into_at(0).base.unwrap();
        let of = |suit: Suit| {
            (0..52)
                .map(|k| set_base(None, CardId(k), true))
                .find(|b| b.suit == suit)
                .unwrap()
                .suit_nominal_original
        };
        for (i, suit) in [(0, Suit::Hearts), (1, before)] {
            let card = env.game.gs.areas.hand_mut().into_at(i);
            base.suit_nominal_original = of(suit);
            card.base = Some(base);
        }
        env.clear_free_moves();
        let ids = env.game.gs.areas.ids(AreaId::Hand).to_vec();
        let (mut a, mut b) = (Buffers::new(), Buffers::new());
        a.write(&mut env);
        assert!(!env.step(mode).refused);
        b.write(&mut env);
        let now = env.game.gs.areas.ids(AreaId::Hand);
        let at = |id: u32| now.iter().position(|&i| i == id);
        let turned = at(ids[0]) > at(ids[1]);
        (a.all(), b.all(), turned)
    };
    for mode in [ACT_SORT_HAND_SUIT, ACT_SORT_HAND_RANK] {
        let (clubs, spades) = (seen(Suit::Clubs, mode), seen(Suit::Spades, mode));
        assert!(clubs.2 != spades.2, "the sort did the same to both");
        assert!(clubs.0 == spades.0 && clubs.1 == spades.1);
    }
}

/// Steamodded gives a Negative joker in a pack no button when there are more jokers than slots.
#[test]
fn a_negative_joker_brings_one_slot() {
    let mut env = SingleEnv::new(0, 7, spec(Legality::Balatrobot, false), false);
    for _ in 0..5 {
        let op = serde_json::json!({"op": "add", "key": "j_joker"});
        env.game.apply_setup_op(&op).unwrap();
    }
    let gs = &mut env.game.gs;
    let mut card = *gs.areas.jokers().at(0);
    card.sort_id = 9999;
    card.edition = Some(jackdaw_core::card::Edition::new(EditionKind::Negative));
    gs.areas.push(AreaId::PackCards, card);
    let pick = Action::PickPackCard {
        index: 0,
        targets: None,
    };
    env.game.gs.joker_slots = 5.0;
    assert!(env.bot_can(&pick));
    env.game.gs.joker_slots = 4.0;
    assert!(!env.bot_can(&pick));
}

/// With full slots Wraith needs a sale first, and after the cash-out it costs the round's pay.
#[test]
fn a_joker_can_be_sold_for_wraith_before_the_cash_out() {
    let mut env = SingleEnv::new(0, 7, spec(Legality::Balatrobot, true), false);
    env.step(ACT_SELECT_BLIND);
    env.game.gs.joker_slots = 2.0;
    for key in ["c_wraith", "j_joker", "j_joker"] {
        let op = serde_json::json!({"op": "add", "key": key});
        env.game.apply_setup_op(&op).unwrap();
    }
    env.game.gs.blind.as_mut().unwrap().chips = 1.0;
    env.step(0);
    assert_eq!(env.game.gs.phase, Phase::RoundEval);
    let mut mask = vec![0u8; ACTION_DIM];
    env.write_action_mask(&mut mask);
    assert_eq!(mask[ACT_SELL_JOKER_START], 1);
    assert_eq!(mask[ACT_USE_CONSUMABLE_START], 0);
    env.step(ACT_SELL_JOKER_START);
    env.write_action_mask(&mut mask);
    assert_eq!(mask[ACT_SELL_JOKER_START], 0);
    assert_eq!(mask[ACT_USE_CONSUMABLE_START], 1);
}

/// Death leaves a copy of Cerulean Bell's card that is forced too: Balatro keeps both selected.
#[test]
fn every_forced_card_is_in_every_play() {
    let hand = |n: usize, forced: &[usize]| {
        let mut env = SingleEnv::new(0, 1, spec(Legality::Balatrobot, false), false);
        env.step(ACT_SELECT_BLIND);
        for key in ["c_devil", "c_death"] {
            let op = serde_json::json!({"op": "add", "key": key});
            env.game.apply_setup_op(&op).unwrap();
        }
        deal_up_to(&mut env, n);
        for &i in forced {
            force(&mut env, i);
        }
        env.clear_free_moves();
        env
    };
    let mut b = Buffers::new();
    let mut env = hand(8, &[1, 3]);
    b.write(&mut env);
    for (s, e) in SUBSETS.iter().enumerate().filter(|(_, e)| e.max_idx < 8) {
        let holds = e.bitmask & 0b1010 == 0b1010;
        assert_eq!(b.mask[ACT_PLAY_START + s] != 0, holds);
        assert_eq!(b.mask[ACT_DISCARD_START + s] != 0, holds);
    }
    // The Devil takes one card, Death these two
    let uses = env.game.gs.areas.consumables().len() - 2;
    assert_eq!(b.mask[ACT_USE_CONSUMABLE_START + uses], 0);
    assert!(!env.step(ACT_USE_CONSUMABLE_START + uses + 1).refused);
    b.write(&mut env);
    assert_eq!(b.mask[ACT_CONFIRM_TARGET], 1);
    assert!(!env.step(ACT_CONFIRM_TARGET).refused);

    // both past the window, side by side and with one in its last place: neither pushes the other out
    for forced in [&[12, 13][..], &[9, 10], &[9, 17], &[10, 15, 16]] {
        let mut env = hand(18, forced);
        env.free_moves_used = env.spec.max_free_moves;
        for _ in 0..60 {
            b.write(&mut env);
            if b.mask[..2 * NUM_SUBSETS].iter().any(|&m| m != 0) {
                break;
            }
            let swaps = ACT_SWAP_HAND_RIGHT_START..ACT_SWAP_HAND_RIGHT_START + MAX_HAND_SWAPS;
            let back: Vec<usize> = swaps.filter(|&i| b.mask[i] != 0).collect();
            assert_eq!(back.len(), 1);
            assert!(!env.step(back[0]).refused);
        }
        assert!(env.forced_cards().iter().all(|&f| f < HAND_WINDOW));
    }
}

/// With free moves left, the last swap is the one it says, also with a forced card beyond it.
#[test]
fn the_last_swap_is_no_detour_while_moves_are_free() {
    let mut env = SingleEnv::new(0, 1, spec(Legality::Balatrobot, false), false);
    env.step(ACT_SELECT_BLIND);
    deal_up_to(&mut env, 18);
    force(&mut env, 17);
    env.clear_free_moves();
    let before = env.game.gs.areas.ids(AreaId::Hand).to_vec();
    assert!(!env.step(ACT_SWAP_HAND_RIGHT_START + 14).refused);
    let now = env.game.gs.areas.ids(AreaId::Hand);
    assert_eq!(
        [now[14], now[15], now[17]],
        [before[15], before[14], before[17]]
    );
}

/// A sort gives face-down cards new names, so an order tried before it says nothing of one after it.
#[test]
fn a_sort_takes_no_swap_away() {
    let mut env = SingleEnv::new(0, 1, spec(Legality::Balatrobot, false), false);
    env.step(ACT_SELECT_BLIND);
    for i in 0..env.game.gs.areas.hand().len() {
        env.game.gs.areas.hand_mut().into_at(i).facing = Facing::Back;
    }
    env.clear_free_moves();
    assert!(!env.step(ACT_SWAP_HAND_RIGHT_START).refused);
    assert!(!env.step(ACT_SORT_HAND_SUIT).refused);
    assert!(!env.step(ACT_SWAP_HAND_RIGHT_START).refused);
}

/// Cryptid would copy the mark of Cerulean Bell's card onto a card that isn't selected.
#[test]
fn a_forced_card_is_not_to_be_copied() {
    let mut env = SingleEnv::new(0, 1, spec(Legality::Balatrobot, false), false);
    env.step(ACT_SELECT_BLIND);
    for key in ["j_dna", "c_cryptid"] {
        let op = serde_json::json!({"op": "add", "key": key});
        env.game.apply_setup_op(&op).unwrap();
    }
    let cryptid = ACT_USE_CONSUMABLE_START + env.game.gs.areas.consumables().len() - 1;
    let play = |bits: u16| {
        let at = SUBSETS.iter().position(|e| e.bitmask == bits).unwrap();
        ACT_PLAY_START + at
    };
    let mut mask = [0u8; ACTION_DIM];
    env.write_action_mask(&mut mask);
    assert_eq!([cryptid, play(1), play(3)].map(|a| mask[a]), [1, 1, 1]);
    force(&mut env, 0);
    env.clear_free_moves();
    env.write_action_mask(&mut mask);
    assert_eq!([cryptid, play(1), play(3)].map(|a| mask[a]), [0, 1, 1]);
    // DNA copies the card once its mark is gone
    let held = env.game.gs.areas.deck().len() + env.game.gs.areas.hand().len();
    assert!(!env.step(play(1)).refused);
    let gs = &env.game.gs;
    assert_eq!(gs.areas.deck().len() + gs.areas.hand().len(), held);
    assert!(env.forced_cards().is_empty());
}

/// A saved state marks Cerulean Bell's card and its copies alike.
#[test]
fn a_saved_state_with_several_marked_cards_is_refused() {
    let mut env = SingleEnv::new(0, 1, spec(Legality::Balatrobot, false), false);
    env.step(ACT_SELECT_BLIND);
    for (i, taken) in [(1, true), (4, false)] {
        force(&mut env, i);
        let json = env.game.snapshot().to_string();
        assert_eq!(env.restore(&json, None, false).is_ok(), taken);
        assert!(env.restore(&json, None, true).is_ok());
    }
}

#[test]
fn a_run_that_is_over_is_no_start() {
    let mut env = SingleEnv::new(0, 1, spec(Legality::Balatrobot, false), false);
    env.step(ACT_SELECT_BLIND);
    while env.game.gs.phase != Phase::GameOver {
        env.step(ACT_PLAY_START);
    }
    let over = env.snapshot_json();
    let mut fresh = SingleEnv::new(0, 1, spec(Legality::Balatrobot, false), false);
    assert!(fresh.restore(&over, None, false).is_err());
    fresh.restore(&over, None, true).unwrap();
}

/// Immolate can take the last cards of the hand that a Spectral pack dealt. What is left in the pack may
/// all need one. Steamodded lets the player skip it. Balatro alone doesn't, and hangs.
#[test]
fn a_pack_without_a_hand_can_be_skipped() {
    let (none, hole) = (["c_aura", "c_cryptid"], ["c_aura", "c_black_hole"]);
    for (legality, left, lost) in [
        (Legality::Balatrobot, none, false),
        (Legality::Balatrobot152, none, false),
        (Legality::Vanilla, none, true),
        (Legality::Vanilla, hole, false),
    ] {
        let mut env = SingleEnv::new(0, 1, spec(legality, false), false);
        env.step(ACT_SELECT_BLIND);
        let set = serde_json::json!({"op": "set", "chips": 1e6, "dollars": 100});
        env.game.apply_setup_op(&set).unwrap();
        env.step(ACT_PLAY_START);
        env.step(ACT_CASH_OUT);
        let center = |key: &str| jackdaw_data::center_by_key(key).unwrap();
        let booster = env.game.gs.areas.shop_booster_mut().into_at(0);
        booster.set_ability(center("p_spectral_mega_1"), 0.0);
        assert!(!env.step(ACT_OPEN_BOOSTER_START).refused);
        for (i, key) in ["c_immolate", left[0], left[1]].into_iter().enumerate() {
            let card = env.game.gs.areas.pack_cards_mut().into_at(i);
            card.set_ability(center(key), 0.0);
        }
        // nothing to sell or use
        while !env.game.gs.areas.consumables().is_empty() {
            env.game.gs.areas.remove(AreaId::Consumables, 0);
        }
        while env.game.gs.areas.pack_cards().len() > 3 {
            env.game.gs.areas.remove(AreaId::PackCards, 3);
        }
        while env.game.gs.areas.hand().len() > 5 {
            let card = env.game.gs.areas.remove(AreaId::Hand, 5);
            env.game.gs.areas.push(AreaId::Deck, card);
        }
        env.clear_free_moves();
        let mut mask = [0u8; ACTION_DIM];
        env.write_action_mask(&mut mask);
        assert_eq!(mask[ACT_PICK_PACK_START], 1);
        let res = env.step(ACT_PICK_PACK_START);
        assert!(env.game.gs.areas.hand().is_empty());
        assert_eq!(
            (res.refused, res.terminated, res.ep_won),
            (false, lost, false)
        );
        env.write_action_mask(&mut mask);
        assert_eq!(mask.contains(&1), !lost);
        if lost {
            let mut fresh = SingleEnv::new(0, 1, spec(legality, false), false);
            let held = fresh.snapshot_json();
            assert!(fresh.restore(&env.snapshot_json(), None, false).is_err());
            assert_eq!(fresh.snapshot_json(), held);
            // with jokers to swap there is a move, whatever this environment did before
            for key in ["j_joker", "j_greedy_joker"] {
                let op = serde_json::json!({"op": "add", "key": key});
                env.game.apply_setup_op(&op).unwrap();
            }
            let jokers = env.game.gs.areas.jokers_mut();
            jokers.for_each(|c| c.set_eternal(true)); // not for sale
            fresh.free_moves_used = fresh.spec.max_free_moves;
            fresh.restore(&env.snapshot_json(), None, false).unwrap();
            assert!(fresh.has_move());
            fresh.free_moves_used = fresh.spec.max_free_moves;
            assert!(!fresh.has_move(), "a swap isn't the only move");
        }
        let skips = legality != Legality::Vanilla;
        assert_eq!(mask[ACT_SKIP_PACK] != 0, skips);
        if skips {
            let size = env.game.gs.hand_size;
            assert!(!env.step(ACT_SKIP_PACK).refused);
            assert_eq!(
                (env.game.gs.phase, env.game.gs.hand_size),
                (Phase::Shop, size)
            );
        }
    }
}

/// Every other order tried, and the forced card beyond the last swap: that swap brings it back.
#[test]
fn a_far_forced_card_comes_back_when_nothing_else_is_left() {
    let mut env = SingleEnv::new(0, 1, spec(Legality::Balatrobot, false), false);
    env.step(ACT_SELECT_BLIND);
    deal_up_to(&mut env, 18);
    force(&mut env, 17);
    env.clear_free_moves();
    let (jokers, mut names) = env.order_ids();
    for i in 0..MAX_HAND_SWAPS {
        names.swap(i, i + 1);
        env.visited_orders.push(order_hash(&jokers, &names));
        names.swap(i, i + 1);
    }
    let mut mask = [0u8; ACTION_DIM];
    env.write_action_mask(&mut mask);
    let last = ACT_SWAP_HAND_RIGHT_START + MAX_HAND_SWAPS - 1;
    assert_eq!(mask[last], 1);
    assert!(!env.step(last).refused);
    assert_eq!(env.forced_cards(), [16]);
}

/// Only the first cards of a big hand can be chosen, so one past them that Aura takes is no target.
#[test]
fn aura_needs_its_card_within_reach() {
    let mut env = SingleEnv::new(0, 1, spec(Legality::Balatrobot, false), false);
    env.step(ACT_SELECT_BLIND);
    let op = serde_json::json!({"op": "add", "key": "c_aura"});
    env.game.apply_setup_op(&op).unwrap();
    let aura = ACT_USE_CONSUMABLE_START + env.game.gs.areas.consumables().len() - 1;
    deal_up_to(&mut env, 17);
    let mut mask = [0u8; ACTION_DIM];
    for (up, offered) in [(16, 0), (15, 1)] {
        for i in 0..17 {
            let card = env.game.gs.areas.hand_mut().into_at(i);
            card.facing = [Facing::Back, Facing::Front][usize::from(i == up)];
        }
        env.clear_free_moves();
        env.write_action_mask(&mut mask);
        assert_eq!(mask[aura], offered);
    }
}
