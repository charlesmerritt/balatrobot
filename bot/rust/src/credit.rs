//! Credit assignment: how much each decision is credited for what happened later.
//!
//! Three modes, one per `CreditMode`:
//! - `single`: one chain through every decision (the old trainer's);
//! - `two_timescale`: PRNT's and AlphaDefect's split. Strategy decisions (between rounds) form a
//!   chain that skips the round and collects its rewards; tactics (in a round) form a short chain
//!   that ends with the round and takes the strategy value there;
//! - `two_timescale_blind`: the same split, but strategy credit fades per blind passed and not
//!   per decision, so a busy shop doesn't push the end of the run further away.

use rayon::prelude::*;
use serde::Deserialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CreditMode {
    Single,
    TwoTimescale,
    TwoTimescaleBlind,
}

#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CreditSpec {
    pub mode: CreditMode,
    /// Discount per decision of the chain.
    pub gamma: f32,
    /// Trace decay per decision in a round (and in the `single` chain).
    pub lam_tactics: f32,
    /// Trace decay per strategy decision.
    pub lam_strategy: f32,
    /// Trace decay per blind passed (`two_timescale_blind` only).
    pub lam_blind: f32,
}

impl CreditSpec {
    pub fn validate(&self) -> Result<(), String> {
        for (name, v) in [
            ("gamma", self.gamma),
            ("lam_tactics", self.lam_tactics),
            ("lam_strategy", self.lam_strategy),
            ("lam_blind", self.lam_blind),
        ] {
            if !(0.0..=1.0).contains(&v) {
                return Err(format!("credit.{name} must be in [0, 1], got {v}"));
            }
        }
        Ok(())
    }
}

/// A `(T, N)` rollout, row-major, and the state after its last step.
pub struct Rollout<'a> {
    pub steps: usize,
    pub envs: usize,
    pub rewards: &'a [f32],
    /// The episode ended with this step.
    pub dones: &'a [u8],
    pub is_strategy: &'a [u8],
    /// Blinds passed when the decision was made.
    pub passed: &'a [i16],
    /// The value estimate of the decision's own kind (strategy or tactics).
    pub values: &'a [f32],
    /// The state after the last step: blinds passed, and the value for the decision it asks for.
    pub next_passed: &'a [i16],
    pub next_values: &'a [f32],
}

impl Rollout<'_> {
    pub fn validate(&self) -> Result<(), String> {
        let n = self.steps * self.envs;
        let full = [
            ("rewards", self.rewards.len()),
            ("dones", self.dones.len()),
            ("is_strategy", self.is_strategy.len()),
            ("passed", self.passed.len()),
            ("values", self.values.len()),
        ];
        let last = [
            ("next_passed", self.next_passed.len()),
            ("next_values", self.next_values.len()),
        ];
        for ((name, got), want) in full
            .into_iter()
            .map(|x| (x, n))
            .chain(last.into_iter().map(|x| (x, self.envs)))
        {
            if got != want {
                return Err(format!("{name}: expected {want} elements, got {got}"));
            }
        }
        Ok(())
    }
}

/// Advantages of every decision, `(T, N)` row-major. Value targets are `advantage + value`.
pub fn advantages(spec: &CreditSpec, ro: &Rollout<'_>) -> Vec<f32> {
    let (t_max, n) = (ro.steps, ro.envs);
    let columns: Vec<Vec<f32>> = (0..n)
        .into_par_iter()
        .map(|e| match spec.mode {
            CreditMode::Single => single(spec, ro, e),
            _ => two_timescale(spec, ro, e),
        })
        .collect();
    let mut out = vec![0.0f32; t_max * n];
    for (e, col) in columns.iter().enumerate() {
        for (t, &a) in col.iter().enumerate() {
            out[t * n + e] = a;
        }
    }
    out
}

fn single(spec: &CreditSpec, ro: &Rollout<'_>, e: usize) -> Vec<f32> {
    let mut adv = vec![0.0f32; ro.steps];
    let (mut next_v, mut trace) = (ro.next_values[e], 0.0f32);
    for t in (0..ro.steps).rev() {
        let i = t * ro.envs + e;
        if ro.dones[i] != 0 {
            (next_v, trace) = (0.0, 0.0);
        }
        let delta = ro.rewards[i] + spec.gamma * next_v - ro.values[i];
        trace = delta + spec.gamma * spec.lam_tactics * trace;
        adv[t] = trace;
        next_v = ro.values[i];
    }
    adv
}

fn two_timescale(spec: &CreditSpec, ro: &Rollout<'_>, e: usize) -> Vec<f32> {
    let mut adv = vec![0.0f32; ro.steps];
    // The strategy chain: the value and trace of the next strategy decision, and the rewards
    // collected since the one being credited.
    let (mut s_next_v, mut s_trace, mut s_reward) = (ro.next_values[e], 0.0f32, 0.0f32);
    let mut s_next_passed = ro.next_passed[e];
    // The tactics chain inside the current round.
    let (mut t_next_v, mut t_trace) = (ro.next_values[e], 0.0f32);
    let mut t_next_passed = ro.next_passed[e];
    for t in (0..ro.steps).rev() {
        let i = t * ro.envs + e;
        if ro.dones[i] != 0 {
            (s_next_v, s_trace, s_reward) = (0.0, 0.0, 0.0);
            (t_next_v, t_trace) = (0.0, 0.0);
            s_next_passed = ro.passed[i];
        }
        let (r, v) = (ro.rewards[i], ro.values[i]);
        if ro.is_strategy[i] != 0 {
            let lam = match spec.mode {
                CreditMode::TwoTimescaleBlind => {
                    let blinds = i32::from(s_next_passed) - i32::from(ro.passed[i]);
                    spec.lam_strategy * spec.lam_blind.powi(blinds.max(0))
                }
                _ => spec.lam_strategy,
            };
            let delta = r + s_reward + spec.gamma * s_next_v - v;
            s_trace = delta + spec.gamma * lam * s_trace;
            adv[t] = s_trace;
            (s_next_v, s_reward, s_next_passed) = (v, 0.0, ro.passed[i]);
            // The round before this decision ends here: its last move takes this value.
            (t_next_v, t_trace) = (v, 0.0);
        } else {
            // With nothing to choose between two rounds, no strategy decision stands between them.
            // The round still ends, and takes the value of the next one's first decision.
            if t_next_passed != ro.passed[i] {
                t_trace = 0.0;
            }
            let delta = r + spec.gamma * t_next_v - v;
            t_trace = delta + spec.gamma * spec.lam_tactics * t_trace;
            adv[t] = t_trace;
            t_next_v = v;
            s_reward += r;
        }
        t_next_passed = ro.passed[i];
    }
    adv
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(mode: CreditMode, lam: f32, lam_blind: f32) -> CreditSpec {
        CreditSpec {
            mode,
            gamma: 1.0,
            lam_tactics: lam,
            lam_strategy: lam,
            lam_blind,
        }
    }

    struct Data {
        rewards: Vec<f32>,
        dones: Vec<u8>,
        kind: Vec<u8>,
        passed: Vec<i16>,
        values: Vec<f32>,
    }

    fn run(spec: CreditSpec, d: &Data, next: (i16, f32)) -> Vec<f32> {
        let ro = Rollout {
            steps: d.rewards.len(),
            envs: 1,
            rewards: &d.rewards,
            dones: &d.dones,
            is_strategy: &d.kind,
            passed: &d.passed,
            values: &d.values,
            next_passed: &[next.0],
            next_values: &[next.1],
        };
        ro.validate().unwrap();
        advantages(&spec, &ro)
    }

    /// `blinds` rounds of two shop choices and `plays` hands, won at the end, no value estimates.
    fn won_run(blinds: usize, plays: usize) -> Data {
        let mut d = Data {
            rewards: vec![],
            dones: vec![],
            kind: vec![],
            passed: vec![],
            values: vec![],
        };
        for b in 0..blinds {
            for k in 0..2 + plays {
                d.rewards.push(0.0);
                d.dones.push(0);
                d.kind.push(u8::from(k < 2));
                d.passed.push(b as i16);
                d.values.push(0.0);
            }
        }
        *d.rewards.last_mut().unwrap() = 1.0;
        *d.dones.last_mut().unwrap() = 1;
        d
    }

    #[test]
    fn single_chain_fades_with_every_decision() {
        let adv = run(spec(CreditMode::Single, 0.9, 1.0), &won_run(3, 4), (0, 9.0));
        assert_eq!(adv.len(), 18);
        for (t, a) in adv.iter().enumerate() {
            assert!((a - 0.9f32.powi(17 - t as i32)).abs() < 1e-5, "t={t} a={a}");
        }
    }

    #[test]
    fn strategy_credit_ignores_how_many_hands_were_played() {
        let s = spec(CreditMode::TwoTimescale, 0.9, 1.0);
        let short = run(s, &won_run(3, 1), (0, 9.0));
        let long = run(s, &won_run(3, 12), (0, 9.0));
        assert!((short[0] - long[0]).abs() < 1e-6);
        // six strategy decisions; the last one collects the win itself
        assert!((short[0] - 0.9f32.powi(5)).abs() < 1e-5);
    }

    #[test]
    fn blind_decay_ignores_how_many_shop_choices_were_made() {
        let s = spec(CreditMode::TwoTimescaleBlind, 1.0, 0.9);
        let adv = run(s, &won_run(5, 3), (0, 9.0));
        assert!((adv[0] - 0.9f32.powi(4)).abs() < 1e-5);
        assert!((adv[1] - adv[0]).abs() < 1e-6, "same blind, same credit");
    }

    #[test]
    fn tactics_end_with_the_round_and_take_the_strategy_value() {
        // hand, hand | shop (value 0.7) | hand, then the rollout stops
        let d = Data {
            rewards: vec![0.0, 0.1, 0.0, 0.0],
            dones: vec![0; 4],
            kind: vec![0, 0, 1, 0],
            passed: vec![0, 0, 1, 1],
            values: vec![0.2, 0.3, 0.7, 0.4],
        };
        let adv = run(spec(CreditMode::TwoTimescale, 1.0, 1.0), &d, (1, 0.5));
        assert!((adv[1] - (0.1 + 0.7 - 0.3)).abs() < 1e-6);
        assert!((adv[0] - (0.1 + 0.7 - 0.2)).abs() < 1e-6);
        assert!((adv[2] - (0.5 - 0.7)).abs() < 1e-6);
        assert!((adv[3] - (0.5 - 0.4)).abs() < 1e-6);
    }

    #[test]
    fn tactics_end_with_the_round_when_nothing_was_chosen_after_it() {
        // hand, hand | cash-out, shop and blind with one legal move each | hand, hand
        let d = Data {
            rewards: vec![0.0, 0.1, 0.0, 5.0],
            dones: vec![0, 0, 0, 1],
            kind: vec![0; 4],
            passed: vec![0, 0, 1, 1],
            values: vec![0.2, 0.3, 0.7, 0.4],
        };
        for mode in [CreditMode::TwoTimescale, CreditMode::TwoTimescaleBlind] {
            let adv = run(spec(mode, 1.0, 1.0), &d, (0, 0.0));
            assert!((adv[2] - (5.0 - 0.7)).abs() < 1e-6);
            assert!((adv[1] - (0.1 + 0.7 - 0.3)).abs() < 1e-6, "{mode:?}");
            assert!((adv[0] - (0.1 + 0.7 - 0.2)).abs() < 1e-6, "{mode:?}");
        }
    }

    #[test]
    fn nothing_crosses_the_end_of_a_run() {
        for mode in [
            CreditMode::Single,
            CreditMode::TwoTimescale,
            CreditMode::TwoTimescaleBlind,
        ] {
            // run 1 is lost at once; run 2 pays 5
            let d = Data {
                rewards: vec![0.0, 0.0, 0.0, 5.0],
                dones: vec![0, 1, 0, 1],
                kind: vec![1, 0, 1, 0],
                passed: vec![0, 0, 0, 0],
                values: vec![0.0; 4],
            };
            let adv = run(spec(mode, 1.0, 1.0), &d, (0, 100.0));
            assert_eq!(&adv[..2], &[0.0, 0.0], "{mode:?}");
            assert_eq!(&adv[2..], &[5.0, 5.0], "{mode:?}");
        }
    }

    #[test]
    fn with_no_decay_every_mode_gives_the_return_minus_the_value() {
        let mut d = won_run(4, 3);
        for (i, v) in d.values.iter_mut().enumerate() {
            *v = 0.01 * i as f32;
        }
        let want: Vec<f32> = d.values.iter().map(|v| 1.0 - v).collect();
        let single = run(spec(CreditMode::Single, 1.0, 1.0), &d, (0, 0.0));
        for (a, w) in single.iter().zip(&want) {
            assert!((a - w).abs() < 1e-4);
        }
        // with the split, only strategy decisions see the whole run
        let split = run(spec(CreditMode::TwoTimescale, 1.0, 1.0), &d, (0, 0.0));
        for i in (0..d.kind.len()).filter(|&i| d.kind[i] == 1) {
            assert!((split[i] - want[i]).abs() < 1e-4, "i={i}");
        }
    }

    #[test]
    fn specs_out_of_range_are_refused() {
        assert!(spec(CreditMode::Single, 1.1, 1.0).validate().is_err());
        assert!(spec(CreditMode::Single, 0.95, f32::NAN).validate().is_err());
        assert!(spec(CreditMode::Single, 0.95, 1.0).validate().is_ok());
    }
}
