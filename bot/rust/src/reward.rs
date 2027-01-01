//! Rewards as data: a `RewardSpec` says what each event pays, so an experiment picks or changes a
//! reward in its config and never in this code.
//!
//! A reward has two parts, kept apart so that progress can be faded out during training:
//! - the **outcome** part: winning and losing the run;
//! - the **progress** part: everything a run can earn without winning, times `progress_scale`.

use serde::Deserialize;

/// Blinds between the start of a run and its win.
pub const BLINDS_TO_WIN: f64 = 24.0;

#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RewardSpec {
    /// Winning the run.
    pub win: f32,
    /// Losing the run (usually 0 or negative).
    pub loss: f32,
    /// Clearing any blind.
    pub blind: f32,
    /// Clearing a boss blind, on top of `blind`.
    pub boss_bonus: f32,
    /// Losing, times how much of the last blind's target was scored (0 to 0.99).
    pub loss_progress: f32,
    /// Each free move (reordering cards or jokers, cancelling a target choice),
    /// up to `free_moves_charged` in a run.
    pub free_move: f32,
    /// The most free moves of a run that `free_move` goes for. It keeps every return in the range the
    /// critic can give.
    pub free_moves_charged: u32,
    /// Potential-based shaping: `c * blinds passed / 24` is paid as the run advances and taken
    /// back when it ends, so it never changes which strategy is best.
    pub potential: f32,
}

impl RewardSpec {
    pub fn validate(&self) -> Result<(), String> {
        let fields = [
            ("win", self.win),
            ("loss", self.loss),
            ("blind", self.blind),
            ("boss_bonus", self.boss_bonus),
            ("loss_progress", self.loss_progress),
            ("free_move", self.free_move),
            ("potential", self.potential),
        ];
        match fields.iter().find(|(_, v)| !v.is_finite()) {
            Some((name, v)) => Err(format!("reward.{name} must be finite, got {v}")),
            None => Ok(()),
        }
    }
}

/// How an episode stands after a step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Outcome {
    #[default]
    Running,
    Won,
    /// Lost, or stopped at the step limit: a policy that never finishes a run has not won it.
    Lost,
}

/// What one environment step did, as far as a reward can depend on it.
#[derive(Clone, Copy, Debug, Default)]
pub struct StepEvents {
    pub blind_cleared: bool,
    pub boss_cleared: bool,
    pub free_move: bool,
    pub outcome: Outcome,
    /// Share of the current blind's target scored, for `loss_progress`.
    pub round_progress: f64,
    /// Blinds passed (cleared or skipped) before and after the step.
    pub passed_before: u32,
    pub passed_after: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Reward {
    pub outcome: f32,
    pub progress: f32,
}

impl Reward {
    pub fn total(self, progress_scale: f32) -> f32 {
        self.outcome + progress_scale * self.progress
    }
}

impl std::ops::AddAssign for Reward {
    fn add_assign(&mut self, o: Reward) {
        self.outcome += o.outcome;
        self.progress += o.progress;
    }
}

fn potential(c: f32, passed: u32) -> f32 {
    c * (f64::from(passed).min(BLINDS_TO_WIN) / BLINDS_TO_WIN) as f32
}

pub fn reward(spec: &RewardSpec, ev: &StepEvents) -> Reward {
    let mut r = Reward::default();
    match ev.outcome {
        Outcome::Running => {}
        Outcome::Won => r.outcome += spec.win,
        Outcome::Lost => {
            r.outcome += spec.loss;
            r.progress += spec.loss_progress * ev.round_progress.clamp(0.0, 0.99) as f32;
        }
    }
    if ev.blind_cleared {
        r.progress += spec.blind;
    }
    if ev.boss_cleared {
        r.progress += spec.boss_bonus;
    }
    if ev.free_move {
        r.progress += spec.free_move;
    }
    let after = if ev.outcome == Outcome::Running {
        potential(spec.potential, ev.passed_after)
    } else {
        0.0
    };
    r.progress += after - potential(spec.potential, ev.passed_before);
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    const ZERO: RewardSpec = RewardSpec {
        win: 0.0,
        loss: 0.0,
        blind: 0.0,
        boss_bonus: 0.0,
        loss_progress: 0.0,
        free_move: 0.0,
        free_moves_charged: 300,
        potential: 0.0,
    };

    /// The rewards of a run that clears `cleared` blinds and then ends.
    fn run(spec: &RewardSpec, cleared: u32, won: bool) -> Reward {
        let mut sum = Reward::default();
        for k in 0..cleared {
            let last = won && k + 1 == cleared;
            sum += reward(
                spec,
                &StepEvents {
                    blind_cleared: true,
                    boss_cleared: k % 3 == 2,
                    outcome: if last { Outcome::Won } else { Outcome::Running },
                    passed_before: k,
                    passed_after: k + 1,
                    ..Default::default()
                },
            );
        }
        if !won {
            sum += reward(
                spec,
                &StepEvents {
                    outcome: Outcome::Lost,
                    passed_before: cleared,
                    passed_after: cleared,
                    round_progress: 0.5,
                    ..Default::default()
                },
            );
        }
        sum
    }

    #[test]
    fn milestones_of_a_full_win_add_up() {
        let spec = RewardSpec {
            win: 4.0,
            blind: 0.10,
            boss_bonus: 0.15,
            loss_progress: 0.02,
            ..ZERO
        };
        let won = run(&spec, 24, true);
        assert!((won.outcome - 4.0).abs() < 1e-5);
        assert!((won.progress - 3.6).abs() < 1e-5);
        let lost = run(&spec, 4, false);
        assert_eq!(lost.outcome, 0.0);
        assert!((lost.progress - (0.4 + 0.15 + 0.01)).abs() < 1e-5);
    }

    #[test]
    fn potential_shaping_sums_to_zero_over_any_run() {
        let spec = RewardSpec {
            win: 1.0,
            potential: 0.5,
            ..ZERO
        };
        for (cleared, won) in [(24, true), (0, false), (7, false), (23, false)] {
            let r = run(&spec, cleared, won);
            assert!(r.progress.abs() < 1e-5, "{cleared} {won}: {r:?}");
            assert_eq!(r.outcome, if won { 1.0 } else { 0.0 });
        }
    }

    #[test]
    fn scaling_progress_leaves_the_outcome_alone() {
        let r = Reward {
            outcome: 4.0,
            progress: 2.0,
        };
        assert_eq!(r.total(1.0), 6.0);
        assert_eq!(r.total(0.0), 4.0);
    }

    #[test]
    fn unknown_reward_fields_are_refused() {
        let ok = r#"{"win":1,"loss":0,"blind":0,"boss_bonus":0,"loss_progress":0,"free_move":0,"free_moves_charged":300,"potential":0}"#;
        assert!(serde_json::from_str::<RewardSpec>(ok).is_ok());
        let bad = ok.replace("potential", "potentail");
        assert!(serde_json::from_str::<RewardSpec>(&bad).is_err());
    }
}
