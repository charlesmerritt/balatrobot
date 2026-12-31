//! `balatro_rl._core`: the vectorised environment, credit assignment and static tables.
//!
//! Python allocates every array once and hands it over; Rust fills it in parallel with the GIL
//! released. The layout is adapted from PRNT (MIT, see LICENSE-PRNT).

mod constants;
mod credit;
mod env;
mod moves;
mod obs;
mod preview;
mod reward;

use jackdaw_data::center_by_key;
use mimalloc::MiMalloc;
use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::constants::*;
use crate::credit::{CreditSpec, Rollout, advantages};
use crate::env::{EnvSpec, SingleEnv, StepResult};
use crate::obs::ObsOut;
use crate::reward::{CHARGED_FREE_MOVES, RewardSpec};

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn value_error(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn check_len(name: &str, got: usize, want: usize) -> PyResult<()> {
    if got == want {
        return Ok(());
    }
    Err(PyValueError::new_err(format!(
        "{name}: expected {want} elements, got {got}"
    )))
}

/// The writable rows of one array, one per environment, to be filled by different threads.
struct Rows<T> {
    ptr: *mut T,
    width: usize,
}

// SAFETY: each environment writes only its own row, and rows do not overlap.
unsafe impl<T: Send> Send for Rows<T> {}
unsafe impl<T: Send> Sync for Rows<T> {}

impl<T: Element> Rows<T> {
    /// `buf` must stay alive, and nothing else may touch the array, while the rows are in use.
    fn new(buf: &PyBuffer<T>, name: &str, n: usize, width: usize) -> PyResult<Self> {
        if buf.readonly() || !buf.is_c_contiguous() {
            return Err(PyValueError::new_err(format!(
                "{name} must be writable and C-contiguous"
            )));
        }
        check_len(name, buf.item_count(), n * width)?;
        Ok(Rows {
            ptr: buf.buf_ptr().cast(),
            width,
        })
    }

    /// Where the first `n` rows lie in memory.
    fn span(&self, n: usize) -> (usize, usize) {
        let start = self.ptr as usize;
        (start, start + n * self.width * size_of::<T>())
    }

    /// SAFETY: `i` is below the row count, and no two live slices share a row.
    #[allow(clippy::mut_from_ref)]
    unsafe fn row(&self, i: usize) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(i * self.width), self.width) }
    }
}

/// Refuse arrays that share memory: every one is written on its own, from several threads.
fn check_apart(mut spans: Vec<(usize, usize)>) -> PyResult<()> {
    spans.sort_unstable();
    if spans.windows(2).any(|w| w[1].0 < w[0].1) {
        return Err(PyValueError::new_err("two of the arrays share memory"));
    }
    Ok(())
}

/// The arrays an observation is written to: the attributes of a Python batch.
#[derive(FromPyObject)]
struct ObsBuffers {
    global_feats: PyBuffer<f32>,
    tok_valid: PyBuffer<u8>,
    tok_kind: PyBuffer<i16>,
    tok_center: PyBuffer<i16>,
    tok_slot: PyBuffer<i16>,
    tok_feats: PyBuffer<f32>,
    previews: PyBuffer<f32>,
    mask: PyBuffer<u8>,
    is_strategy: PyBuffer<u8>,
    passed: PyBuffer<i16>,
}

/// The arrays the outcome of a step is written to.
#[derive(FromPyObject)]
struct StepBuffers {
    reward: PyBuffer<f32>,
    reward_progress: PyBuffer<f32>,
    terminated: PyBuffer<u8>,
    truncated: PyBuffer<u8>,
    ep_won: PyBuffer<u8>,
    ep_ante: PyBuffer<f32>,
    ep_blinds: PyBuffer<f32>,
    ep_passed: PyBuffer<f32>,
    ep_steps: PyBuffer<i32>,
}

struct ObsRows {
    global: Rows<f32>,
    valid: Rows<u8>,
    kind: Rows<i16>,
    center: Rows<i16>,
    slot: Rows<i16>,
    feats: Rows<f32>,
    previews: Rows<f32>,
    mask: Rows<u8>,
    is_strategy: Rows<u8>,
    passed: Rows<i16>,
}

impl ObsRows {
    fn spans(&self, n: usize) -> Vec<(usize, usize)> {
        vec![
            self.global.span(n),
            self.valid.span(n),
            self.kind.span(n),
            self.center.span(n),
            self.slot.span(n),
            self.feats.span(n),
            self.previews.span(n),
            self.mask.span(n),
            self.is_strategy.span(n),
            self.passed.span(n),
        ]
    }

    fn new(b: &ObsBuffers, n: usize) -> PyResult<Self> {
        Ok(ObsRows {
            global: Rows::new(&b.global_feats, "global_feats", n, D_GLOBAL)?,
            valid: Rows::new(&b.tok_valid, "tok_valid", n, MAX_TOKENS)?,
            kind: Rows::new(&b.tok_kind, "tok_kind", n, MAX_TOKENS)?,
            center: Rows::new(&b.tok_center, "tok_center", n, MAX_TOKENS)?,
            slot: Rows::new(&b.tok_slot, "tok_slot", n, MAX_TOKENS)?,
            feats: Rows::new(&b.tok_feats, "tok_feats", n, MAX_TOKENS * D_TOKEN)?,
            previews: Rows::new(&b.previews, "previews", n, NUM_SUBSETS * D_PREVIEW)?,
            mask: Rows::new(&b.mask, "mask", n, ACTION_DIM)?,
            is_strategy: Rows::new(&b.is_strategy, "is_strategy", n, 1)?,
            passed: Rows::new(&b.passed, "passed", n, 1)?,
        })
    }

    /// SAFETY: as `Rows::row`.
    unsafe fn write(&self, i: usize, env: &mut SingleEnv) {
        unsafe {
            let mut obs = ObsOut {
                global: self.global.row(i),
                tok_valid: self.valid.row(i),
                tok_kind: self.kind.row(i),
                tok_center: self.center.row(i),
                tok_slot: self.slot.row(i),
                tok_feats: self.feats.row(i),
            };
            env.write_state(&mut obs, self.previews.row(i), self.mask.row(i));
            self.is_strategy.row(i)[0] = u8::from(env.is_strategy());
            self.passed.row(i)[0] = env.blinds_passed().min(i16::MAX as u32) as i16;
        }
    }
}

struct StepRows {
    reward: Rows<f32>,
    reward_progress: Rows<f32>,
    terminated: Rows<u8>,
    truncated: Rows<u8>,
    ep_won: Rows<u8>,
    ep_ante: Rows<f32>,
    ep_blinds: Rows<f32>,
    ep_passed: Rows<f32>,
    ep_steps: Rows<i32>,
}

impl StepRows {
    fn spans(&self, n: usize) -> Vec<(usize, usize)> {
        vec![
            self.reward.span(n),
            self.reward_progress.span(n),
            self.terminated.span(n),
            self.truncated.span(n),
            self.ep_won.span(n),
            self.ep_ante.span(n),
            self.ep_blinds.span(n),
            self.ep_passed.span(n),
            self.ep_steps.span(n),
        ]
    }

    fn new(b: &StepBuffers, n: usize) -> PyResult<Self> {
        Ok(StepRows {
            reward: Rows::new(&b.reward, "reward", n, 1)?,
            reward_progress: Rows::new(&b.reward_progress, "reward_progress", n, 1)?,
            terminated: Rows::new(&b.terminated, "terminated", n, 1)?,
            truncated: Rows::new(&b.truncated, "truncated", n, 1)?,
            ep_won: Rows::new(&b.ep_won, "ep_won", n, 1)?,
            ep_ante: Rows::new(&b.ep_ante, "ep_ante", n, 1)?,
            ep_blinds: Rows::new(&b.ep_blinds, "ep_blinds", n, 1)?,
            ep_passed: Rows::new(&b.ep_passed, "ep_passed", n, 1)?,
            ep_steps: Rows::new(&b.ep_steps, "ep_steps", n, 1)?,
        })
    }

    /// SAFETY: as `Rows::row`.
    unsafe fn write(&self, i: usize, r: &StepResult, progress_scale: f32) {
        unsafe {
            self.reward.row(i)[0] = r.reward.total(progress_scale);
            self.reward_progress.row(i)[0] = progress_scale * r.reward.progress;
            self.terminated.row(i)[0] = u8::from(r.terminated);
            self.truncated.row(i)[0] = u8::from(r.truncated);
            self.ep_won.row(i)[0] = u8::from(r.ep_won);
            self.ep_ante.row(i)[0] = r.ep_ante;
            self.ep_blinds.row(i)[0] = r.ep_blinds;
            self.ep_passed.row(i)[0] = r.ep_passed;
            self.ep_steps.row(i)[0] = r.ep_steps as i32;
        }
    }
}

/// Many runs stepped together.
#[pyclass(module = "balatro_rl._core")]
struct VecEnv {
    envs: Vec<SingleEnv>,
    pool: rayon::ThreadPool,
    progress_scale: f32,
}

impl VecEnv {
    fn env(&self, i: usize) -> PyResult<&SingleEnv> {
        self.envs
            .get(i)
            .ok_or_else(|| PyIndexError::new_err(format!("no environment {i}")))
    }

    fn env_mut(&mut self, i: usize) -> PyResult<&mut SingleEnv> {
        self.envs
            .get_mut(i)
            .ok_or_else(|| PyIndexError::new_err(format!("no environment {i}")))
    }
}

#[pymethods]
impl VecEnv {
    #[new]
    #[pyo3(signature = (num_envs, spec, *, seed = 0, threads = 0, auto_reset = true))]
    fn new(
        py: Python<'_>,
        num_envs: usize,
        spec: &str,
        seed: u64,
        threads: usize,
        auto_reset: bool,
    ) -> PyResult<Self> {
        if num_envs == 0 {
            return Err(PyValueError::new_err("num_envs must be at least 1"));
        }
        let spec = EnvSpec::from_json(spec).map_err(value_error)?;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("balatro-env-{i}"))
            .build()
            .map_err(value_error)?;
        let envs = py.allow_threads(|| {
            pool.install(|| {
                (0..num_envs)
                    .into_par_iter()
                    .map(|i| SingleEnv::new(i, seed, spec.clone(), auto_reset))
                    .collect()
            })
        });
        Ok(VecEnv {
            envs,
            pool,
            progress_scale: 1.0,
        })
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.envs.len()
    }

    /// Scale the progress part of every later reward (0 leaves only winning and losing).
    fn set_progress_scale(&mut self, scale: f32) -> PyResult<()> {
        if !scale.is_finite() || scale < 0.0 {
            return Err(PyValueError::new_err("the scale must be 0 or more"));
        }
        self.progress_scale = scale;
        Ok(())
    }

    /// Replace the reward from the next step on.
    fn set_reward(&mut self, spec: &str) -> PyResult<()> {
        let r: RewardSpec = serde_json::from_str(spec).map_err(value_error)?;
        r.validate().map_err(value_error)?;
        self.envs.iter_mut().for_each(|e| e.set_reward(r));
        Ok(())
    }

    /// Start a new run in every environment, on the given seeds or random ones.
    #[pyo3(signature = (obs, seeds = None))]
    fn reset(
        &mut self,
        py: Python<'_>,
        obs: ObsBuffers,
        seeds: Option<Vec<String>>,
    ) -> PyResult<()> {
        let n = self.envs.len();
        if let Some(s) = &seeds {
            check_len("seeds", s.len(), n)?;
            if let Some(bad) = s.iter().find(|s| s.is_empty() || !s.is_ascii()) {
                return Err(PyValueError::new_err(format!("bad seed {bad:?}")));
            }
        }
        let rows = ObsRows::new(&obs, n)?;
        check_apart(rows.spans(n))?;
        let VecEnv { envs, pool, .. } = self;
        py.allow_threads(|| {
            pool.install(|| {
                envs.par_iter_mut().enumerate().for_each(|(i, env)| {
                    env.reset(seeds.as_ref().map(|s| s[i].as_str()), None, None);
                    // SAFETY: row i belongs to environment i alone.
                    unsafe { rows.write(i, env) };
                });
            });
        });
        Ok(())
    }

    /// Take one move in every environment. A negative move leaves its environment as it is.
    fn step(
        &mut self,
        py: Python<'_>,
        actions: PyBuffer<i64>,
        obs: ObsBuffers,
        out: StepBuffers,
    ) -> PyResult<()> {
        let n = self.envs.len();
        check_len("actions", actions.item_count(), n)?;
        let actions = actions.to_vec(py)?;
        let (obs, out) = (ObsRows::new(&obs, n)?, StepRows::new(&out, n)?);
        check_apart([obs.spans(n), out.spans(n)].concat())?;
        let VecEnv {
            envs,
            pool,
            progress_scale,
        } = self;
        let scale = *progress_scale;
        let refused: Vec<usize> = py.allow_threads(|| {
            pool.install(|| {
                envs.par_iter_mut()
                    .enumerate()
                    .filter_map(|(i, env)| {
                        let res = match usize::try_from(actions[i]) {
                            Ok(id) => env.step(id),
                            Err(_) => StepResult::default(),
                        };
                        // SAFETY: row i belongs to environment i alone.
                        unsafe {
                            out.write(i, &res, scale);
                            if actions[i] >= 0 {
                                obs.write(i, env);
                            }
                        }
                        res.refused.then_some(i)
                    })
                    .collect()
            })
        });
        match refused.first() {
            Some(&i) => Err(PyValueError::new_err(format!(
                "environment {i}: move {} ({}) is not legal",
                actions[i],
                usize::try_from(actions[i]).map_or("none".into(), moves::label)
            ))),
            None => Ok(()),
        }
    }

    /// Write the current observations again, after `restore`.
    fn observe(&mut self, py: Python<'_>, obs: ObsBuffers) -> PyResult<()> {
        let rows = ObsRows::new(&obs, self.envs.len())?;
        check_apart(rows.spans(self.envs.len()))?;
        let VecEnv { envs, pool, .. } = self;
        py.allow_threads(|| {
            pool.install(|| {
                envs.par_iter_mut().enumerate().for_each(|(i, env)| {
                    // SAFETY: row i belongs to environment i alone.
                    unsafe { rows.write(i, env) };
                });
            });
        });
        Ok(())
    }

    /// Start a run of one environment on a seed, deck and stake.
    #[pyo3(signature = (i, seed = None, deck = None, stake = None))]
    fn reset_one(
        &mut self,
        i: usize,
        seed: Option<&str>,
        deck: Option<&str>,
        stake: Option<u8>,
    ) -> PyResult<()> {
        let deck = match deck {
            None => None,
            Some(k) if k.starts_with("b_") => {
                Some(center_by_key(k).ok_or_else(|| value_error(format!("unknown deck {k:?}")))?)
            }
            Some(k) => return Err(value_error(format!("unknown deck {k:?}"))),
        };
        if stake.is_some_and(|s| !(1..=8).contains(&s)) {
            return Err(value_error("stakes are 1 to 8"));
        }
        self.env_mut(i)?.reset(seed, deck, stake);
        Ok(())
    }

    /// The whole state of a run as JSON, hidden parts included. Never show it to a policy.
    fn snapshot(&self, i: usize) -> PyResult<String> {
        Ok(self.env(i)?.snapshot_json())
    }

    /// Take a run over from a snapshot (see `SingleEnv::restore`).
    #[pyo3(signature = (i, snapshot, *, resample = None, same_run = false))]
    fn restore(
        &mut self,
        i: usize,
        snapshot: &str,
        resample: Option<u64>,
        same_run: bool,
    ) -> PyResult<()> {
        self.env_mut(i)?
            .restore(snapshot, resample, same_run)
            .map_err(value_error)
    }

    /// Replace what the player cannot see in one environment.
    fn resample_hidden(&mut self, i: usize, seed: u64) -> PyResult<()> {
        self.env_mut(i)?.resample_hidden(seed);
        Ok(())
    }

    /// The BalatroBot request of a move, as `(method, params JSON)`; `None` if it sends nothing.
    fn bot_request(&self, i: usize, action: usize) -> PyResult<Option<(String, String)>> {
        self.env(i)?.bot_request(action).map_err(value_error)
    }
}

/// Advantages of a `(T, N)` rollout. See `credit.rs`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn credit_advantages(
    py: Python<'_>,
    spec: &str,
    steps: usize,
    envs: usize,
    rewards: PyBuffer<f32>,
    dones: PyBuffer<u8>,
    is_strategy: PyBuffer<u8>,
    passed: PyBuffer<i16>,
    values: PyBuffer<f32>,
    next_passed: PyBuffer<i16>,
    next_values: PyBuffer<f32>,
    out: PyBuffer<f32>,
) -> PyResult<()> {
    let spec: CreditSpec = serde_json::from_str(spec).map_err(value_error)?;
    spec.validate().map_err(value_error)?;
    let rewards = rewards.to_vec(py)?;
    let dones = dones.to_vec(py)?;
    let is_strategy = is_strategy.to_vec(py)?;
    let passed = passed.to_vec(py)?;
    let values = values.to_vec(py)?;
    let next_passed = next_passed.to_vec(py)?;
    let next_values = next_values.to_vec(py)?;
    let ro = Rollout {
        steps,
        envs,
        rewards: &rewards,
        dones: &dones,
        is_strategy: &is_strategy,
        passed: &passed,
        values: &values,
        next_passed: &next_passed,
        next_values: &next_values,
    };
    ro.validate().map_err(value_error)?;
    let adv = py.allow_threads(|| advantages(&spec, &ro));
    out.copy_from_slice(py, &adv)
}

/// The static description of every card, joker and pack: `(values, rows, columns)`.
#[pyfunction]
fn content_table() -> (Vec<f32>, usize, usize) {
    (CONTENT_TABLE.clone(), CONTENT_ROWS, D_CONTENT)
}

/// Which window cards each of the 637 subsets holds, row-major.
#[pyfunction]
fn subset_table() -> Vec<f32> {
    let mut table = vec![0.0f32; NUM_SUBSETS * HAND_WINDOW];
    for (s, e) in SUBSETS.iter().enumerate() {
        for &c in &e.cards[..usize::from(e.len)] {
            table[s * HAND_WINDOW + usize::from(c)] = 1.0;
        }
    }
    table
}

/// A short name for a move, for logs and reports.
#[pyfunction]
fn move_label(action: usize) -> String {
    moves::label(action)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VecEnv>()?;
    m.add_function(wrap_pyfunction!(credit_advantages, m)?)?;
    m.add_function(wrap_pyfunction!(content_table, m)?)?;
    m.add_function(wrap_pyfunction!(subset_table, m)?)?;
    m.add_function(wrap_pyfunction!(move_label, m)?)?;
    for (name, v) in [
        ("HAND_WINDOW", HAND_WINDOW),
        ("NUM_SUBSETS", NUM_SUBSETS),
        ("ACTION_DIM", ACTION_DIM),
        ("MAX_TOKENS", MAX_TOKENS),
        ("D_GLOBAL", D_GLOBAL),
        ("D_TOKEN", D_TOKEN),
        ("D_PREVIEW", D_PREVIEW),
        ("D_CONTENT", D_CONTENT),
        ("CONTENT_ROWS", CONTENT_ROWS),
        ("CHARGED_FREE_MOVES", CHARGED_FREE_MOVES as usize),
    ] {
        m.add(name, v)?;
    }
    Ok(())
}
