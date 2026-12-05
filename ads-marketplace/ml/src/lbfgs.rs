//! Native multi-threaded Rust L-BFGS trainer for `Score-R1` L2-regularized logistic regression.
//!
//! Solves the exact same strictly convex objective as [`crate::PyTorchTrainer`]
//! (`ml/pytorch/train_lr.py`) — L2-regularized logistic regression over sparse discrete entity
//! embeddings plus an unregularized intercept — entirely in-process with zero Python/JSON IPC:
//!
//! - Partitions sufficient-statistics groups across CPU cores via [`std::thread::scope`] with
//!   pre-allocated worker gradient buffers (reused across iterations and across daily retrains).
//! - Deterministic reduction order across worker threads (`0..T`) yields bit-for-bit reproducible
//!   weights for a given thread count.
//! - Uses two-loop L-BFGS (Nocedal & Wright Algorithm 7.4) with safeguarded Strong Wolfe line
//!   search (Algorithms 3.5 & 3.6, cubic/quadratic interpolation + bisection zoom).

use std::{
    collections::{HashMap, VecDeque},
    env,
    fs::{self, File},
    io::{self, BufWriter, Error, ErrorKind, Write},
    path::Path,
    thread,
};

use tempfile::NamedTempFile;

use crate::model::{
    LogisticRegressionModel, MODEL_SCHEMA_VERSION, ModelArtifact, SufficientStatsPayload,
    TrainingConfig, TrainingSummary,
};
use crate::records::{ImpressionClickRecord, ImpressionLogStore};

/// Canonical trainer identifier recorded in exported JSON model artifacts.
pub const PARALLEL_LBFGS_TRAINER_NAME: &str = "rust-parallel-lbfgs";

const THREADS_ENV_VAR: &str = "ADS_ML_THREADS";
const PARALLEL_GROUP_THRESHOLD: usize = 2_048;
const PARALLEL_DIM_THRESHOLD: usize = 16_384;
const DENSE_UC_LIMIT: usize = 2_000_000;

const WOLFE_C1: f64 = 1e-4;
const WOLFE_C2: f64 = 0.9;
const MAX_LINE_SEARCH_EVALS: usize = 25;

#[derive(Clone, Copy)]
struct CompactGroup {
    u_off: u32,
    c_off: u32,
    a_off: u32,
    k_off: u32,
    uc_off: u32,
    same: u8,
    impressions: f64,
    clicks: f64,
}

struct PreparedDataset {
    user_vocab: Vec<String>,
    ad_cat_vocab: Vec<String>,
    adv_vocab: Vec<String>,
    camp_vocab: Vec<String>,
    uc_pairs: Vec<(u32, u32)>,
    off_u: usize,
    off_c: usize,
    off_a: usize,
    off_k: usize,
    off_uc: usize,
    dim: usize,
    groups: Vec<CompactGroup>,
    total_impressions: u64,
    total_clicks: u64,
}

/// Native multi-threaded Rust L-BFGS trainer for [`LogisticRegressionModel`] (`Score-R1`).
///
/// Reuses scratch gradient buffers across daily cold-training calls while cold-starting
/// weights from scratch on every call.
pub struct ParallelLbfgsTrainer {
    num_threads: usize,
    worker_grads: Vec<Vec<f64>>,
}

impl Default for ParallelLbfgsTrainer {
    fn default() -> Self {
        Self::new()
    }
}

impl ParallelLbfgsTrainer {
    /// Create a trainer using `ADS_ML_THREADS` (if set and > 0) or all available hardware threads.
    pub fn new() -> Self {
        let env_threads = env::var(THREADS_ENV_VAR)
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 0);
        let threads = env_threads.unwrap_or_else(|| {
            thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        });
        Self::with_threads(threads)
    }

    /// Create a trainer pinned to an explicit thread count (clamped to at least 1).
    pub fn with_threads(num_threads: usize) -> Self {
        Self {
            num_threads: num_threads.max(1),
            worker_grads: Vec::new(),
        }
    }

    /// Maximum number of worker threads used during parallel objective/gradient evaluation.
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Cold-train a fresh [`LogisticRegressionModel`] directly from pre-aggregated sufficient
    /// statistics in memory. If `model_out` is `Some(path)`, atomically writes a Schema v1 JSON
    /// model artifact to `path`.
    pub fn train_from_sufficient_stats(
        &mut self,
        payload: &SufficientStatsPayload<'_>,
        model_out: Option<&Path>,
        config: TrainingConfig,
    ) -> io::Result<LogisticRegressionModel> {
        self.train_sufficient_stats_with_options(
            payload,
            model_out,
            config,
            PARALLEL_LBFGS_TRAINER_NAME,
            0.0,
        )
    }

    pub(crate) fn train_sufficient_stats_with_options(
        &mut self,
        payload: &SufficientStatsPayload<'_>,
        model_out: Option<&Path>,
        config: TrainingConfig,
        trainer_name: &str,
        intercept_shift: f64,
    ) -> io::Result<LogisticRegressionModel> {
        config.validate()?;
        let dataset = build_dataset_from_payload(payload)?;
        self.train_dataset(dataset, model_out, config, trainer_name, intercept_shift)
    }

    /// Cold-train a fresh [`LogisticRegressionModel`] on specific logged days in `store`.
    pub fn train_from_days(
        &mut self,
        store: &ImpressionLogStore,
        days: impl IntoIterator<Item = usize>,
        model_out: Option<&Path>,
        config: TrainingConfig,
    ) -> io::Result<LogisticRegressionModel> {
        config.validate()?;
        let day_list: Vec<usize> = days.into_iter().collect();
        if day_list.is_empty() {
            let model = LogisticRegressionModel::untrained();
            if let Some(path) = model_out {
                write_empty_artifact(path, PARALLEL_LBFGS_TRAINER_NAME)?;
            }
            return Ok(model);
        }
        let mut records = Vec::new();
        for day in day_list {
            records.extend(store.read_day(day)?);
        }
        let dataset = build_dataset_from_records(records.iter());
        self.train_dataset(dataset, model_out, config, PARALLEL_LBFGS_TRAINER_NAME, 0.0)
    }

    /// Cold-train a fresh [`LogisticRegressionModel`] on all logged days `1..=through_day`.
    pub fn train_from_log_store(
        &mut self,
        store: &ImpressionLogStore,
        through_day: usize,
        model_out: Option<&Path>,
        config: TrainingConfig,
    ) -> io::Result<LogisticRegressionModel> {
        config.validate()?;
        if through_day == 0 {
            let model = LogisticRegressionModel::untrained();
            if let Some(path) = model_out {
                write_empty_artifact(path, PARALLEL_LBFGS_TRAINER_NAME)?;
            }
            return Ok(model);
        }
        self.train_from_days(store, 1..=through_day, model_out, config)
    }

    /// Cold-train a fresh [`LogisticRegressionModel`] directly from in-memory records.
    pub fn train_from_records<'a>(
        &mut self,
        records: impl IntoIterator<Item = &'a ImpressionClickRecord>,
        config: TrainingConfig,
    ) -> io::Result<LogisticRegressionModel> {
        config.validate()?;
        let dataset = build_dataset_from_records(records);
        self.train_dataset(dataset, None, config, PARALLEL_LBFGS_TRAINER_NAME, 0.0)
    }

    fn train_dataset(
        &mut self,
        dataset: PreparedDataset,
        model_out: Option<&Path>,
        config: TrainingConfig,
        trainer_name: &str,
        intercept_shift: f64,
    ) -> io::Result<LogisticRegressionModel> {
        if dataset.total_impressions == 0 {
            let model = LogisticRegressionModel::untrained();
            if let Some(path) = model_out {
                write_empty_artifact(path, trainer_name)?;
            }
            return Ok(model);
        }

        let dim = dataset.dim;
        let mut weights = vec![0.0_f64; dim];
        let mut grad = vec![0.0_f64; dim];

        let (n_iter, converged, data_loss) =
            if dataset.total_clicks == 0 || dataset.total_clicks == dataset.total_impressions {
                let smoothed_p =
                    (dataset.total_clicks as f64 + 0.5) / (dataset.total_impressions as f64 + 1.0);
                weights[0] = (smoothed_p / (1.0 - smoothed_p)).ln();
                let (_, dl) = self.evaluate_objective_and_grad(
                    &dataset.groups,
                    &weights,
                    config.l2_penalty,
                    &mut grad,
                );
                (0usize, true, dl)
            } else {
                let prior_p = dataset.total_clicks as f64 / dataset.total_impressions as f64;
                weights[0] = (prior_p / (1.0 - prior_p)).ln();
                self.run_lbfgs(&dataset.groups, &mut weights, &mut grad, config)
            };

        let summary = TrainingSummary {
            impressions: dataset.total_impressions,
            clicks: dataset.total_clicks,
            unique_groups: dataset.groups.len(),
            feature_count: dim,
            iterations: n_iter,
            converged,
            mean_log_loss: data_loss / (dataset.total_impressions as f64),
        };

        let intercept = weights[0] + intercept_shift;
        let same_category_weight = weights[1];
        let user_weights = weights[dataset.off_u..dataset.off_c].to_vec();
        let ad_cat_weights = weights[dataset.off_c..dataset.off_a].to_vec();
        let adv_weights = weights[dataset.off_a..dataset.off_k].to_vec();
        let camp_weights = weights[dataset.off_k..dataset.off_uc].to_vec();
        let uc_weights = weights[dataset.off_uc..dataset.dim].to_vec();

        if let Some(path) = model_out {
            let artifact = build_model_artifact(
                &dataset,
                trainer_name,
                intercept,
                same_category_weight,
                &user_weights,
                &ad_cat_weights,
                &adv_weights,
                &camp_weights,
                &uc_weights,
                summary,
            );
            write_artifact_atomic(path, &artifact)?;
        }

        let user_ids: HashMap<String, u32> = dataset
            .user_vocab
            .into_iter()
            .enumerate()
            .map(|(i, s)| (s, i as u32))
            .collect();
        let ad_category_ids: HashMap<String, u32> = dataset
            .ad_cat_vocab
            .into_iter()
            .enumerate()
            .map(|(i, s)| (s, i as u32))
            .collect();
        let advertiser_ids: HashMap<String, u32> = dataset
            .adv_vocab
            .into_iter()
            .enumerate()
            .map(|(i, s)| (s, i as u32))
            .collect();
        let campaign_ids: HashMap<String, u32> = dataset
            .camp_vocab
            .into_iter()
            .enumerate()
            .map(|(i, s)| (s, i as u32))
            .collect();
        let user_ad_category_ids: HashMap<(u32, u32), u32> = dataset
            .uc_pairs
            .into_iter()
            .enumerate()
            .map(|(i, pair)| (pair, i as u32))
            .collect();

        Ok(LogisticRegressionModel::from_parts(
            trainer_name.to_owned(),
            None,
            intercept,
            same_category_weight,
            user_ids,
            user_weights,
            ad_category_ids,
            ad_cat_weights,
            advertiser_ids,
            adv_weights,
            campaign_ids,
            camp_weights,
            user_ad_category_ids,
            uc_weights,
            summary,
        ))
    }

    fn effective_threads(&self, num_groups: usize) -> usize {
        if self.num_threads <= 1 || num_groups < PARALLEL_GROUP_THRESHOLD {
            1
        } else {
            self.num_threads
                .min((num_groups / PARALLEL_GROUP_THRESHOLD).max(1))
        }
    }

    fn ensure_worker_buffers(&mut self, threads: usize, dim: usize) {
        if self.worker_grads.len() < threads {
            self.worker_grads.resize_with(threads, Vec::new);
        }
        for buf in &mut self.worker_grads[..threads] {
            if buf.len() != dim {
                buf.resize(dim, 0.0);
            }
        }
    }

    /// Evaluate `(total_loss, data_loss)` and populate `grad[0..dim]` in parallel over `groups`.
    fn evaluate_objective_and_grad(
        &mut self,
        groups: &[CompactGroup],
        weights: &[f64],
        l2_penalty: f64,
        grad: &mut [f64],
    ) -> (f64, f64) {
        let dim = weights.len();
        let threads = self.effective_threads(groups.len());

        let data_loss = if threads == 1 {
            grad.fill(0.0);
            let dl = evaluate_chunk(groups, weights, grad);
            let mut reg_sq = 0.0_f64;
            for j in 1..dim {
                let w = weights[j];
                reg_sq += w * w;
                grad[j] += l2_penalty * w;
            }
            return (dl + 0.5 * l2_penalty * reg_sq, dl);
        } else {
            self.ensure_worker_buffers(threads, dim);
            let chunk_size = groups.len().div_ceil(threads);
            let worker_grads = &mut self.worker_grads[..threads];
            let (first_grad, rest_grads) = worker_grads.split_first_mut().unwrap();

            let mut chunk_losses = vec![0.0_f64; threads];
            thread::scope(|scope| {
                let mut handles = Vec::with_capacity(threads - 1);
                for (offset_t, local_grad) in rest_grads.iter_mut().enumerate() {
                    let t = offset_t + 1;
                    let start = (t * chunk_size).min(groups.len());
                    let end = ((t + 1) * chunk_size).min(groups.len());
                    let slice = &groups[start..end];
                    handles.push(scope.spawn(move || {
                        local_grad.fill(0.0);
                        evaluate_chunk(slice, weights, local_grad)
                    }));
                }
                // Run chunk 0 on the caller thread to avoid an extra OS thread spawn and
                // eliminate context-switch contention on small core counts.
                let first_end = chunk_size.min(groups.len());
                first_grad.fill(0.0);
                chunk_losses[0] = evaluate_chunk(&groups[..first_end], weights, first_grad);
                for (offset_t, handle) in handles.into_iter().enumerate() {
                    chunk_losses[offset_t + 1] =
                        handle.join().expect("L-BFGS worker thread panicked");
                }
            });

            chunk_losses.into_iter().sum::<f64>()
        };

        // Deterministic fixed-order reduction across workers (0..threads) + L2 regularization.
        let worker_refs: &[Vec<f64>] = &self.worker_grads[..threads];
        let reg_sq = if dim >= PARALLEL_DIM_THRESHOLD {
            let coord_chunk = dim.div_ceil(threads);
            let mut partial_regs = vec![0.0_f64; threads];
            thread::scope(|scope| {
                let mut chunks_iter = grad.chunks_mut(coord_chunk);
                let first_slice = chunks_iter.next().unwrap();
                let mut handles = Vec::with_capacity(threads - 1);
                for (offset_t, grad_slice) in chunks_iter.enumerate() {
                    let t = offset_t + 1;
                    let offset = t * coord_chunk;
                    let w_slice = &weights[offset..offset + grad_slice.len()];
                    handles.push(scope.spawn(move || {
                        reduce_grad_slice(offset, grad_slice, w_slice, worker_refs, l2_penalty)
                    }));
                }
                partial_regs[0] = reduce_grad_slice(
                    0,
                    first_slice,
                    &weights[..first_slice.len()],
                    worker_refs,
                    l2_penalty,
                );
                for (offset_t, handle) in handles.into_iter().enumerate() {
                    partial_regs[offset_t + 1] =
                        handle.join().expect("L-BFGS reduce thread panicked");
                }
            });
            partial_regs.into_iter().sum::<f64>()
        } else {
            reduce_grad_slice(0, grad, weights, worker_refs, l2_penalty)
        };

        (data_loss + 0.5 * l2_penalty * reg_sq, data_loss)
    }

    fn run_lbfgs(
        &mut self,
        groups: &[CompactGroup],
        weights: &mut [f64],
        grad: &mut [f64],
        config: TrainingConfig,
    ) -> (usize, bool, f64) {
        let dim = weights.len();
        let (mut f_val, mut data_loss) =
            self.evaluate_objective_and_grad(groups, weights, config.l2_penalty, grad);

        let mut grad_inf = inf_norm(grad);
        if grad_inf <= config.gradient_tolerance {
            return (0, true, data_loss);
        }

        let mut history: VecDeque<(Vec<f64>, Vec<f64>, f64)> =
            VecDeque::with_capacity(config.history_size);
        let mut direction = vec![0.0_f64; dim];
        let mut q = vec![0.0_f64; dim];
        let mut alphas = vec![0.0_f64; config.history_size];
        let mut trial_weights = vec![0.0_f64; dim];
        let mut trial_grad = vec![0.0_f64; dim];
        let mut best_weights = vec![0.0_f64; dim];
        let mut best_grad = vec![0.0_f64; dim];
        let mut scratch_s = vec![0.0_f64; dim];
        let mut scratch_y = vec![0.0_f64; dim];

        let mut iterations = 0usize;
        let mut converged = false;

        for iter in 0..config.max_iterations {
            // Compute search direction d_k = -H_k g_k via L-BFGS two-loop recursion.
            compute_lbfgs_direction(grad, &history, &mut q, &mut alphas, &mut direction);
            let mut g_dot_d = dot(grad, &direction);
            if !g_dot_d.is_finite() || g_dot_d >= 0.0 {
                // Reset curvature history and fall back to steepest descent if not a descent step.
                history.clear();
                for j in 0..dim {
                    direction[j] = -grad[j];
                }
                g_dot_d = dot(grad, &direction);
                if g_dot_d >= 0.0 {
                    converged = true;
                    break;
                }
            }

            let initial_step = if history.is_empty() {
                let g_l1 = l1_norm(grad);
                if g_l1 > 0.0 {
                    (1.0 / g_l1).min(1.0)
                } else {
                    1.0
                }
            } else {
                1.0
            };

            let ls = self.strong_wolfe_line_search(
                groups,
                config.l2_penalty,
                weights,
                f_val,
                data_loss,
                g_dot_d,
                &direction,
                initial_step,
                &mut trial_weights,
                &mut trial_grad,
                &mut best_weights,
                &mut best_grad,
            );

            iterations = iter + 1;

            if ls.alpha == 0.0 || !ls.f_val.is_finite() {
                // Could not make further progress along current direction.
                if !history.is_empty() {
                    history.clear();
                    continue;
                }
                converged = grad_inf <= config.gradient_tolerance;
                break;
            }

            let prev_f = f_val;
            let mut s_inf = 0.0_f64;
            let mut sy = 0.0_f64;
            let mut ss = 0.0_f64;
            let mut yy = 0.0_f64;

            for j in 0..dim {
                let sj = best_weights[j] - weights[j];
                let yj = best_grad[j] - grad[j];
                scratch_s[j] = sj;
                scratch_y[j] = yj;
                s_inf = s_inf.max(sj.abs());
                sy += sj * yj;
                ss += sj * sj;
                yy += yj * yj;
                weights[j] = best_weights[j];
                grad[j] = best_grad[j];
            }

            f_val = ls.f_val;
            data_loss = ls.data_loss;
            grad_inf = inf_norm(grad);

            if grad_inf <= config.gradient_tolerance {
                converged = true;
                break;
            }
            let loss_change = (prev_f - f_val).abs();
            let loss_scale = prev_f.abs().max(f_val.abs()).max(1.0);
            if loss_change <= config.relative_loss_tolerance
                || (iter >= 2
                    && loss_change <= 0.1 * config.relative_loss_tolerance * loss_scale
                    && grad_inf <= 1e-2)
                || s_inf <= 1e-12
            {
                converged = true;
                break;
            }

            // Cautious curvature update: recycle oldest buffer when history is full.
            if sy > 1e-12 * (ss * yy).sqrt() {
                let (mut next_s, mut next_y) = if history.len() == config.history_size {
                    let (old_s, old_y, _) = history.pop_front().unwrap();
                    (old_s, old_y)
                } else {
                    (vec![0.0_f64; dim], vec![0.0_f64; dim])
                };
                std::mem::swap(&mut scratch_s, &mut next_s);
                std::mem::swap(&mut scratch_y, &mut next_y);
                history.push_back((next_s, next_y, 1.0 / sy));
            }
        }

        (iterations, converged, data_loss)
    }

    #[allow(clippy::too_many_arguments)]
    fn strong_wolfe_line_search(
        &mut self,
        groups: &[CompactGroup],
        l2_penalty: f64,
        base_weights: &[f64],
        f0: f64,
        data_loss0: f64,
        g0: f64,
        direction: &[f64],
        initial_step: f64,
        trial_weights: &mut [f64],
        trial_grad: &mut [f64],
        best_weights: &mut [f64],
        best_grad: &mut [f64],
    ) -> LineSearchResult {
        let mut evals = 0usize;
        let mut alpha_prev = 0.0_f64;
        let mut f_prev = f0;
        let mut g_prev = g0;
        let mut alpha = initial_step.clamp(1e-12, 1e6);

        let mut best = LineSearchResult {
            alpha: 0.0,
            f_val: f0,
            data_loss: data_loss0,
        };

        let eval_at = |trainer: &mut Self,
                       eval_count: &mut usize,
                       a: f64,
                       tw: &mut [f64],
                       tg: &mut [f64],
                       bw: &mut [f64],
                       bg: &mut [f64],
                       best_res: &mut LineSearchResult|
         -> (f64, f64, f64) {
            *eval_count += 1;
            for j in 0..base_weights.len() {
                tw[j] = base_weights[j] + a * direction[j];
            }
            let (f, dl) = trainer.evaluate_objective_and_grad(groups, tw, l2_penalty, tg);
            let dg = dot(tg, direction);
            if f.is_finite() && f < best_res.f_val {
                best_res.alpha = a;
                best_res.f_val = f;
                best_res.data_loss = dl;
                bw.copy_from_slice(tw);
                bg.copy_from_slice(tg);
            }
            (f, dl, dg)
        };

        let mut bracket: Option<(f64, f64, f64, f64, f64, f64)> = None;

        for i in 0..MAX_LINE_SEARCH_EVALS {
            if evals >= MAX_LINE_SEARCH_EVALS {
                break;
            }
            let (f_curr, dl_curr, g_curr) = eval_at(
                self,
                &mut evals,
                alpha,
                trial_weights,
                trial_grad,
                best_weights,
                best_grad,
                &mut best,
            );

            if !f_curr.is_finite() || !g_curr.is_finite() {
                alpha *= 0.25;
                if alpha < 1e-15 {
                    break;
                }
                continue;
            }

            if f_curr > f0 + WOLFE_C1 * alpha * g0 || (i > 0 && f_curr >= f_prev) {
                bracket = Some((alpha_prev, f_prev, g_prev, alpha, f_curr, g_curr));
                break;
            }
            if g_curr.abs() <= -WOLFE_C2 * g0 {
                best_weights.copy_from_slice(trial_weights);
                best_grad.copy_from_slice(trial_grad);
                return LineSearchResult {
                    alpha,
                    f_val: f_curr,
                    data_loss: dl_curr,
                };
            }
            if g_curr >= 0.0 {
                bracket = Some((alpha, f_curr, g_curr, alpha_prev, f_prev, g_prev));
                break;
            }

            alpha_prev = alpha;
            f_prev = f_curr;
            g_prev = g_curr;
            alpha = (alpha * 2.0).min(1e6);
        }

        if let Some((mut a_lo, mut f_lo, mut g_lo, mut a_hi, mut f_hi, mut g_hi)) = bracket {
            while evals < MAX_LINE_SEARCH_EVALS {
                if (a_hi - a_lo).abs() <= 1e-14 * a_lo.abs().max(a_hi.abs()).max(1.0) {
                    break;
                }
                let a_j = safeguarded_cubic_interp(a_lo, f_lo, g_lo, a_hi, f_hi, g_hi);
                let (f_j, dl_j, g_j) = eval_at(
                    self,
                    &mut evals,
                    a_j,
                    trial_weights,
                    trial_grad,
                    best_weights,
                    best_grad,
                    &mut best,
                );

                if !f_j.is_finite() || f_j > f0 + WOLFE_C1 * a_j * g0 || f_j >= f_lo {
                    a_hi = a_j;
                    f_hi = f_j;
                    g_hi = g_j;
                } else {
                    if g_j.abs() <= -WOLFE_C2 * g0 {
                        best_weights.copy_from_slice(trial_weights);
                        best_grad.copy_from_slice(trial_grad);
                        return LineSearchResult {
                            alpha: a_j,
                            f_val: f_j,
                            data_loss: dl_j,
                        };
                    }
                    if g_j * (a_hi - a_lo) >= 0.0 {
                        a_hi = a_lo;
                        f_hi = f_lo;
                        g_hi = g_lo;
                    }
                    a_lo = a_j;
                    f_lo = f_j;
                    g_lo = g_j;
                }
            }
        }

        best
    }
}

struct LineSearchResult {
    alpha: f64,
    f_val: f64,
    data_loss: f64,
}

#[inline]
fn softplus_and_sigmoid(z: f64) -> (f64, f64) {
    if z >= 0.0 {
        let e = (-z).exp();
        (z + e.ln_1p(), 1.0 / (1.0 + e))
    } else {
        let e = z.exp();
        (e.ln_1p(), e / (1.0 + e))
    }
}

fn evaluate_chunk(groups: &[CompactGroup], weights: &[f64], local_grad: &mut [f64]) -> f64 {
    let w0 = weights[0];
    let w1 = weights[1];
    let mut g0 = 0.0_f64;
    let mut g1 = 0.0_f64;
    let mut local_loss = 0.0_f64;

    for g in groups {
        let mut z = w0
            + weights[g.u_off as usize]
            + weights[g.c_off as usize]
            + weights[g.a_off as usize]
            + weights[g.k_off as usize]
            + weights[g.uc_off as usize];
        if g.same != 0 {
            z += w1;
        }
        let (sp, sig) = softplus_and_sigmoid(z);
        local_loss += g.impressions * sp - g.clicks * z;
        let r = g.impressions * sig - g.clicks;
        g0 += r;
        if g.same != 0 {
            g1 += r;
        }
        local_grad[g.u_off as usize] += r;
        local_grad[g.c_off as usize] += r;
        local_grad[g.a_off as usize] += r;
        local_grad[g.k_off as usize] += r;
        local_grad[g.uc_off as usize] += r;
    }

    local_grad[0] += g0;
    local_grad[1] += g1;
    local_loss
}

fn reduce_grad_slice(
    offset: usize,
    grad_slice: &mut [f64],
    w_slice: &[f64],
    worker_grads: &[Vec<f64>],
    l2_penalty: f64,
) -> f64 {
    let len = grad_slice.len();
    let mut reg_sq = 0.0_f64;
    for i in 0..len {
        let idx = offset + i;
        let mut sum = 0.0_f64;
        for wg in worker_grads {
            sum += wg[idx];
        }
        if idx >= 1 {
            let w = w_slice[i];
            reg_sq += w * w;
            sum += l2_penalty * w;
        }
        grad_slice[i] = sum;
    }
    reg_sq
}

fn compute_lbfgs_direction(
    grad: &[f64],
    history: &VecDeque<(Vec<f64>, Vec<f64>, f64)>,
    q: &mut [f64],
    alphas: &mut [f64],
    direction: &mut [f64],
) {
    let dim = grad.len();
    if history.is_empty() {
        for j in 0..dim {
            direction[j] = -grad[j];
        }
        return;
    }

    q.copy_from_slice(grad);
    let m = history.len();
    for i in (0..m).rev() {
        let (ref s, ref y, rho) = history[i];
        let a = rho * dot(s, q);
        alphas[i] = a;
        for j in 0..dim {
            q[j] -= a * y[j];
        }
    }

    let (ref last_s, ref last_y, _) = history[m - 1];
    let yy = dot(last_y, last_y);
    let sy = dot(last_s, last_y);
    let gamma = if yy > 0.0 && sy > 0.0 { sy / yy } else { 1.0 };

    for j in 0..dim {
        direction[j] = gamma * q[j];
    }

    for i in 0..m {
        let (ref s, ref y, rho) = history[i];
        let beta = rho * dot(y, direction);
        let coeff = alphas[i] - beta;
        for j in 0..dim {
            direction[j] += coeff * s[j];
        }
    }

    for d in direction.iter_mut() {
        *d = -*d;
    }
}

fn safeguarded_cubic_interp(
    a_lo: f64,
    f_lo: f64,
    g_lo: f64,
    a_hi: f64,
    f_hi: f64,
    g_hi: f64,
) -> f64 {
    let lo = a_lo.min(a_hi);
    let hi = a_lo.max(a_hi);
    let span = hi - lo;
    let mid = 0.5 * (lo + hi);
    if !f_lo.is_finite() || !f_hi.is_finite() || !g_lo.is_finite() || !g_hi.is_finite() {
        return mid;
    }

    let delta = a_hi - a_lo;
    if delta.abs() < 1e-15 {
        return mid;
    }

    let d1 = g_lo + g_hi - 3.0 * (f_lo - f_hi) / (a_lo - a_hi);
    let disc = d1 * d1 - g_lo * g_hi;
    let candidate = if disc >= 0.0 {
        let d2 = delta.signum() * disc.sqrt();
        let denom = g_hi - g_lo + 2.0 * d2;
        if denom.abs() > 1e-15 {
            a_hi - delta * ((g_hi + d2 - d1) / denom)
        } else {
            mid
        }
    } else {
        mid
    };

    let margin = 0.1 * span;
    if candidate.is_finite() && candidate >= lo + margin && candidate <= hi - margin {
        candidate
    } else {
        mid
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[inline]
fn inf_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()))
}

#[inline]
fn l1_norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x.abs()).sum()
}

fn build_dataset_from_payload(payload: &SufficientStatsPayload<'_>) -> io::Result<PreparedDataset> {
    let n_u = payload.user_vocab.len();
    let n_c = payload.ad_category_vocab.len();
    let n_a = payload.advertiser_vocab.len();
    let n_k = payload.campaign_vocab.len();

    let off_u = 2usize;
    let off_c = off_u + n_u;
    let off_a = off_c + n_c;
    let off_k = off_a + n_a;
    let off_uc = off_k + n_k;

    let use_dense = n_u.checked_mul(n_c).is_some_and(|p| p <= DENSE_UC_LIMIT);
    let mut dense_uc = if use_dense {
        vec![u32::MAX; n_u * n_c]
    } else {
        Vec::new()
    };
    let mut sparse_uc: HashMap<(usize, usize), u32> = HashMap::new();
    let mut uc_pairs: Vec<(u32, u32)> = Vec::new();
    let mut groups: Vec<CompactGroup> = Vec::with_capacity(payload.groups.len());

    let mut total_impressions = 0u64;
    let mut total_clicks = 0u64;

    for &(u, c, a, k, same_u8, imp, clk) in payload.groups {
        if imp == 0 {
            continue;
        }
        if u >= n_u || c >= n_c || a >= n_a || k >= n_k {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                format!(
                    "sufficient-stats index out of bounds: (u={u}/{n_u}, c={c}/{n_c}, a={a}/{n_a}, k={k}/{n_k})"
                ),
            ));
        }
        if clk > imp {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                format!("sufficient-stats group has clicks ({clk}) > impressions ({imp})"),
            ));
        }

        let uc_idx = if use_dense {
            let slot = &mut dense_uc[u * n_c + c];
            if *slot == u32::MAX {
                let idx = uc_pairs.len() as u32;
                *slot = idx;
                uc_pairs.push((u as u32, c as u32));
                idx
            } else {
                *slot
            }
        } else {
            *sparse_uc.entry((u, c)).or_insert_with(|| {
                let idx = uc_pairs.len() as u32;
                uc_pairs.push((u as u32, c as u32));
                idx
            })
        };

        groups.push(CompactGroup {
            u_off: (off_u + u) as u32,
            c_off: (off_c + c) as u32,
            a_off: (off_a + a) as u32,
            k_off: (off_k + k) as u32,
            uc_off: (off_uc + uc_idx as usize) as u32,
            same: u8::from(same_u8 != 0),
            impressions: imp as f64,
            clicks: clk as f64,
        });
        total_impressions = total_impressions.saturating_add(imp);
        total_clicks = total_clicks.saturating_add(clk);
    }

    let dim = off_uc + uc_pairs.len();
    Ok(PreparedDataset {
        user_vocab: payload.user_vocab.iter().map(|&s| s.to_owned()).collect(),
        ad_cat_vocab: payload
            .ad_category_vocab
            .iter()
            .map(|&s| s.to_owned())
            .collect(),
        adv_vocab: payload
            .advertiser_vocab
            .iter()
            .map(|&s| s.to_owned())
            .collect(),
        camp_vocab: payload
            .campaign_vocab
            .iter()
            .map(|&s| s.to_owned())
            .collect(),
        uc_pairs,
        off_u,
        off_c,
        off_a,
        off_k,
        off_uc,
        dim,
        groups,
        total_impressions,
        total_clicks,
    })
}

fn build_dataset_from_records<'a>(
    records: impl IntoIterator<Item = &'a ImpressionClickRecord>,
) -> PreparedDataset {
    let mut user_to_id: HashMap<String, usize> = HashMap::new();
    let mut user_vocab: Vec<String> = Vec::new();
    let mut cat_to_id: HashMap<String, usize> = HashMap::new();
    let mut ad_cat_vocab: Vec<String> = Vec::new();
    let mut adv_to_id: HashMap<String, usize> = HashMap::new();
    let mut adv_vocab: Vec<String> = Vec::new();
    let mut camp_to_id: HashMap<String, usize> = HashMap::new();
    let mut camp_vocab: Vec<String> = Vec::new();
    let mut uc_to_id: HashMap<(usize, usize), usize> = HashMap::new();
    let mut uc_pairs: Vec<(u32, u32)> = Vec::new();

    struct RawGroup {
        u: usize,
        c: usize,
        a: usize,
        k: usize,
        uc: usize,
        same: u8,
        impressions: u64,
        clicks: u64,
    }

    let mut group_to_idx: HashMap<(usize, usize, usize, usize, u8), usize> = HashMap::new();
    let mut raw_groups: Vec<RawGroup> = Vec::new();

    let mut total_impressions = 0u64;
    let mut total_clicks = 0u64;

    for rec in records {
        let u = intern(&mut user_to_id, &mut user_vocab, &rec.user_id);
        let c = intern(&mut cat_to_id, &mut ad_cat_vocab, &rec.ad_category_id);
        let a = intern(&mut adv_to_id, &mut adv_vocab, &rec.advertiser_id);
        let k = intern(&mut camp_to_id, &mut camp_vocab, &rec.campaign_id);
        let same = u8::from(rec.organic_category_id == rec.ad_category_id);

        let key = (u, c, a, k, same);
        if let Some(&g_idx) = group_to_idx.get(&key) {
            raw_groups[g_idx].impressions += 1;
            if rec.clicked {
                raw_groups[g_idx].clicks += 1;
            }
        } else {
            let uc = *uc_to_id.entry((u, c)).or_insert_with(|| {
                let idx = uc_pairs.len();
                uc_pairs.push((u as u32, c as u32));
                idx
            });
            let g_idx = raw_groups.len();
            group_to_idx.insert(key, g_idx);
            raw_groups.push(RawGroup {
                u,
                c,
                a,
                k,
                uc,
                same,
                impressions: 1,
                clicks: u64::from(rec.clicked),
            });
        }
        total_impressions += 1;
        if rec.clicked {
            total_clicks += 1;
        }
    }

    let off_u = 2usize;
    let off_c = off_u + user_vocab.len();
    let off_a = off_c + ad_cat_vocab.len();
    let off_k = off_a + adv_vocab.len();
    let off_uc = off_k + camp_vocab.len();
    let dim = off_uc + uc_pairs.len();

    let groups = raw_groups
        .into_iter()
        .map(|g| CompactGroup {
            u_off: (off_u + g.u) as u32,
            c_off: (off_c + g.c) as u32,
            a_off: (off_a + g.a) as u32,
            k_off: (off_k + g.k) as u32,
            uc_off: (off_uc + g.uc) as u32,
            same: g.same,
            impressions: g.impressions as f64,
            clicks: g.clicks as f64,
        })
        .collect();

    PreparedDataset {
        user_vocab,
        ad_cat_vocab,
        adv_vocab,
        camp_vocab,
        uc_pairs,
        off_u,
        off_c,
        off_a,
        off_k,
        off_uc,
        dim,
        groups,
        total_impressions,
        total_clicks,
    }
}

fn intern(map: &mut HashMap<String, usize>, vocab: &mut Vec<String>, key: &str) -> usize {
    if let Some(&idx) = map.get(key) {
        return idx;
    }
    let idx = vocab.len();
    vocab.push(key.to_owned());
    map.insert(key.to_owned(), idx);
    idx
}

#[allow(clippy::too_many_arguments)]
fn build_model_artifact(
    dataset: &PreparedDataset,
    trainer_name: &str,
    intercept: f64,
    same_category_weight: f64,
    user_weights: &[f64],
    ad_cat_weights: &[f64],
    adv_weights: &[f64],
    camp_weights: &[f64],
    uc_weights: &[f64],
    summary: TrainingSummary,
) -> ModelArtifact {
    let users = dataset
        .user_vocab
        .iter()
        .zip(user_weights.iter())
        .map(|(k, &v)| (k.clone(), v))
        .collect();
    let ad_categories = dataset
        .ad_cat_vocab
        .iter()
        .zip(ad_cat_weights.iter())
        .map(|(k, &v)| (k.clone(), v))
        .collect();
    let advertisers = dataset
        .adv_vocab
        .iter()
        .zip(adv_weights.iter())
        .map(|(k, &v)| (k.clone(), v))
        .collect();
    let campaigns = dataset
        .camp_vocab
        .iter()
        .zip(camp_weights.iter())
        .map(|(k, &v)| (k.clone(), v))
        .collect();
    let user_ad_categories = dataset
        .uc_pairs
        .iter()
        .zip(uc_weights.iter())
        .map(|(&(u, c), &v)| {
            (
                dataset.user_vocab[u as usize].clone(),
                dataset.ad_cat_vocab[c as usize].clone(),
                v,
            )
        })
        .collect();

    ModelArtifact {
        schema_version: MODEL_SCHEMA_VERSION,
        trainer: trainer_name.to_owned(),
        torch_version: None,
        intercept,
        same_category_weight,
        users,
        ad_categories,
        advertisers,
        campaigns,
        user_ad_categories,
        summary,
    }
}

pub(crate) fn write_empty_artifact(path: &Path, trainer_name: &str) -> io::Result<()> {
    let artifact = ModelArtifact {
        schema_version: MODEL_SCHEMA_VERSION,
        trainer: trainer_name.to_owned(),
        torch_version: None,
        intercept: 0.0,
        same_category_weight: 0.0,
        users: HashMap::new(),
        ad_categories: HashMap::new(),
        advertisers: HashMap::new(),
        campaigns: HashMap::new(),
        user_ad_categories: Vec::new(),
        summary: TrainingSummary::default(),
    };
    write_artifact_atomic(path, &artifact)
}

fn write_artifact_atomic(path: &Path, artifact: &ModelArtifact) -> io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut temp = NamedTempFile::new_in(parent)?;
    {
        let mut writer = BufWriter::new(&mut temp);
        serde_json::to_writer(&mut writer, artifact).map_err(Error::other)?;
        writer.flush()?;
    }
    temp.persist(path).map_err(|err| err.error)?;
    // Verify file is readable on disk.
    let _ = File::open(path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{PARALLEL_LBFGS_TRAINER_NAME, ParallelLbfgsTrainer};
    use crate::{
        AdCandidate, CtrModel, ImpressionClickRecord, ImpressionLogStore, LogisticRegressionModel,
        PyTorchTrainer, RankingContext, SufficientStatsPayload, TrainingConfig,
    };

    fn sample_record(
        day: usize,
        user_id: &str,
        organic_category_id: &str,
        campaign_id: &str,
        advertiser_id: &str,
        ad_category_id: &str,
        clicked: bool,
    ) -> ImpressionClickRecord {
        ImpressionClickRecord {
            day,
            user_id: user_id.to_owned(),
            organic_item_id: format!("org-{organic_category_id}"),
            organic_category_id: organic_category_id.to_owned(),
            campaign_id: campaign_id.to_owned(),
            advertiser_id: advertiser_id.to_owned(),
            ad_item_id: format!("item-{campaign_id}"),
            ad_category_id: ad_category_id.to_owned(),
            ad_price_cents: 5_000,
            cpc_cents: 100,
            clicked,
        }
    }

    #[test]
    fn untrained_and_degenerate_datasets_behave_cleanly() {
        let mut trainer = ParallelLbfgsTrainer::with_threads(2);
        let empty = trainer
            .train_from_records(&[], TrainingConfig::default())
            .unwrap();
        assert!(!empty.is_trained());

        let zero_clicks = vec![
            sample_record(1, "u1", "cat-1", "c1", "a1", "cat-1", false),
            sample_record(1, "u2", "cat-2", "c2", "a2", "cat-3", false),
        ];
        let zero_model = trainer
            .train_from_records(&zero_clicks, TrainingConfig::default())
            .unwrap();
        assert_eq!(zero_model.trainer(), PARALLEL_LBFGS_TRAINER_NAME);
        assert!(zero_model.summary().converged);
        assert_eq!(zero_model.summary().iterations, 0);
        assert_eq!(zero_model.same_category_weight(), 0.0);
        let expected_p: f64 = 0.5 / 3.0;
        let expected_intercept = (expected_p / (1.0 - expected_p)).ln();
        assert!((zero_model.intercept() - expected_intercept).abs() < 1e-12);

        let all_clicks = vec![
            sample_record(1, "u1", "cat-1", "c1", "a1", "cat-1", true),
            sample_record(1, "u2", "cat-2", "c2", "a2", "cat-3", true),
        ];
        let all_model = trainer
            .train_from_records(&all_clicks, TrainingConfig::default())
            .unwrap();
        assert!(all_model.summary().converged);
        assert!(all_model.intercept() > 0.0);
    }

    #[test]
    fn parallel_lbfgs_matches_pytorch_trainer_to_high_precision() {
        let temp = tempfile::tempdir().unwrap();
        let store = ImpressionLogStore::new(temp.path());
        store.clear().unwrap();

        let mut day1 = store.create_day_writer(1).unwrap();
        for i in 0..100 {
            let clicked = i % 10 == 0;
            day1.write(&sample_record(
                1, "u1", "cat-c", "camp-a", "adv-a", "cat-a", clicked,
            ))
            .unwrap();
            day1.write(&sample_record(
                1, "u1", "cat-c", "camp-b", "adv-b", "cat-b", false,
            ))
            .unwrap();
        }
        day1.finish().unwrap();

        let mut day2 = store.create_day_writer(2).unwrap();
        for i in 0..100 {
            let clicked = i % 10 == 0;
            day2.write(&sample_record(
                2, "u2", "cat-c", "camp-b", "adv-b", "cat-b", clicked,
            ))
            .unwrap();
            day2.write(&sample_record(
                2, "u2", "cat-c", "camp-a", "adv-a", "cat-a", false,
            ))
            .unwrap();
            day2.write(&sample_record(
                2, "u3", "cat-d", "camp-d", "adv-d", "cat-d", clicked,
            ))
            .unwrap();
            day2.write(&sample_record(
                2, "u3", "cat-d", "camp-e", "adv-e", "cat-e", false,
            ))
            .unwrap();
        }
        day2.finish().unwrap();

        let mut pt = PyTorchTrainer::spawn().unwrap();
        let pt_model = pt
            .train_from_log_store(
                &store,
                2,
                &temp.path().join("model-pytorch.json"),
                TrainingConfig::default(),
            )
            .unwrap();

        let mut rust_trainer = ParallelLbfgsTrainer::with_threads(2);
        let rust_model_path = temp.path().join("model-rust.json");
        let rust_model = rust_trainer
            .train_from_log_store(&store, 2, Some(&rust_model_path), TrainingConfig::default())
            .unwrap();

        assert_eq!(rust_model.trainer(), PARALLEL_LBFGS_TRAINER_NAME);
        assert!(rust_model.summary().converged);
        assert_eq!(
            rust_model.summary().impressions,
            pt_model.summary().impressions
        );
        assert_eq!(rust_model.summary().clicks, pt_model.summary().clicks);
        assert!(
            (rust_model.intercept() - pt_model.intercept()).abs() < 1e-4,
            "intercept mismatch: rust={} pytorch={}",
            rust_model.intercept(),
            pt_model.intercept()
        );
        assert!(
            (rust_model.same_category_weight() - pt_model.same_category_weight()).abs() < 1e-4,
            "same_category_weight mismatch: rust={} pytorch={}",
            rust_model.same_category_weight(),
            pt_model.same_category_weight()
        );
        assert!(
            (rust_model.summary().mean_log_loss - pt_model.summary().mean_log_loss).abs() < 1e-6,
            "mean_log_loss mismatch: rust={} pytorch={}",
            rust_model.summary().mean_log_loss,
            pt_model.summary().mean_log_loss
        );

        let candidates = [
            AdCandidate {
                campaign_id: "camp-a",
                advertiser_id: "adv-a",
                ad_item_id: "item-camp-a",
                ad_category_id: "cat-a",
                ad_price_cents: 5_000,
            },
            AdCandidate {
                campaign_id: "camp-b",
                advertiser_id: "adv-b",
                ad_item_id: "item-camp-b",
                ad_category_id: "cat-b",
                ad_price_cents: 5_000,
            },
            AdCandidate {
                campaign_id: "camp-d",
                advertiser_id: "adv-d",
                ad_item_id: "item-camp-d",
                ad_category_id: "cat-d",
                ad_price_cents: 5_000,
            },
            AdCandidate {
                campaign_id: "camp-unseen",
                advertiser_id: "adv-unseen",
                ad_item_id: "item-unseen",
                ad_category_id: "cat-unseen",
                ad_price_cents: 5_000,
            },
        ];

        for user_id in ["u1", "u2", "u3", "u-new"] {
            for org_cat in ["cat-a", "cat-b", "cat-c", "cat-d", "cat-unseen"] {
                let ctx = RankingContext {
                    user_id,
                    organic_category_id: org_cat,
                };
                for cand in &candidates {
                    let p_pt = pt_model.predict_ctr(&ctx, cand);
                    let p_rust = rust_model.predict_ctr(&ctx, cand);
                    assert!(
                        (p_pt - p_rust).abs() < 1e-5,
                        "pCTR mismatch for ({user_id}, {org_cat}, {}): pytorch={p_pt} rust={p_rust}",
                        cand.campaign_id
                    );
                }
            }
        }

        // Exported JSON artifact must round-trip cleanly via LogisticRegressionModel::load_from_file.
        let reloaded = LogisticRegressionModel::load_from_file(&rust_model_path).unwrap();
        assert_eq!(reloaded.trainer(), PARALLEL_LBFGS_TRAINER_NAME);
        assert!((reloaded.intercept() - rust_model.intercept()).abs() < 1e-12);
        assert!(
            (reloaded.same_category_weight() - rust_model.same_category_weight()).abs() < 1e-12
        );
    }

    #[test]
    fn single_thread_and_multi_thread_agree_and_are_deterministic() {
        // Build 12,000 groups across 200 users x 60 campaigns so multi-threading activates.
        let user_vocab: Vec<String> = (0..200).map(|u| format!("user-{u:04}")).collect();
        let cat_vocab: Vec<String> = (0..20).map(|c| format!("cat-{c:02}")).collect();
        let adv_vocab: Vec<String> = (0..10).map(|a| format!("adv-{a:02}")).collect();
        let camp_vocab: Vec<String> = (0..60).map(|k| format!("camp-{k:03}")).collect();

        let user_refs: Vec<&str> = user_vocab.iter().map(String::as_str).collect();
        let cat_refs: Vec<&str> = cat_vocab.iter().map(String::as_str).collect();
        let adv_refs: Vec<&str> = adv_vocab.iter().map(String::as_str).collect();
        let camp_refs: Vec<&str> = camp_vocab.iter().map(String::as_str).collect();

        let mut groups = Vec::with_capacity(12_000);
        for u in 0..200usize {
            let pref_cat = u % 20;
            for k in 0..60usize {
                let c = k % 20;
                let a = k % 10;
                let imp = 20u64 + ((u + k) % 15) as u64;
                let clk = if c == pref_cat {
                    (imp / 5).max(1)
                } else if (u * 31 + k * 17) % 97 == 0 {
                    1
                } else {
                    0
                };
                groups.push((u, c, a, k, 0u8, imp, clk));
            }
        }

        let payload = SufficientStatsPayload {
            user_vocab: &user_refs,
            ad_category_vocab: &cat_refs,
            advertiser_vocab: &adv_refs,
            campaign_vocab: &camp_refs,
            groups: &groups,
        };

        let mut t1 = ParallelLbfgsTrainer::with_threads(1);
        let mut t4 = ParallelLbfgsTrainer::with_threads(4);

        let m1 = t1
            .train_from_sufficient_stats(&payload, None, TrainingConfig::default())
            .unwrap();
        let m4_a = t4
            .train_from_sufficient_stats(&payload, None, TrainingConfig::default())
            .unwrap();
        let m4_b = t4
            .train_from_sufficient_stats(&payload, None, TrainingConfig::default())
            .unwrap();

        assert!(m1.summary().converged);
        assert!(m4_a.summary().converged);
        assert_eq!(m4_a.intercept(), m4_b.intercept());
        assert_eq!(m4_a.summary().mean_log_loss, m4_b.summary().mean_log_loss);
        assert!(
            (m1.intercept() - m4_a.intercept()).abs() < 1e-4,
            "1-thread vs 4-thread intercept mismatch: {} vs {}",
            m1.intercept(),
            m4_a.intercept()
        );
        assert!(
            (m1.summary().mean_log_loss - m4_a.summary().mean_log_loss).abs() < 1e-8,
            "1-thread vs 4-thread mean_log_loss mismatch: {} vs {}",
            m1.summary().mean_log_loss,
            m4_a.summary().mean_log_loss
        );

        let candidates: Vec<AdCandidate<'_>> = (0..60usize)
            .map(|k| AdCandidate {
                campaign_id: camp_refs[k],
                advertiser_id: adv_refs[k % 10],
                ad_item_id: camp_refs[k],
                ad_category_id: cat_refs[k % 20],
                ad_price_cents: 1_000,
            })
            .collect();
        let scorer1 = m1.prepare_scorer(&user_refs, &cat_refs, &candidates);
        let scorer4 = m4_a.prepare_scorer(&user_refs, &cat_refs, &candidates);

        // Preferred category campaign must score substantially higher than non-preferred.
        assert!(scorer4.score_ctr(0, 0, 0) > scorer4.score_ctr(0, 0, 1) * 3.0);
        for u in 0..10 {
            for k in 0..20 {
                assert!(
                    (scorer1.score_ctr(u, 0, k) - scorer4.score_ctr(u, 0, k)).abs() < 1e-5,
                    "1-thread vs 4-thread pCTR mismatch for ({u}, {k}): {} vs {}",
                    scorer1.score_ctr(u, 0, k),
                    scorer4.score_ctr(u, 0, k)
                );
            }
        }
    }
}
