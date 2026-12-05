//! 50-50 balanced negative-subsampling L2 logistic regression trainer (`Score-Balanced`).
//!
//! Keeps **all** positive (click) samples and uniformly subsamples without replacement an equal
//! number of negative (non-click) samples (`K = min(positives, negatives)`) to construct a 50-50
//! balanced training set, then trains L2-regularized logistic regression via
//! [`crate::ParallelLbfgsTrainer`] and applies exact prior log-odds recalibration
//! (`w_0_cal = w_0_bal + ln(q)`, where `q = K / negatives`) so predicted probabilities remain
//! calibrated to the true underlying CTR (He et al., ADKDD 2014).
//!
//! Sampling directly over pre-aggregated sufficient statistics uses sequential multivariate
//! Hypergeometric draws (`X_g ~ Hypergeometric(rem_neg, n_g, rem_draw)`), which is
//! mathematically identical to uniformly shuffling all individual negative impressions without
//! replacement and taking the first `P`, while running in `O(groups)` time without expanding
//! millions of raw rows.

use std::{
    collections::HashMap,
    io::{self, Error, ErrorKind},
    path::Path,
};

use crate::lbfgs::{ParallelLbfgsTrainer, write_empty_artifact};
use crate::model::{LogisticRegressionModel, SufficientStatsPayload, TrainingConfig};
use crate::records::{ImpressionClickRecord, ImpressionLogStore};

/// Canonical trainer identifier recorded in exported JSON model artifacts for `Score-Balanced`.
pub const BALANCED_LBFGS_TRAINER_NAME: &str = "rust-balanced-lbfgs";

/// Default deterministic RNG seed for negative subsampling.
pub const DEFAULT_SUBSAMPLE_SEED: u64 = 42;

/// Native Rust L2 logistic regression trainer using 50-50 balanced negative subsampling and
/// exact log-odds prior recalibration.
pub struct BalancedLbfgsTrainer {
    inner: ParallelLbfgsTrainer,
    seed: u64,
}

impl Default for BalancedLbfgsTrainer {
    fn default() -> Self {
        Self::new(DEFAULT_SUBSAMPLE_SEED)
    }
}

impl BalancedLbfgsTrainer {
    /// Create a balanced trainer using all available hardware threads (or `ADS_ML_THREADS`)
    /// and a deterministic base `seed` for negative subsampling.
    pub fn new(seed: u64) -> Self {
        Self {
            inner: ParallelLbfgsTrainer::new(),
            seed,
        }
    }

    /// Create a balanced trainer with explicit thread count and subsampling `seed`.
    pub fn with_threads_and_seed(num_threads: usize, seed: u64) -> Self {
        Self {
            inner: ParallelLbfgsTrainer::with_threads(num_threads),
            seed,
        }
    }

    /// Cold-train a calibrated 50-50 balanced [`LogisticRegressionModel`] directly from
    /// pre-aggregated sufficient statistics.
    ///
    /// `salt` (e.g., the 1-based simulation day) is mixed with the trainer's base `seed` so each
    /// daily retrain draws an independent deterministic random negative subsample.
    pub fn train_from_sufficient_stats(
        &mut self,
        payload: &SufficientStatsPayload<'_>,
        salt: u64,
        model_out: Option<&Path>,
        config: TrainingConfig,
    ) -> io::Result<LogisticRegressionModel> {
        config.validate()?;
        let (balanced_groups, positives, total_negatives, sampled_negatives) =
            subsample_groups_50_50(payload.groups, mix_seed(self.seed, salt))?;

        if positives == 0 && total_negatives == 0 {
            let model = LogisticRegressionModel::untrained();
            if let Some(path) = model_out {
                write_empty_artifact(path, BALANCED_LBFGS_TRAINER_NAME)?;
            }
            return Ok(model);
        }

        // Degenerate all-negative or all-positive datasets cannot be balanced 50-50; fall back
        // to the full dataset so the trainer produces the standard smoothed constant prior.
        if positives == 0 || total_negatives == 0 {
            return self.inner.train_sufficient_stats_with_options(
                payload,
                model_out,
                config,
                BALANCED_LBFGS_TRAINER_NAME,
                0.0,
            );
        }

        let subsampling_rate = (sampled_negatives as f64) / (total_negatives as f64);
        let intercept_shift = if sampled_negatives < total_negatives {
            subsampling_rate.ln()
        } else {
            0.0
        };

        let balanced_payload = SufficientStatsPayload {
            user_vocab: payload.user_vocab,
            ad_category_vocab: payload.ad_category_vocab,
            advertiser_vocab: payload.advertiser_vocab,
            campaign_vocab: payload.campaign_vocab,
            groups: &balanced_groups,
        };

        self.inner.train_sufficient_stats_with_options(
            &balanced_payload,
            model_out,
            config,
            BALANCED_LBFGS_TRAINER_NAME,
            intercept_shift,
        )
    }

    /// Cold-train a calibrated 50-50 balanced model on specific logged days in `store`.
    pub fn train_from_days(
        &mut self,
        store: &ImpressionLogStore,
        days: impl IntoIterator<Item = usize>,
        salt: u64,
        model_out: Option<&Path>,
        config: TrainingConfig,
    ) -> io::Result<LogisticRegressionModel> {
        config.validate()?;
        let day_list: Vec<usize> = days.into_iter().collect();
        if day_list.is_empty() {
            let model = LogisticRegressionModel::untrained();
            if let Some(path) = model_out {
                write_empty_artifact(path, BALANCED_LBFGS_TRAINER_NAME)?;
            }
            return Ok(model);
        }
        let mut records = Vec::new();
        for day in day_list {
            records.extend(store.read_day(day)?);
        }
        self.train_from_records_with_out(records.iter(), salt, model_out, config)
    }

    /// Cold-train a calibrated 50-50 balanced model on all logged days `1..=through_day`.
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
                write_empty_artifact(path, BALANCED_LBFGS_TRAINER_NAME)?;
            }
            return Ok(model);
        }
        self.train_from_days(
            store,
            1..=through_day,
            through_day as u64,
            model_out,
            config,
        )
    }

    /// Cold-train a calibrated 50-50 balanced model directly from in-memory records.
    pub fn train_from_records<'a>(
        &mut self,
        records: impl IntoIterator<Item = &'a ImpressionClickRecord>,
        config: TrainingConfig,
    ) -> io::Result<LogisticRegressionModel> {
        self.train_from_records_with_out(records, 0, None, config)
    }

    fn train_from_records_with_out<'a>(
        &mut self,
        records: impl IntoIterator<Item = &'a ImpressionClickRecord>,
        salt: u64,
        model_out: Option<&Path>,
        config: TrainingConfig,
    ) -> io::Result<LogisticRegressionModel> {
        config.validate()?;
        let mut user_to_id: HashMap<String, usize> = HashMap::new();
        let mut user_vocab: Vec<String> = Vec::new();
        let mut cat_to_id: HashMap<String, usize> = HashMap::new();
        let mut cat_vocab: Vec<String> = Vec::new();
        let mut adv_to_id: HashMap<String, usize> = HashMap::new();
        let mut adv_vocab: Vec<String> = Vec::new();
        let mut camp_to_id: HashMap<String, usize> = HashMap::new();
        let mut camp_vocab: Vec<String> = Vec::new();
        let mut group_to_idx: HashMap<(usize, usize, usize, usize, u8), usize> = HashMap::new();
        let mut groups: Vec<(usize, usize, usize, usize, u8, u64, u64)> = Vec::new();

        for rec in records {
            let u = intern(&mut user_to_id, &mut user_vocab, &rec.user_id);
            let c = intern(&mut cat_to_id, &mut cat_vocab, &rec.ad_category_id);
            let a = intern(&mut adv_to_id, &mut adv_vocab, &rec.advertiser_id);
            let k = intern(&mut camp_to_id, &mut camp_vocab, &rec.campaign_id);
            let same = u8::from(rec.organic_category_id == rec.ad_category_id);
            let key = (u, c, a, k, same);
            if let Some(&idx) = group_to_idx.get(&key) {
                groups[idx].5 += 1;
                if rec.clicked {
                    groups[idx].6 += 1;
                }
            } else {
                let idx = groups.len();
                group_to_idx.insert(key, idx);
                groups.push((u, c, a, k, same, 1, u64::from(rec.clicked)));
            }
        }

        let user_refs: Vec<&str> = user_vocab.iter().map(String::as_str).collect();
        let cat_refs: Vec<&str> = cat_vocab.iter().map(String::as_str).collect();
        let adv_refs: Vec<&str> = adv_vocab.iter().map(String::as_str).collect();
        let camp_refs: Vec<&str> = camp_vocab.iter().map(String::as_str).collect();
        let payload = SufficientStatsPayload {
            user_vocab: &user_refs,
            ad_category_vocab: &cat_refs,
            advertiser_vocab: &adv_refs,
            campaign_vocab: &camp_refs,
            groups: &groups,
        };
        self.train_from_sufficient_stats(&payload, salt, model_out, config)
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

type SufficientGroup = (usize, usize, usize, usize, u8, u64, u64);

/// Uniformly subsample negatives without replacement across sufficient-statistics groups to build
/// an exact 50-50 balanced dataset (`all P positives + min(P, N) random negatives`).
fn subsample_groups_50_50(
    groups: &[SufficientGroup],
    seed: u64,
) -> io::Result<(Vec<SufficientGroup>, u64, u64, u64)> {
    let mut total_positives = 0u64;
    let mut total_negatives = 0u64;
    for &(_, _, _, _, _, imp, clk) in groups {
        if clk > imp {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                format!("sufficient-stats group has clicks ({clk}) > impressions ({imp})"),
            ));
        }
        total_positives = total_positives.saturating_add(clk);
        total_negatives = total_negatives.saturating_add(imp - clk);
    }

    if total_positives == 0 || total_negatives == 0 {
        return Ok((Vec::new(), total_positives, total_negatives, 0));
    }

    let target_negatives = total_positives.min(total_negatives);
    let mut rem_neg = total_negatives;
    let mut rem_draw = target_negatives;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);

    let est_cap = groups
        .len()
        .min((total_positives + target_negatives) as usize);
    let mut balanced = Vec::with_capacity(est_cap);

    for &(u, c, a, k, same, imp, clk) in groups {
        let neg = imp - clk;
        let sampled_neg = if neg == 0 || rem_draw == 0 {
            0
        } else {
            let draw = sample_hypergeometric(rem_neg, neg, rem_draw, &mut rng);
            rem_neg -= neg;
            rem_draw -= draw;
            draw
        };
        let kept_imp = clk + sampled_neg;
        if kept_imp > 0 {
            balanced.push((u, c, a, k, same, kept_imp, clk));
        }
    }

    Ok((balanced, total_positives, total_negatives, target_negatives))
}

#[inline]
fn mix_seed(seed: u64, salt: u64) -> u64 {
    let mut z = seed ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Zero-dependency deterministic Xoshiro256++ PRNG seeded via SplitMix64.
struct Xoshiro256PlusPlus {
    s: [u64; 4],
}

impl Xoshiro256PlusPlus {
    fn seed_from_u64(mut seed: u64) -> Self {
        let mut next_sm64 = || {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Self {
            s: [next_sm64(), next_sm64(), next_sm64(), next_sm64()],
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform `f64` in `[0, 1)` with full 53-bit mantissa precision.
    #[inline]
    fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Uniform integer in `[0, upper)` via rejection sampling (zero modulo bias).
    #[inline]
    fn gen_range_u64(&mut self, upper: u64) -> u64 {
        debug_assert!(upper > 0);
        let zone = u64::MAX - (u64::MAX % upper);
        loop {
            let v = self.next_u64();
            if v < zone {
                return v % upper;
            }
        }
    }
}

/// Exact draw `X ~ Hypergeometric(pop, good, draws)`: number of `good` items drawn when
/// sampling `draws` items uniformly without replacement from a population of size `pop`.
fn sample_hypergeometric(pop: u64, good: u64, draws: u64, rng: &mut Xoshiro256PlusPlus) -> u64 {
    debug_assert!(good <= pop && draws <= pop);
    if good == 0 || draws == 0 {
        return 0;
    }
    if draws == pop {
        return good;
    }
    if good == pop {
        return draws;
    }

    // Reduce via symmetry so both effective parameters are <= pop / 2.
    let flip_good = good > pop - good;
    let flip_draws = draws > pop - draws;
    let g_eff = if flip_good { pop - good } else { good };
    let d_eff = if flip_draws { pop - draws } else { draws };

    // Hypergeometric(pop, g_eff, d_eff) == Hypergeometric(pop, d_eff, g_eff).
    let (a, b) = if g_eff <= d_eff {
        (g_eff, d_eff)
    } else {
        (d_eff, g_eff)
    };

    let y = sample_hypergeometric_canonical(pop, a, b, rng);

    match (flip_good, flip_draws) {
        (false, false) => y,
        (true, false) => draws - y,
        (false, true) => good - y,
        (true, true) => good + draws - pop + y,
    }
}

/// Exact Hypergeometric draw with canonical ordering `0 < a <= b <= pop / 2`.
fn sample_hypergeometric_canonical(pop: u64, a: u64, b: u64, rng: &mut Xoshiro256PlusPlus) -> u64 {
    // Direct exact simulation without replacement when `a` is small.
    if a <= 32 {
        let mut rem_pop = pop;
        let mut rem_b = b;
        let mut hits = 0u64;
        for _ in 0..a {
            if rem_b == 0 {
                break;
            }
            if rng.gen_range_u64(rem_pop) < rem_b {
                hits += 1;
                rem_b -= 1;
            }
            rem_pop -= 1;
        }
        return hits;
    }

    let pop_f = pop as f64;
    let a_f = a as f64;
    let b_f = b as f64;
    let mode = (((a_f + 1.0) * (b_f + 1.0)) / (pop_f + 2.0)).floor() as u64;

    if mode < 10 {
        // Exact inverse-CDF scan starting from x = 0 (fast when mean/mode < 10).
        return sample_hypergeometric_hin(pop, a, b, rng);
    }

    // Kachitvichyanukul & Schmeiser (1985) H2PE exact rejection algorithm.
    sample_hypergeometric_h2pe(pop, a, b, mode, rng)
}

/// Exact Hypergeometric inverse-CDF (HIN) algorithm for small mode (`mode < 10`).
fn sample_hypergeometric_hin(pop: u64, a: u64, b: u64, rng: &mut Xoshiro256PlusPlus) -> u64 {
    let bad = pop - b;
    let log_p0 = ln_choose(bad, a) - ln_choose(pop, a);
    let mut p = log_p0.exp();
    let mut u = rng.next_f64();
    let mut x = 0u64;
    let max_x = a;

    // P(X = x+1) / P(X = x) = ((a - x) * (b - x)) / ((x + 1) * (bad - a + x + 1))
    while u > p && x < max_x {
        u -= p;
        let num = ((a - x) as f64) * ((b - x) as f64);
        let den = ((x + 1) as f64) * ((bad - a + x + 1) as f64);
        p *= num / den;
        x += 1;
        if p == 0.0 {
            break;
        }
    }
    x
}

/// Exact Kachitvichyanukul & Schmeiser (1985) H2PE rejection sampler (`0 < a <= b <= pop/2`, `mode >= 10`).
fn sample_hypergeometric_h2pe(
    pop: u64,
    a: u64,
    b: u64,
    mode: u64,
    rng: &mut Xoshiro256PlusPlus,
) -> u64 {
    let n1 = a as f64;
    let n2 = (pop - a) as f64;
    let tn = pop as f64;
    let k = b as f64;
    let m = mode as f64;

    let d = (1.5 * (((tn - k) * k * n1 * n2) / ((tn - 1.0) * tn * tn)).sqrt()).floor() + 0.5;
    let xl = m - d + 0.5;
    let xr = m + d + 0.5;

    let a_const =
        ln_factorial(m) + ln_factorial(n1 - m) + ln_factorial(k - m) + ln_factorial(n2 - k + m);

    let kl = ((tn - k - n1 + xl) * xl).max(1e-300);
    let kr = ((n1 - xr + 1.0) * (k - xr + 1.0)).max(1e-300);
    let lamdl = -(xl * (n2 - k + xl) / ((n1 - xl + 1.0) * (k - xl + 1.0)).max(1e-300)).ln();
    let lamdr =
        -((n1 - xr + 1.0) * (k - xr + 1.0) / ((xr + 1.0) * (n2 - k + xr + 1.0)).max(1e-300)).ln();

    // Guard against degenerate tail rates (falls back to HIN if envelope degenerates).
    if !lamdl.is_finite()
        || lamdl <= 0.0
        || !lamdr.is_finite()
        || lamdr <= 0.0
        || kl <= 0.0
        || kr <= 0.0
    {
        return sample_hypergeometric_hin(pop, a, b, rng);
    }

    let p1 = 2.0 * d;
    let p2 = p1 + (1.0 / lamdl);
    let p3 = p2 + (1.0 / lamdr);

    loop {
        let u = rng.next_f64() * p3;
        let v = rng.next_f64();
        let y_f = if u < p1 {
            // Uniform center region.
            (xl + u).floor()
        } else if u <= p2 {
            // Left exponential tail.
            let y_cand = (xl + (v.max(1e-300).ln()) / lamdl).floor();
            if y_cand < 0.0 {
                continue;
            }
            // Rescale v into rejection test below.
            let v_scaled = v * (u - p1) * lamdl;
            let y = y_cand as u64;
            if y > a {
                continue;
            }
            if accept_h2pe(v_scaled, y as f64, a_const, n1, n2, k) {
                return y;
            }
            continue;
        } else {
            // Right exponential tail.
            let y_cand = (xr - (v.max(1e-300).ln()) / lamdr).floor();
            if y_cand > n1 {
                continue;
            }
            let v_scaled = v * (u - p2) * lamdr;
            let y = y_cand as u64;
            if y > a {
                continue;
            }
            if accept_h2pe(v_scaled, y as f64, a_const, n1, n2, k) {
                return y;
            }
            continue;
        };

        if y_f < 0.0 || y_f > n1 {
            continue;
        }
        let y = y_f as u64;
        if accept_h2pe(v, y as f64, a_const, n1, n2, k) {
            return y;
        }
    }
}

#[inline]
fn accept_h2pe(v: f64, y: f64, a_const: f64, n1: f64, n2: f64, k: f64) -> bool {
    if v <= 0.0 {
        return true;
    }
    let log_accept = a_const
        - ln_factorial(y)
        - ln_factorial(n1 - y)
        - ln_factorial(k - y)
        - ln_factorial(n2 - k + y);
    v.ln() <= log_accept
}

#[inline]
fn ln_choose(n: u64, k: u64) -> f64 {
    if k > n {
        return f64::NEG_INFINITY;
    }
    ln_factorial(n as f64) - ln_factorial(k as f64) - ln_factorial((n - k) as f64)
}

/// High-precision `ln(n!) = ln(Gamma(n + 1))` using Lanczos approximation (`g = 7`, `< 1e-14` error).
#[inline]
fn ln_factorial(n: f64) -> f64 {
    if n <= 1.0 {
        return 0.0;
    }
    ln_gamma(n + 1.0)
}

fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

#[cfg(test)]
mod tests {
    use super::{
        BALANCED_LBFGS_TRAINER_NAME, BalancedLbfgsTrainer, Xoshiro256PlusPlus,
        sample_hypergeometric, subsample_groups_50_50,
    };
    use crate::{
        AdCandidate, CtrModel, ImpressionClickRecord, ImpressionLogStore, LogisticRegressionModel,
        ParallelLbfgsTrainer, RankingContext, SufficientStatsPayload, TrainingConfig,
    };

    #[test]
    fn hypergeometric_sampler_matches_exact_mean_and_variance_across_regimes() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(12345);
        // Test small (direct), low-mode (HIN), large-mode (H2PE), and flipped-symmetry regimes.
        for (pop, good, draws) in [
            (100u64, 20u64, 15u64),
            (50_000, 500, 300),
            (100_000, 12_000, 8_000),
            (10_000_000, 400_000, 250_000),
            (10_000, 8_000, 7_500),
        ] {
            let trials = 10_000usize;
            let mut sum = 0.0_f64;
            let mut sum_sq = 0.0_f64;
            for _ in 0..trials {
                let x = sample_hypergeometric(pop, good, draws, &mut rng);
                let lo = (good + draws).saturating_sub(pop);
                let hi = good.min(draws);
                assert!((lo..=hi).contains(&x));
                let xf = x as f64;
                sum += xf;
                sum_sq += xf * xf;
            }
            let emp_mean = sum / trials as f64;
            let emp_var = (sum_sq / trials as f64) - emp_mean * emp_mean;

            let p = good as f64 / pop as f64;
            let theo_mean = (draws as f64) * p;
            let theo_var =
                (draws as f64) * p * (1.0 - p) * ((pop - draws) as f64 / (pop - 1) as f64);
            let se = (theo_var / trials as f64).sqrt();

            assert!(
                (emp_mean - theo_mean).abs() < 4.5 * se.max(1e-6),
                "mean mismatch for ({pop}, {good}, {draws}): emp={emp_mean} theo={theo_mean} se={se}"
            );
            assert!(
                ((emp_var - theo_var).abs() / theo_var.max(1.0)) < 0.08,
                "var mismatch for ({pop}, {good}, {draws}): emp={emp_var} theo={theo_var}"
            );
        }
    }

    #[test]
    fn subsampling_creates_exact_50_50_balanced_dataset_and_drops_empty_groups() {
        // 1,000 groups with 500 positives and 99,500 negatives (0.5% base CTR).
        let mut groups = Vec::with_capacity(1_000);
        for g in 0..1_000usize {
            let clk = u64::from(g % 2 == 0);
            groups.push((g % 100, g % 10, g % 5, g % 25, 0u8, 100u64, clk));
        }

        let (bal_a, pos, neg, sampled_neg) = subsample_groups_50_50(&groups, 77).unwrap();
        let (bal_b, _, _, _) = subsample_groups_50_50(&groups, 77).unwrap();
        assert_eq!(bal_a, bal_b);
        assert_eq!(pos, 500);
        assert_eq!(neg, 99_500);
        assert_eq!(sampled_neg, 500);

        let sum_pos: u64 = bal_a.iter().map(|g| g.6).sum();
        let sum_imp: u64 = bal_a.iter().map(|g| g.5).sum();
        assert_eq!(sum_pos, 500);
        assert_eq!(sum_imp, 1_000); // Exact 50-50: 500 positives + 500 negatives!
        assert!(bal_a.iter().all(|g| g.5 > 0 && g.6 <= g.5));
        assert!(bal_a.len() < groups.len());
    }

    #[test]
    fn balanced_trainer_learns_calibrated_ctr_and_matches_ranking_of_full_model() {
        let user_vocab: Vec<String> = (0..100).map(|u| format!("user-{u:03}")).collect();
        let cat_vocab: Vec<String> = (0..20).map(|c| format!("cat-{c:02}")).collect();
        let adv_vocab: Vec<String> = (0..10).map(|a| format!("adv-{a:02}")).collect();
        let camp_vocab: Vec<String> = (0..40).map(|k| format!("camp-{k:02}")).collect();

        let user_refs: Vec<&str> = user_vocab.iter().map(String::as_str).collect();
        let cat_refs: Vec<&str> = cat_vocab.iter().map(String::as_str).collect();
        let adv_refs: Vec<&str> = adv_vocab.iter().map(String::as_str).collect();
        let camp_refs: Vec<&str> = camp_vocab.iter().map(String::as_str).collect();

        // Preferred category has 4% CTR, non-preferred has 0.1% CTR (overall ~0.3% CTR).
        let mut groups = Vec::with_capacity(4_000);
        let mut total_imp = 0u64;
        let mut total_clk = 0u64;
        for u in 0..100usize {
            let pref_cat = u % 20;
            for k in 0..40usize {
                let c = k % 20;
                let a = k % 10;
                let imp = 1_000u64;
                let clk = if c == pref_cat { 40 } else { 1 };
                groups.push((u, c, a, k, 0u8, imp, clk));
                total_imp += imp;
                total_clk += clk;
            }
        }
        let true_avg_ctr = total_clk as f64 / total_imp as f64;

        let payload = SufficientStatsPayload {
            user_vocab: &user_refs,
            ad_category_vocab: &cat_refs,
            advertiser_vocab: &adv_refs,
            campaign_vocab: &camp_refs,
            groups: &groups,
        };

        let temp = tempfile::tempdir().unwrap();
        let model_path = temp.path().join("model-balanced.json");

        let mut balanced_trainer = BalancedLbfgsTrainer::with_threads_and_seed(2, 42);
        let balanced = balanced_trainer
            .train_from_sufficient_stats(&payload, 1, Some(&model_path), TrainingConfig::default())
            .unwrap();
        let balanced_repeat = balanced_trainer
            .train_from_sufficient_stats(&payload, 1, None, TrainingConfig::default())
            .unwrap();

        assert_eq!(balanced.trainer(), BALANCED_LBFGS_TRAINER_NAME);
        assert!(
            balanced.summary().converged,
            "balanced did not converge: {:?}",
            balanced.summary()
        );
        // Exact 50-50 balanced training set: clicks == total_clk, impressions == 2 * total_clk.
        assert_eq!(balanced.summary().clicks, total_clk);
        assert_eq!(balanced.summary().impressions, 2 * total_clk);
        assert_eq!(balanced.intercept(), balanced_repeat.intercept());

        // Reload exported artifact and verify parity.
        let reloaded = LogisticRegressionModel::load_from_file(&model_path).unwrap();
        assert_eq!(reloaded.trainer(), BALANCED_LBFGS_TRAINER_NAME);
        assert!((reloaded.intercept() - balanced.intercept()).abs() < 1e-12);

        // Verify calibrated predictions and preferred-category ranking vs full L-BFGS model.
        let mut full_trainer = ParallelLbfgsTrainer::with_threads(2);
        let full = full_trainer
            .train_from_sufficient_stats(&payload, None, TrainingConfig::default())
            .unwrap();

        let candidates: Vec<AdCandidate<'_>> = (0..40usize)
            .map(|k| AdCandidate {
                campaign_id: camp_refs[k],
                advertiser_id: adv_refs[k % 10],
                ad_item_id: camp_refs[k],
                ad_category_id: cat_refs[k % 20],
                ad_price_cents: 1_000,
            })
            .collect();

        let bal_scorer = balanced.prepare_scorer(&user_refs, &cat_refs, &candidates);
        let full_scorer = full.prepare_scorer(&user_refs, &cat_refs, &candidates);

        let mut sum_bal_p = 0.0_f64;
        let mut top1_matches = 0usize;
        for u in 0..100usize {
            let pref_cat = u % 20;
            let mut best_bal = (0usize, -1.0_f64);
            let mut best_full = (0usize, -1.0_f64);
            for k in 0..40usize {
                let pb = bal_scorer.score_ctr(u, 0, k);
                let pf = full_scorer.score_ctr(u, 0, k);
                sum_bal_p += pb;
                if pb > best_bal.1 {
                    best_bal = (k, pb);
                }
                if pf > best_full.1 {
                    best_full = (k, pf);
                }
            }
            if best_bal.0 % 20 == pref_cat && best_full.0 % 20 == pref_cat {
                top1_matches += 1;
            }
        }
        assert_eq!(top1_matches, 100);
        let mean_pred_ctr = sum_bal_p / 4_000.0;
        // Prior log-odds recalibration keeps mean predicted CTR close to true CTR (~0.003),
        // nowhere near the uncalibrated 0.50 balanced training rate.
        assert!(
            (mean_pred_ctr - true_avg_ctr).abs() < 0.002,
            "recalibrated mean pCTR ({mean_pred_ctr}) drifted from true CTR ({true_avg_ctr})"
        );
    }

    #[test]
    fn balanced_trainer_handles_log_store_and_degenerate_inputs() {
        let temp = tempfile::tempdir().unwrap();
        let store = ImpressionLogStore::new(temp.path());
        store.clear().unwrap();
        let mut writer = store.create_day_writer(1).unwrap();
        for i in 0..100 {
            writer
                .write(&ImpressionClickRecord {
                    day: 1,
                    user_id: format!("u{}", i % 5),
                    organic_item_id: "org-1".to_owned(),
                    organic_category_id: "cat-0".to_owned(),
                    campaign_id: format!("c{}", i % 4),
                    advertiser_id: "a1".to_owned(),
                    ad_item_id: "item-1".to_owned(),
                    ad_category_id: format!("cat-{}", i % 2),
                    ad_price_cents: 1_000,
                    cpc_cents: 100,
                    clicked: i % 10 == 0,
                })
                .unwrap();
        }
        writer.finish().unwrap();

        let mut trainer = BalancedLbfgsTrainer::new(7);
        let empty = trainer
            .train_from_log_store(&store, 0, None, TrainingConfig::default())
            .unwrap();
        assert!(!empty.is_trained());

        let m = trainer
            .train_from_log_store(&store, 1, None, TrainingConfig::default())
            .unwrap();
        assert_eq!(m.trainer(), BALANCED_LBFGS_TRAINER_NAME);
        assert_eq!(m.summary().clicks, 10);
        assert_eq!(m.summary().impressions, 20);
        let ctx = RankingContext {
            user_id: "u0",
            organic_category_id: "cat-0",
        };
        let ad_pos = AdCandidate {
            campaign_id: "c0",
            advertiser_id: "a1",
            ad_item_id: "item-1",
            ad_category_id: "cat-0",
            ad_price_cents: 1_000,
        };
        let ad_neg = AdCandidate {
            campaign_id: "c1",
            advertiser_id: "a1",
            ad_item_id: "item-1",
            ad_category_id: "cat-1",
            ad_price_cents: 1_000,
        };
        assert!(m.predict_ctr(&ctx, &ad_pos) > m.predict_ctr(&ctx, &ad_neg));
    }
}
