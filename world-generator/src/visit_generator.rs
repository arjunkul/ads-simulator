//! Visit generator and ad-slot arrival driver inside `world-generator`.
//!
//! Samples visiting users uniformly without depending on preferences (`RNG_STREAM` = 1),
//! unconditionally attaches monotonically non-decreasing PST diurnal visit timestamps
//! (`MonotonicPstTimestampStream` on `TIMESTAMP_RNG_STREAM` = 5) upstream of and independent of
//! any downstream ad-server algorithm, issues user-ID-only ad requests against an
//! [`AdServingTarget`] (such as `ad_server::AdServer`), evaluates visitor click responses through
//! [`UserActivityOracle`], and reports delivered impressions and click billing back to the ad
//! server.

use std::io::{Error, ErrorKind};

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::marketplace::Marketplace;
use crate::thread_pool::{BatchThreadPool, default_thread_count};
use crate::timestamp::{MonotonicPstTimestampStream, PstTimestamp, TIMESTAMP_RNG_STREAM, Weekday};
use crate::user_activity_oracle::{
    CLICK_RNG_STREAM, DEFAULT_WEEKEND_CTR_DROP_RATE, DEFAULT_WORLD_MODEL, INTEREST_COUNT,
    MAX_CLICK_PROBABILITY, PREFERENCE_RNG_STREAM, UserActivityOracle, UserPreferenceProfile,
    WorldModel, WorldModelV1Params,
};

pub const DEFAULT_DAYS: usize = 30;
/// Default number of ad slots produced per visitor arrival.
/// For now each visitor only has 1 ad slot, so the world only accepts a single ad per request.
pub const DEFAULT_SLOTS_PER_VISIT: usize = 1;
/// Default number of visitor requests processed in parallel per batch before updating campaign
/// budgets, pacing ledgers, and impression/click statistics.
pub const DEFAULT_BATCH_SIZE: usize = 1_000;
/// Default number of ad-server requests issued on a weekday when no impression target is specified.
/// Weekends (Saturday/Sunday) scale down by [`DEFAULT_WEEKEND_VISIT_DROP_RATE`] (25% -> 9,000/day),
/// producing 336,000 natural impressions across 30 days (22 weekdays × 12,000 + 8 weekend days × 9,000).
pub const DEFAULT_DAILY_REQUESTS: usize = 12_000;
/// Default fractional reduction in visit arrival rate on weekends (Saturday/Sunday): 25% lower (`0.75x`).
pub const DEFAULT_WEEKEND_VISIT_DROP_RATE: f64 = 0.25;
pub const DEFAULT_SEED: u64 = 42;
/// ChaCha8 RNG stream for preference-independent visit arrivals.
pub const RNG_STREAM: u64 = 1;
/// ChaCha8 32-bit word stride reserved per `request_id` for parallel ad-server RNG seeking.
const SERVE_RNG_WORDS_PER_REQUEST: u128 = 1_024;
/// ChaCha8 32-bit word stride reserved per `request_id` for parallel click-oracle RNG seeking.
const CLICK_RNG_WORDS_PER_REQUEST: u128 = 64;

const fn default_slots_per_visit() -> usize {
    DEFAULT_SLOTS_PER_VISIT
}

const fn default_batch_size() -> usize {
    DEFAULT_BATCH_SIZE
}

const fn default_weekend_visit_drop_rate() -> f64 {
    DEFAULT_WEEKEND_VISIT_DROP_RATE
}

const fn default_weekend_ctr_drop_rate() -> f64 {
    DEFAULT_WEEKEND_CTR_DROP_RATE
}

/// Apportion `target` impressions across `1..=days` proportionally to each day's weekday/weekend
/// visit weight (`1.0` on weekdays, `1.0 - weekend_visit_drop_rate` on weekends) using Hamilton
/// largest-remainder rounding so the sum across all days equals exact `target`.
pub fn compute_daily_quotas(target: u64, days: usize, weekend_visit_drop_rate: f64) -> Vec<u64> {
    if days == 0 {
        return Vec::new();
    }
    if weekend_visit_drop_rate <= 0.0 {
        let days_u64 = days as u64;
        return (1..=days)
            .map(|day| target / days_u64 + u64::from(day as u64 <= target % days_u64))
            .collect();
    }
    let weights: Vec<f64> = (1..=days)
        .map(|day| {
            if Weekday::from_sim_day(day).is_weekend() {
                1.0 - weekend_visit_drop_rate
            } else {
                1.0
            }
        })
        .collect();
    let total_weight: f64 = weights.iter().sum();
    let mut quotas = Vec::with_capacity(days);
    let mut remainders = Vec::with_capacity(days);
    let mut allocated = 0u64;
    for (idx, &w) in weights.iter().enumerate() {
        let exact = (target as f64) * (w / total_weight);
        let floor = (exact.floor() as u64).min(target.saturating_sub(allocated));
        quotas.push(floor);
        remainders.push((idx, exact - floor as f64));
        allocated += floor;
    }
    let leftover = (target - allocated) as usize;
    remainders.sort_by(|&(idx_a, rem_a), &(idx_b, rem_b)| {
        if (rem_a - rem_b).abs() <= 1e-12 {
            idx_a.cmp(&idx_b)
        } else {
            rem_b.total_cmp(&rem_a)
        }
    });
    for &(idx, _) in remainders.iter().take(leftover) {
        quotas[idx] += 1;
    }
    quotas
}

/// Compute natural-mode request count for 1-based `day` given weekday `daily_requests` and
/// `weekend_visit_drop_rate`.
#[inline]
pub fn daily_requests_for_sim_day(
    day: usize,
    daily_requests: usize,
    weekend_visit_drop_rate: f64,
) -> usize {
    if Weekday::from_sim_day(day).is_weekend() {
        ((daily_requests as f64) * (1.0 - weekend_visit_drop_rate)).round() as usize
    } else {
        daily_requests
    }
}

/// Compiled specification of the `visit_generator` module inside `world-generator`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisitGeneratorSpec {
    pub crate_name: String,
    pub module_name: String,
    pub binary_name: String,
    pub version: String,
    pub default_days: usize,
    pub default_slots_per_visit: usize,
    pub default_batch_size: usize,
    pub default_daily_requests: usize,
    pub default_weekend_visit_drop_rate: f64,
    pub default_weekend_ctr_drop_rate: f64,
    pub default_seed: u64,
    pub default_world_model: WorldModel,
    pub interest_count: usize,
    pub rng_stream: u64,
    pub timestamp_rng_stream: u64,
    pub click_rng_stream: u64,
    pub preference_rng_stream: u64,
    pub max_click_probability: f64,
    pub user_independent_arrivals: bool,
}

/// Return the live compiled specification of the `visit_generator` module.
pub fn visit_generator_spec() -> VisitGeneratorSpec {
    VisitGeneratorSpec {
        crate_name: env!("CARGO_PKG_NAME").to_owned(),
        module_name: "visit_generator".to_owned(),
        binary_name: "visit-generator".to_owned(),
        version: env!("CARGO_PKG_VERSION").to_owned(),
        default_days: DEFAULT_DAYS,
        default_slots_per_visit: DEFAULT_SLOTS_PER_VISIT,
        default_batch_size: DEFAULT_BATCH_SIZE,
        default_daily_requests: DEFAULT_DAILY_REQUESTS,
        default_weekend_visit_drop_rate: DEFAULT_WEEKEND_VISIT_DROP_RATE,
        default_weekend_ctr_drop_rate: DEFAULT_WEEKEND_CTR_DROP_RATE,
        default_seed: DEFAULT_SEED,
        default_world_model: DEFAULT_WORLD_MODEL,
        interest_count: INTEREST_COUNT,
        rng_stream: RNG_STREAM,
        timestamp_rng_stream: TIMESTAMP_RNG_STREAM,
        click_rng_stream: CLICK_RNG_STREAM,
        preference_rng_stream: PREFERENCE_RNG_STREAM,
        max_click_probability: MAX_CLICK_PROBABILITY,
        user_independent_arrivals: true,
    }
}

/// Interface implemented by an ad server (such as `ad_server::AdServer`) so [`VisitGenerator`]
/// can drive user-ID-only ad requests, upstream visit clocks, and impression/click billing without
/// creating a cyclic dependency on `ad-server`.
pub trait AdServingTarget {
    type Ad: Clone;
    type Response;

    fn set_day(&mut self, day: usize) -> Result<(), Error>;
    fn set_second_of_day(&mut self, second_of_day: u32) -> Result<(), Error>;
    /// Serve up to `requested_ads` ads for `user_id` as requested by the world model's visit slot count.
    fn serve_ads(&mut self, user_id: &str, requested_ads: usize) -> Self::Response;
    fn into_response_parts(response: Self::Response) -> (String, Vec<Self::Ad>);
    fn ad_slot_position(ad: &Self::Ad) -> usize;
    fn ad_campaign_index(ad: &Self::Ad) -> usize;
    fn ad_category_id(ad: &Self::Ad) -> &str;
    fn ad_advertiser_id(ad: &Self::Ad) -> &str;
    fn record_impression(
        &mut self,
        day: usize,
        campaign_index: usize,
        clicked: bool,
    ) -> Result<Option<u64>, Error>;
}

/// Read-only thread-safe extension of [`AdServingTarget`] enabling parallel batch serving
/// across a [`BatchThreadPool`] with batch-level statistics and budget updates.
pub trait ParallelAdServingTarget: AdServingTarget + Sync {
    /// Per-worker reusable scratch buffers (allocated once per worker per batch).
    type Scratch: Default;

    /// Base seeded ChaCha8 RNG for ad serving (workers seek per-`request_id` word positions).
    fn serving_rng_base(&self) -> ChaCha8Rng;

    /// Serve up to `requested_ads` campaign indices read-only against the current start-of-batch
    /// snapshot for `(user_index, user_id, second_of_day)`, writing selected campaign indices
    /// into `out` (`out.len() <= requested_ads`).
    #[allow(clippy::too_many_arguments)]
    fn serve_batch_item_readonly(
        &self,
        user_index: usize,
        user_id: &str,
        second_of_day: u32,
        requested_ads: usize,
        rng: &mut ChaCha8Rng,
        scratch: &mut Self::Scratch,
        out: &mut Vec<usize>,
    );

    /// True if `campaign_index` currently has remaining budget >= CPC (checked at batch commit
    /// time to guarantee zero overspend when multiple clicks hit the same campaign within a batch).
    fn campaign_has_budget(&self, campaign_index: usize) -> bool;

    /// Borrow the category ID of `campaign_index` without allocation.
    fn campaign_category_id(&self, campaign_index: usize) -> &str;

    /// Borrow the advertiser ID of `campaign_index` without allocation.
    fn campaign_advertiser_id(&self, campaign_index: usize) -> &str;
}

/// Configuration for [`VisitGenerator`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisitGeneratorConfig {
    pub seed: u64,
    /// Optional seed used to generate visitor preferred categories and `world-model-v1` noise
    /// parameters (defaults to `seed`).
    pub preference_seed: Option<u64>,
    pub days: usize,
    /// Number of ad slots produced per visitor arrival (defaults to `1`, so the world accepts
    /// at most a single ad per visit even if an ad server returns a larger slate).
    #[serde(default = "default_slots_per_visit")]
    pub slots_per_visit: usize,
    /// Number of visitor requests executed in parallel per batch before updating statistics
    /// (defaults to `1_000`; set to `1` for strictly sequential 1-by-1 execution).
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,
    /// Optional worker thread pool size (`None` uses the host's maximum useful parallelism via
    /// `std::thread::available_parallelism()`).
    #[serde(default)]
    pub threads: Option<usize>,
    pub daily_requests: usize,
    /// Fractional reduction in visit arrival rate on weekends (Saturday/Sunday), in `[0.0, 1.0)`.
    /// Defaults to `0.25` (25% lower visit rate on weekends).
    #[serde(default = "default_weekend_visit_drop_rate")]
    pub weekend_visit_drop_rate: f64,
    /// Fractional reduction in visitor CTR means on weekends (Saturday/Sunday), in `[0.0, 1.0]`.
    /// Defaults to `0.20` (20% lower CTR means on weekends).
    #[serde(default = "default_weekend_ctr_drop_rate")]
    pub weekend_ctr_drop_rate: f64,
    pub target_impressions: Option<u64>,
    pub max_click_probability: f64,
    #[serde(default)]
    pub world_model: WorldModel,
}

impl Default for VisitGeneratorConfig {
    fn default() -> Self {
        Self {
            seed: DEFAULT_SEED,
            preference_seed: None,
            days: DEFAULT_DAYS,
            slots_per_visit: DEFAULT_SLOTS_PER_VISIT,
            batch_size: DEFAULT_BATCH_SIZE,
            threads: None,
            daily_requests: DEFAULT_DAILY_REQUESTS,
            weekend_visit_drop_rate: DEFAULT_WEEKEND_VISIT_DROP_RATE,
            weekend_ctr_drop_rate: DEFAULT_WEEKEND_CTR_DROP_RATE,
            target_impressions: None,
            max_click_probability: MAX_CLICK_PROBABILITY,
            world_model: DEFAULT_WORLD_MODEL,
        }
    }
}

/// A single ad impression delivered from an ad-server response slate along with the visitor's
/// upstream monotonic visit timestamp and click outcome from [`UserActivityOracle`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeneratedImpression<A> {
    pub day: usize,
    /// Upstream monotonically non-decreasing PST visit second of day in `[0, 86_400)`.
    pub second_of_day: u32,
    pub request_id: u64,
    pub slot_position: usize,
    pub user_id: String,
    pub ad: A,
    pub clicked: bool,
}

impl<A> GeneratedImpression<A> {
    /// Return the visit's [`PstTimestamp`].
    #[inline]
    pub fn timestamp(&self) -> PstTimestamp {
        PstTimestamp::new(self.day, self.second_of_day)
    }

    /// Return the visit's calendar [`Weekday`].
    #[inline]
    pub const fn weekday(&self) -> Weekday {
        Weekday::from_sim_day(self.day)
    }

    /// True if this visit occurred on a weekend (Saturday or Sunday).
    #[inline]
    pub const fn is_weekend(&self) -> bool {
        self.weekday().is_weekend()
    }
}

/// Compact zero-allocation impression record emitted during batch commits in
/// [`VisitGenerator::run_day_parallel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchImpressionEvent {
    pub day: usize,
    /// Upstream monotonically non-decreasing PST visit second of day in `[0, 86_400)`.
    pub second_of_day: u32,
    pub request_id: u64,
    pub slot_position: usize,
    pub user_index: usize,
    pub campaign_index: usize,
    pub clicked: bool,
}

impl BatchImpressionEvent {
    /// Return the visit's [`PstTimestamp`].
    #[inline]
    pub fn timestamp(&self) -> PstTimestamp {
        PstTimestamp::new(self.day, self.second_of_day)
    }

    /// Return the visit's calendar [`Weekday`].
    #[inline]
    pub const fn weekday(&self) -> Weekday {
        Weekday::from_sim_day(self.day)
    }

    /// True if this visit occurred on a weekend (Saturday or Sunday).
    #[inline]
    pub const fn is_weekend(&self) -> bool {
        self.weekday().is_weekend()
    }
}

/// Aggregate counters produced by running one day of visit generation, slot serving, and
/// user activity click evaluation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DayGenerationStats {
    pub day: usize,
    #[serde(default)]
    pub weekday: Weekday,
    #[serde(default)]
    pub is_weekend: bool,
    pub ad_requests: u64,
    pub opportunities: u64,
    pub insufficient_budget: u64,
    pub impressions: u64,
    pub clicks: u64,
    pub spend_cents: u64,
}

#[derive(Clone, Copy, Default)]
struct BatchSingleSlot {
    request_id: u64,
    user_index: usize,
    second_of_day: u32,
    /// `Some((campaign_index, clicked))` when a single ad was served, `None` if unserved.
    served: Option<(usize, bool)>,
}

#[derive(Clone, Default)]
struct BatchMultiSlot {
    request_id: u64,
    user_index: usize,
    second_of_day: u32,
    /// `(slot_position, campaign_index, clicked)` entries for `slots_per_visit > 1`.
    served: Vec<(usize, usize, bool)>,
}

fn invalid(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidInput, message.into())
}

fn validate_visit_config(config: &VisitGeneratorConfig) -> Result<(), Error> {
    if config.days == 0 {
        return Err(invalid("days must be positive"));
    }
    if config.slots_per_visit == 0 {
        return Err(invalid("slots_per_visit must be positive"));
    }
    if config.batch_size == 0 {
        return Err(invalid("batch_size must be positive"));
    }
    if let Some(0) = config.threads {
        return Err(invalid("threads must be positive"));
    }
    if !config.weekend_visit_drop_rate.is_finite()
        || !(0.0..1.0).contains(&config.weekend_visit_drop_rate)
    {
        return Err(invalid(
            "weekend_visit_drop_rate must be finite and within [0.0, 1.0)",
        ));
    }
    if !config.weekend_ctr_drop_rate.is_finite()
        || !(0.0..=1.0).contains(&config.weekend_ctr_drop_rate)
    {
        return Err(invalid(
            "weekend_ctr_drop_rate must be finite and within [0.0, 1.0]",
        ));
    }
    Ok(())
}

/// Visit generator driving preference-independent shopper arrivals, ad-slot requests against an
/// [`AdServingTarget`], and click evaluation via [`UserActivityOracle`].
pub struct VisitGenerator {
    user_activity_oracle: UserActivityOracle,
    config: VisitGeneratorConfig,
    daily_quotas: Option<Vec<u64>>,
    rng: ChaCha8Rng,
    thread_pool: BatchThreadPool,
    batch_single_buf: Vec<BatchSingleSlot>,
    next_request_id: u64,
    total_impressions_delivered: u64,
}

impl VisitGenerator {
    /// Construct a new [`VisitGenerator`] directly from a [`Marketplace`], preserving full retail
    /// group, category, and advertiser metadata for [`WorldModel::V1`].
    pub fn from_marketplace(
        marketplace: &Marketplace,
        config: VisitGeneratorConfig,
    ) -> Result<Self, Error> {
        validate_visit_config(&config)?;
        let pref_seed = config.preference_seed.unwrap_or(config.seed);
        let user_activity_oracle = UserActivityOracle::from_marketplace(
            marketplace,
            pref_seed,
            config.seed,
            config.max_click_probability,
            config.world_model,
        )?
        .with_weekend_ctr_drop_rate(config.weekend_ctr_drop_rate)?;
        let daily_quotas = config
            .target_impressions
            .map(|target| compute_daily_quotas(target, config.days, config.weekend_visit_drop_rate));
        let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
        rng.set_stream(RNG_STREAM);
        let num_threads = config.threads.unwrap_or_else(default_thread_count);

        Ok(Self {
            user_activity_oracle,
            config,
            daily_quotas,
            rng,
            thread_pool: BatchThreadPool::new(num_threads),
            batch_single_buf: Vec::new(),
            next_request_id: 1,
            total_impressions_delivered: 0,
        })
    }

    /// Construct a new [`VisitGenerator`] from `user_ids` and marketplace `category_ids`,
    /// generating each visitor's preferred categories internally on `PREFERENCE_RNG_STREAM`.
    ///
    /// Visit arrivals remain preference-independent on `RNG_STREAM` and send only `user_id` to
    /// [`AdServingTarget::serve_ads`]. Visitor click decisions use the internal
    /// [`UserActivityOracle`] on `CLICK_RNG_STREAM`.
    pub fn new(
        user_ids: Vec<String>,
        category_ids: Vec<String>,
        config: VisitGeneratorConfig,
    ) -> Result<Self, Error> {
        let pref_seed = config.preference_seed.unwrap_or(config.seed);
        let preference_model = crate::user_preferences::UserPreferenceModel::from_ids(
            &user_ids,
            &category_ids,
            pref_seed,
            config.world_model.default_preference_drift(),
        )?;
        let v1_params = match config.world_model {
            WorldModel::V0 => None,
            WorldModel::V1 | WorldModel::V2 => {
                Some(WorldModelV1Params::from_category_ids(&category_ids, pref_seed))
            }
        };
        Self::with_preference_model_and_v1_params(preference_model, config, v1_params)
    }

    /// Construct a new [`VisitGenerator`] with caller-supplied [`UserPreferenceProfile`]s.
    pub fn with_preferences(
        profiles: Vec<UserPreferenceProfile>,
        config: VisitGeneratorConfig,
    ) -> Result<Self, Error> {
        let pref_seed = config.preference_seed.unwrap_or(config.seed);
        let preference_model = crate::user_preferences::UserPreferenceModel::new(
            profiles,
            Vec::new(),
            pref_seed,
            config.world_model.default_preference_drift(),
        )?;
        Self::with_preference_model_and_v1_params(preference_model, config, None)
    }

    fn with_preference_model_and_v1_params(
        preference_model: crate::user_preferences::UserPreferenceModel,
        config: VisitGeneratorConfig,
        v1_params: Option<WorldModelV1Params>,
    ) -> Result<Self, Error> {
        validate_visit_config(&config)?;
        let user_activity_oracle = UserActivityOracle::with_preference_model(
            preference_model,
            config.seed,
            config.max_click_probability,
            config.world_model,
            v1_params,
        )?
        .with_weekend_ctr_drop_rate(config.weekend_ctr_drop_rate)?;
        let daily_quotas = config
            .target_impressions
            .map(|target| compute_daily_quotas(target, config.days, config.weekend_visit_drop_rate));

        let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
        rng.set_stream(RNG_STREAM);
        let num_threads = config.threads.unwrap_or_else(default_thread_count);

        Ok(Self {
            user_activity_oracle,
            config,
            daily_quotas,
            rng,
            thread_pool: BatchThreadPool::new(num_threads),
            batch_single_buf: Vec::new(),
            next_request_id: 1,
            total_impressions_delivered: 0,
        })
    }

    /// Number of ad slots produced per visitor arrival (and maximum ads accepted per request).
    pub fn slots_per_visit(&self) -> usize {
        self.config.slots_per_visit
    }

    /// Configured batch size used for parallel batch execution and statistics updates.
    pub fn batch_size(&self) -> usize {
        self.config.batch_size
    }

    /// Active worker thread pool size (including the calling thread).
    pub fn thread_count(&self) -> usize {
        self.thread_pool.num_threads()
    }

    /// Active [`WorldModel`] used by the internal [`UserActivityOracle`].
    pub fn world_model(&self) -> WorldModel {
        self.user_activity_oracle.world_model()
    }

    /// Configured fractional weekend visit-rate drop (`[0.0, 1.0)`).
    pub fn weekend_visit_drop_rate(&self) -> f64 {
        self.config.weekend_visit_drop_rate
    }

    /// Configured fractional weekend CTR mean drop (`[0.0, 1.0]`).
    pub fn weekend_ctr_drop_rate(&self) -> f64 {
        self.config.weekend_ctr_drop_rate
    }

    /// Multiplicative visit-rate factor for 1-based `day` (`1.0 - weekend_visit_drop_rate` on
    /// Saturday/Sunday, `1.0` on weekdays).
    #[inline]
    pub fn visit_rate_multiplier(&self, day: usize) -> f64 {
        if Weekday::from_sim_day(day).is_weekend() {
            1.0 - self.config.weekend_visit_drop_rate
        } else {
            1.0
        }
    }

    /// Natural-mode request count for 1-based `day` (scaled down on weekends).
    #[inline]
    pub fn daily_requests_for_day(&self, day: usize) -> usize {
        daily_requests_for_sim_day(
            day,
            self.config.daily_requests,
            self.config.weekend_visit_drop_rate,
        )
    }

    /// All visitor preference profiles owned by this generator's oracle.
    pub fn user_preferences(&self) -> &[UserPreferenceProfile] {
        self.user_activity_oracle.preferences()
    }

    /// Borrow the underlying [`UserActivityOracle`].
    pub fn user_activity_oracle(&self) -> &UserActivityOracle {
        &self.user_activity_oracle
    }

    /// Mutably borrow the underlying [`UserActivityOracle`].
    pub fn user_activity_oracle_mut(&mut self) -> &mut UserActivityOracle {
        &mut self.user_activity_oracle
    }

    /// Return the daily impression quota for 1-based `day` when `target_impressions` is set
    /// (proportionally scaled down on weekends so total across all days hits exact target).
    pub fn daily_quota(&self, day: usize) -> Option<u64> {
        self.daily_quotas
            .as_ref()
            .and_then(|quotas| day.checked_sub(1).and_then(|idx| quotas.get(idx).copied()))
    }

    fn generate_request_indexed<T: AdServingTarget>(
        &mut self,
        ad_server: &mut T,
    ) -> Result<(u64, usize, T::Response), Error> {
        let user_count = self.user_activity_oracle.user_count();
        if user_count == 0 {
            return Err(invalid("cannot generate ad request with zero users"));
        }
        let user_index = self.rng.random_range(0..user_count);
        let user_id = self.user_activity_oracle.user_id(user_index).to_owned();
        let request_id = self.next_request_id;
        self.next_request_id += 1;
        let response = ad_server.serve_ads(&user_id, self.config.slots_per_visit);
        Ok((request_id, user_index, response))
    }

    /// Issue a single preference-independent ad request to `ad_server` requesting `slots_per_visit`
    /// ads and return `(request_id, response)`.
    pub fn generate_request<T: AdServingTarget>(
        &mut self,
        ad_server: &mut T,
    ) -> Result<(u64, T::Response), Error> {
        let (request_id, _, response) = self.generate_request_indexed(ad_server)?;
        Ok((request_id, response))
    }

    /// Execute one simulated day (1-based `day`), generating user visits with upstream monotonic
    /// PST diurnal timestamps, querying `ad_server.serve_ads(user_id, slots_per_visit)`, accepting
    /// at most `slots_per_visit` ads per visitor, evaluating visitor clicks via
    /// [`UserActivityOracle`], recording outcomes back to `ad_server.record_impression`, and
    /// notifying `on_impression` for each delivered impression.
    pub fn run_day<T, F>(
        &mut self,
        day: usize,
        ad_server: &mut T,
        mut on_impression: F,
    ) -> Result<DayGenerationStats, Error>
    where
        T: AdServingTarget,
        F: FnMut(&GeneratedImpression<T::Ad>),
    {
        if day == 0 || day > self.config.days {
            return Err(invalid(format!(
                "day {day} out of range 1..={}",
                self.config.days
            )));
        }
        ad_server.set_day(day)?;
        self.user_activity_oracle.set_day(day);

        let weekday = Weekday::from_sim_day(day);
        let quota = self.daily_quota(day);
        let daily_requests = self.daily_requests_for_day(day);
        let slots_per_visit = self.config.slots_per_visit;
        let expected_visits = match quota {
            None => daily_requests as u64,
            Some(target_for_day) => target_for_day.div_ceil(slots_per_visit as u64),
        };
        let mut ts_stream = MonotonicPstTimestampStream::new(day, expected_visits, self.config.seed);
        let mut stats = DayGenerationStats {
            day,
            weekday,
            is_weekend: weekday.is_weekend(),
            ..DayGenerationStats::default()
        };

        match quota {
            None => {
                if self.user_activity_oracle.user_count() == 0 {
                    return Ok(stats);
                }
                for _ in 0..daily_requests {
                    let second_of_day = ts_stream.next_second_of_day();
                    ad_server.set_second_of_day(second_of_day)?;
                    let (request_id, user_index, response) =
                        self.generate_request_indexed(ad_server)?;
                    stats.ad_requests += 1;
                    let (resp_user_id, ads) = T::into_response_parts(response);
                    if ads.is_empty() {
                        stats.opportunities += 1;
                        stats.insufficient_budget += 1;
                        continue;
                    }
                    for ad in ads.into_iter().take(slots_per_visit) {
                        stats.opportunities += 1;
                        let clicked = self.user_activity_oracle.evaluate_click_for_index(
                            user_index,
                            T::ad_category_id(&ad),
                            T::ad_advertiser_id(&ad),
                        );
                        let cost =
                            ad_server.record_impression(day, T::ad_campaign_index(&ad), clicked)?;
                        let impression = GeneratedImpression {
                            day,
                            second_of_day,
                            request_id,
                            slot_position: T::ad_slot_position(&ad),
                            user_id: resp_user_id.clone(),
                            ad,
                            clicked,
                        };
                        on_impression(&impression);
                        stats.impressions += 1;
                        self.total_impressions_delivered += 1;
                        if let Some(cost) = cost {
                            stats.clicks += 1;
                            stats.spend_cents += cost;
                        }
                    }
                }
            }
            Some(target_for_day) => {
                while stats.impressions < target_for_day {
                    if self.user_activity_oracle.user_count() == 0 {
                        return Err(invalid(format!(
                            "impression target cannot be reached on day {day}: no users available ({} impressions delivered)",
                            self.total_impressions_delivered
                        )));
                    }
                    let second_of_day = ts_stream.next_second_of_day();
                    ad_server.set_second_of_day(second_of_day)?;
                    let (request_id, user_index, response) =
                        self.generate_request_indexed(ad_server)?;
                    stats.ad_requests += 1;
                    let (resp_user_id, ads) = T::into_response_parts(response);
                    if ads.is_empty() {
                        return Err(invalid(format!(
                            "impression target cannot be reached on day {day}: no campaigns that can afford the CPC ({} impressions delivered)",
                            self.total_impressions_delivered
                        )));
                    }
                    for ad in ads.into_iter().take(slots_per_visit) {
                        if stats.impressions >= target_for_day {
                            break;
                        }
                        stats.opportunities += 1;
                        let clicked = self.user_activity_oracle.evaluate_click_for_index(
                            user_index,
                            T::ad_category_id(&ad),
                            T::ad_advertiser_id(&ad),
                        );
                        let cost =
                            ad_server.record_impression(day, T::ad_campaign_index(&ad), clicked)?;
                        let impression = GeneratedImpression {
                            day,
                            second_of_day,
                            request_id,
                            slot_position: T::ad_slot_position(&ad),
                            user_id: resp_user_id.clone(),
                            ad,
                            clicked,
                        };
                        on_impression(&impression);
                        stats.impressions += 1;
                        self.total_impressions_delivered += 1;
                        if let Some(cost) = cost {
                            stats.clicks += 1;
                            stats.spend_cents += cost;
                        }
                    }
                }
            }
        }

        Ok(stats)
    }

    /// Execute one simulated day (1-based `day`) using batched parallel execution across the
    /// internal [`BatchThreadPool`] (default batch size `1_000`, thread pool sized to host
    /// `available_parallelism()`).
    ///
    /// Upstream monotonic PST diurnal visit timestamps are always generated for every visit on
    /// `TIMESTAMP_RNG_STREAM` (Stream 5), independent of any downstream ad-server algorithm.
    ///
    /// Within each batch of up to `batch_size` visitor requests:
    /// 1. Visits `(request_id, user_index, second_of_day)` are generated sequentially in monotonic
    ///    timestamp order.
    /// 2. All requests in the batch are served (read-only against the start-of-batch snapshot) and
    ///    click-evaluated in parallel across the worker thread pool using deterministic
    ///    `request_id`-indexed ChaCha8 RNG positions (thread-count-independent determinism).
    /// 3. Delivered impressions, clicks, spend, and budget retirements are committed sequentially
    ///    at the end of the batch in exact `request_id` order, guarding against mid-batch budget
    ///    depletion so ledgers stay strictly balanced.
    ///
    /// When `batch_size <= 1`, executes strictly 1-by-1 sequentially.
    pub fn run_day_parallel<T, F>(
        &mut self,
        day: usize,
        ad_server: &mut T,
        mut on_impression: F,
    ) -> Result<DayGenerationStats, Error>
    where
        T: ParallelAdServingTarget,
        F: FnMut(&BatchImpressionEvent),
    {
        if day == 0 || day > self.config.days {
            return Err(invalid(format!(
                "day {day} out of range 1..={}",
                self.config.days
            )));
        }
        ad_server.set_day(day)?;
        self.user_activity_oracle.set_day(day);

        if self.config.batch_size <= 1 {
            return self.run_day_sequential_indexed(day, ad_server, on_impression);
        }

        let weekday = Weekday::from_sim_day(day);
        let quota = self.daily_quota(day);
        let slots_per_visit = self.config.slots_per_visit;
        let batch_size = self.config.batch_size;
        let user_count = self.user_activity_oracle.user_count();
        let mut stats = DayGenerationStats {
            day,
            weekday,
            is_weekend: weekday.is_weekend(),
            ..DayGenerationStats::default()
        };

        if slots_per_visit == 1 {
            self.run_day_parallel_single_slot(
                day,
                quota,
                batch_size,
                user_count,
                ad_server,
                &mut stats,
                &mut on_impression,
            )?;
        } else {
            self.run_day_parallel_multi_slot(
                day,
                quota,
                slots_per_visit,
                batch_size,
                user_count,
                ad_server,
                &mut stats,
                &mut on_impression,
            )?;
        }

        Ok(stats)
    }

    fn run_day_sequential_indexed<T, F>(
        &mut self,
        day: usize,
        ad_server: &mut T,
        mut on_impression: F,
    ) -> Result<DayGenerationStats, Error>
    where
        T: ParallelAdServingTarget,
        F: FnMut(&BatchImpressionEvent),
    {
        let weekday = Weekday::from_sim_day(day);
        let quota = self.daily_quota(day);
        let daily_requests = self.daily_requests_for_day(day);
        let slots_per_visit = self.config.slots_per_visit;
        let expected_visits = match quota {
            None => daily_requests as u64,
            Some(target_for_day) => target_for_day.div_ceil(slots_per_visit as u64),
        };
        let mut ts_stream = MonotonicPstTimestampStream::new(day, expected_visits, self.config.seed);
        let mut stats = DayGenerationStats {
            day,
            weekday,
            is_weekend: weekday.is_weekend(),
            ..DayGenerationStats::default()
        };

        match quota {
            None => {
                if self.user_activity_oracle.user_count() == 0 {
                    return Ok(stats);
                }
                for _ in 0..daily_requests {
                    let second_of_day = ts_stream.next_second_of_day();
                    ad_server.set_second_of_day(second_of_day)?;
                    let (request_id, user_index, response) =
                        self.generate_request_indexed(ad_server)?;
                    stats.ad_requests += 1;
                    let (_resp_user_id, ads) = T::into_response_parts(response);
                    if ads.is_empty() {
                        stats.opportunities += 1;
                        stats.insufficient_budget += 1;
                        continue;
                    }
                    for ad in ads.into_iter().take(slots_per_visit) {
                        stats.opportunities += 1;
                        let campaign_index = T::ad_campaign_index(&ad);
                        let slot_position = T::ad_slot_position(&ad);
                        let clicked = self.user_activity_oracle.evaluate_click_for_index(
                            user_index,
                            T::ad_category_id(&ad),
                            T::ad_advertiser_id(&ad),
                        );
                        let cost = ad_server.record_impression(day, campaign_index, clicked)?;
                        on_impression(&BatchImpressionEvent {
                            day,
                            second_of_day,
                            request_id,
                            slot_position,
                            user_index,
                            campaign_index,
                            clicked,
                        });
                        stats.impressions += 1;
                        self.total_impressions_delivered += 1;
                        if let Some(cost) = cost {
                            stats.clicks += 1;
                            stats.spend_cents += cost;
                        }
                    }
                }
            }
            Some(target_for_day) => {
                while stats.impressions < target_for_day {
                    if self.user_activity_oracle.user_count() == 0 {
                        return Err(invalid(format!(
                            "impression target cannot be reached on day {day}: no users available ({} impressions delivered)",
                            self.total_impressions_delivered
                        )));
                    }
                    let second_of_day = ts_stream.next_second_of_day();
                    ad_server.set_second_of_day(second_of_day)?;
                    let (request_id, user_index, response) =
                        self.generate_request_indexed(ad_server)?;
                    stats.ad_requests += 1;
                    let (_resp_user_id, ads) = T::into_response_parts(response);
                    if ads.is_empty() {
                        return Err(invalid(format!(
                            "impression target cannot be reached on day {day}: no campaigns that can afford the CPC ({} impressions delivered)",
                            self.total_impressions_delivered
                        )));
                    }
                    for ad in ads.into_iter().take(slots_per_visit) {
                        if stats.impressions >= target_for_day {
                            break;
                        }
                        stats.opportunities += 1;
                        let campaign_index = T::ad_campaign_index(&ad);
                        let slot_position = T::ad_slot_position(&ad);
                        let clicked = self.user_activity_oracle.evaluate_click_for_index(
                            user_index,
                            T::ad_category_id(&ad),
                            T::ad_advertiser_id(&ad),
                        );
                        let cost = ad_server.record_impression(day, campaign_index, clicked)?;
                        on_impression(&BatchImpressionEvent {
                            day,
                            second_of_day,
                            request_id,
                            slot_position,
                            user_index,
                            campaign_index,
                            clicked,
                        });
                        stats.impressions += 1;
                        self.total_impressions_delivered += 1;
                        if let Some(cost) = cost {
                            stats.clicks += 1;
                            stats.spend_cents += cost;
                        }
                    }
                }
            }
        }

        Ok(stats)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_day_parallel_single_slot<T, F>(
        &mut self,
        day: usize,
        quota: Option<u64>,
        batch_size: usize,
        user_count: usize,
        ad_server: &mut T,
        stats: &mut DayGenerationStats,
        on_impression: &mut F,
    ) -> Result<(), Error>
    where
        T: ParallelAdServingTarget,
        F: FnMut(&BatchImpressionEvent),
    {
        let serve_rng_base = ad_server.serving_rng_base();
        let click_rng_base = self.user_activity_oracle.click_rng_base();
        let daily_requests = self.daily_requests_for_day(day);
        let expected_visits = match quota {
            None => daily_requests as u64,
            Some(target_for_day) => target_for_day,
        };
        let mut ts_stream = MonotonicPstTimestampStream::new(day, expected_visits, self.config.seed);

        match quota {
            None => {
                if user_count == 0 {
                    return Ok(());
                }
                let total_requests = daily_requests;
                let mut req_offset = 0usize;
                while req_offset < total_requests {
                    let batch_len = (total_requests - req_offset).min(batch_size);
                    self.batch_single_buf.clear();
                    self.batch_single_buf.reserve(batch_len);
                    for _ in 0..batch_len {
                        let user_index = self.rng.random_range(0..user_count);
                        let request_id = self.next_request_id;
                        self.next_request_id += 1;
                        let second_of_day = ts_stream.next_second_of_day();
                        self.batch_single_buf.push(BatchSingleSlot {
                            request_id,
                            user_index,
                            second_of_day,
                            served: None,
                        });
                    }

                    // Parallel serving & click evaluation over the batch of up to 1,000 visits.
                    {
                        let oracle = &self.user_activity_oracle;
                        let server_ref: &T = ad_server;
                        self.thread_pool
                            .execute_chunks(&mut self.batch_single_buf, |_offset, chunk| {
                                let mut scratch = T::Scratch::default();
                                let mut selected = Vec::with_capacity(1);
                                let mut serve_rng = serve_rng_base.clone();
                                let mut click_rng = click_rng_base.clone();

                                for item in chunk.iter_mut() {
                                    serve_rng.set_word_pos(
                                        u128::from(item.request_id) * SERVE_RNG_WORDS_PER_REQUEST,
                                    );
                                    selected.clear();
                                    let user_id = oracle.user_id(item.user_index);
                                    server_ref.serve_batch_item_readonly(
                                        item.user_index,
                                        user_id,
                                        item.second_of_day,
                                        1,
                                        &mut serve_rng,
                                        &mut scratch,
                                        &mut selected,
                                    );
                                    if let Some(&campaign_index) = selected.first() {
                                        let clicked = oracle.evaluate_click_at_word_pos(
                                            item.user_index,
                                            server_ref.campaign_category_id(campaign_index),
                                            server_ref.campaign_advertiser_id(campaign_index),
                                            u128::from(item.request_id)
                                                * CLICK_RNG_WORDS_PER_REQUEST,
                                            &mut click_rng,
                                        );
                                        item.served = Some((campaign_index, clicked));
                                    } else {
                                        item.served = None;
                                    }
                                }
                            });
                    }

                    // Sequential batch statistics & budget commit in deterministic request order.
                    for item in &self.batch_single_buf {
                        stats.ad_requests += 1;
                        stats.opportunities += 1;
                        match item.served {
                            None => {
                                stats.insufficient_budget += 1;
                            }
                            Some((campaign_index, clicked)) => {
                                if !ad_server.campaign_has_budget(campaign_index) {
                                    stats.insufficient_budget += 1;
                                    continue;
                                }
                                let cost =
                                    ad_server.record_impression(day, campaign_index, clicked)?;
                                on_impression(&BatchImpressionEvent {
                                    day,
                                    second_of_day: item.second_of_day,
                                    request_id: item.request_id,
                                    slot_position: 1,
                                    user_index: item.user_index,
                                    campaign_index,
                                    clicked,
                                });
                                stats.impressions += 1;
                                self.total_impressions_delivered += 1;
                                if let Some(cost) = cost {
                                    stats.clicks += 1;
                                    stats.spend_cents += cost;
                                }
                            }
                        }
                    }

                    req_offset += batch_len;
                }
            }
            Some(target_for_day) => {
                while stats.impressions < target_for_day {
                    if user_count == 0 {
                        return Err(invalid(format!(
                            "impression target cannot be reached on day {day}: no users available ({} impressions delivered)",
                            self.total_impressions_delivered
                        )));
                    }
                    let remaining = (target_for_day - stats.impressions) as usize;
                    let batch_len = remaining.min(batch_size);

                    self.batch_single_buf.clear();
                    self.batch_single_buf.reserve(batch_len);
                    for _ in 0..batch_len {
                        let user_index = self.rng.random_range(0..user_count);
                        let request_id = self.next_request_id;
                        self.next_request_id += 1;
                        let second_of_day = ts_stream.next_second_of_day();
                        self.batch_single_buf.push(BatchSingleSlot {
                            request_id,
                            user_index,
                            second_of_day,
                            served: None,
                        });
                    }

                    {
                        let oracle = &self.user_activity_oracle;
                        let server_ref: &T = ad_server;
                        self.thread_pool
                            .execute_chunks(&mut self.batch_single_buf, |_offset, chunk| {
                                let mut scratch = T::Scratch::default();
                                let mut selected = Vec::with_capacity(1);
                                let mut serve_rng = serve_rng_base.clone();
                                let mut click_rng = click_rng_base.clone();

                                for item in chunk.iter_mut() {
                                    serve_rng.set_word_pos(
                                        u128::from(item.request_id) * SERVE_RNG_WORDS_PER_REQUEST,
                                    );
                                    selected.clear();
                                    let user_id = oracle.user_id(item.user_index);
                                    server_ref.serve_batch_item_readonly(
                                        item.user_index,
                                        user_id,
                                        item.second_of_day,
                                        1,
                                        &mut serve_rng,
                                        &mut scratch,
                                        &mut selected,
                                    );
                                    if let Some(&campaign_index) = selected.first() {
                                        let clicked = oracle.evaluate_click_at_word_pos(
                                            item.user_index,
                                            server_ref.campaign_category_id(campaign_index),
                                            server_ref.campaign_advertiser_id(campaign_index),
                                            u128::from(item.request_id)
                                                * CLICK_RNG_WORDS_PER_REQUEST,
                                            &mut click_rng,
                                        );
                                        item.served = Some((campaign_index, clicked));
                                    } else {
                                        item.served = None;
                                    }
                                }
                            });
                    }

                    let mut batch_delivered = 0u64;
                    for item in &self.batch_single_buf {
                        if stats.impressions >= target_for_day {
                            break;
                        }
                        stats.ad_requests += 1;
                        if let Some((campaign_index, clicked)) = item.served {
                            if !ad_server.campaign_has_budget(campaign_index) {
                                continue;
                            }
                            stats.opportunities += 1;
                            let cost =
                                ad_server.record_impression(day, campaign_index, clicked)?;
                            on_impression(&BatchImpressionEvent {
                                day,
                                second_of_day: item.second_of_day,
                                request_id: item.request_id,
                                slot_position: 1,
                                user_index: item.user_index,
                                campaign_index,
                                clicked,
                            });
                            stats.impressions += 1;
                            self.total_impressions_delivered += 1;
                            batch_delivered += 1;
                            if let Some(cost) = cost {
                                stats.clicks += 1;
                                stats.spend_cents += cost;
                            }
                        }
                    }

                    if batch_delivered == 0 {
                        return Err(invalid(format!(
                            "impression target cannot be reached on day {day}: no campaigns that can afford the CPC ({} impressions delivered)",
                            self.total_impressions_delivered
                        )));
                    }
                }
            }
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_day_parallel_multi_slot<T, F>(
        &mut self,
        day: usize,
        quota: Option<u64>,
        slots_per_visit: usize,
        batch_size: usize,
        user_count: usize,
        ad_server: &mut T,
        stats: &mut DayGenerationStats,
        on_impression: &mut F,
    ) -> Result<(), Error>
    where
        T: ParallelAdServingTarget,
        F: FnMut(&BatchImpressionEvent),
    {
        let serve_rng_base = ad_server.serving_rng_base();
        let click_rng_base = self.user_activity_oracle.click_rng_base();
        let daily_requests = self.daily_requests_for_day(day);
        let expected_visits = match quota {
            None => daily_requests as u64,
            Some(target_for_day) => target_for_day.div_ceil(slots_per_visit as u64),
        };
        let mut ts_stream = MonotonicPstTimestampStream::new(day, expected_visits, self.config.seed);
        let mut batch_buf: Vec<BatchMultiSlot> = Vec::with_capacity(batch_size);

        match quota {
            None => {
                if user_count == 0 {
                    return Ok(());
                }
                let total_requests = daily_requests;
                let mut req_offset = 0usize;
                while req_offset < total_requests {
                    let batch_len = (total_requests - req_offset).min(batch_size);
                    batch_buf.clear();
                    for _ in 0..batch_len {
                        let user_index = self.rng.random_range(0..user_count);
                        let request_id = self.next_request_id;
                        self.next_request_id += 1;
                        let second_of_day = ts_stream.next_second_of_day();
                        batch_buf.push(BatchMultiSlot {
                            request_id,
                            user_index,
                            second_of_day,
                            served: Vec::new(),
                        });
                    }

                    {
                        let oracle = &self.user_activity_oracle;
                        let server_ref: &T = ad_server;
                        self.thread_pool
                            .execute_chunks(&mut batch_buf, |_offset, chunk| {
                                let mut scratch = T::Scratch::default();
                                let mut selected = Vec::with_capacity(slots_per_visit);
                                let mut serve_rng = serve_rng_base.clone();
                                let mut click_rng = click_rng_base.clone();

                                for item in chunk.iter_mut() {
                                    serve_rng.set_word_pos(
                                        u128::from(item.request_id) * SERVE_RNG_WORDS_PER_REQUEST,
                                    );
                                    selected.clear();
                                    let user_id = oracle.user_id(item.user_index);
                                    server_ref.serve_batch_item_readonly(
                                        item.user_index,
                                        user_id,
                                        item.second_of_day,
                                        slots_per_visit,
                                        &mut serve_rng,
                                        &mut scratch,
                                        &mut selected,
                                    );
                                    if !selected.is_empty() {
                                        click_rng.set_word_pos(
                                            u128::from(item.request_id)
                                                * CLICK_RNG_WORDS_PER_REQUEST,
                                        );
                                        item.served.reserve(selected.len());
                                        for (pos, &campaign_index) in selected.iter().enumerate() {
                                            let clicked = oracle.evaluate_click_with_rng(
                                                item.user_index,
                                                server_ref.campaign_category_id(campaign_index),
                                                server_ref.campaign_advertiser_id(campaign_index),
                                                &mut click_rng,
                                            );
                                            item.served.push((pos + 1, campaign_index, clicked));
                                        }
                                    }
                                }
                            });
                    }

                    for item in &batch_buf {
                        stats.ad_requests += 1;
                        if item.served.is_empty() {
                            stats.opportunities += 1;
                            stats.insufficient_budget += 1;
                            continue;
                        }
                        for &(slot_position, campaign_index, clicked) in &item.served {
                            stats.opportunities += 1;
                            if !ad_server.campaign_has_budget(campaign_index) {
                                stats.insufficient_budget += 1;
                                continue;
                            }
                            let cost =
                                ad_server.record_impression(day, campaign_index, clicked)?;
                            on_impression(&BatchImpressionEvent {
                                day,
                                second_of_day: item.second_of_day,
                                request_id: item.request_id,
                                slot_position,
                                user_index: item.user_index,
                                campaign_index,
                                clicked,
                            });
                            stats.impressions += 1;
                            self.total_impressions_delivered += 1;
                            if let Some(cost) = cost {
                                stats.clicks += 1;
                                stats.spend_cents += cost;
                            }
                        }
                    }

                    req_offset += batch_len;
                }
            }
            Some(target_for_day) => {
                while stats.impressions < target_for_day {
                    if user_count == 0 {
                        return Err(invalid(format!(
                            "impression target cannot be reached on day {day}: no users available ({} impressions delivered)",
                            self.total_impressions_delivered
                        )));
                    }
                    let remaining = (target_for_day - stats.impressions) as usize;
                    let batch_len = remaining.div_ceil(slots_per_visit).min(batch_size);

                    batch_buf.clear();
                    for _ in 0..batch_len {
                        let user_index = self.rng.random_range(0..user_count);
                        let request_id = self.next_request_id;
                        self.next_request_id += 1;
                        let second_of_day = ts_stream.next_second_of_day();
                        batch_buf.push(BatchMultiSlot {
                            request_id,
                            user_index,
                            second_of_day,
                            served: Vec::new(),
                        });
                    }

                    {
                        let oracle = &self.user_activity_oracle;
                        let server_ref: &T = ad_server;
                        self.thread_pool
                            .execute_chunks(&mut batch_buf, |_offset, chunk| {
                                let mut scratch = T::Scratch::default();
                                let mut selected = Vec::with_capacity(slots_per_visit);
                                let mut serve_rng = serve_rng_base.clone();
                                let mut click_rng = click_rng_base.clone();

                                for item in chunk.iter_mut() {
                                    serve_rng.set_word_pos(
                                        u128::from(item.request_id) * SERVE_RNG_WORDS_PER_REQUEST,
                                    );
                                    selected.clear();
                                    let user_id = oracle.user_id(item.user_index);
                                    server_ref.serve_batch_item_readonly(
                                        item.user_index,
                                        user_id,
                                        item.second_of_day,
                                        slots_per_visit,
                                        &mut serve_rng,
                                        &mut scratch,
                                        &mut selected,
                                    );
                                    if !selected.is_empty() {
                                        click_rng.set_word_pos(
                                            u128::from(item.request_id)
                                                * CLICK_RNG_WORDS_PER_REQUEST,
                                        );
                                        item.served.reserve(selected.len());
                                        for (pos, &campaign_index) in selected.iter().enumerate() {
                                            let clicked = oracle.evaluate_click_with_rng(
                                                item.user_index,
                                                server_ref.campaign_category_id(campaign_index),
                                                server_ref.campaign_advertiser_id(campaign_index),
                                                &mut click_rng,
                                            );
                                            item.served.push((pos + 1, campaign_index, clicked));
                                        }
                                    }
                                }
                            });
                    }

                    let mut batch_delivered = 0u64;
                    for item in &batch_buf {
                        if stats.impressions >= target_for_day {
                            break;
                        }
                        stats.ad_requests += 1;
                        for &(slot_position, campaign_index, clicked) in &item.served {
                            if stats.impressions >= target_for_day {
                                break;
                            }
                            if !ad_server.campaign_has_budget(campaign_index) {
                                continue;
                            }
                            stats.opportunities += 1;
                            let cost =
                                ad_server.record_impression(day, campaign_index, clicked)?;
                            on_impression(&BatchImpressionEvent {
                                day,
                                second_of_day: item.second_of_day,
                                request_id: item.request_id,
                                slot_position,
                                user_index: item.user_index,
                                campaign_index,
                                clicked,
                            });
                            stats.impressions += 1;
                            self.total_impressions_delivered += 1;
                            batch_delivered += 1;
                            if let Some(cost) = cost {
                                stats.clicks += 1;
                                stats.spend_cents += cost;
                            }
                        }
                    }

                    if batch_delivered == 0 {
                        return Err(invalid(format!(
                            "impression target cannot be reached on day {day}: no campaigns that can afford the CPC ({} impressions delivered)",
                            self.total_impressions_delivered
                        )));
                    }
                }
            }
        }

        Ok(())
    }

    /// Total impressions delivered across all days run so far.
    pub fn total_impressions_delivered(&self) -> u64 {
        self.total_impressions_delivered
    }
}

#[cfg(test)]
mod tests {
    use std::io::Error;

    use crate::marketplace::generate_marketplace;
    use crate::timestamp::{SECONDS_PER_DAY, TIMESTAMP_RNG_STREAM};
    use crate::user_activity_oracle::{
        CLICK_RNG_STREAM, DEFAULT_WORLD_MODEL, INTEREST_COUNT, MAX_CLICK_PROBABILITY,
        PREFERENCE_RNG_STREAM, WorldModel,
    };
    use crate::visit_generator::{
        AdServingTarget, DEFAULT_DAILY_REQUESTS, DEFAULT_SLOTS_PER_VISIT, RNG_STREAM,
        VisitGenerator, VisitGeneratorConfig, visit_generator_spec,
    };

    #[derive(Clone, Debug)]
    struct MockAd {
        slot_position: usize,
        campaign_index: usize,
        category_id: String,
        advertiser_id: String,
    }

    struct MockAdServer {
        slate_size: usize,
        cpc_cents: u64,
        empty: bool,
        last_requested_ads: Option<usize>,
        seen_seconds_of_day: Vec<u32>,
    }

    impl MockAdServer {
        fn new(slate_size: usize, cpc_cents: u64, empty: bool) -> Self {
            Self {
                slate_size,
                cpc_cents,
                empty,
                last_requested_ads: None,
                seen_seconds_of_day: Vec::new(),
            }
        }
    }

    impl AdServingTarget for MockAdServer {
        type Ad = MockAd;
        type Response = (String, Vec<MockAd>);

        fn set_day(&mut self, _day: usize) -> Result<(), Error> {
            Ok(())
        }

        fn set_second_of_day(&mut self, second_of_day: u32) -> Result<(), Error> {
            self.seen_seconds_of_day.push(second_of_day);
            Ok(())
        }

        fn serve_ads(&mut self, user_id: &str, requested_ads: usize) -> Self::Response {
            self.last_requested_ads = Some(requested_ads);
            if self.empty {
                return (user_id.to_owned(), Vec::new());
            }
            let ads = (0..self.slate_size)
                .map(|i| MockAd {
                    slot_position: i + 1,
                    campaign_index: i,
                    category_id: format!("category-{:03}", (i % 100) + 1),
                    advertiser_id: format!("advertiser-{:02}", (i % 50) + 1),
                })
                .collect();
            (user_id.to_owned(), ads)
        }

        fn into_response_parts(response: Self::Response) -> (String, Vec<Self::Ad>) {
            response
        }

        fn ad_slot_position(ad: &Self::Ad) -> usize {
            ad.slot_position
        }

        fn ad_campaign_index(ad: &Self::Ad) -> usize {
            ad.campaign_index
        }

        fn ad_category_id(ad: &Self::Ad) -> &str {
            &ad.category_id
        }

        fn ad_advertiser_id(ad: &Self::Ad) -> &str {
            &ad.advertiser_id
        }

        fn record_impression(
            &mut self,
            _day: usize,
            _campaign_index: usize,
            clicked: bool,
        ) -> Result<Option<u64>, Error> {
            Ok(clicked.then_some(self.cpc_cents))
        }
    }

    #[test]
    fn natural_mode_issues_12000_requests_per_day_and_accepts_single_slot_per_visitor() {
        let mp = generate_marketplace(42);
        let user_ids: Vec<String> = mp.users.iter().map(|u| u.id.clone()).collect();
        let category_ids: Vec<String> = mp.categories.iter().map(|c| c.id.clone()).collect();
        // Even if a misbehaving ad server ignores requested_ads and returns 20 ads,
        // the world requests 1 slot/visitor and only accepts the single top ad (slot 1).
        let mut ad_server = MockAdServer::new(20, 100, false);
        let mut generator = VisitGenerator::new(
            user_ids,
            category_ids,
            VisitGeneratorConfig {
                max_click_probability: 0.0,
                ..VisitGeneratorConfig::default()
            },
        )
        .unwrap();
        assert_eq!(generator.slots_per_visit(), DEFAULT_SLOTS_PER_VISIT);

        let mut prev_second = 0u32;
        let day1 = generator
            .run_day(1, &mut ad_server, |imp| {
                assert_eq!(imp.slot_position, 1);
                assert!(imp.second_of_day >= prev_second);
                assert!(imp.second_of_day < SECONDS_PER_DAY);
                assert_eq!(imp.timestamp().second_of_day, imp.second_of_day);
                prev_second = imp.second_of_day;
            })
            .unwrap();
        assert_eq!(ad_server.last_requested_ads, Some(DEFAULT_SLOTS_PER_VISIT));
        assert_eq!(ad_server.seen_seconds_of_day.len(), DEFAULT_DAILY_REQUESTS);
        assert!(ad_server.seen_seconds_of_day.windows(2).all(|w| w[0] <= w[1]));
        assert!(prev_second > 12 * 3_600);
        assert_eq!(day1.day, 1);
        assert_eq!(day1.ad_requests, DEFAULT_DAILY_REQUESTS as u64);
        assert_eq!(day1.impressions, 12_000);
        assert_eq!(day1.opportunities, 12_000);
        assert_eq!(day1.insufficient_budget, 0);
        assert_eq!(day1.clicks, 0);
        assert_eq!(day1.spend_cents, 0);
    }

    #[test]
    fn targeted_mode_hits_exact_daily_quota_with_one_slot_per_visitor_and_errors_when_empty() {
        let mp = generate_marketplace(42);
        let user_ids: Vec<String> = mp.users.iter().map(|u| u.id.clone()).collect();
        let category_ids: Vec<String> = mp.categories.iter().map(|c| c.id.clone()).collect();
        let mut ad_server = MockAdServer::new(20, 100, false);
        let mut generator = VisitGenerator::new(
            user_ids.clone(),
            category_ids.clone(),
            VisitGeneratorConfig {
                seed: 42,
                preference_seed: None,
                days: 30,
                slots_per_visit: DEFAULT_SLOTS_PER_VISIT,
                daily_requests: DEFAULT_DAILY_REQUESTS,
                target_impressions: Some(1_000),
                max_click_probability: 0.0,
                world_model: WorldModel::V0,
                ..VisitGeneratorConfig::default()
            },
        )
        .unwrap();

        let mut prev_second = 0u32;
        let day1 = generator
            .run_day(1, &mut ad_server, |imp| {
                assert_eq!(imp.slot_position, 1);
                assert!(imp.second_of_day >= prev_second);
                assert!(imp.second_of_day < SECONDS_PER_DAY);
                prev_second = imp.second_of_day;
            })
            .unwrap();
        assert_eq!(ad_server.last_requested_ads, Some(DEFAULT_SLOTS_PER_VISIT));
        // Day 1 (Thursday) gets 36 impressions under 25% weekend weighting for target 1,000.
        assert_eq!(ad_server.seen_seconds_of_day.len(), 36);
        assert!(ad_server.seen_seconds_of_day.windows(2).all(|w| w[0] <= w[1]));
        assert!(prev_second > 10 * 3_600);
        assert_eq!(day1.impressions, 36);
        assert_eq!(day1.ad_requests, 36);
        assert_eq!(day1.weekday, crate::timestamp::Weekday::Thursday);
        assert!(!day1.is_weekend);

        let mut empty_server = MockAdServer::new(1, 100, true);
        let mut gen2 = VisitGenerator::new(
            user_ids,
            category_ids,
            VisitGeneratorConfig {
                seed: 42,
                preference_seed: None,
                days: 30,
                slots_per_visit: DEFAULT_SLOTS_PER_VISIT,
                daily_requests: DEFAULT_DAILY_REQUESTS,
                target_impressions: Some(30),
                ..VisitGeneratorConfig::default()
            },
        )
        .unwrap();
        let err = gen2.run_day(1, &mut empty_server, |_| {}).unwrap_err();
        assert!(err.to_string().contains("cannot be reached on day 1"));
    }

    #[test]
    fn weekend_lowers_visit_rate_and_quotas_proportionally() {
        let mp = generate_marketplace(42);
        let mut ad_server = MockAdServer::new(1, 100, false);
        let mut gen_nat =
            VisitGenerator::from_marketplace(&mp, VisitGeneratorConfig::default()).unwrap();

        // Day 1 = Thu (weekday: 12,000), Day 3 = Sat (weekend: 9,000 = 25% drop).
        let day1 = gen_nat.run_day(1, &mut ad_server, |_| {}).unwrap();
        let day3 = gen_nat.run_day(3, &mut ad_server, |_| {}).unwrap();
        assert_eq!(day1.weekday, crate::timestamp::Weekday::Thursday);
        assert!(!day1.is_weekend);
        assert_eq!(day1.impressions, 12_000);
        assert_eq!(day3.weekday, crate::timestamp::Weekday::Saturday);
        assert!(day3.is_weekend);
        assert_eq!(day3.impressions, 9_000);

        // Targeted 1,000,000 impressions across 30 days sums to exact 1,000,000 with 25% weekend drop.
        let quotas = crate::visit_generator::compute_daily_quotas(
            1_000_000,
            30,
            crate::visit_generator::DEFAULT_WEEKEND_VISIT_DROP_RATE,
        );
        assert_eq!(quotas.len(), 30);
        assert_eq!(quotas.iter().sum::<u64>(), 1_000_000);
        assert_eq!(quotas[0], 35_715); // Day 1 (Thu)
        assert_eq!(quotas[2], 26_786); // Day 3 (Sat)
    }

    #[test]
    fn visit_timestamps_are_monotonic_and_independent_of_downstream_ad_server() {
        let mp = generate_marketplace(42);
        let cfg = VisitGeneratorConfig {
            seed: 99,
            preference_seed: Some(42),
            daily_requests: 500,
            world_model: WorldModel::V1,
            ..VisitGeneratorConfig::default()
        };

        // Two completely different downstream ad servers (one empty, one serving ads with
        // different CPC) must receive the exact same upstream monotonic visit timestamps.
        let mut active_server = MockAdServer::new(1, 250, false);
        let mut empty_server = MockAdServer::new(1, 0, true);
        let mut gen_a = VisitGenerator::from_marketplace(&mp, cfg).unwrap();
        let mut gen_b = VisitGenerator::from_marketplace(&mp, cfg).unwrap();

        let mut emitted_ts = Vec::with_capacity(500);
        gen_a
            .run_day(1, &mut active_server, |imp| {
                emitted_ts.push(imp.second_of_day);
            })
            .unwrap();
        gen_b.run_day(1, &mut empty_server, |_| {}).unwrap();

        assert_eq!(active_server.seen_seconds_of_day.len(), 500);
        assert_eq!(active_server.seen_seconds_of_day, empty_server.seen_seconds_of_day);
        assert_eq!(active_server.seen_seconds_of_day, emitted_ts);
        assert!(emitted_ts.windows(2).all(|w| w[0] <= w[1]));
        assert!(emitted_ts.last().copied().unwrap() > emitted_ts.first().copied().unwrap());
    }

    #[test]
    fn from_marketplace_with_world_model_v1_runs_deterministically_with_clicks() {
        let mp = generate_marketplace(42);
        let mut server_a = MockAdServer::new(1, 100, false);
        let mut server_b = MockAdServer::new(1, 100, false);
        let cfg = VisitGeneratorConfig {
            seed: 42,
            preference_seed: Some(42),
            world_model: WorldModel::V1,
            ..VisitGeneratorConfig::default()
        };
        let mut gen_a = VisitGenerator::from_marketplace(&mp, cfg).unwrap();
        let mut gen_b = VisitGenerator::from_marketplace(&mp, cfg).unwrap();
        assert_eq!(gen_a.world_model(), WorldModel::V1);

        let stats_a = gen_a.run_day(1, &mut server_a, |_| {}).unwrap();
        let stats_b = gen_b.run_day(1, &mut server_b, |_| {}).unwrap();
        assert_eq!(stats_a, stats_b);
        assert_eq!(stats_a.impressions, 12_000);
        assert!(stats_a.clicks > 0);
    }

    #[test]
    fn spec_reports_visit_generator_constants() {
        let spec = visit_generator_spec();
        assert_eq!(spec.crate_name, "world-generator");
        assert_eq!(spec.module_name, "visit_generator");
        assert_eq!(spec.binary_name, "visit-generator");
        assert_eq!(spec.default_world_model, DEFAULT_WORLD_MODEL);
        assert!(spec.user_independent_arrivals);
        assert_eq!(spec.interest_count, INTEREST_COUNT);
        assert_eq!(spec.rng_stream, RNG_STREAM);
        assert_eq!(spec.timestamp_rng_stream, TIMESTAMP_RNG_STREAM);
        assert_eq!(spec.click_rng_stream, CLICK_RNG_STREAM);
        assert_eq!(spec.preference_rng_stream, PREFERENCE_RNG_STREAM);
        assert_eq!(spec.max_click_probability, MAX_CLICK_PROBABILITY);
        assert_eq!(spec.default_slots_per_visit, 1);
        assert_eq!(spec.default_batch_size, 1_000);
        assert_eq!(spec.default_daily_requests, 12_000);
        assert_eq!(
            spec.default_weekend_visit_drop_rate,
            crate::visit_generator::DEFAULT_WEEKEND_VISIT_DROP_RATE
        );
        assert_eq!(
            spec.default_weekend_ctr_drop_rate,
            crate::user_activity_oracle::DEFAULT_WEEKEND_CTR_DROP_RATE
        );
        assert_eq!(spec.default_days, 30);
    }
}
