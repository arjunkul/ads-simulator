//! Time-varying user preference model inside `world-generator`.
//!
//! Models each shopper's preferred product categories ([`UserPreferenceProfile`]) and how the
//! population preference distribution evolves over simulated days:
//! - On Day 1, every shopper is assigned [`INTEREST_COUNT`] (`5`) distinct preferred categories
//!   deterministically on [`PREFERENCE_RNG_STREAM`] (Stream 3).
//! - On each subsequent day (`day >= 2`), there is a configurable probability
//!   ([`DEFAULT_DAILY_PERTURBATION_PROBABILITY`] = `50%`) drawn on [`PREFERENCE_DRIFT_RNG_STREAM`]
//!   (Stream 6) that the user preference distribution is perturbed.
//! - When a perturbation triggers, a deterministic subset of shoppers
//!   ([`DEFAULT_PERTURBED_USER_FRACTION`] = `20%`) shifts [`DEFAULT_PERTURBED_SLOTS_PER_USER`]
//!   (`1`) preferred category to a newly sampled non-preferred category from the marketplace
//!   taxonomy, keeping each shopper's preferred set distinct and fixed-size while introducing
//!   realistic day-to-day preference non-stationarity.

use std::collections::{HashMap, HashSet};
use std::io::{Error, ErrorKind};

use rand::seq::index;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::marketplace::Item;

/// Number of distinct preferred categories assigned to each visitor.
pub const INTEREST_COUNT: usize = 5;
/// ChaCha8 RNG stream for generating initial Day 1 visitor preferred categories.
pub const PREFERENCE_RNG_STREAM: u64 = 3;
/// ChaCha8 RNG stream for daily time-varying user preference distribution perturbations.
pub const PREFERENCE_DRIFT_RNG_STREAM: u64 = 6;
/// Default probability each day (`day >= 2`) that the user preference distribution is perturbed (`50%`).
pub const DEFAULT_DAILY_PERTURBATION_PROBABILITY: f64 = 0.50;
/// Default fraction of users whose preferred categories shift when a daily perturbation occurs (`20%`).
pub const DEFAULT_PERTURBED_USER_FRACTION: f64 = 0.20;
/// Default number of preferred category slots replaced per perturbed user (`1` of `5`).
pub const DEFAULT_PERTURBED_SLOTS_PER_USER: usize = 1;

fn invalid(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidInput, message.into())
}

/// A visitor's preferred product categories owned by `world-generator::user_preferences`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UserPreferenceProfile {
    pub user_id: String,
    pub preferred_category_ids: Vec<String>,
}

/// Return `1.0` for an item in one of the visitor's preferred categories, or `0.0` otherwise.
pub fn score_preference(profile: &UserPreferenceProfile, item: &Item) -> f64 {
    if profile.preferred_category_ids.contains(&item.category_id) {
        1.0
    } else {
        0.0
    }
}

/// Configuration governing daily time-varying perturbation of the user preference distribution.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PreferenceDriftConfig {
    /// Probability on each day (`day >= 2`) that the user preference distribution is perturbed,
    /// in `[0.0, 1.0]` (default `0.50` = 50% chance per day).
    pub daily_perturbation_probability: f64,
    /// Fraction of users whose preferred categories shift on a perturbation day, in `[0.0, 1.0]`
    /// (default `0.20` = 20% of users).
    pub perturbed_user_fraction: f64,
    /// Number of preferred category slots replaced per perturbed user (default `1`).
    pub perturbed_slots_per_user: usize,
}

impl Default for PreferenceDriftConfig {
    fn default() -> Self {
        Self::default_drift()
    }
}

impl PreferenceDriftConfig {
    /// Default time-varying preference drift (`50%` daily chance, `20%` of users swap `1` category).
    pub const fn default_drift() -> Self {
        Self {
            daily_perturbation_probability: DEFAULT_DAILY_PERTURBATION_PROBABILITY,
            perturbed_user_fraction: DEFAULT_PERTURBED_USER_FRACTION,
            perturbed_slots_per_user: DEFAULT_PERTURBED_SLOTS_PER_USER,
        }
    }

    /// Static preference distribution with zero daily drift (used by `world-model-v0` and `v1`).
    pub const fn static_preferences() -> Self {
        Self {
            daily_perturbation_probability: 0.0,
            perturbed_user_fraction: 0.0,
            perturbed_slots_per_user: 0,
        }
    }

    pub fn validate(&self) -> Result<(), Error> {
        if !self.daily_perturbation_probability.is_finite()
            || !(0.0..=1.0).contains(&self.daily_perturbation_probability)
        {
            return Err(invalid(
                "daily_perturbation_probability must be finite and within [0.0, 1.0]",
            ));
        }
        if !self.perturbed_user_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.perturbed_user_fraction)
        {
            return Err(invalid(
                "perturbed_user_fraction must be finite and within [0.0, 1.0]",
            ));
        }
        Ok(())
    }
}

/// Summary of whether and how the user preference distribution was perturbed on a given day.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DailyPerturbationEvent {
    pub day: usize,
    pub perturbed: bool,
    pub affected_users: usize,
    pub replaced_preferences: usize,
}

impl DailyPerturbationEvent {
    const fn none_for_day(day: usize) -> Self {
        Self {
            day,
            perturbed: false,
            affected_users: 0,
            replaced_preferences: 0,
        }
    }
}

/// Deterministically generate Day 1 [`UserPreferenceProfile`]s assigning [`INTEREST_COUNT`]
/// distinct preferred categories (or all available categories if fewer than [`INTEREST_COUNT`])
/// to each user ID on [`PREFERENCE_RNG_STREAM`].
pub fn generate_user_preferences(
    user_ids: &[String],
    category_ids: &[String],
    seed: u64,
) -> Result<Vec<UserPreferenceProfile>, Error> {
    let mut seen_users = HashSet::with_capacity(user_ids.len());
    for uid in user_ids {
        if !seen_users.insert(uid.as_str()) {
            return Err(invalid(format!("duplicate user ID {uid}")));
        }
    }

    let mut seen_categories = HashSet::with_capacity(category_ids.len());
    for cid in category_ids {
        if !seen_categories.insert(cid.as_str()) {
            return Err(invalid(format!("duplicate category ID {cid}")));
        }
    }

    if user_ids.is_empty() {
        return Ok(Vec::new());
    }
    if category_ids.is_empty() {
        return Err(invalid(
            "cannot generate user preferences with zero categories",
        ));
    }

    let k = INTEREST_COUNT.min(category_ids.len());
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    rng.set_stream(PREFERENCE_RNG_STREAM);

    let mut preference_sets = HashSet::with_capacity(user_ids.len());
    let mut profiles = Vec::with_capacity(user_ids.len());

    for uid in user_ids {
        let mut attempts = 0usize;
        let indices = loop {
            let mut sample = index::sample(&mut rng, category_ids.len(), k).into_vec();
            sample.sort_unstable();
            attempts += 1;
            if preference_sets.insert(sample.clone()) || attempts >= 64 {
                break sample;
            }
        };
        let preferred_category_ids = indices
            .into_iter()
            .map(|i| category_ids[i].clone())
            .collect();
        profiles.push(UserPreferenceProfile {
            user_id: uid.clone(),
            preferred_category_ids,
        });
    }

    Ok(profiles)
}

/// Time-varying user preference model tracking each shopper's active preferred categories across
/// simulated days with deterministic daily perturbations on [`PREFERENCE_DRIFT_RNG_STREAM`].
#[derive(Clone, Debug)]
pub struct UserPreferenceModel {
    initial_profiles: Vec<UserPreferenceProfile>,
    current_profiles: Vec<UserPreferenceProfile>,
    user_index: HashMap<String, usize>,
    category_universe: Vec<String>,
    seed: u64,
    drift_config: PreferenceDriftConfig,
    current_day: usize,
    last_perturbation: DailyPerturbationEvent,
    perturbation_history: Vec<DailyPerturbationEvent>,
}

impl UserPreferenceModel {
    /// Construct a [`UserPreferenceModel`] from Day 1 `profiles`, the full `category_universe`,
    /// a deterministic `seed`, and [`PreferenceDriftConfig`].
    pub fn new(
        profiles: Vec<UserPreferenceProfile>,
        category_universe: Vec<String>,
        seed: u64,
        drift_config: PreferenceDriftConfig,
    ) -> Result<Self, Error> {
        drift_config.validate()?;

        let mut user_index = HashMap::with_capacity(profiles.len());
        for (idx, profile) in profiles.iter().enumerate() {
            if user_index.insert(profile.user_id.clone(), idx).is_some() {
                return Err(invalid(format!("duplicate user ID {}", profile.user_id)));
            }
        }

        let mut universe = category_universe;
        if universe.is_empty() {
            for profile in &profiles {
                universe.extend(profile.preferred_category_ids.iter().cloned());
            }
        }
        universe.sort();
        universe.dedup();

        let current_profiles = profiles.clone();

        Ok(Self {
            initial_profiles: profiles,
            current_profiles,
            user_index,
            category_universe: universe,
            seed,
            drift_config,
            current_day: 1,
            last_perturbation: DailyPerturbationEvent::none_for_day(1),
            perturbation_history: Vec::new(),
        })
    }

    /// Generate Day 1 profiles on [`PREFERENCE_RNG_STREAM`] and initialize the time-varying
    /// preference model over `category_ids`.
    pub fn from_ids(
        user_ids: &[String],
        category_ids: &[String],
        seed: u64,
        drift_config: PreferenceDriftConfig,
    ) -> Result<Self, Error> {
        let profiles = generate_user_preferences(user_ids, category_ids, seed)?;
        Self::new(profiles, category_ids.to_vec(), seed, drift_config)
    }

    /// Replace the drift configuration and recompute the active state for [`Self::current_day`].
    pub fn with_drift_config(mut self, drift_config: PreferenceDriftConfig) -> Result<Self, Error> {
        drift_config.validate()?;
        self.drift_config = drift_config;
        let target_day = self.current_day;
        self.reset_to_day_one();
        self.set_day(target_day);
        Ok(self)
    }

    /// Active 1-based simulation day reflected in [`Self::profiles`].
    #[inline]
    pub fn current_day(&self) -> usize {
        self.current_day
    }

    /// Configured daily perturbation parameters.
    #[inline]
    pub fn drift_config(&self) -> PreferenceDriftConfig {
        self.drift_config
    }

    /// Perturbation outcome for [`Self::current_day`].
    #[inline]
    pub fn last_perturbation(&self) -> DailyPerturbationEvent {
        self.last_perturbation
    }

    /// Chronological daily perturbation events recorded for days `2..=current_day`.
    #[inline]
    pub fn perturbation_history(&self) -> &[DailyPerturbationEvent] {
        &self.perturbation_history
    }

    /// Current active preference profiles for [`Self::current_day`].
    #[inline]
    pub fn profiles(&self) -> &[UserPreferenceProfile] {
        &self.current_profiles
    }

    /// Baseline Day 1 preference profiles prior to any daily perturbations.
    #[inline]
    pub fn initial_profiles(&self) -> &[UserPreferenceProfile] {
        &self.initial_profiles
    }

    /// Number of tracked shoppers.
    #[inline]
    pub fn user_count(&self) -> usize {
        self.current_profiles.len()
    }

    /// Borrow the user ID at `idx`.
    #[inline]
    pub fn user_id(&self, idx: usize) -> &str {
        self.current_profiles[idx].user_id.as_str()
    }

    /// Look up the dense user index for `user_id`.
    #[inline]
    pub fn user_index(&self, user_id: &str) -> Option<usize> {
        self.user_index.get(user_id).copied()
    }

    /// Preferred category IDs for `user_id` on [`Self::current_day`].
    pub fn preferred_categories(&self, user_id: &str) -> Result<&[String], Error> {
        let idx = self
            .user_index(user_id)
            .ok_or_else(|| invalid(format!("unknown user ID {user_id}")))?;
        Ok(&self.current_profiles[idx].preferred_category_ids)
    }

    /// True if `category_id` is currently among user `idx`'s preferred categories.
    #[inline]
    pub fn is_preferred(&self, idx: usize, category_id: &str) -> bool {
        self.current_profiles[idx]
            .preferred_category_ids
            .iter()
            .any(|preferred| preferred == category_id)
    }

    /// Evaluate [`score_preference`] for user `idx` on [`Self::current_day`].
    #[inline]
    pub fn score_item_for_index(&self, idx: usize, item: &Item) -> f64 {
        score_preference(&self.current_profiles[idx], item)
    }

    /// Advance (or rewind) the preference distribution to 1-based `day`.
    ///
    /// - Day 1 is always the baseline initial preference distribution.
    /// - Every day `d >= 2` independently rolls a deterministic coin on
    ///   [`PREFERENCE_DRIFT_RNG_STREAM`] with probability
    ///   `drift_config.daily_perturbation_probability` (default `50%`).
    /// - Calling `set_day(d)` repeatedly for the same day is idempotent; calling an earlier day
    ///   replays cleanly from Day 1 so any `(seed, day)` maps to a unique distribution.
    pub fn set_day(&mut self, day: usize) -> DailyPerturbationEvent {
        let target_day = day.max(1);
        if target_day == self.current_day {
            return self.last_perturbation;
        }
        if target_day < self.current_day {
            self.reset_to_day_one();
        }
        for d in (self.current_day + 1)..=target_day {
            let event = self.apply_daily_perturbation(d);
            self.perturbation_history.push(event);
            self.last_perturbation = event;
            self.current_day = d;
        }
        self.last_perturbation
    }

    fn reset_to_day_one(&mut self) {
        self.current_profiles.clone_from(&self.initial_profiles);
        self.current_day = 1;
        self.last_perturbation = DailyPerturbationEvent::none_for_day(1);
        self.perturbation_history.clear();
    }

    fn apply_daily_perturbation(&mut self, day: usize) -> DailyPerturbationEvent {
        if self.drift_config.daily_perturbation_probability <= 0.0
            || self.drift_config.perturbed_user_fraction <= 0.0
            || self.drift_config.perturbed_slots_per_user == 0
            || self.current_profiles.is_empty()
            || self.category_universe.is_empty()
        {
            return DailyPerturbationEvent::none_for_day(day);
        }

        let mut rng = ChaCha8Rng::seed_from_u64(self.seed);
        rng.set_stream(PREFERENCE_DRIFT_RNG_STREAM);
        rng.set_word_pos((day as u128) << 32);

        if !rng.random_bool(self.drift_config.daily_perturbation_probability) {
            return DailyPerturbationEvent::none_for_day(day);
        }

        let user_count = self.current_profiles.len();
        let target_users = ((user_count as f64) * self.drift_config.perturbed_user_fraction)
            .round()
            .clamp(1.0, user_count as f64) as usize;
        let mut selected_users = index::sample(&mut rng, user_count, target_users).into_vec();
        selected_users.sort_unstable();

        let mut affected_users = 0usize;
        let mut replaced_preferences = 0usize;
        let mut non_preferred = Vec::with_capacity(self.category_universe.len());

        for u_idx in selected_users {
            let prefs = &mut self.current_profiles[u_idx].preferred_category_ids;
            if prefs.is_empty() {
                continue;
            }
            non_preferred.clear();
            for cat in &self.category_universe {
                if !prefs.iter().any(|existing| existing == cat) {
                    non_preferred.push(cat.as_str());
                }
            }
            let slots = self
                .drift_config
                .perturbed_slots_per_user
                .min(prefs.len())
                .min(non_preferred.len());
            if slots == 0 {
                continue;
            }

            let drop_indices = index::sample(&mut rng, prefs.len(), slots).into_vec();
            let add_indices = index::sample(&mut rng, non_preferred.len(), slots).into_vec();
            for (&drop_i, &add_i) in drop_indices.iter().zip(add_indices.iter()) {
                prefs[drop_i] = non_preferred[add_i].to_owned();
            }
            prefs.sort();
            affected_users += 1;
            replaced_preferences += slots;
        }

        DailyPerturbationEvent {
            day,
            perturbed: true,
            affected_users,
            replaced_preferences,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use crate::marketplace::generate_marketplace;
    use crate::user_preferences::{
        DEFAULT_DAILY_PERTURBATION_PROBABILITY, INTEREST_COUNT, PreferenceDriftConfig,
        UserPreferenceModel,
    };

    #[test]
    fn daily_perturbation_triggers_roughly_half_of_days_and_preserves_distinct_cardinalities() {
        let mp = generate_marketplace(42);
        let user_ids: Vec<String> = mp.users.iter().map(|u| u.id.clone()).collect();
        let category_ids: Vec<String> = mp.categories.iter().map(|c| c.id.clone()).collect();

        let mut model_a =
            UserPreferenceModel::from_ids(&user_ids, &category_ids, 42, PreferenceDriftConfig::default())
                .unwrap();
        let mut model_b =
            UserPreferenceModel::from_ids(&user_ids, &category_ids, 42, PreferenceDriftConfig::default())
                .unwrap();

        let day1_snapshot = model_a.profiles().to_vec();
        let mut perturbed_days = 0usize;
        let mut unperturbed_days = 0usize;

        for day in 2..=30 {
            let prev = model_a.profiles().to_vec();
            let ev_a = model_a.set_day(day);
            let ev_b = model_b.set_day(day);
            assert_eq!(ev_a, ev_b);
            assert_eq!(model_a.profiles(), model_b.profiles());
            assert_eq!(ev_a.day, day);

            if ev_a.perturbed {
                perturbed_days += 1;
                assert!(ev_a.affected_users > 0);
                assert_eq!(ev_a.replaced_preferences, ev_a.affected_users);
                assert_ne!(model_a.profiles(), prev.as_slice());
            } else {
                unperturbed_days += 1;
                assert_eq!(ev_a.affected_users, 0);
                assert_eq!(model_a.profiles(), prev.as_slice());
            }

            // Every shopper keeps exactly INTEREST_COUNT distinct valid categories.
            for profile in model_a.profiles() {
                assert_eq!(profile.preferred_category_ids.len(), INTEREST_COUNT);
                let distinct: HashSet<&str> = profile
                    .preferred_category_ids
                    .iter()
                    .map(String::as_str)
                    .collect();
                assert_eq!(distinct.len(), INTEREST_COUNT);
            }
        }

        // With 50% daily chance over 29 transitions, both perturbed and unperturbed days occur.
        assert!(perturbed_days >= 5 && unperturbed_days >= 5);
        assert_ne!(model_a.profiles(), day1_snapshot.as_slice());

        // Rewinding to Day 1 restores the exact initial baseline distribution, and jumping
        // straight to Day 30 reproduces the exact sequential Day 30 distribution.
        let day30_sequential = model_a.profiles().to_vec();
        model_a.set_day(1);
        assert_eq!(model_a.profiles(), day1_snapshot.as_slice());
        model_a.set_day(30);
        assert_eq!(model_a.profiles(), day30_sequential.as_slice());
    }

    #[test]
    fn perturbation_rate_converges_to_50_percent_over_many_days() {
        let mp = generate_marketplace(42);
        let user_ids: Vec<String> = mp.users.iter().take(20).map(|u| u.id.clone()).collect();
        let category_ids: Vec<String> = mp.categories.iter().map(|c| c.id.clone()).collect();
        let mut model =
            UserPreferenceModel::from_ids(&user_ids, &category_ids, 7, PreferenceDriftConfig::default())
                .unwrap();

        let days = 400usize;
        for d in 2..=(days + 1) {
            model.set_day(d);
        }
        let triggered = model
            .perturbation_history()
            .iter()
            .filter(|e| e.perturbed)
            .count();
        let empirical_rate = (triggered as f64) / (days as f64);
        assert!(
            (empirical_rate - DEFAULT_DAILY_PERTURBATION_PROBABILITY).abs() < 0.08,
            "expected ~50% perturbation rate, got {empirical_rate:.3} ({triggered}/{days})"
        );
    }

    #[test]
    fn static_drift_config_keeps_preferences_unchanged() {
        let mp = generate_marketplace(42);
        let user_ids: Vec<String> = mp.users.iter().map(|u| u.id.clone()).collect();
        let category_ids: Vec<String> = mp.categories.iter().map(|c| c.id.clone()).collect();
        let mut model = UserPreferenceModel::from_ids(
            &user_ids,
            &category_ids,
            42,
            PreferenceDriftConfig::static_preferences(),
        )
        .unwrap();
        let day1 = model.profiles().to_vec();
        for d in 2..=30 {
            let ev = model.set_day(d);
            assert!(!ev.perturbed);
        }
        assert_eq!(model.profiles(), day1.as_slice());
    }
}
