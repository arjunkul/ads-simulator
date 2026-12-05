//! User preference profiles and visitor click oracle (`UserActivityOracle`).
//!
//! Models how visiting shoppers respond to ads in the simulated world:
//! 1. **User preferred categories (`INTEREST_COUNT`, `PREFERENCE_RNG_STREAM`)**: assigns each
//!    visitor a unique set of preferred product categories ([`UserPreferenceProfile`]) and exposes
//!    [`score_preference`].
//! 2. **User activity oracle ([`UserActivityOracle`], `CLICK_RNG_STREAM`)**: supports selectable
//!    world models ([`WorldModel`]):
//!    - [`WorldModel::V0`]: binary category-match Bernoulli oracle (`MAX_CLICK_PROBABILITY` = 4%
//!      if the ad's category is among the user's preferred categories, `0%` otherwise) with static
//!      preferences.
//!    - [`WorldModel::V1`]: hierarchical noisy logit oracle injecting static CTR shifts and
//!      varying per-impression stochastic noise across each retail group, category, and
//!      `(advertiser, category)` combo, with non-zero background CTR on non-preferred categories
//!      and static preferences.
//!    - [`WorldModel::V2`]: [`WorldModel::V1`] noisy hierarchical logit oracle plus time-varying
//!      daily user preference drift (50% daily chance of perturbing the preference distribution).

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::io::{Error, ErrorKind};
use std::str::FromStr;

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::marketplace::{Advertiser, Category, Item, Marketplace};
use crate::timestamp::Weekday;
pub use crate::user_preferences::{
    DEFAULT_DAILY_PERTURBATION_PROBABILITY, DEFAULT_PERTURBED_SLOTS_PER_USER,
    DEFAULT_PERTURBED_USER_FRACTION, DailyPerturbationEvent, INTEREST_COUNT,
    PREFERENCE_DRIFT_RNG_STREAM, PREFERENCE_RNG_STREAM, PreferenceDriftConfig,
    UserPreferenceModel, UserPreferenceProfile, generate_user_preferences, score_preference,
};

/// ChaCha8 RNG stream for the visitor [`UserActivityOracle`] click & noise draws.
pub const CLICK_RNG_STREAM: u64 = 2;
/// ChaCha8 RNG stream for generating `world-model-v1` hierarchical shift and noise parameters.
pub const WORLD_MODEL_RNG_STREAM: u64 = 4;
/// Click probability when a served ad matches one of the visiting user's preferred categories.
pub const MAX_CLICK_PROBABILITY: f64 = 0.04;
/// Default baseline click probability for non-preferred categories under [`WorldModel::V1`].
pub const V1_NON_PREFERRED_BASE_CTR: f64 = 0.002;
/// Default fractional reduction applied to CTR means on weekends (Saturday/Sunday): 20% lower (`0.80x`).
pub const DEFAULT_WEEKEND_CTR_DROP_RATE: f64 = 0.20;
/// Default world model used when none is specified (`world-model-v0` preserves baselines).
pub const DEFAULT_WORLD_MODEL: WorldModel = WorldModel::V0;

// Hierarchical logit-space shift std-devs and per-impression noise std-dev bounds for world-model v1.
const V1_GROUP_SHIFT_STD: f64 = 0.15;
const V1_GROUP_NOISE_MIN: f64 = 0.10;
const V1_GROUP_NOISE_MAX: f64 = 0.16;

const V1_CATEGORY_SHIFT_STD: f64 = 0.20;
const V1_CATEGORY_NOISE_MIN: f64 = 0.12;
const V1_CATEGORY_NOISE_MAX: f64 = 0.20;

const V1_ADVERTISER_SHIFT_STD: f64 = 0.12;
const V1_ADVERTISER_NOISE_MIN: f64 = 0.08;
const V1_ADVERTISER_NOISE_MAX: f64 = 0.14;

const V1_COMBO_SHIFT_STD: f64 = 0.18;
const V1_COMBO_NOISE_MIN: f64 = 0.12;
const V1_COMBO_NOISE_MAX: f64 = 0.20;

/// Click-oracle world model version governing shopper click probabilities, noise injection, and
/// time-varying preference drift.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WorldModel {
    /// `world-model-v0`: Binary category-match oracle (`4%` preferred / `0%` non-preferred,
    /// scaled by `(1 - weekend_ctr_drop_rate)` on weekends) with static preferences.
    #[default]
    #[serde(
        rename = "world-model-v0",
        alias = "v0",
        alias = "V0",
        alias = "world_model_v0",
        alias = "world-model v0"
    )]
    V0,
    /// `world-model-v1`: Hierarchical logit oracle with per-(group, category, advertiser) static
    /// CTR shifts, varying per-impression stochastic noise, noisy non-preferred background CTR,
    /// weekend CTR mean scaling, and static preferences.
    #[serde(
        rename = "world-model-v1",
        alias = "v1",
        alias = "V1",
        alias = "world_model_v1",
        alias = "world-model v1"
    )]
    V1,
    /// `world-model-v2`: `world-model-v1` noisy hierarchical logit oracle plus time-varying daily
    /// user preference drift (50% daily chance of perturbing the preference distribution).
    #[serde(
        rename = "world-model-v2",
        alias = "v2",
        alias = "V2",
        alias = "world_model_v2",
        alias = "world-model v2"
    )]
    V2,
}

impl WorldModel {
    /// All registered world models in version order.
    pub const fn all() -> &'static [WorldModel] {
        &[WorldModel::V0, WorldModel::V1, WorldModel::V2]
    }

    /// True if this world model enables daily time-varying user preference perturbation (`V2`).
    pub const fn has_preference_drift(self) -> bool {
        matches!(self, WorldModel::V2)
    }

    /// Default [`PreferenceDriftConfig`] for this world model (`static_preferences` for `V0`/`V1`,
    /// 50% daily perturbation for `V2`).
    pub const fn default_preference_drift(self) -> PreferenceDriftConfig {
        match self {
            WorldModel::V0 | WorldModel::V1 => PreferenceDriftConfig::static_preferences(),
            WorldModel::V2 => PreferenceDriftConfig::default_drift(),
        }
    }

    /// Canonical identifier (`"world-model-v0"`, `"world-model-v1"`, or `"world-model-v2"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            WorldModel::V0 => "world-model-v0",
            WorldModel::V1 => "world-model-v1",
            WorldModel::V2 => "world-model-v2",
        }
    }

    /// Short human-readable name.
    pub const fn name(self) -> &'static str {
        match self {
            WorldModel::V0 => "World Model v0 (Binary Category Oracle)",
            WorldModel::V1 => "World Model v1 (Noisy Hierarchical Oracle)",
            WorldModel::V2 => "World Model v2 (Noisy Hierarchical + Daily Preference Drift)",
        }
    }

    /// Human-readable description of the oracle behavior.
    pub const fn description(self) -> &'static str {
        match self {
            WorldModel::V0 => {
                "Binary category-match Bernoulli click model: 4.0% on user preferred categories (0.0% otherwise), reduced by 20% on weekends, with static preferences"
            }
            WorldModel::V1 => {
                "Hierarchical logit click model injecting static CTR shifts and varying per-impression stochastic noise per retail group, category, and advertiser combo, with non-zero background CTR, 20% lower CTR means on weekends, and static preferences"
            }
            WorldModel::V2 => {
                "world-model-v1 noisy hierarchical logit click model plus time-varying user preferences: every day (day >= 2) has a 50% chance to perturb the shopper preference distribution"
            }
        }
    }

    /// Concise mathematical formula for dashboards and documentation.
    pub const fn formula(self) -> &'static str {
        match self {
            WorldModel::V0 => {
                "p(click | u, c, d) = m_wknd(d) * (0.04 if c in prefs(u) else 0.0)"
            }
            WorldModel::V1 => {
                "p(click | u, g, c, a, d) = m_wknd(d) * sigmoid(logit(p_base(u, c)) + mu_{g,c,a} + sigma_{g,c,a} * N(0,1))"
            }
            WorldModel::V2 => {
                "p(click | u, g, c, a, d) = m_wknd(d) * sigmoid(logit(p_base(u, c, d)) + mu_{g,c,a} + sigma_{g,c,a} * N(0,1)); P(drift_d) = 0.50"
            }
        }
    }
}

impl fmt::Display for WorldModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for WorldModel {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let normalized = s.trim().to_ascii_lowercase().replace(['_', ' '], "-");
        match normalized.as_str() {
            "v0" | "world-model-v0" | "binary" => Ok(WorldModel::V0),
            "v1" | "world-model-v1" | "noisy" => Ok(WorldModel::V1),
            "v2" | "world-model-v2" | "drift" => Ok(WorldModel::V2),
            other => Err(format!(
                "unknown world model '{other}' (supported: world-model-v0/v0, world-model-v1/v1, world-model-v2/v2)"
            )),
        }
    }
}

/// Metadata describing a registered click-oracle [`WorldModel`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldModelInfo {
    pub id: String,
    pub name: String,
    pub description: String,
    pub formula: String,
}

/// Compiled specification of the `user_activity_oracle` module inside `world-generator`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UserActivityOracleSpec {
    pub crate_name: String,
    pub module_name: String,
    pub version: String,
    pub default_world_model: WorldModel,
    pub supported_world_models: Vec<WorldModelInfo>,
    pub interest_count: usize,
    pub click_rng_stream: u64,
    pub preference_rng_stream: u64,
    pub preference_drift_rng_stream: u64,
    pub world_model_rng_stream: u64,
    pub max_click_probability: f64,
    pub v1_non_preferred_base_ctr: f64,
    pub default_weekend_ctr_drop_rate: f64,
    pub default_daily_perturbation_probability: f64,
}

/// Return the live compiled specification of the `user_activity_oracle` module.
pub fn user_activity_oracle_spec() -> UserActivityOracleSpec {
    UserActivityOracleSpec {
        crate_name: env!("CARGO_PKG_NAME").to_owned(),
        module_name: "user_activity_oracle".to_owned(),
        version: env!("CARGO_PKG_VERSION").to_owned(),
        default_world_model: DEFAULT_WORLD_MODEL,
        supported_world_models: WorldModel::all()
            .iter()
            .map(|&wm| WorldModelInfo {
                id: wm.as_str().to_owned(),
                name: wm.name().to_owned(),
                description: wm.description().to_owned(),
                formula: wm.formula().to_owned(),
            })
            .collect(),
        interest_count: INTEREST_COUNT,
        click_rng_stream: CLICK_RNG_STREAM,
        preference_rng_stream: PREFERENCE_RNG_STREAM,
        preference_drift_rng_stream: PREFERENCE_DRIFT_RNG_STREAM,
        world_model_rng_stream: WORLD_MODEL_RNG_STREAM,
        max_click_probability: MAX_CLICK_PROBABILITY,
        v1_non_preferred_base_ctr: V1_NON_PREFERRED_BASE_CTR,
        default_weekend_ctr_drop_rate: DEFAULT_WEEKEND_CTR_DROP_RATE,
        default_daily_perturbation_probability: DEFAULT_DAILY_PERTURBATION_PROBABILITY,
    }
}

/// Inspectable breakdown of `world-model-v1` static logit shifts and per-impression noise std-devs
/// for a `(retail group, category, advertiser)` combination.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ComboNoiseProfile {
    pub group: String,
    pub category_id: String,
    pub advertiser_id: String,
    pub group_shift: f64,
    pub category_shift: f64,
    pub advertiser_shift: f64,
    pub combo_shift: f64,
    pub total_shift: f64,
    pub group_noise_std: f64,
    pub category_noise_std: f64,
    pub advertiser_noise_std: f64,
    pub combo_noise_std: f64,
    pub total_noise_std: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct EffectPair {
    shift: f64,
    noise_std: f64,
}

/// Deterministic hierarchical static-shift and noise-variance tables for [`WorldModel::V1`].
#[derive(Clone, Debug)]
pub struct WorldModelV1Params {
    category_to_group: HashMap<String, String>,
    group_effects: HashMap<String, EffectPair>,
    category_effects: HashMap<String, EffectPair>,
    advertiser_effects: HashMap<String, EffectPair>,
    combo_effects: HashMap<String, HashMap<String, EffectPair>>,
}

impl WorldModelV1Params {
    /// Generate deterministic `world-model-v1` shift and noise tables across all retail groups,
    /// categories, advertisers, and `(advertiser, category)` catalog combos on
    /// [`WORLD_MODEL_RNG_STREAM`] (Stream 4).
    pub fn from_categories_and_advertisers(
        categories: &[Category],
        advertisers: &[Advertiser],
        seed: u64,
    ) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        rng.set_stream(WORLD_MODEL_RNG_STREAM);

        let mut group_order = Vec::new();
        let mut seen_groups = HashSet::new();
        let mut category_to_group = HashMap::with_capacity(categories.len());
        for cat in categories {
            category_to_group.insert(cat.id.clone(), cat.group.clone());
            if seen_groups.insert(cat.group.as_str()) {
                group_order.push(cat.group.clone());
            }
        }

        let mut group_effects = HashMap::with_capacity(group_order.len());
        for group in &group_order {
            let shift = sample_standard_normal(&mut rng) * V1_GROUP_SHIFT_STD;
            let noise_std = rng.random_range(V1_GROUP_NOISE_MIN..=V1_GROUP_NOISE_MAX);
            group_effects.insert(group.clone(), EffectPair { shift, noise_std });
        }

        let mut category_effects = HashMap::with_capacity(categories.len());
        for cat in categories {
            let shift = sample_standard_normal(&mut rng) * V1_CATEGORY_SHIFT_STD;
            let noise_std = rng.random_range(V1_CATEGORY_NOISE_MIN..=V1_CATEGORY_NOISE_MAX);
            category_effects.insert(cat.id.clone(), EffectPair { shift, noise_std });
        }

        let mut advertiser_effects = HashMap::with_capacity(advertisers.len());
        let mut combo_effects: HashMap<String, HashMap<String, EffectPair>> =
            HashMap::with_capacity(advertisers.len());
        for adv in advertisers {
            let adv_shift = sample_standard_normal(&mut rng) * V1_ADVERTISER_SHIFT_STD;
            let adv_noise_std = rng.random_range(V1_ADVERTISER_NOISE_MIN..=V1_ADVERTISER_NOISE_MAX);
            advertiser_effects.insert(
                adv.id.clone(),
                EffectPair {
                    shift: adv_shift,
                    noise_std: adv_noise_std,
                },
            );

            let mut seen_cats = HashSet::new();
            let adv_combos = combo_effects.entry(adv.id.clone()).or_default();
            for item in &adv.catalog {
                if seen_cats.insert(item.category_id.as_str()) {
                    let shift = sample_standard_normal(&mut rng) * V1_COMBO_SHIFT_STD;
                    let noise_std = rng.random_range(V1_COMBO_NOISE_MIN..=V1_COMBO_NOISE_MAX);
                    adv_combos.insert(item.category_id.clone(), EffectPair { shift, noise_std });
                }
            }
        }

        Self {
            category_to_group,
            group_effects,
            category_effects,
            advertiser_effects,
            combo_effects,
        }
    }

    /// Generate `world-model-v1` tables directly from a [`Marketplace`].
    pub fn from_marketplace(marketplace: &Marketplace, seed: u64) -> Self {
        Self::from_categories_and_advertisers(&marketplace.categories, &marketplace.advertisers, seed)
    }

    /// Generate `world-model-v1` tables from category IDs alone (grouping every 10 categories into
    /// synthetic retail groups when full marketplace metadata is unavailable).
    pub fn from_category_ids(category_ids: &[String], seed: u64) -> Self {
        let synthetic_categories: Vec<Category> = category_ids
            .iter()
            .enumerate()
            .map(|(idx, id)| Category {
                id: id.clone(),
                group: format!("group-{:02}", (idx / 10) + 1),
                name: id.clone(),
            })
            .collect();
        Self::from_categories_and_advertisers(&synthetic_categories, &[], seed)
    }

    /// Inspect the decomposed static shift and noise std-dev for a `(category_id, advertiser_id)` combo.
    pub fn combo_profile(&self, category_id: &str, advertiser_id: &str) -> ComboNoiseProfile {
        let group = self
            .category_to_group
            .get(category_id)
            .cloned()
            .unwrap_or_else(|| "unknown".to_owned());
        let g = self
            .group_effects
            .get(&group)
            .copied()
            .unwrap_or(EffectPair {
                shift: 0.0,
                noise_std: 0.0,
            });
        let c = self
            .category_effects
            .get(category_id)
            .copied()
            .unwrap_or(EffectPair {
                shift: 0.0,
                noise_std: 0.0,
            });
        let a = self
            .advertiser_effects
            .get(advertiser_id)
            .copied()
            .unwrap_or(EffectPair {
                shift: 0.0,
                noise_std: 0.0,
            });
        let ac = self
            .combo_effects
            .get(advertiser_id)
            .and_then(|cats| cats.get(category_id))
            .copied()
            .unwrap_or(EffectPair {
                shift: 0.0,
                noise_std: 0.0,
            });

        let total_shift = g.shift + c.shift + a.shift + ac.shift;
        let total_noise_std = (g.noise_std * g.noise_std
            + c.noise_std * c.noise_std
            + a.noise_std * a.noise_std
            + ac.noise_std * ac.noise_std)
            .sqrt();

        ComboNoiseProfile {
            group,
            category_id: category_id.to_owned(),
            advertiser_id: advertiser_id.to_owned(),
            group_shift: g.shift,
            category_shift: c.shift,
            advertiser_shift: a.shift,
            combo_shift: ac.shift,
            total_shift,
            group_noise_std: g.noise_std,
            category_noise_std: c.noise_std,
            advertiser_noise_std: a.noise_std,
            combo_noise_std: ac.noise_std,
            total_noise_std,
        }
    }

    #[inline]
    fn combined_effect(&self, category_id: &str, advertiser_id: &str) -> EffectPair {
        let mut shift = 0.0;
        let mut noise_var = 0.0;

        if let Some(group) = self.category_to_group.get(category_id)
            && let Some(e) = self.group_effects.get(group)
        {
            shift += e.shift;
            noise_var += e.noise_std * e.noise_std;
        }
        if let Some(e) = self.category_effects.get(category_id) {
            shift += e.shift;
            noise_var += e.noise_std * e.noise_std;
        }
        if !advertiser_id.is_empty() {
            if let Some(e) = self.advertiser_effects.get(advertiser_id) {
                shift += e.shift;
                noise_var += e.noise_std * e.noise_std;
            }
            if let Some(adv_combos) = self.combo_effects.get(advertiser_id)
                && let Some(e) = adv_combos.get(category_id)
            {
                shift += e.shift;
                noise_var += e.noise_std * e.noise_std;
            }
        }

        EffectPair {
            shift,
            noise_std: noise_var.sqrt(),
        }
    }
}

fn invalid(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidInput, message.into())
}

#[inline]
fn logit(p: f64) -> f64 {
    let clamped = p.clamp(1e-9, 1.0 - 1e-9);
    (clamped / (1.0 - clamped)).ln()
}

#[inline]
fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    }
}

#[inline]
fn sample_standard_normal(rng: &mut impl Rng) -> f64 {
    let u1 = (1.0 - rng.random::<f64>()).max(f64::MIN_POSITIVE);
    let u2 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// User activity oracle modeling whether a visiting shopper clicks a served ad.
///
/// Owns a time-varying [`UserPreferenceModel`] (initial preferences on `PREFERENCE_RNG_STREAM`,
/// daily 50% preference-distribution perturbations on `PREFERENCE_DRIFT_RNG_STREAM`) and uses a
/// dedicated ChaCha8 RNG stream (`CLICK_RNG_STREAM`) independent from visit generation
/// (`RNG_STREAM`), world-model parameter generation (`WORLD_MODEL_RNG_STREAM`), and ad-server
/// ranking (Stream 0).
///
/// - Under [`WorldModel::V0`], an ad in one of the user's preferred categories clicks with
///   probability `max_click_probability` (default `4%`), and `0%` otherwise.
/// - Under [`WorldModel::V1`], each retail group, category, and `(advertiser, category)` combo
///   has a seeded static logit shift and noise std-dev; every impression draws fresh Gaussian
///   logit noise scaled by that combo's noise level, and non-preferred categories have a noisy
///   non-zero background CTR (`V1_NON_PREFERRED_BASE_CTR` = `0.2%`).
pub struct UserActivityOracle {
    preference_model: UserPreferenceModel,
    max_click_probability: f64,
    weekend_ctr_drop_rate: f64,
    current_weekday: Weekday,
    world_model: WorldModel,
    v1_params: Option<WorldModelV1Params>,
    click_seed: u64,
    rng: ChaCha8Rng,
}

impl UserActivityOracle {
    /// Construct a new [`UserActivityOracle`] under [`WorldModel::V0`] with
    /// [`MAX_CLICK_PROBABILITY`] (`4%` preferred / `0%` else) and [`DEFAULT_WEEKEND_CTR_DROP_RATE`].
    pub fn new(profiles: Vec<UserPreferenceProfile>, seed: u64) -> Result<Self, Error> {
        Self::with_max_click_probability(profiles, seed, MAX_CLICK_PROBABILITY)
    }

    /// Construct a new [`UserActivityOracle`] under [`WorldModel::V0`] with an explicit
    /// preferred-category click probability.
    pub fn with_max_click_probability(
        profiles: Vec<UserPreferenceProfile>,
        seed: u64,
        max_click_probability: f64,
    ) -> Result<Self, Error> {
        Self::with_world_model(profiles, seed, max_click_probability, WorldModel::V0, None)
    }

    /// Construct a new [`UserActivityOracle`] with an explicit [`WorldModel`] and optional
    /// precomputed [`WorldModelV1Params`].
    pub fn with_world_model(
        profiles: Vec<UserPreferenceProfile>,
        seed: u64,
        max_click_probability: f64,
        world_model: WorldModel,
        v1_params: Option<WorldModelV1Params>,
    ) -> Result<Self, Error> {
        let preference_model = UserPreferenceModel::new(
            profiles,
            Vec::new(),
            seed,
            world_model.default_preference_drift(),
        )?;
        Self::with_preference_model(
            preference_model,
            seed,
            max_click_probability,
            world_model,
            v1_params,
        )
    }

    /// Construct a new [`UserActivityOracle`] backed by a caller-supplied [`UserPreferenceModel`].
    pub fn with_preference_model(
        preference_model: UserPreferenceModel,
        click_seed: u64,
        max_click_probability: f64,
        world_model: WorldModel,
        v1_params: Option<WorldModelV1Params>,
    ) -> Result<Self, Error> {
        if !max_click_probability.is_finite() || !(0.0..=1.0).contains(&max_click_probability) {
            return Err(invalid(
                "max_click_probability must be finite and within [0.0, 1.0]",
            ));
        }

        let resolved_v1_params = match world_model {
            WorldModel::V0 => None,
            WorldModel::V1 | WorldModel::V2 => Some(v1_params.unwrap_or_else(|| {
                let mut cats: Vec<String> = preference_model
                    .profiles()
                    .iter()
                    .flat_map(|p| p.preferred_category_ids.iter().cloned())
                    .collect();
                cats.sort();
                cats.dedup();
                WorldModelV1Params::from_category_ids(&cats, click_seed)
            })),
        };

        let mut rng = ChaCha8Rng::seed_from_u64(click_seed);
        rng.set_stream(CLICK_RNG_STREAM);

        Ok(Self {
            preference_model,
            max_click_probability,
            weekend_ctr_drop_rate: DEFAULT_WEEKEND_CTR_DROP_RATE,
            current_weekday: Weekday::from_sim_day(1),
            world_model,
            v1_params: resolved_v1_params,
            click_seed,
            rng,
        })
    }

    /// Configure the fractional CTR mean reduction applied on weekends (`[0.0, 1.0]`).
    pub fn with_weekend_ctr_drop_rate(
        mut self,
        weekend_ctr_drop_rate: f64,
    ) -> Result<Self, Error> {
        if !weekend_ctr_drop_rate.is_finite() || !(0.0..=1.0).contains(&weekend_ctr_drop_rate) {
            return Err(invalid(
                "weekend_ctr_drop_rate must be finite and within [0.0, 1.0]",
            ));
        }
        self.weekend_ctr_drop_rate = weekend_ctr_drop_rate;
        Ok(self)
    }

    /// Configure the daily preference-distribution perturbation parameters.
    pub fn with_preference_drift(
        mut self,
        drift_config: PreferenceDriftConfig,
    ) -> Result<Self, Error> {
        self.preference_model = self.preference_model.with_drift_config(drift_config)?;
        Ok(self)
    }

    /// Generate visitor preferred categories from `user_ids` and `category_ids` and build a
    /// [`UserActivityOracle`] under [`WorldModel::V0`].
    pub fn from_ids(
        user_ids: &[String],
        category_ids: &[String],
        preference_seed: u64,
        click_seed: u64,
        max_click_probability: f64,
    ) -> Result<Self, Error> {
        let preference_model = UserPreferenceModel::from_ids(
            user_ids,
            category_ids,
            preference_seed,
            WorldModel::V0.default_preference_drift(),
        )?;
        Self::with_preference_model(
            preference_model,
            click_seed,
            max_click_probability,
            WorldModel::V0,
            None,
        )
    }

    /// Build a [`UserActivityOracle`] directly from a [`Marketplace`] using the requested
    /// [`WorldModel`]. When [`WorldModel::V1`] or [`WorldModel::V2`] is selected, hierarchical
    /// shift and noise tables are seeded from `preference_seed` across all retail groups,
    /// categories, and advertisers. Daily preference drift is enabled only for [`WorldModel::V2`].
    pub fn from_marketplace(
        marketplace: &Marketplace,
        preference_seed: u64,
        click_seed: u64,
        max_click_probability: f64,
        world_model: WorldModel,
    ) -> Result<Self, Error> {
        let user_ids: Vec<String> = marketplace.users.iter().map(|u| u.id.clone()).collect();
        let category_ids: Vec<String> = marketplace
            .categories
            .iter()
            .map(|c| c.id.clone())
            .collect();
        let preference_model = UserPreferenceModel::from_ids(
            &user_ids,
            &category_ids,
            preference_seed,
            world_model.default_preference_drift(),
        )?;
        let v1_params = match world_model {
            WorldModel::V0 => None,
            WorldModel::V1 | WorldModel::V2 => Some(WorldModelV1Params::from_marketplace(
                marketplace,
                preference_seed,
            )),
        };
        Self::with_preference_model(
            preference_model,
            click_seed,
            max_click_probability,
            world_model,
            v1_params,
        )
    }

    /// Update the oracle's active simulation day (1-based), setting its [`Weekday`] context and
    /// advancing [`UserPreferenceModel`] (perturbing preferences with 50% daily probability under
    /// [`WorldModel::V2`]; static under [`WorldModel::V0`] and [`WorldModel::V1`]).
    #[inline]
    pub fn set_day(&mut self, day: usize) {
        self.current_weekday = Weekday::from_sim_day(day);
        self.preference_model.set_day(day);
    }

    /// Explicitly set the oracle's active [`Weekday`] context.
    #[inline]
    pub fn set_weekday(&mut self, weekday: Weekday) {
        self.current_weekday = weekday;
    }

    /// Active [`Weekday`] currently governing weekend CTR scaling.
    #[inline]
    pub fn current_weekday(&self) -> Weekday {
        self.current_weekday
    }

    /// Configured fractional CTR mean reduction applied on weekends (default `0.20` = 20% lower).
    #[inline]
    pub fn weekend_ctr_drop_rate(&self) -> f64 {
        self.weekend_ctr_drop_rate
    }

    /// Multiplicative CTR factor for `weekday` (`1.0 - weekend_ctr_drop_rate` on Sat/Sun, `1.0` otherwise).
    #[inline]
    pub fn ctr_multiplier_for_weekday(&self, weekday: Weekday) -> f64 {
        if weekday.is_weekend() {
            1.0 - self.weekend_ctr_drop_rate
        } else {
            1.0
        }
    }

    /// Active multiplicative CTR factor for the oracle's current [`Weekday`].
    #[inline]
    pub fn current_ctr_multiplier(&self) -> f64 {
        self.ctr_multiplier_for_weekday(self.current_weekday)
    }

    /// Active [`WorldModel`] governing this oracle.
    pub fn world_model(&self) -> WorldModel {
        self.world_model
    }

    /// Borrow the underlying time-varying [`UserPreferenceModel`].
    pub fn preference_model(&self) -> &UserPreferenceModel {
        &self.preference_model
    }

    /// Inspect the `world-model-v1` shift and noise breakdown for `(category_id, advertiser_id)`,
    /// or `None` when running under [`WorldModel::V0`].
    pub fn combo_noise_profile(
        &self,
        category_id: &str,
        advertiser_id: &str,
    ) -> Option<ComboNoiseProfile> {
        self.v1_params
            .as_ref()
            .map(|params| params.combo_profile(category_id, advertiser_id))
    }

    /// All visitor preference profiles currently active in this oracle.
    pub fn preferences(&self) -> &[UserPreferenceProfile] {
        self.preference_model.profiles()
    }

    /// Preferred category IDs for `user_id` on the oracle's active day.
    pub fn preferred_categories(&self, user_id: &str) -> Result<&[String], Error> {
        self.preference_model.preferred_categories(user_id)
    }

    /// Configured base click probability for ads in a user's preferred category.
    pub fn max_click_probability(&self) -> f64 {
        self.max_click_probability
    }

    /// Deterministic base/median click probability for `user_id` on an ad in `category_id`
    /// (without advertiser-specific shift).
    pub fn click_probability(&self, user_id: &str, category_id: &str) -> Result<f64, Error> {
        self.click_probability_for_ad(user_id, category_id, "")
    }

    /// Deterministic base/median click probability for `user_id` on an ad from `advertiser_id`
    /// in `category_id` (before per-impression stochastic noise under [`WorldModel::V1`]).
    pub fn click_probability_for_ad(
        &self,
        user_id: &str,
        category_id: &str,
        advertiser_id: &str,
    ) -> Result<f64, Error> {
        let idx = self
            .preference_model
            .user_index(user_id)
            .ok_or_else(|| invalid(format!("unknown user ID {user_id}")))?;
        Ok(self.median_click_probability_for_index(idx, category_id, advertiser_id))
    }

    /// Sample whether `user_id` clicks an ad in `category_id` using this oracle's isolated click
    /// RNG stream (with empty advertiser context).
    pub fn evaluate_click(&mut self, user_id: &str, category_id: &str) -> Result<bool, Error> {
        self.evaluate_ad_click(user_id, category_id, "")
    }

    /// Sample whether `user_id` clicks an ad from `advertiser_id` in `category_id` using this
    /// oracle's isolated click RNG stream.
    pub fn evaluate_ad_click(
        &mut self,
        user_id: &str,
        category_id: &str,
        advertiser_id: &str,
    ) -> Result<bool, Error> {
        let idx = self
            .preference_model
            .user_index(user_id)
            .ok_or_else(|| invalid(format!("unknown user ID {user_id}")))?;
        Ok(self.evaluate_click_for_index(idx, category_id, advertiser_id))
    }

    /// Sample whether `user_id` clicks catalog `item` via [`score_preference`] (under `V0`) or
    /// the active world model.
    pub fn evaluate_item_click(&mut self, user_id: &str, item: &Item) -> Result<bool, Error> {
        let idx = self
            .preference_model
            .user_index(user_id)
            .ok_or_else(|| invalid(format!("unknown user ID {user_id}")))?;
        match self.world_model {
            WorldModel::V0 => {
                let score = self.preference_model.score_item_for_index(idx, item);
                let prob = self.max_click_probability * score * self.current_ctr_multiplier();
                Ok(self.rng.random_bool(prob))
            }
            WorldModel::V1 | WorldModel::V2 => Ok(self.evaluate_click_for_index(idx, &item.category_id, "")),
        }
    }

    pub(crate) fn user_count(&self) -> usize {
        self.preference_model.user_count()
    }

    pub(crate) fn user_id(&self, idx: usize) -> &str {
        self.preference_model.user_id(idx)
    }

    fn is_preferred(&self, idx: usize, category_id: &str) -> bool {
        self.preference_model.is_preferred(idx, category_id)
    }

    fn v1_base_probability(&self, preferred: bool) -> f64 {
        if self.max_click_probability <= 0.0 {
            return 0.0;
        }
        if preferred {
            self.max_click_probability
        } else {
            (V1_NON_PREFERRED_BASE_CTR * (self.max_click_probability / MAX_CLICK_PROBABILITY))
                .clamp(0.0, 1.0)
        }
    }

    fn median_click_probability_for_index(
        &self,
        idx: usize,
        category_id: &str,
        advertiser_id: &str,
    ) -> f64 {
        let preferred = self.is_preferred(idx, category_id);
        let ctr_mult = self.current_ctr_multiplier();
        if ctr_mult <= 0.0 {
            return 0.0;
        }
        let weekday_prob = match self.world_model {
            WorldModel::V0 => {
                if preferred {
                    self.max_click_probability
                } else {
                    0.0
                }
            }
            WorldModel::V1 | WorldModel::V2 => {
                let base_p = self.v1_base_probability(preferred);
                if base_p <= 0.0 {
                    return 0.0;
                }
                if base_p >= 1.0 {
                    1.0
                } else {
                    let effect = self
                        .v1_params
                        .as_ref()
                        .map(|p| p.combined_effect(category_id, advertiser_id))
                        .unwrap_or(EffectPair {
                            shift: 0.0,
                            noise_std: 0.0,
                        });
                    sigmoid(logit(base_p) + effect.shift)
                }
            }
        };
        (weekday_prob * ctr_mult).clamp(0.0, 1.0)
    }

    /// Sample the per-impression click probability (with stochastic noise applied under
    /// [`WorldModel::V1`]) for testing and diagnostics.
    pub fn sample_impression_click_probability(
        &mut self,
        user_id: &str,
        category_id: &str,
        advertiser_id: &str,
    ) -> Result<f64, Error> {
        let idx = self
            .preference_model
            .user_index(user_id)
            .ok_or_else(|| invalid(format!("unknown user ID {user_id}")))?;
        Ok(self.draw_impression_probability(idx, category_id, advertiser_id))
    }

    /// Return a freshly initialized ChaCha8 RNG keyed for this oracle's click stream
    /// (`CLICK_RNG_STREAM`), suitable for deterministic per-request `set_word_pos` seeking
    /// across worker threads.
    #[inline]
    pub fn click_rng_base(&self) -> ChaCha8Rng {
        let mut rng = ChaCha8Rng::seed_from_u64(self.click_seed);
        rng.set_stream(CLICK_RNG_STREAM);
        rng
    }

    #[inline]
    fn draw_impression_probability_with_rng(
        &self,
        idx: usize,
        category_id: &str,
        advertiser_id: &str,
        rng: &mut ChaCha8Rng,
    ) -> f64 {
        let ctr_mult = self.current_ctr_multiplier();
        if ctr_mult <= 0.0 {
            return 0.0;
        }
        let preferred = self.is_preferred(idx, category_id);
        let weekday_prob = match self.world_model {
            WorldModel::V0 => {
                if preferred {
                    self.max_click_probability
                } else {
                    0.0
                }
            }
            WorldModel::V1 | WorldModel::V2 => {
                let base_p = self.v1_base_probability(preferred);
                if base_p <= 0.0 {
                    return 0.0;
                }
                if base_p >= 1.0 {
                    1.0
                } else {
                    let effect = self
                        .v1_params
                        .as_ref()
                        .map(|p| p.combined_effect(category_id, advertiser_id))
                        .unwrap_or(EffectPair {
                            shift: 0.0,
                            noise_std: 0.0,
                        });
                    let eps = sample_standard_normal(rng);
                    sigmoid(logit(base_p) + effect.shift + effect.noise_std * eps)
                }
            }
        };
        (weekday_prob * ctr_mult).clamp(0.0, 1.0)
    }

    #[inline]
    fn draw_impression_probability(
        &mut self,
        idx: usize,
        category_id: &str,
        advertiser_id: &str,
    ) -> f64 {
        let ctr_mult = self.current_ctr_multiplier();
        if ctr_mult <= 0.0 {
            return 0.0;
        }
        let preferred = self.is_preferred(idx, category_id);
        let weekday_prob = match self.world_model {
            WorldModel::V0 => {
                if preferred {
                    self.max_click_probability
                } else {
                    0.0
                }
            }
            WorldModel::V1 | WorldModel::V2 => {
                let base_p = self.v1_base_probability(preferred);
                if base_p <= 0.0 {
                    return 0.0;
                }
                if base_p >= 1.0 {
                    1.0
                } else {
                    let effect = self
                        .v1_params
                        .as_ref()
                        .map(|p| p.combined_effect(category_id, advertiser_id))
                        .unwrap_or(EffectPair {
                            shift: 0.0,
                            noise_std: 0.0,
                        });
                    let eps = sample_standard_normal(&mut self.rng);
                    sigmoid(logit(base_p) + effect.shift + effect.noise_std * eps)
                }
            }
        };
        (weekday_prob * ctr_mult).clamp(0.0, 1.0)
    }

    /// Read-only thread-safe click evaluation using an explicit caller-provided RNG (used by
    /// parallel batch workers).
    #[inline]
    pub fn evaluate_click_with_rng(
        &self,
        idx: usize,
        category_id: &str,
        advertiser_id: &str,
        rng: &mut ChaCha8Rng,
    ) -> bool {
        let prob = self.draw_impression_probability_with_rng(idx, category_id, advertiser_id, rng);
        if prob <= 0.0 {
            false
        } else {
            rng.random_bool(prob)
        }
    }

    /// Read-only thread-safe click evaluation seeking `rng` to `word_pos` lazily only when a
    /// random draw is actually required (avoids flushing ChaCha8 state on 0%-CTR non-preferred
    /// impressions under [`WorldModel::V0`]).
    #[inline]
    pub fn evaluate_click_at_word_pos(
        &self,
        idx: usize,
        category_id: &str,
        advertiser_id: &str,
        word_pos: u128,
        rng: &mut ChaCha8Rng,
    ) -> bool {
        match self.world_model {
            WorldModel::V0 => {
                let prob = self.max_click_probability * self.current_ctr_multiplier();
                if prob <= 0.0 || !self.is_preferred(idx, category_id) {
                    return false;
                }
                rng.set_word_pos(word_pos);
                rng.random_bool(prob)
            }
            WorldModel::V1 | WorldModel::V2 => {
                rng.set_word_pos(word_pos);
                self.evaluate_click_with_rng(idx, category_id, advertiser_id, rng)
            }
        }
    }

    pub(crate) fn evaluate_click_for_index(
        &mut self,
        idx: usize,
        category_id: &str,
        advertiser_id: &str,
    ) -> bool {
        let prob = self.draw_impression_probability(idx, category_id, advertiser_id);
        self.rng.random_bool(prob)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::str::FromStr;

    use crate::marketplace::{Item, generate_marketplace};
    use crate::timestamp::Weekday;
    use crate::user_activity_oracle::{
        CLICK_RNG_STREAM, DEFAULT_DAILY_PERTURBATION_PROBABILITY, DEFAULT_WEEKEND_CTR_DROP_RATE,
        DEFAULT_WORLD_MODEL, INTEREST_COUNT, MAX_CLICK_PROBABILITY, PREFERENCE_DRIFT_RNG_STREAM,
        PREFERENCE_RNG_STREAM, UserActivityOracle, UserPreferenceProfile,
        V1_NON_PREFERRED_BASE_CTR, WORLD_MODEL_RNG_STREAM, WorldModel, generate_user_preferences,
        score_preference, user_activity_oracle_spec,
    };

    #[test]
    fn world_model_parsing_display_and_json_round_trip() {
        for (raw, expected) in [
            ("v0", WorldModel::V0),
            ("V0", WorldModel::V0),
            ("world-model-v0", WorldModel::V0),
            ("world-model v0", WorldModel::V0),
            ("v1", WorldModel::V1),
            ("V1", WorldModel::V1),
            ("world-model-v1", WorldModel::V1),
            ("world-model v1", WorldModel::V1),
            ("v2", WorldModel::V2),
            ("V2", WorldModel::V2),
            ("world-model-v2", WorldModel::V2),
            ("world-model v2", WorldModel::V2),
            ("drift", WorldModel::V2),
        ] {
            assert_eq!(WorldModel::from_str(raw).unwrap(), expected);
        }
        assert!(WorldModel::from_str("v99").is_err());
        assert_eq!(WorldModel::V0.to_string(), "world-model-v0");
        assert_eq!(WorldModel::V1.to_string(), "world-model-v1");
        assert_eq!(WorldModel::V2.to_string(), "world-model-v2");
        assert!(!WorldModel::V0.has_preference_drift());
        assert!(!WorldModel::V1.has_preference_drift());
        assert!(WorldModel::V2.has_preference_drift());
        assert_eq!(WorldModel::default(), DEFAULT_WORLD_MODEL);

        for wm in WorldModel::all() {
            let json = serde_json::to_string(wm).unwrap();
            let parsed: WorldModel = serde_json::from_str(&json).unwrap();
            assert_eq!(parsed, *wm);
        }
        assert_eq!(
            serde_json::from_str::<WorldModel>("\"v1\"").unwrap(),
            WorldModel::V1
        );
        assert_eq!(
            serde_json::from_str::<WorldModel>("\"v2\"").unwrap(),
            WorldModel::V2
        );
    }

    #[test]
    fn generates_unique_five_category_preferences_per_user_and_scores_by_category() {
        let mp = generate_marketplace(42);
        let user_ids: Vec<String> = mp.users.iter().map(|u| u.id.clone()).collect();
        let category_ids: Vec<String> = mp.categories.iter().map(|c| c.id.clone()).collect();
        let valid_categories: HashSet<&str> = category_ids.iter().map(String::as_str).collect();

        let prefs_a = generate_user_preferences(&user_ids, &category_ids, 42).unwrap();
        let prefs_b = generate_user_preferences(&user_ids, &category_ids, 42).unwrap();
        let prefs_c = generate_user_preferences(&user_ids, &category_ids, 99).unwrap();

        assert_eq!(prefs_a, prefs_b);
        assert_ne!(prefs_a, prefs_c);
        assert_eq!(prefs_a.len(), user_ids.len());

        let mut unique_sets = HashSet::new();
        for profile in &prefs_a {
            assert_eq!(profile.preferred_category_ids.len(), INTEREST_COUNT);
            let distinct: HashSet<&str> = profile
                .preferred_category_ids
                .iter()
                .map(String::as_str)
                .collect();
            assert_eq!(distinct.len(), INTEREST_COUNT);
            assert!(distinct.iter().all(|c| valid_categories.contains(c)));
            assert!(unique_sets.insert(profile.preferred_category_ids.clone()));
        }

        let reader = UserPreferenceProfile {
            user_id: "user-0001".into(),
            preferred_category_ids: vec!["books".into()],
        };
        let book = Item {
            id: "catalog-0001".into(),
            category_id: "books".into(),
            name: "Book".into(),
            price_cents: 1_000,
        };
        let game = Item {
            id: "catalog-0002".into(),
            category_id: "games".into(),
            name: "Game".into(),
            price_cents: 1_000,
        };
        assert_eq!(score_preference(&reader, &book), 1.0);
        assert_eq!(score_preference(&reader, &game), 0.0);
    }

    #[test]
    fn user_activity_oracle_v0_clicks_only_preferred_categories_and_is_deterministic() {
        let profiles = vec![UserPreferenceProfile {
            user_id: "user-0001".to_owned(),
            preferred_category_ids: vec!["category-001".to_owned()],
        }];

        let mut oracle_a = UserActivityOracle::new(profiles.clone(), 42).unwrap();
        let mut oracle_b = UserActivityOracle::new(profiles, 42).unwrap();
        assert_eq!(oracle_a.world_model(), WorldModel::V0);
        assert!(
            oracle_a
                .combo_noise_profile("category-001", "advertiser-01")
                .is_none()
        );
        assert_eq!(
            oracle_a
                .click_probability("user-0001", "category-001")
                .unwrap(),
            MAX_CLICK_PROBABILITY
        );
        assert_eq!(
            oracle_a
                .click_probability("user-0001", "category-099")
                .unwrap(),
            0.0
        );

        let mut pref_clicks_a = 0u64;
        let mut pref_clicks_b = 0u64;
        for _ in 0..5_000 {
            assert!(!oracle_a.evaluate_click("user-0001", "category-099").unwrap());
            assert!(!oracle_b.evaluate_click("user-0001", "category-099").unwrap());
            let ca = oracle_a.evaluate_click("user-0001", "category-001").unwrap();
            let cb = oracle_b.evaluate_click("user-0001", "category-001").unwrap();
            assert_eq!(ca, cb);
            if ca {
                pref_clicks_a += 1;
            }
            if cb {
                pref_clicks_b += 1;
            }
        }
        assert_eq!(pref_clicks_a, pref_clicks_b);
        assert!(
            (130..=270).contains(&pref_clicks_a),
            "expected ~200 clicks at 4% over 5,000 draws, got {pref_clicks_a}"
        );
    }

    #[test]
    fn world_model_v1_varies_shifts_and_noise_across_groups_categories_and_advertisers() {
        let mp = generate_marketplace(42);
        let mut oracle_a = UserActivityOracle::from_marketplace(
            &mp,
            42,
            42,
            MAX_CLICK_PROBABILITY,
            WorldModel::V1,
        )
        .unwrap();
        let mut oracle_b = UserActivityOracle::from_marketplace(
            &mp,
            42,
            42,
            MAX_CLICK_PROBABILITY,
            WorldModel::V1,
        )
        .unwrap();
        let oracle_diff_seed = UserActivityOracle::from_marketplace(
            &mp,
            99,
            99,
            MAX_CLICK_PROBABILITY,
            WorldModel::V1,
        )
        .unwrap();

        assert_eq!(oracle_a.world_model(), WorldModel::V1);

        // Two advertisers in the same specialty (Electronics: advertiser-01 and advertiser-11)
        // share category-001 (Phones), while advertiser-02 is in Home (category-011).
        let p_elec_a1_c1 = oracle_a
            .combo_noise_profile("category-001", "advertiser-01")
            .unwrap();
        let p_elec_a11_c1 = oracle_a
            .combo_noise_profile("category-001", "advertiser-11")
            .unwrap();
        let p_elec_a1_c2 = oracle_a
            .combo_noise_profile("category-002", "advertiser-01")
            .unwrap();
        let p_home_a2_c11 = oracle_a
            .combo_noise_profile("category-011", "advertiser-02")
            .unwrap();

        // Same retail group shares group effect; different retail groups differ.
        assert_eq!(p_elec_a1_c1.group, "Electronics");
        assert_eq!(p_home_a2_c11.group, "Home");
        assert_eq!(p_elec_a1_c1.group_shift, p_elec_a1_c2.group_shift);
        assert_eq!(p_elec_a1_c1.group_noise_std, p_elec_a1_c2.group_noise_std);
        assert_ne!(p_elec_a1_c1.group_shift, p_home_a2_c11.group_shift);
        assert_ne!(p_elec_a1_c1.group_noise_std, p_home_a2_c11.group_noise_std);

        // Same category across different advertisers shares category effect, but advertiser + combo differ.
        assert_eq!(p_elec_a1_c1.category_shift, p_elec_a11_c1.category_shift);
        assert_ne!(p_elec_a1_c1.advertiser_shift, p_elec_a11_c1.advertiser_shift);
        assert_ne!(p_elec_a1_c1.combo_shift, p_elec_a11_c1.combo_shift);
        assert_ne!(p_elec_a1_c1.total_noise_std, p_elec_a11_c1.total_noise_std);

        // Same advertiser across different categories shares advertiser effect, but category + combo differ.
        assert_eq!(p_elec_a1_c1.advertiser_shift, p_elec_a1_c2.advertiser_shift);
        assert_ne!(p_elec_a1_c1.category_shift, p_elec_a1_c2.category_shift);
        assert_ne!(p_elec_a1_c1.combo_shift, p_elec_a1_c2.combo_shift);

        // Different seed produces different noise profile.
        let p_other_seed = oracle_diff_seed
            .combo_noise_profile("category-001", "advertiser-01")
            .unwrap();
        assert_ne!(p_elec_a1_c1.total_shift, p_other_seed.total_shift);
        assert_ne!(p_elec_a1_c1.total_noise_std, p_other_seed.total_noise_std);

        // Per-impression stochastic noise produces varying probabilities for the same (user, cat, adv)
        // and is deterministic across identical seeds.
        let pref_cat = oracle_a
            .preferred_categories("user-0001")
            .unwrap()[0]
            .clone();
        let non_pref_cat = mp
            .categories
            .iter()
            .find(|c| {
                !oracle_a
                    .preferred_categories("user-0001")
                    .unwrap()
                    .contains(&c.id)
            })
            .unwrap()
            .id
            .clone();
        let pref_adv = mp
            .advertisers
            .iter()
            .find(|a| a.catalog.iter().any(|it| it.category_id == pref_cat))
            .unwrap()
            .id
            .clone();
        let non_pref_adv = mp
            .advertisers
            .iter()
            .find(|a| a.catalog.iter().any(|it| it.category_id == non_pref_cat))
            .unwrap()
            .id
            .clone();

        let mut sampled_probs = Vec::with_capacity(200);
        for _ in 0..200 {
            let pa = oracle_a
                .sample_impression_click_probability("user-0001", &pref_cat, &pref_adv)
                .unwrap();
            let pb = oracle_b
                .sample_impression_click_probability("user-0001", &pref_cat, &pref_adv)
                .unwrap();
            assert_eq!(pa, pb);
            assert!(pa > 0.0 && pa < 1.0);
            sampled_probs.push(pa);
        }
        let min_p = sampled_probs.iter().copied().fold(f64::INFINITY, f64::min);
        let max_p = sampled_probs
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            max_p - min_p > 0.005,
            "per-impression noise must vary click probabilities across impressions (min={min_p}, max={max_p})"
        );

        // Non-preferred categories have non-zero noisy CTR, still significantly below preferred CTR.
        let pref_median = oracle_a
            .click_probability_for_ad("user-0001", &pref_cat, &pref_adv)
            .unwrap();
        let non_pref_median = oracle_a
            .click_probability_for_ad("user-0001", &non_pref_cat, &non_pref_adv)
            .unwrap();
        assert!(non_pref_median > 0.0 && non_pref_median < pref_median);

        let mut non_pref_clicks = 0u64;
        let mut pref_clicks = 0u64;
        for _ in 0..10_000 {
            if oracle_a
                .evaluate_ad_click("user-0001", &non_pref_cat, &non_pref_adv)
                .unwrap()
            {
                non_pref_clicks += 1;
            }
            if oracle_a
                .evaluate_ad_click("user-0001", &pref_cat, &pref_adv)
                .unwrap()
            {
                pref_clicks += 1;
            }
        }
        assert!(
            non_pref_clicks > 0,
            "world-model-v1 must allow non-zero noisy clicks on non-preferred categories"
        );
        assert!(
            pref_clicks > non_pref_clicks * 2,
            "preferred clicks ({pref_clicks}) should substantially exceed non-preferred clicks ({non_pref_clicks})"
        );

        // Zero max_click_probability still produces strictly zero clicks under v1.
        let mut zero_oracle =
            UserActivityOracle::from_marketplace(&mp, 42, 42, 0.0, WorldModel::V1).unwrap();
        for _ in 0..500 {
            assert!(
                !zero_oracle
                    .evaluate_ad_click("user-0001", &pref_cat, &pref_adv)
                    .unwrap()
            );
            assert!(
                !zero_oracle
                    .evaluate_ad_click("user-0001", &non_pref_cat, &non_pref_adv)
                    .unwrap()
            );
        }
    }

    #[test]
    fn weekend_lowers_ctr_means_by_configured_fraction_for_v0_and_v1() {
        let mp = generate_marketplace(42);
        let mut oracle_v0 = UserActivityOracle::from_marketplace(
            &mp,
            42,
            42,
            MAX_CLICK_PROBABILITY,
            WorldModel::V0,
        )
        .unwrap();
        let mut oracle_v1 = UserActivityOracle::from_marketplace(
            &mp,
            42,
            42,
            MAX_CLICK_PROBABILITY,
            WorldModel::V1,
        )
        .unwrap();

        let pref_cat = oracle_v0.preferred_categories("user-0001").unwrap()[0].clone();
        let adv = mp.advertisers[0].id.clone();

        // Day 1 (Thursday) = weekday (1.0x), Day 3 (Saturday) = weekend (0.80x).
        oracle_v0.set_day(1);
        let v0_wkday = oracle_v0
            .click_probability_for_ad("user-0001", &pref_cat, &adv)
            .unwrap();
        oracle_v0.set_day(3);
        let v0_wknd = oracle_v0
            .click_probability_for_ad("user-0001", &pref_cat, &adv)
            .unwrap();
        assert!((v0_wkday - MAX_CLICK_PROBABILITY).abs() < 1e-12);
        assert!(
            (v0_wknd - MAX_CLICK_PROBABILITY * (1.0 - DEFAULT_WEEKEND_CTR_DROP_RATE)).abs() < 1e-12
        );

        oracle_v1.set_weekday(Weekday::Thursday);
        let v1_wkday = oracle_v1
            .click_probability_for_ad("user-0001", &pref_cat, &adv)
            .unwrap();
        oracle_v1.set_weekday(Weekday::Sunday);
        let v1_wknd = oracle_v1
            .click_probability_for_ad("user-0001", &pref_cat, &adv)
            .unwrap();
        assert!(
            (v1_wknd - v1_wkday * (1.0 - DEFAULT_WEEKEND_CTR_DROP_RATE)).abs() < 1e-12,
            "v1 weekend CTR ({v1_wknd}) must equal 0.80 * weekday CTR ({v1_wkday})"
        );
    }

    #[test]
    fn preference_drift_applies_only_to_world_model_v2() {
        let mp = generate_marketplace(42);
        let mut oracle_v0 = UserActivityOracle::from_marketplace(
            &mp,
            42,
            42,
            MAX_CLICK_PROBABILITY,
            WorldModel::V0,
        )
        .unwrap();
        let mut oracle_v1 = UserActivityOracle::from_marketplace(
            &mp,
            42,
            42,
            MAX_CLICK_PROBABILITY,
            WorldModel::V1,
        )
        .unwrap();
        let mut oracle_v2 = UserActivityOracle::from_marketplace(
            &mp,
            42,
            42,
            MAX_CLICK_PROBABILITY,
            WorldModel::V2,
        )
        .unwrap();

        assert_eq!(
            oracle_v0.preference_model().drift_config(),
            crate::user_preferences::PreferenceDriftConfig::static_preferences()
        );
        assert_eq!(
            oracle_v1.preference_model().drift_config(),
            crate::user_preferences::PreferenceDriftConfig::static_preferences()
        );
        assert_eq!(
            oracle_v2.preference_model().drift_config(),
            crate::user_preferences::PreferenceDriftConfig::default_drift()
        );
        assert_eq!(
            oracle_v2
                .preference_model()
                .drift_config()
                .daily_perturbation_probability,
            DEFAULT_DAILY_PERTURBATION_PROBABILITY
        );

        let initial_v0 = oracle_v0.preference_model().profiles().to_vec();
        let initial_v1 = oracle_v1.preference_model().profiles().to_vec();
        let initial_v2 = oracle_v2.preference_model().profiles().to_vec();
        assert_eq!(initial_v0, initial_v1);
        assert_eq!(initial_v1, initial_v2);

        // V2 shares V1's hierarchical logit parameters (same combo noise profiles).
        assert_eq!(
            oracle_v1.combo_noise_profile("category-001", "advertiser-01"),
            oracle_v2.combo_noise_profile("category-001", "advertiser-01")
        );

        let mut v2_perturbed_days = 0usize;
        for day in 1..=30 {
            oracle_v0.set_day(day);
            oracle_v1.set_day(day);
            oracle_v2.set_day(day);
            assert!(
                !oracle_v0.preference_model().last_perturbation().perturbed,
                "V0 must not perturb preferences on day {day}"
            );
            assert!(
                !oracle_v1.preference_model().last_perturbation().perturbed,
                "V1 must not perturb preferences on day {day}"
            );
            assert_eq!(oracle_v0.preference_model().profiles(), initial_v0.as_slice());
            assert_eq!(oracle_v1.preference_model().profiles(), initial_v1.as_slice());
            if oracle_v2.preference_model().last_perturbation().perturbed {
                v2_perturbed_days += 1;
            }
        }

        assert!(
            v2_perturbed_days > 0 && v2_perturbed_days < 29,
            "expected V2 to perturb roughly half of days 2..=30, got {v2_perturbed_days}"
        );
        assert_ne!(
            oracle_v2.preference_model().profiles(),
            initial_v2.as_slice(),
            "V2 preferences must drift away from day-1 baseline by day 30"
        );
    }

    #[test]
    fn spec_reports_user_activity_oracle_constants_and_world_models() {
        let spec = user_activity_oracle_spec();
        assert_eq!(spec.crate_name, "world-generator");
        assert_eq!(spec.module_name, "user_activity_oracle");
        assert_eq!(spec.default_world_model, DEFAULT_WORLD_MODEL);
        assert_eq!(spec.supported_world_models.len(), 3);
        assert_eq!(spec.supported_world_models[0].id, "world-model-v0");
        assert_eq!(spec.supported_world_models[1].id, "world-model-v1");
        assert_eq!(spec.supported_world_models[2].id, "world-model-v2");
        assert_eq!(spec.interest_count, INTEREST_COUNT);
        assert_eq!(spec.click_rng_stream, CLICK_RNG_STREAM);
        assert_eq!(spec.preference_rng_stream, PREFERENCE_RNG_STREAM);
        assert_eq!(
            spec.preference_drift_rng_stream,
            PREFERENCE_DRIFT_RNG_STREAM
        );
        assert_eq!(spec.world_model_rng_stream, WORLD_MODEL_RNG_STREAM);
        assert_eq!(spec.max_click_probability, MAX_CLICK_PROBABILITY);
        assert_eq!(spec.v1_non_preferred_base_ctr, V1_NON_PREFERRED_BASE_CTR);
        assert_eq!(
            spec.default_weekend_ctr_drop_rate,
            DEFAULT_WEEKEND_CTR_DROP_RATE
        );
        assert_eq!(
            spec.default_daily_perturbation_probability,
            DEFAULT_DAILY_PERTURBATION_PROBABILITY
        );
    }
}
