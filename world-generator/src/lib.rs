//! World generator for the ads marketplace simulator.
//!
//! Encapsulates all synthetic world generation and shopper behavior modeling:
//! - [`marketplace`]: deterministic 10x10 product taxonomy, advertisers, catalogs, organic items,
//!   shoppers, and organic browsing events.
//! - [`timestamp`]: monotonic upstream PST diurnal visit timestamps (`MonotonicPstTimestampStream`,
//!   `sample_pst_second_of_day`).
//! - [`visit_generator`]: preference-independent shopper visit arrivals (`VisitGenerator`) driving
//!   ad-server slot requests (`AdServingTarget`).
//! - [`user_activity_oracle`]: visitor preferred categories (`UserPreferenceProfile`,
//!   `score_preference`) and the click oracle (`UserActivityOracle`).

pub mod marketplace;
mod taxonomy;
pub mod thread_pool;
pub mod timestamp;
pub mod user_activity_oracle;
pub mod visit_generator;

pub use marketplace::{
    ADVERTISER_COUNT, AFFINITY_VIEWS, Advertiser, BrowseReason, BrowsingEvent, CATALOG_SIZE,
    CATEGORIES_PER_GROUP, CURRENCY, Category, DEFAULT_SEED, EXPLORATION_VIEWS, Item, Marketplace,
    MarketplaceSpec, ORGANIC_PER_CATEGORY, SCHEMA_VERSION, TAXONOMY_GROUP_COUNT, USER_COUNT, User,
    generate_marketplace, marketplace_spec, taxonomy,
};
pub use thread_pool::{BatchThreadPool, default_thread_count};
pub use timestamp::{
    HOURS_PER_DAY, MonotonicPstTimestampStream, PstTimestamp, SECONDS_PER_DAY, SECONDS_PER_HOUR,
    TIMESTAMP_RNG_STREAM, TIMEZONE_LABEL, Weekday, pst_second_from_quantile,
    sample_pst_second_of_day,
};
pub use user_activity_oracle::{
    CLICK_RNG_STREAM, ComboNoiseProfile, DEFAULT_WEEKEND_CTR_DROP_RATE, DEFAULT_WORLD_MODEL,
    INTEREST_COUNT, MAX_CLICK_PROBABILITY, PREFERENCE_RNG_STREAM, UserActivityOracle,
    UserActivityOracleSpec, UserPreferenceProfile, V1_NON_PREFERRED_BASE_CTR,
    WORLD_MODEL_RNG_STREAM, WorldModel, WorldModelInfo, WorldModelV1Params,
    generate_user_preferences, score_preference, user_activity_oracle_spec,
};
pub use visit_generator::{
    AdServingTarget, BatchImpressionEvent, DEFAULT_BATCH_SIZE, DEFAULT_DAILY_REQUESTS,
    DEFAULT_DAYS, DEFAULT_SEED as VISIT_DEFAULT_SEED, DEFAULT_SLOTS_PER_VISIT,
    DEFAULT_WEEKEND_VISIT_DROP_RATE, DayGenerationStats, GeneratedImpression,
    ParallelAdServingTarget, RNG_STREAM, VisitGenerator, VisitGeneratorConfig, VisitGeneratorSpec,
    compute_daily_quotas, daily_requests_for_sim_day, visit_generator_spec,
};
