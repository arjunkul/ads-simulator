//! Named simulation benchmark run profiles (`P1`–`P6`).
//!
//! Each profile bundles a complete 5-axis ad-serving strategy stack, click-oracle
//! world model, 30-day campaign budget range, and impression target into a single
//! reproducible preset selectable via `sim-agent --profile <P1..P6>`.

use std::fmt;
use std::str::FromStr;

use ad_server::{
    BiddingStrategy, PacingStrategy, RankerStrategy, RetrievalStrategy, ScoringStrategy,
};
use serde::{Deserialize, Serialize};
use world_generator::WorldModel;

use crate::agent::{AgentConfig, DEFAULT_SLATE_SIZE};

/// Standard 30-day impression target for benchmark run profiles (`100,000,000`).
pub const BENCHMARK_IMPRESSIONS: u64 = 100_000_000;
/// Standard minimum randomized 30-day campaign budget for benchmark profiles (`$10,000.00`).
pub const BENCHMARK_MIN_CAMPAIGN_BUDGET_CENTS: u64 = 1_000_000;
/// Standard maximum randomized 30-day campaign budget for benchmark profiles (`$100,000.00`).
pub const BENCHMARK_MAX_CAMPAIGN_BUDGET_CENTS: u64 = 10_000_000;

/// Predefined 100M-impression simulation benchmark run profiles (`P1`–`P6`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RunProfile {
    /// P1: Uniform random baseline (`R1/S0/P0/basebid`, `world-model-v0`).
    #[serde(rename = "P1", alias = "p1")]
    P1,
    /// P2: Online UCB1 bandit + 10% ε-greedy (`R2/S1/P0/basebid`, `world-model-v0`).
    #[serde(rename = "P2", alias = "p2")]
    P2,
    /// P3: Personalized `Score-R1` LR + `pacing-1` + `bidding-autobid-v0` on `world-model-v0`.
    #[serde(rename = "P3", alias = "p3")]
    P3,
    /// P4: Personalized `Score-R1` LR + `pacing-1` + `bidding-autobid-v0` on `world-model-v1`.
    #[serde(rename = "P4", alias = "p4")]
    P4,
    /// P5: Personalized `Score-R1` LR + `pacing-1` + `bidding-autobid-v0` on `world-model-v2` (daily preference drift).
    #[serde(rename = "P5", alias = "p5")]
    P5,
    /// P6: Personalized 50-50 balanced negative-subsampling `Score-Balanced` (`S6`) LR + `pacing-1` + `bidding-autobid-v0` on `world-model-v2` (daily preference drift).
    #[serde(rename = "P6", alias = "p6")]
    P6,
}

impl RunProfile {
    /// All registered benchmark run profiles in order.
    pub const fn all() -> &'static [RunProfile] {
        &[
            RunProfile::P1,
            RunProfile::P2,
            RunProfile::P3,
            RunProfile::P4,
            RunProfile::P5,
            RunProfile::P6,
        ]
    }

    /// Canonical short identifier (`"P1"`..`"P6"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::P1 => "P1",
            Self::P2 => "P2",
            Self::P3 => "P3",
            Self::P4 => "P4",
            Self::P5 => "P5",
            Self::P6 => "P6",
        }
    }

    /// Short human-readable label matching dashboard naming conventions.
    pub const fn name(self) -> &'static str {
        match self {
            Self::P1 => "P1 · R1/S0/P0 (WM-v0)",
            Self::P2 => "P2 · R2/S1/P0 (WM-v0)",
            Self::P3 => "P3 · R3/Score-R1/pacing-1/autobid (WM-v0)",
            Self::P4 => "P4 · R3/Score-R1/pacing-1/autobid (WM-v1)",
            Self::P5 => "P5 · R3/Score-R1/pacing-1/autobid (WM-v2)",
            Self::P6 => "P6 · R3/Score-Balanced/pacing-1/autobid (WM-v2)",
        }
    }

    /// Detailed description of the profile configuration.
    pub const fn description(self) -> &'static str {
        match self {
            Self::P1 => {
                "Unbiased single-slot uniform random baseline (Retrieve-V0, R1, S0, P0, bidding-basebid) on world-model-v0 (100M impressions)"
            }
            Self::P2 => {
                "Online UCB1 CTR bandit with 10% epsilon-greedy exploration (Retrieve-V0, R2, S1, P0, bidding-basebid) on world-model-v0 (100M impressions)"
            }
            Self::P3 => {
                "Personalized Score-R1 L-BFGS LR with Greedy Top-K, 24h PST linear pacing, and eCPM autobidding on world-model-v0 (100M impressions)"
            }
            Self::P4 => {
                "Personalized Score-R1 L-BFGS LR with Greedy Top-K, 24h PST linear pacing, and eCPM autobidding on noisy hierarchical world-model-v1 (100M impressions)"
            }
            Self::P5 => {
                "Personalized Score-R1 L-BFGS LR with Greedy Top-K, 24h PST linear pacing, and eCPM autobidding on drifting noisy world-model-v2 (100M impressions)"
            }
            Self::P6 => {
                "Personalized Score-Balanced (S6) 50-50 negative-subsampled L-BFGS LR with Greedy Top-K, 24h PST linear pacing, and eCPM autobidding on drifting noisy world-model-v2 (100M impressions)"
            }
        }
    }

    /// Construct the default [`AgentConfig`] for this run profile.
    pub fn to_agent_config(self) -> AgentConfig {
        let base = AgentConfig {
            campaign_budget_cents: None,
            campaign_budget_min_cents: BENCHMARK_MIN_CAMPAIGN_BUDGET_CENTS,
            campaign_budget_max_cents: BENCHMARK_MAX_CAMPAIGN_BUDGET_CENTS,
            impressions: Some(BENCHMARK_IMPRESSIONS),
            retrieval: RetrievalStrategy::RetrieveV0,
            slate_size: DEFAULT_SLATE_SIZE,
            ..AgentConfig::default()
        };

        match self {
            Self::P1 => AgentConfig {
                ranker: RankerStrategy::R1,
                scoring: ScoringStrategy::S0,
                pacing: PacingStrategy::P0,
                bidding: BiddingStrategy::Basebid,
                world_model: WorldModel::V0,
                ..base
            },
            Self::P2 => AgentConfig {
                ranker: RankerStrategy::R2,
                scoring: ScoringStrategy::S1,
                pacing: PacingStrategy::P0,
                bidding: BiddingStrategy::Basebid,
                world_model: WorldModel::V0,
                ..base
            },
            Self::P3 => AgentConfig {
                ranker: RankerStrategy::R3,
                scoring: ScoringStrategy::ScoreR1,
                pacing: PacingStrategy::Pacing1,
                bidding: BiddingStrategy::AutobidV0,
                world_model: WorldModel::V0,
                ..base
            },
            Self::P4 => AgentConfig {
                ranker: RankerStrategy::R3,
                scoring: ScoringStrategy::ScoreR1,
                pacing: PacingStrategy::Pacing1,
                bidding: BiddingStrategy::AutobidV0,
                world_model: WorldModel::V1,
                ..base
            },
            Self::P5 => AgentConfig {
                ranker: RankerStrategy::R3,
                scoring: ScoringStrategy::ScoreR1,
                pacing: PacingStrategy::Pacing1,
                bidding: BiddingStrategy::AutobidV0,
                world_model: WorldModel::V2,
                ..base
            },
            Self::P6 => AgentConfig {
                ranker: RankerStrategy::R3,
                scoring: ScoringStrategy::ScoreBalanced,
                pacing: PacingStrategy::Pacing1,
                bidding: BiddingStrategy::AutobidV0,
                world_model: WorldModel::V2,
                ..base
            },
        }
    }
}

impl fmt::Display for RunProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for RunProfile {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_uppercase().as_str() {
            "P1" => Ok(Self::P1),
            "P2" => Ok(Self::P2),
            "P3" => Ok(Self::P3),
            "P4" => Ok(Self::P4),
            "P5" => Ok(Self::P5),
            "P6" => Ok(Self::P6),
            other => Err(format!(
                "unknown run profile '{other}' (supported: P1, P2, P3, P4, P5, P6)"
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;

    use ad_server::{
        BiddingStrategy, PacingStrategy, RankerStrategy, RetrievalStrategy, ScoringStrategy,
    };
    use world_generator::WorldModel;

    use super::{
        BENCHMARK_IMPRESSIONS, BENCHMARK_MAX_CAMPAIGN_BUDGET_CENTS,
        BENCHMARK_MIN_CAMPAIGN_BUDGET_CENTS, RunProfile,
    };

    #[test]
    fn parse_display_and_json_round_trip() {
        for (raw, expected) in [
            ("P1", RunProfile::P1),
            ("p1", RunProfile::P1),
            ("P2", RunProfile::P2),
            ("P3", RunProfile::P3),
            ("P4", RunProfile::P4),
            ("P5", RunProfile::P5),
            ("p5", RunProfile::P5),
            ("P6", RunProfile::P6),
            ("p6", RunProfile::P6),
        ] {
            assert_eq!(RunProfile::from_str(raw).unwrap(), expected);
            let json = serde_json::to_string(&expected).unwrap();
            let parsed: RunProfile = serde_json::from_str(&json).unwrap();
            assert_eq!(parsed, expected);
        }
        assert!(RunProfile::from_str("P99").is_err());
        assert_eq!(RunProfile::all().len(), 6);
    }

    #[test]
    fn p5_matches_p4_except_world_model_v2() {
        let p4 = RunProfile::P4.to_agent_config();
        let p5 = RunProfile::P5.to_agent_config();

        assert_eq!(p4.world_model, WorldModel::V1);
        assert_eq!(p5.world_model, WorldModel::V2);

        assert_eq!(p5.retrieval, RetrievalStrategy::RetrieveV0);
        assert_eq!(p5.ranker, RankerStrategy::R3);
        assert_eq!(p5.scoring, ScoringStrategy::ScoreR1);
        assert_eq!(p5.pacing, PacingStrategy::Pacing1);
        assert_eq!(p5.bidding, BiddingStrategy::AutobidV0);
        assert_eq!(p5.slate_size, 1);
        assert_eq!(p5.impressions, Some(BENCHMARK_IMPRESSIONS));
        assert_eq!(
            p5.campaign_budget_min_cents,
            BENCHMARK_MIN_CAMPAIGN_BUDGET_CENTS
        );
        assert_eq!(
            p5.campaign_budget_max_cents,
            BENCHMARK_MAX_CAMPAIGN_BUDGET_CENTS
        );

        let mut p4_with_v2 = p4;
        p4_with_v2.world_model = WorldModel::V2;
        assert_eq!(p5, p4_with_v2);
    }

    #[test]
    fn p6_matches_p5_except_score_balanced() {
        let p5 = RunProfile::P5.to_agent_config();
        let p6 = RunProfile::P6.to_agent_config();

        assert_eq!(p5.scoring, ScoringStrategy::ScoreR1);
        assert_eq!(p6.scoring, ScoringStrategy::ScoreBalanced);

        assert_eq!(p6.world_model, WorldModel::V2);
        assert_eq!(p6.retrieval, RetrievalStrategy::RetrieveV0);
        assert_eq!(p6.ranker, RankerStrategy::R3);
        assert_eq!(p6.pacing, PacingStrategy::Pacing1);
        assert_eq!(p6.bidding, BiddingStrategy::AutobidV0);
        assert_eq!(p6.slate_size, 1);
        assert_eq!(p6.impressions, Some(BENCHMARK_IMPRESSIONS));
        assert_eq!(
            p6.campaign_budget_min_cents,
            BENCHMARK_MIN_CAMPAIGN_BUDGET_CENTS
        );
        assert_eq!(
            p6.campaign_budget_max_cents,
            BENCHMARK_MAX_CAMPAIGN_BUDGET_CENTS
        );

        let mut p5_with_s6 = p5;
        p5_with_s6.scoring = ScoringStrategy::ScoreBalanced;
        assert_eq!(p6, p5_with_s6);
    }
}
