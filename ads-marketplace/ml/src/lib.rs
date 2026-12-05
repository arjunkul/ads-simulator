//! Impression-click logging and ML CTR modeling (native parallel L-BFGS, PyTorch LR & XGBoost GBDT) for ad ranking.

mod lbfgs;
mod model;
mod records;
mod xgboost;

pub use lbfgs::{PARALLEL_LBFGS_TRAINER_NAME, ParallelLbfgsTrainer};
pub use model::{
    CtrModel, LogisticRegressionModel, PreparedScorer, PyTorchTrainer, SufficientStatsPayload,
    TrainingConfig, TrainingSummary,
};
pub use records::{
    AdCandidate, BorrowedImpressionClickRecord, DailyImpressionWriter, ImpressionClickRecord,
    ImpressionClickRef, ImpressionLogStore, RankingContext,
};
pub use xgboost::{XgboostCtrModel, XgboostTrainer, XgboostTrainingConfig};
