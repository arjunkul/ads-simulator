# `ads-ml`: Impression-Click Logging & CTR Models (`Score-R1`, `Score-Balanced` & `Score-XGB`)

Standalone ML module providing **native multi-threaded Rust L-BFGS** trainers (`ads-marketplace/ml/src/lbfgs.rs` for `Score-R1` and `ads-marketplace/ml/src/balanced.rs` for `Score-Balanced`) alongside optional **PyTorch** (`pytorch/train_lr.py`) and **XGBoost** (`xgboost/train_xgb.py`) training pipelines plus a **Rust** logging, model-loading, and fast-scoring interface (`ads-ml` crate):

- **Daily impression-click disk logging** (`ImpressionLogStore`, `DailyImpressionWriter`, `ImpressionClickRecord`, `ImpressionClickRef`): writes one JSONL file per simulation day (`day-01.jsonl`, `day-02.jsonl`, …) and manages per-day model artifacts (`model-day-01.json`, …).
- **Native parallel Rust L-BFGS trainer (`Score-R1`)** (`src/lbfgs.rs`, `ParallelLbfgsTrainer`, `LogisticRegressionModel`, `CtrModel`, `TrainingConfig`, `TrainingSummary`): cold-trains L2-regularized logistic regression directly in Rust using exact sufficient statistics, parallelized across CPU cores via `std::thread::scope` (override thread count via `ADS_ML_THREADS`) with deterministic worker reduction and safeguarded Strong Wolfe L-BFGS — zero Python/JSON IPC overhead. A reference PyTorch trainer (`PyTorchTrainer`, `pytorch/train_lr.py`) is retained for parity validation and standalone CLI checkpoints.
- **50-50 balanced negative-subsampling trainer (`Score-Balanced` / `S6`)** (`src/balanced.rs`, `BalancedLbfgsTrainer`): keeps **all** positive (click) impressions and uniformly subsamples without replacement an equal number of random negatives (`K = min(P, N)`) directly over sufficient statistics via exact sequential Hypergeometric draws, trains L2 logistic regression via `ParallelLbfgsTrainer` on the compact `2 * P` dataset, and applies exact prior log-odds recalibration (`w_0_cal = w_0_bal + ln(K / N)`) so predicted CTRs remain calibrated.
- **XGBoost GBDT trainer (`Score-XGB` / `S5`)** (`xgboost/train_xgb.py`, `XgboostTrainer`, `XgboostCtrModel`, `XgboostTrainingConfig`): cold-trains a `binary:logistic` gradient-boosted decision tree ensemble on leak-free leave-one-out Bayesian-smoothed CTR & exposure features plus entity indices, exporting portable flat decision trees for zero-allocation native Rust inference. Also supports standalone CLI and persistent `--serve-stdio` worker mode.
- **Fast Rust candidate scoring** (`PreparedScorer`): loads either logistic regression weights (`Score-R1`, `Score-Balanced`) or XGBoost flat decision trees (`Score-XGB`) and pre-indexes them for low-latency scoring over fixed user, category, and campaign tables while matching `CtrModel::predict_ctr` exactly.

## Setup

`Score-R1` and `Score-Balanced` run natively in Rust with zero Python dependencies. For `Score-XGB` or the optional PyTorch reference trainer (override the Python interpreter with `ADS_ML_PYTHON`):

```sh
pip install -r ads-marketplace/ml/xgboost/requirements.txt
pip install --index-url https://download.pytorch.org/whl/cpu -r ads-marketplace/ml/pytorch/requirements.txt
```

## Features

Both models train purely on observable impression-click fields (never accessing latent user preference profiles):

### `Score-R1` (PyTorch L2 Logistic Regression)
- Global intercept (unregularized)
- Contextual category match (`ad_category_id == organic_category_id`)
- One-hot embedding weights for `user_id`, `ad_category_id`, `advertiser_id`, `campaign_id`
- User × ad-category interaction (`(user_id, ad_category_id)`)

### `Score-XGB` (XGBoost GBDT)
- Contextual category match (`same_category`)
- Leave-one-out Bayesian-smoothed CTR (`(clicks_loo + m * p0) / (imp_loo + m)`) and `log1p(imp_loo)` exposure counts for `(user, ad_category)`, `user`, `ad_category`, `advertiser`, and `campaign`
- Encoded `ad_category_idx` and `advertiser_idx`

## Standalone CLI training

PyTorch (`Score-R1`):

```sh
python3 ml/pytorch/train_lr.py \
  --log-dir /tmp/ads-cpc/impressions-r1 \
  --through-day 10 \
  --model-out /tmp/ads-cpc/impressions-r1/model-day-10.json \
  --checkpoint-out /tmp/ads-cpc/impressions-r1/model-day-10.pt
```

XGBoost (`Score-XGB`):

```sh
python3 ml/xgboost/train_xgb.py \
  --log-dir /tmp/ads-cpc/impressions-xgb \
  --through-day 10 \
  --model-out /tmp/ads-cpc/impressions-xgb/model-day-10.json
```

## Verification

```sh
python3 -m unittest ml/pytorch/test_train_lr.py ml/xgboost/test_train_xgb.py -v
cargo test --locked --manifest-path ml/Cargo.toml
```
