# Ads Marketplace Simulation

Runs a seeded 30-day click-only CPC simulation with an explicit 5-axis ad-serving strategy stack:

1. **Retrieval (`--retrieval` / `--retrieval-strategy`)**: `Retrieve-V0` (O(20) sparse-set index uniformly sampling up to 20 funded campaigns per request).
2. **Pacing (`--pacing`)**: `P0` (`none`), `P1` (even daily cap), `P2` (smooth probabilistic), `pacing-1` (24-hour PST diurnal linear schedule).
3. **Bidding (`--bidding`)**: `bidding-basebid` (`B0`), `bidding-autobid-v0` (`B1`, 1st-price auction `basebid * pCTR * pacing_factor`).
4. **Scoring (`--scoring` / `--scoring-strategy`)**: `S0` (`Score-Uniform`), `S1` (Online UCB1 CTR), `S2` (Empirical CTR), `S3` (Empirical eCPM), `Score-R1` (daily cold-trained native parallel Rust L-BFGS L2 logistic regression via `ads-ml`), `Score-XGB` / `S5` (daily cold-trained XGBoost GBDT via `ads-ml`), `Score-Balanced` / `S6` (daily cold-trained 50-50 balanced negative-subsampling L-BFGS with log-odds prior recalibration via `ads-ml`).
5. **Ranking (`--ranker` / `--ranking-strategy`)**: `R1` (`Rank-Uniform`), `R2` (Bandit Top-K + 10% ε-greedy), `R3` (`Rank-Greedy`). Defaults to `slate_size = 1` (single ad per request), matching `world-generator`'s `VisitGenerator` which produces 1 slot per visitor (`DEFAULT_SLOTS_PER_VISIT = 1`, `12,000` natural requests/day).
6. **World Model (`--world-model`)**: `world-model-v0` (`v0`, binary 4% preferred / 0% non-preferred baseline), `world-model-v1` (`v1`, noisy hierarchical logit oracle injecting static CTR shifts and varying per-impression Gaussian noise per retail group, category, and advertiser combo, with noisy non-preferred background CTR), or `world-model-v2` (`v2`, `world-model-v1` plus time-varying daily user preference drift with a 50% daily chance of perturbing the shopper preference distribution).

## Benchmark Run Profiles (`sim-agent --profile`)

All named profiles run 100M impressions (`slate_size = 1`, `Retrieve-V0`, randomized campaign budgets `$10k–$100k`):

| Profile | World Model | Ranking | Scoring | Pacing | Bidding |
|---|---|---|---|---|---|
| `P1` | `world-model-v0` | `R1` | `S0` | `P0` | `bidding-basebid` |
| `P2` | `world-model-v0` | `R2` | `S1` | `P0` | `bidding-basebid` |
| `P3` | `world-model-v0` | `R3` | `Score-R1` | `pacing-1` | `bidding-autobid-v0` |
| `P4` | `world-model-v1` | `R3` | `Score-R1` | `pacing-1` | `bidding-autobid-v0` |
| `P5` | `world-model-v2` | `R3` | `Score-R1` | `pacing-1` | `bidding-autobid-v0` |
| `P6` | `world-model-v2` | `R3` | `Score-Balanced` (`S6`) | `pacing-1` | `bidding-autobid-v0` |

```bash
cargo run --release -p sim-agent -- --profile P5 --output-dir output/p5
```

## Run

```bash
cargo run --release -p ads-marketplace-simulation -- \
  --marketplace output/marketplace.json \
  --output output/simulation.json \
  --world-model world-model-v1 \
  --retrieval Retrieve-V0 \
  --ranker R2 \
  --scoring S1 \
  --pacing pacing-1 \
  --bidding bidding-autobid-v0 \
  --impressions 1000000
```
