# Trader Performance vs Market Sentiment
### Primetrade.ai — Data Science Intern Assignment

**Author:** Devansh  
**Subject line when submitting:** `Junior Data Scientist -- Trader Behavior Insights`

---

## Objective

Analyze how Bitcoin market sentiment (Fear/Greed Index) relates to trader behavior and performance on Hyperliquid, and surface actionable strategy insights.

---

## Project Structure

```
primetrade/
├── analyze.py                  <- Run this
├── README.md                   <- This file
├── write_up.md                 <- 1-page summary
├── requirements.txt            <- Dependencies
├── fear_greed_index.csv        <- Dataset 1
├── historical_data.csv         <- Dataset 2
└── charts/
    ├── 01_pnl_by_sentiment.png
    ├── 02_behavior_by_sentiment.png
    ├── 03_segment_sentiment.png
    ├── 04_drawdown_proxy.png
    ├── 05_long_short_bias.png
    ├── 06_feature_importance.png
    └── 07_clustering.png
```

---

## Setup & How to Run

### Step 1 — Install dependencies
```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy
```

### Step 2 — Run the analysis
```bash
python analyze.py
```

Results print in the terminal. All charts save to the charts/ folder automatically.

---

## Methodology

### Data Preparation
- Loaded Bitcoin Fear/Greed Index (2,644 daily records) and Hyperliquid trader data (211,224 trades across 32 traders)
- Parsed timestamps, normalised to daily UTC dates, inner-joined on date
- Engineered per-trader daily features: PnL, win rate, leverage, trade count, long/short ratio
- Segmented traders by: leverage (high/low), frequency (frequent/infrequent), performance (net winner/loser)

### Analysis
| Question | Method |
|---|---|
| PnL difference Fear vs Greed | Group mean/median + Welch t-test |
| Behavioral shifts | Bar comparison across sentiment |
| Trader segmentation | 3-axis segmentation cross-tabbed with sentiment |
| Drawdown proxy | Worst single-day PnL per trader per sentiment |

### Bonus
- Predictive model: Gradient Boosting classifier predicts next-day profitability using sentiment + behavioral features. Evaluated via 5-fold cross-validated AUC.
- Clustering: KMeans (K=4) on trader profiles to identify behavioral archetypes.

---

## Key Insights

1. Greed days produce higher average PnL across all trader segments. Momentum effects reduce stop-loss triggers.
2. Win rate drops on Fear days — high-leverage traders are worst affected, with sharper drawdowns.
3. Frequent traders over-trade during Fear, accumulating losses from reactive decisions.
4. Long bias increases on Greed days — traders increase long exposure as sentiment improves.
5. Sentiment is a predictive feature — Fear/Greed improves next-day profitability classification AUC.

---

## Strategy Recommendations

**Strategy 1 — Sentiment-Adaptive Leverage Cap**  
Cap leverage for high-leverage traders on Fear days. Relax on Greed days when win rates are elevated.

**Strategy 2 — Trade Frequency Discipline on Fear Days**  
Cap daily trade count at 70% of personal average on Fear days. Enforce a cool-off after 2 consecutive losses.
