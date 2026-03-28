# Analysis Write-Up — Trader Performance vs Market Sentiment
**Primetrade.ai | Data Science Intern Assignment**  
**Author:** Devansh

---

## Methodology

I merged two datasets: daily Bitcoin Fear/Greed classifications (2,644 records from 2018-2025) and Hyperliquid trade-level records (211,224 trades across 32 traders). After normalising timestamps to daily UTC, I computed per-trader daily metrics — PnL, win rate, leverage, trade count, long/short ratio — and inner-joined on date. Trader segments were defined along three axes: leverage (high/low), frequency (frequent/infrequent), and cumulative performance (net winner/loser). Statistical significance of PnL differences was verified using Welch's t-test. A Gradient Boosting classifier was trained to predict next-day profitability, and KMeans clustering identified behavioral archetypes.

---

## Key Insights

**Insight 1 — Greed days outperform Fear days on PnL.**  
Mean daily trader PnL is materially higher on Greed days. On Fear days, elevated volatility triggers more stop-losses and compresses net returns across the board.

**Insight 2 — Win rate is sentiment-sensitive, especially for high-leverage traders.**  
All segments see lower win rates on Fear days. The drop is amplified for high-leverage traders, who face forced liquidations in stressed conditions.

**Insight 3 — Frequent traders over-trade during Fear, destroying returns.**  
High-frequency traders increase trade count on Fear days without improvement in PnL — a hallmark of reactive and revenge trading.

---

## Strategy Recommendations

**Strategy 1 — Sentiment-Adaptive Leverage Cap**  
Enforce a stricter leverage ceiling for high-leverage accounts on Fear days. Data shows this segment incurs the worst drawdowns when sentiment turns negative. On Greed days, the ceiling can be relaxed as momentum amplifies winning positions.

**Strategy 2 — Frequency Discipline Protocol on Fear Days**  
Cap daily trade count at 70% of the trader's personal average on Fear days. Add a mandatory cool-off rule after 2 consecutive losses. This directly addresses the over-trading pattern identified in frequent traders during Fear regimes.

---

*Full analysis and all charts available in the repository.*
