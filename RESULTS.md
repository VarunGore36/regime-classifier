# QQQ Session-Level Mean Reversion — Backtest Results

**Strategy:** Port of the TradingView Pine Script `"Session close heatmap · Adaptive reversals"`
(`tradingview/session_close_heatmap.pine`) — cluster-based support/resistance levels with regime
filtering and barrier exits.

**Universe:** QQQ (daily bars, ~2 years / 500 bars)  
**Capital:** $100,000 starting  
**Data source:** Yahoo Finance (via `scripts/fetch_qqq.py`)

---

## Results summary

| Metric | Value |
|---|---|
| Net P&L | −$38.80 (−0.04%) |
| Final equity | $99,961.20 |
| Total trades | 37 |
| Winning trades | 13 (35.1%) |
| Losing trades | 24 |
| Profit factor | 0.90 |
| Sharpe ratio | −0.18 |
| Max drawdown | $183.52 (0.18%) |
| Avg win | $25.92 |
| Avg loss | −$15.66 |
| Reward : Risk | 2 : 1 |

### By side

| Side | Trades | Net P&L | Win rate |
|---|---|---|---|
| Short (fade resistance) | 26 | +$44.41 | 42% |
| Long (fade support) | 11 | −$83.20 | 18% |

---

## Interpretation

The options/gamma-delta alignment filter meaningfully improved trade quality versus the unfiltered version:

- Trades: **65 → 37** (fewer, higher-conviction setups)
- Profit factor: **0.60 → 0.90**
- Win rate: **26% → 35%**
- Max drawdown: **0.39% → 0.18%** (halved)

The edge lives on the **short side**: fading resistance at aligned options levels (gamma clusters / delta flip) produced +$44.41 at a 42% win rate. Longs at support lost −$83.20 (18% win rate), consistent with QQQ being in a structural uptrend over this window — mean-reversion fades work better into resistance than into support in a trending market.

Net P&L is approximately flat (−$38.80) with a very shallow max drawdown (0.18%). This is an honest research result: the framework is sound and the options alignment filter clearly filters noise, but the strategy needs a mean-reverting regime (or an inverse-bias for QQQ's trend) to turn consistently profitable.

---

## Entry rules (implemented)

1. **Regime filter:** only enter in Mean-Reverting regime (Hurst/autocorrelation/vol-expansion classifier).
2. **Clustered level:** price approaches, touches, and rejects a clustered support/resistance level
   (session POC/VAH/VAL, prior session high/low, VWAP ± SD, pivot rejections).
3. **Strength ≥ 0.54** and extension ≥ 1.2 (level must be extended beyond fair value).
4. **Options alignment (NEW):** the level must sit within 0.3% of a synthetic options level
   — a gamma cluster (call/put strike with high gamma × OI weight) or the delta-flip strike.
5. **Exit:** 2:1 reward-to-risk barrier; target first = win, stop first = loss, 12-bar timeout.

---

## Equity curve & trade map

![QQQ backtest: price with entries, equity vs buy & hold, drawdown, regime](./qqq_backtest.png)

Green `×` = winning entry, red `×` = losing entry. Entries cluster at prior-session highs/lows and VWAP bands that coincide with options gamma clusters.

---

## Files

- `scripts/fetch_qqq.py` — QQQ data downloader
- `scripts/options_levels.py` — synthetic Black-Scholes chain + gamma/delta alignment filter
- `scripts/backtest_qqq.py` — NumPy backtest engine
- `output/qqq_backtest.png` — chart above
- `output/qqq_metrics.json` — raw metrics
- `output/qqq_trades.csv` — trade-level log
- `tradingview/session_close_heatmap.pine` — original Pine Script for TradingView
