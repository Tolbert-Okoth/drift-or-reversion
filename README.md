# driftcheck: is that dip-buying edge mean reversion, or just drift?

[![tests](https://github.com/Tolbert-Okoth/drift-or-reversion/actions/workflows/tests.yml/badge.svg)](https://github.com/Tolbert-Okoth/drift-or-reversion/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue)
![license](https://img.shields.io/badge/license-MIT-green)
![data](https://img.shields.io/badge/data-synthetic%20only-lightgrey)

"Buy the dip" backtests on equity indices look great. Most of them are long an asset that rose for a decade, at well-chosen moments. `driftcheck` holds the trading rule fixed and asks four questions:

1. **De-drift re-run:** does the edge survive when the market's average drift is removed? Every bar's shape and every move's size stay the same.
2. **Timing placebo:** do the entry *days* beat random days with the same holding periods? Random days earn the same drift, so only real timing passes.
3. **Per-signal scoring:** does a "smarter" limit entry help? Per *filled trade* a limit order always looks better. Per *signal*, with missed fills counted as zero, the adverse selection shows up.
4. **Stack collapse and circular-shift placebo:** do AND-stacked signals add information, or fire on the same bars? For slow always-in systems, does timing beat the same exposure shifted in time?

![de-drift](docs/dedrift.png)

## What the demo shows (synthetic data, `python examples/headline.py`)
| Market | Trades | Strategy IR | Buy & hold IR | De-drifted IR | Timing: real vs random p95 (%/trade) | Verdict |
|---|---|---|---|---|---|---|
| Drift only, no reversion | 125 | 0.56 | 1.16 | **−0.09** | +0.30 vs +0.50 | drift |
| Drift + planted reversion | 109 | 1.82 | 2.94 | **+0.57** | +1.31 vs +1.04 | reversion |

The same rule looks profitable in both markets. Only the one with real reversion survives the two checks.

| Entry after the same signals | Fill rate | Per filled trade (ATR) | **Per signal (ATR)** |
|---|---|---|---|
| Market at close | 100 % | 0.291 | **0.291** |
| Limit 0.25 ATR below close | 68 % | 0.359 | **0.244** |
| Limit 0.5 ATR below close | 41 % | 0.498 | **0.204** |

The deeper the limit, the better each filled trade and the worse the strategy: the missed signals are the ones that rebounded straight away.

## Why I built it
- **Nasdaq dip-buying:** on a decade of daily US tech-index data, a walk-forward bag of 346 dip-buy configurations had an out-of-sample IR of **1.06**, against **0.66** for buy-and-hold.
  - **De-drifted, the same bag scored +0.01.**
  - Its timing beat random entries, +0.15 vs +0.10 ATR per trade: real, but thin.
  - Limit entries raised the per-trade gain from +0.15 to +0.24 ATR. **Per signal they were worth −0.04 to +0.01:** no improvement.
- **A published "top-5 stacked mean-reversion" set:** Connors RSI, %B, MA stretch, N down closes and 10-bar low, with stop-and-reverse exits.
  - The five stacks **collapsed to two distinct strategies** because the later conditions were implied by the first ones.
  - On gold daily: IR −0.24. On the Nasdaq: +0.14, against buy-and-hold at +0.95.
  - Split by side, the long half made +119 % and the short half lost 76 %: a drift signature, not timing.

## Quick start
```bash
pip install "git+https://github.com/Tolbert-Okoth/drift-or-reversion.git#egg=driftcheck[plot]"
```
```python
import driftcheck as dc

dd = dc.dedrift_ohlc(df)                                   # re-run your unchanged strategy on dd
tp = dc.timing_placebo(df.close, entries, holds, scale=df.close)   # real vs random entry days, same holds
filled, px = dc.limit_fill(close, low, open_, atr, entries, offset_atr=0.25)
value = dc.per_signal_value(trade_values, filled)          # misses count as 0
pos = dc.stop_and_reverse(long_sig, short_sig)
sp = dc.circular_shift_placebo(pos, open_, close)          # same exposure, timing destroyed
dc.stack_overlap({"crsi": s2, "pctb": s3, "stretch": s4})  # P(col | row): ~1 means redundant when stacked
```

## API
| Function | What it does |
|---|---|
| `dedrift_ohlc(df)` | OHLC path with the mean log drift removed; bar shapes and move sizes kept |
| `timing_placebo(close, entries, holds, ...)` | Mean trade vs random entry days with identical holds; p-value, p95, pass |
| `hold_returns(close, entries, holds, cost, scale)` | Close-to-close trade results (optionally in ATR or % units) |
| `limit_fill(close, low, open_, atr, signals, offset_atr, at_low)` | Next-bar limit fills (gap through the limit fills at the open) |
| `per_signal_value(trade_value, filled)` | Value per signal with missed fills counted as 0 |
| `stop_and_reverse(long, short)` / `position_returns(pos, open_, close)` | Always-in position path and its daily returns |
| `circular_shift_placebo(pos, open_, close)` | Exposure-preserving timing placebo for slow systems |
| `stack_overlap(signals)` / `redundant_stacks(stacks, signals)` | Find stacked conditions that add nothing |
| `block_bootstrap_ci(x)`, `annual_ir(x)` | Dependence-aware CI of the IR; annualised IR |

## Limits
- The de-drift test assumes a constant drift. Where drift changes by regime, run it per era.
- The random-entry placebo is only as good as its sampling window. Restrict it to periods when the strategy could actually trade.
- A pass here is a necessary condition, not a sufficient one. It still needs out-of-sample data, costs and a forward test.

MIT licence. The data in this repo is synthetic. The real-market results above come from my own research, and the code here is the method, not the strategies.
