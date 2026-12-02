"""Core tests that separate a mean-reversion edge from drift, exposure and order-type mechanics.

Every function works on plain numpy / pandas inputs, so it can sit behind any backtester.
Conventions: `open_`, `high`, `low`, `close` are aligned 1-D arrays of daily (or any) bars; a "signal" at bar i is
known at that bar's close; holding periods are counted in bars.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def annual_ir(x, periods: int = 252) -> float:
    """Annualised information ratio of a per-period return series (0 when flat)."""
    x = np.asarray(x, float)
    s = x.std()
    return float(x.mean() / s * np.sqrt(periods)) if s > 0 else 0.0


def dedrift_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """Remove the average close-to-close log drift from an OHLC frame, keeping every bar's shape and every move's size.

    Re-running an unchanged strategy on this path answers: how much of the profit came from the market's drift?
    A genuine reversion edge lives in how price moves after a dip, so it survives; a drift harvester collapses to ~0.
    """
    lc = np.log(df["close"].to_numpy(float))
    r = np.r_[0.0, np.diff(lc)]
    mu = r[1:].mean()
    nc = lc[0] + np.cumsum(np.r_[0.0, r[1:] - mu])
    out = df.copy()
    for col in ("open", "high", "low"):
        out[col] = np.exp(nc + np.log(df[col].to_numpy(float)) - lc)
    out["close"] = np.exp(nc)
    return out


def hold_returns(close, entries, holds, cost: float = 0.0, scale=None) -> np.ndarray:
    """Close-to-close long returns for entries at bar `entries` held `holds` bars, minus `cost`, divided by `scale`
    (e.g. ATR at entry). Trades running past the end of the data are dropped."""
    close = np.asarray(close, float); entries = np.asarray(entries, int); holds = np.asarray(holds, int)
    ok = entries + holds < len(close)
    e, h = entries[ok], holds[ok]
    pnl = close[e + h] - close[e] - cost
    if scale is not None:
        pnl = pnl / np.asarray(scale, float)[e]
    return pnl


def timing_placebo(close, entries, holds, cost: float = 0.0, scale=None, n_rep: int = 500, window=None, seed: int = 0) -> dict:
    """Do the strategy's entry *days* matter? Compare its mean trade with random entry days carrying the same holding periods.

    Random days sample the same drift, so a pass means real timing information; a fail means the profit is exposure.
    `window` = (lo, hi) bar range for random entries (default: the span of the real entries).
    """
    entries = np.asarray(entries, int); holds = np.asarray(holds, int)
    real = hold_returns(close, entries, holds, cost, scale)
    lo, hi = window if window is not None else (int(entries.min()), int(entries.max()) + 1)
    g = np.random.default_rng(seed)
    pl = np.array([hold_returns(close, g.integers(lo, hi, len(entries)), holds, cost, scale).mean() for _ in range(n_rep)])
    return dict(real_mean=float(real.mean()), n=int(len(real)), placebo_mean=float(pl.mean()), placebo_p95=float(np.quantile(pl, 0.95)),
                p=float(np.mean(pl >= real.mean())), passes=bool(real.mean() > np.quantile(pl, 0.95)))


def limit_fill(close, low, open_, atr, signals, offset_atr: float = 0.25, at_low: bool = False):
    """Next-bar limit buy after each signal at close - offset*ATR (or at the signal bar's low). Fills if the next bar
    trades through the limit, at min(next open, limit) - a gap below the limit fills at the open.
    Returns (filled mask, fill price) aligned with `signals`."""
    close, low, open_, atr = (np.asarray(a, float) for a in (close, low, open_, atr))
    s = np.asarray(signals, int)
    s = s[s + 1 < len(close)]
    lim = low[s] if at_low else close[s] - offset_atr * atr[s]
    nxt = s + 1
    filled = low[nxt] <= lim
    price = np.where(filled, np.minimum(open_[nxt], lim), np.nan)
    return filled, price


def per_signal_value(trade_value, filled) -> float:
    """Value per *signal*: missed fills count as zero. This is the number that exposes limit-order adverse selection -
    per *filled trade* a limit always looks better, because it skips the trades that rebound immediately."""
    trade_value = np.asarray(trade_value, float); filled = np.asarray(filled, bool)
    return float(np.where(filled, np.nan_to_num(trade_value), 0.0).mean())


def stop_and_reverse(long_signal, short_signal, warmup: int = 0) -> np.ndarray:
    """Position path (+1 / -1 / 0) for an always-in stop-and-reverse rule. Signal at close i -> position from bar i+1."""
    lg = np.asarray(long_signal, bool); sh = np.asarray(short_signal, bool); n = len(lg)
    pos = np.zeros(n); cur = 0.0
    for i in range(warmup, n - 1):
        if lg[i] and cur <= 0:
            cur = 1.0
        elif sh[i] and cur >= 0:
            cur = -1.0
        pos[i + 1] = cur
    return pos


def position_returns(pos, open_, close, cost_per_fill: float = 0.0) -> np.ndarray:
    """Daily returns of a position path entered at the open: overnight leg uses yesterday's position, the day leg today's."""
    pos = np.asarray(pos, float); o = np.asarray(open_, float); c = np.asarray(close, float)
    prev = np.r_[0.0, pos[:-1]]; pc = np.r_[np.nan, c[:-1]]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = prev * (o / pc - 1) + pos * (c / o - 1) - np.abs(pos - prev) * cost_per_fill / o
    return np.nan_to_num(r)


def circular_shift_placebo(pos, open_, close, cost_per_fill: float = 0.0, n_rep: int = 500, min_shift: int = 60, seed: int = 0) -> dict:
    """Keep a position path's exposure (time in market, long/short mix, holding lengths) but destroy its timing by circular
    shifts. The right control for slow, always-in systems whose P&L comes from *holding*, not from entry timing."""
    pos = np.asarray(pos, float)
    real = annual_ir(position_returns(pos, open_, close, cost_per_fill))
    g = np.random.default_rng(seed)
    pl = np.array([annual_ir(position_returns(np.roll(pos, int(g.integers(min_shift, len(pos) - min_shift))), open_, close, cost_per_fill))
                   for _ in range(n_rep)])
    return dict(real_ir=real, placebo_mean=float(pl.mean()), placebo_p95=float(np.quantile(pl, 0.95)), p=float(np.mean(pl >= real)),
                passes=bool(real > np.quantile(pl, 0.95)))


def stack_overlap(signals: dict) -> pd.DataFrame:
    """P(column fires | row fires) for boolean signal arrays. A value near 1 means the column adds nothing when stacked
    (AND-ed) after the row - 'five-signal' stacks often collapse to two."""
    names = list(signals)
    m = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        A = np.asarray(signals[a], bool)
        for b in names:
            B = np.asarray(signals[b], bool)
            m.loc[a, b] = float((A & B).sum() / A.sum()) if A.sum() else np.nan
    return m


def redundant_stacks(stacks: dict, signals: dict) -> dict:
    """Map each stack (tuple of signal names) to the first earlier stack that fires on exactly the same bars."""
    fired = {k: np.logical_and.reduce([np.asarray(signals[s], bool) for s in v]) for k, v in stacks.items()}
    out = {}
    keys = list(stacks)
    for i, k in enumerate(keys):
        for j in keys[:i]:
            if np.array_equal(fired[k], fired[j]):
                out[k] = j
                break
    return out


def block_bootstrap_ci(x, block: int = 21, n_rep: int = 5000, seed: int = 0, periods: int = 252):
    """Circular block-bootstrap 95 % CI of the annualised IR (dependence-aware)."""
    x = np.asarray(x, float); n = len(x); g = np.random.default_rng(seed)
    st = g.integers(0, n, (n_rep, -(-n // block)))
    idx = ((st[:, :, None] + np.arange(block)) % n).reshape(n_rep, -1)[:, :n]
    X = x[idx]
    s = X.mean(1) / X.std(1) * np.sqrt(periods)
    return float(np.quantile(s, 0.025)), float(np.quantile(s, 0.975))
