"""Reproduce the README figures and tables on synthetic data. Run: python examples/headline.py (needs matplotlib)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import driftcheck as dc

DOCS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs"); os.makedirs(DOCS, exist_ok=True)


def market(n=3000, drift=0.0004, reversion=0.0, seed=3):
    """Daily OHLC with GARCH-like volatility and optional mean reversion after large down days."""
    g = np.random.default_rng(seed); r = np.zeros(n); v = np.full(n, 0.012)
    for i in range(1, n):
        v[i] = np.sqrt(1e-6 + 0.9 * v[i - 1] ** 2 + 0.08 * r[i - 1] ** 2)
        r[i] = drift + v[i] * g.standard_normal() - reversion * min(r[i - 1], 0) / max(v[i - 1], 1e-9) * v[i]
    c = 100 * np.exp(np.cumsum(r)); o = np.r_[c[0], c[:-1]] * np.exp(g.normal(0, 0.002, n))
    h = np.maximum(o, c) * np.exp(np.abs(g.normal(0, 0.005, n))); lo = np.minimum(o, c) * np.exp(-np.abs(g.normal(0, 0.005, n)))
    return pd.DataFrame(dict(open=o, high=h, low=lo, close=c), index=pd.bdate_range("2012-01-02", periods=n))


def dip_buy(df, hold=5):
    c = df.close.to_numpy(); r = np.r_[0, np.diff(np.log(c))]; sd = pd.Series(r).rolling(20).std().to_numpy()
    sig = np.flatnonzero((r < -1.5 * sd) & np.isfinite(sd)); keep = []; last = -1
    for s in sig:
        if s > last:
            keep.append(s); last = s + hold
    return np.array(keep), np.full(len(keep), hold)


def daily_pnl(df, entries, holds):
    c = df.close.to_numpy(); pnl = np.zeros(len(c))
    for e, h in zip(entries, holds):
        if e + h < len(c):
            pnl[e + 1:e + h + 1] += np.diff(np.log(c[e:e + h + 1]))
    return pnl


rows = []; curves = {}
for name, rev in (("drift only, no reversion", 0.0), ("drift + planted reversion", 0.4)):
    df = market(reversion=rev); e, h = dip_buy(df); pnl = daily_pnl(df, e, h)
    bh = np.r_[0, np.diff(np.log(df.close.to_numpy()))]
    dd = dc.dedrift_ohlc(df); e2, h2 = dip_buy(dd); pnl_dd = daily_pnl(dd, e2, h2)
    tp = dc.timing_placebo(df.close.to_numpy(), e, h, scale=df.close.to_numpy(), n_rep=500, seed=1)
    rows.append({"market": name, "trades": len(e), "strategy IR": round(dc.annual_ir(pnl), 2), "buy & hold IR": round(dc.annual_ir(bh), 2),
                 "de-drifted IR": round(dc.annual_ir(pnl_dd), 2), "timing: real vs random p95 (%/trade)": f"{100 * tp['real_mean']:+.2f} vs {100 * tp['placebo_p95']:+.2f}",
                 "verdict": "reversion" if (tp["passes"] and dc.annual_ir(pnl_dd) > 0.3) else "drift"})
    curves[name] = (np.cumsum(pnl), np.cumsum(pnl_dd))
tab = pd.DataFrame(rows); print(tab.to_string(index=False)); tab.to_csv(os.path.join(DOCS, "headline_table.csv"), index=False)

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, (name, (a, b)) in zip(axes, curves.items()):
    ax.plot(a, label="dip-buy on the real path"); ax.plot(b, label="same rule, drift removed"); ax.set_title(name); ax.set_xlabel("trading day")
axes[0].set_ylabel("cumulative log return"); axes[0].legend(); fig.suptitle("A dip-buy that only harvests drift collapses when drift is removed")
fig.tight_layout(); fig.savefig(os.path.join(DOCS, "dedrift.png"), dpi=120)

# limit-order adverse selection: per filled trade vs per signal
df = market(reversion=0.0, seed=9); e, h = dip_buy(df, hold=5)
c, lo, o = (df[k].to_numpy() for k in ("close", "low", "open")); atr = pd.Series(df.high - df.low).rolling(20).mean().to_numpy()
mkt = dc.hold_returns(c, e, h, scale=atr)
res = [("market at close", 1.0, float(mkt.mean()), dc.per_signal_value(mkt, np.ones(len(mkt), bool)))]
for off in (0.25, 0.5):
    f, px = dc.limit_fill(c, lo, o, atr, e, offset_atr=off); ok = e + 1 < len(c); ee = e[ok]
    val = np.where(f, (c[np.minimum(ee + 1 + h[ok] - 1, len(c) - 1)] - px) / atr[ee], np.nan)
    res.append((f"limit {off} ATR below close", float(f.mean()), float(np.nanmean(val)), dc.per_signal_value(val, f)))
lt = pd.DataFrame(res, columns=["entry", "fill rate", "per filled trade (ATR)", "per signal (ATR)"]).round(3); print(lt.to_string(index=False))
lt.to_csv(os.path.join(DOCS, "limit_table.csv"), index=False)
