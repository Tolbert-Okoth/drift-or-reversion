import unittest

import numpy as np
import pandas as pd

import driftcheck as dc


def ohlc(n=600, drift=0.001, seed=0):
    g = np.random.default_rng(seed); c = 100 * np.exp(np.cumsum(drift + 0.01 * g.standard_normal(n)))
    o = np.r_[c[0], c[:-1]]; h = np.maximum(o, c) * 1.003; lo = np.minimum(o, c) * 0.997
    return pd.DataFrame(dict(open=o, high=h, low=lo, close=c), index=pd.bdate_range("2020-01-01", periods=n))


class DriftCheckTests(unittest.TestCase):
    def test_dedrift_removes_mean_and_keeps_shape(self):
        df = ohlc(); dd = dc.dedrift_ohlc(df)
        self.assertAlmostEqual(np.diff(np.log(dd.close)).mean(), 0.0, places=12)
        np.testing.assert_allclose(np.log(dd.high / dd.close), np.log(df.high / df.close))
        np.testing.assert_allclose(np.abs(np.diff(np.log(dd.close)) - np.diff(np.log(df.close))).std(), 0.0, atol=1e-12)

    def test_timing_placebo_detects_planted_timing(self):
        c = np.cumsum(np.ones(500)) + 100.0; c[np.arange(50, 450, 20) + 1] += 5   # jump the bar after each entry
        entries = np.arange(50, 450, 20); holds = np.ones(len(entries), int)
        out = dc.timing_placebo(c, entries, holds, n_rep=200, seed=1)
        self.assertTrue(out["passes"]); self.assertGreater(out["real_mean"], out["placebo_p95"])

    def test_timing_placebo_null_on_pure_drift(self):
        c = 100 + np.arange(1000) * 0.1
        out = dc.timing_placebo(c, np.arange(10, 900, 7), np.full(128, 3), n_rep=100, seed=2)
        self.assertFalse(out["passes"]); self.assertAlmostEqual(out["real_mean"], 0.3, places=9)

    def test_limit_fill_rules(self):
        close = np.array([100., 100., 100.]); low = np.array([99., 99.5, 98.]); open_ = np.array([100., 99.0, 100.]); atr = np.full(3, 2.0)
        f, px = dc.limit_fill(close, low, open_, atr, [0, 1], offset_atr=0.25)        # limits at 99.5
        self.assertTrue(f[0]); self.assertEqual(px[0], 99.0)                              # gap below the limit fills at the open
        self.assertTrue(f[1]); self.assertEqual(px[1], 99.5)
        f2, _ = dc.limit_fill(close, low, open_, atr, [0], at_low=True)                    # limit at 99, next low 99.5 -> no fill
        self.assertFalse(f2[0])

    def test_per_signal_counts_misses_as_zero(self):
        self.assertAlmostEqual(dc.per_signal_value([1.0, np.nan, 3.0, np.nan], [True, False, True, False]), 1.0)

    def test_stop_and_reverse_and_returns(self):
        lg = np.array([0, 1, 0, 0, 0, 0], bool); sh = np.array([0, 0, 0, 1, 0, 0], bool)
        pos = dc.stop_and_reverse(lg, sh)
        np.testing.assert_array_equal(pos, [0, 0, 1, 1, -1, -1])
        o = np.full(6, 100.0); c = np.full(6, 101.0)
        r = dc.position_returns(pos, o, c)
        self.assertAlmostEqual(r[2], 0.01)

    def test_stack_overlap_and_redundancy(self):
        a = np.array([1, 1, 0, 1, 0], bool); b = np.array([1, 1, 1, 1, 0], bool)
        m = dc.stack_overlap({"a": a, "b": b}); self.assertEqual(m.loc["a", "b"], 1.0)
        red = dc.redundant_stacks({"K1": ("a",), "K2": ("a", "b")}, {"a": a, "b": b}); self.assertEqual(red, {"K2": "K1"})

    def test_circular_shift_and_ci(self):
        df = ohlc(800, seed=4); pos = np.ones(800); pos[:100] = 0
        out = dc.circular_shift_placebo(pos, df.open.to_numpy(), df.close.to_numpy(), n_rep=50, seed=0)
        self.assertFalse(out["passes"])
        lo, hi = dc.block_bootstrap_ci(np.random.default_rng(0).normal(0.001, 0.01, 1000), n_rep=500)
        self.assertLess(lo, hi)


if __name__ == "__main__":
    unittest.main()
