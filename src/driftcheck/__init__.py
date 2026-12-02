"""driftcheck: is that dip-buying edge mean reversion, or just drift and exposure?"""
from .core import (annual_ir, block_bootstrap_ci, circular_shift_placebo, dedrift_ohlc, hold_returns, limit_fill, per_signal_value,
                   position_returns, redundant_stacks, stack_overlap, stop_and_reverse, timing_placebo)

__all__ = ["annual_ir", "block_bootstrap_ci", "circular_shift_placebo", "dedrift_ohlc", "hold_returns", "limit_fill", "per_signal_value",
           "position_returns", "redundant_stacks", "stack_overlap", "stop_and_reverse", "timing_placebo"]
__version__ = "0.1.0"
