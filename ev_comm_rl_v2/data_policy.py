"""
data_policy.py  --  PHASE 1: single source of truth for every data rule.

Why a separate file?  If a threshold or a split date lives in three different
scripts, the three drift apart and your results stop being comparable.  Every
later phase (environment, baselines, RL) imports these constants from HERE.

Change a value here, re-run phase1_data_report.py, and everything stays consistent.
"""
import pandas as pd

LOCAL_TZ = "America/Los_Angeles"      # both Caltech and JPL sites (see 'timezone' column)

# ---- Plausibility thresholds (ASSUMPTIONS -- justify them in your report) -------
EVSE_MAX_KW      = 6.6    # Level-2 port, ~32 A x 208 V.  ASSUMPTION: confirm from ACN documentation.
MIN_DURATION_H   = 0.25   # shorter than 15 min = probably a plug glitch, not a real session
MAX_DURATION_H   = 48.0   # longer than 2 days = parked car, not a charging need
MAX_REQUEST_KWH  = 100.0  # larger than any real battery (largest delivered in data: 108.8, a single row)
MIN_WINDOW_H     = 0.25   # requested-departure window must be at least 15 min
REQUEST_CONSISTENCY_TOL_KWH = 0.15   # |kWhRequested - miles*Wh/mile/1000| tolerance

# ---- Chronological splits (by LOCAL connection date) ------------------------------
# Demand collapses in March 2020 (COVID).  So:
#   train / val / test_id   = pre-COVID regime, in strict time order  (no shuffling!)
#   test_shift              = COVID + post-COVID regime -> a *temporal distribution-shift* test (Phase 8)
SPLIT_BOUNDS = [
    ("train",      "2018-01-01", "2019-06-30"),
    ("val",        "2019-07-01", "2019-10-31"),
    ("test_id",    "2019-11-01", "2020-02-29"),
    ("test_shift", "2020-03-01", "2099-12-31"),
]
SPLIT_ORDER = [s[0] for s in SPLIT_BOUNDS]


def assign_split(local_dates):
    """Map each local connection date to 'train' / 'val' / 'test_id' / 'test_shift'."""
    d = pd.to_datetime(local_dates)
    out = pd.Series("unassigned", index=d.index, dtype=object)
    for name, lo, hi in SPLIT_BOUNDS:
        out[(d >= pd.Timestamp(lo)) & (d <= pd.Timestamp(hi))] = name
    return out
