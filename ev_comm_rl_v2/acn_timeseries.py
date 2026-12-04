"""Utilities for loading the public ACN-Data Static per-session time series.

Expected layout:
ACN-Data-Static/
  time series data/
    caltech/<site>/*.csv.gz
    jpl/<site>/*.csv.gz

Each compressed file contains timestamp, charging current, pilot signal,
voltage, charging state, cumulative energy and power.
"""
from pathlib import Path
import re
import gzip
import pandas as pd
import numpy as np

COLS = {
    "current": "Charging Current (A)",
    "pilot": "Actual Pilot (A)",
    "voltage": "Voltage (V)",
    "state": "Charging State",
    "energy": "Energy Delivered (kWh)",
    "power": "Power (kW)",
}


def norm_session_id(value):
    """Normalize session IDs such as 2_39_78_362_2018-... to 2-39-78-362."""
    s = str(value).strip().replace("_", "-")
    # The first four numeric fields identify the ACN session/EVSE record.
    m = re.match(r"^(\d+-\d+-\d+-\d+)", s)
    return m.group(1) if m else s


def _candidate_key_from_filename(path):
    stem = path.name
    if stem.endswith(".csv.gz"):
        stem = stem[:-7]
    return norm_session_id(stem)


class ACNTimeSeriesStore:
    def __init__(self, root, cache_size=256):
        self.root = Path(root)
        self.ts_root = self.root / "time series data"
        self.cache = {}
        self.cache_size = int(cache_size)
        self.index = {}
        if not self.ts_root.exists():
            raise FileNotFoundError(
                f"ACN time-series directory not found: {self.ts_root}\n"
                "Download/clone ACN-Data-Static and set timeseries_root in config.py."
            )
        self._build_index()

    def _build_index(self):
        # Index only compressed CSV files; the first match for a session ID is retained.
        for p in self.ts_root.rglob("*.csv.gz"):
            key = _candidate_key_from_filename(p)
            self.index.setdefault(key, p)
        if not self.index:
            raise FileNotFoundError(f"No *.csv.gz time-series files found under {self.ts_root}")

    def has(self, session_id):
        return norm_session_id(session_id) in self.index

    def load(self, session_id):
        key = norm_session_id(session_id)
        if key in self.cache:
            return self.cache[key].copy()
        if key not in self.index:
            raise KeyError(f"No ACN time series found for session {session_id} (key={key})")
        path = self.index[key]
        df = pd.read_csv(path, compression="gzip")
        # Static snapshot uses timestamp as first column.
        first = df.columns[0]
        df = df.rename(columns={first: "timestamp"})
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        for c in COLS.values():
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.dropna(subset=["timestamp"]).sort_values("timestamp").drop_duplicates("timestamp")
        # Fill only short measurement gaps; do not invent long traces.
        for c in [COLS["current"], COLS["pilot"], COLS["voltage"], COLS["power"], COLS["energy"]]:
            if c in df.columns:
                df[c] = df[c].interpolate(limit=3).ffill().bfill()
        if len(self.cache) >= self.cache_size:
            self.cache.pop(next(iter(self.cache)))
        self.cache[key] = df.copy()
        return df

    def profile(self, session_id, elapsed_seconds, dt_seconds):
        """Return a fixed-rate trace aligned to episode elapsed time."""
        df = self.load(session_id)
        if df.empty:
            return None
        t0 = df["timestamp"].iloc[0]
        target = pd.date_range(t0, periods=max(1, int(np.ceil(elapsed_seconds / dt_seconds)) + 1),
                               freq=pd.to_timedelta(dt_seconds, unit="s"), tz="UTC")
        # We only need the value at one elapsed time here.
        ts = t0 + pd.to_timedelta(float(elapsed_seconds), unit="s")
        row = df.iloc[(df["timestamp"] - ts).abs().argsort()[:1]].iloc[0]
        return {
            "current_a": float(row.get(COLS["current"], 0.0) or 0.0),
            "pilot_a": float(row.get(COLS["pilot"], 0.0) or 0.0),
            "voltage_v": float(row.get(COLS["voltage"], 240.0) or 240.0),
            "power_kw": float(row.get(COLS["power"], 0.0) or 0.0),
            "energy_kwh": float(row.get(COLS["energy"], 0.0) or 0.0),
            "state": float(row.get(COLS["state"], 0.0) if np.isscalar(row.get(COLS["state"], 0.0)) else 0.0),
        }
