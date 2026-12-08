"""
preprocess.py  --  PHASE 1 (revised)

WHAT CHANGED vs the original (tag original-v2):
  1. userInputs is a LIST of user edits, not a dict.  The old parser silently
     returned {} for every row, so kWhRequested was NaN for 100% of sessions.
  2. "Requested" and "delivered" energy are kept as separate columns.  The
     column `energy_source` says which one `energy_required` came from, so a
     fallback to delivered energy can never happen silently.
  3. Raw durations are kept (`session_hours_raw`); clipping is recorded in flags.
  4. Every quality problem is an explicit True/False flag (f_*), not a hidden fix.
  5. Local-time columns and the chronological `split` label are added.
"""
import ast
import numpy as np
import pandas as pd

import data_policy as dp

REQUIRED = [
    "connectionTime", "disconnectTime", "doneChargingTime",
    "kWhDelivered", "stationID", "spaceID", "siteID", "userInputs", "sessionID",
]


# ----------------------------------------------------------------------------
# 1. userInputs parsing
# ----------------------------------------------------------------------------
def to_utc(series, name, max_bad_frac=0.01):
    """Parse timestamp strings ELEMENT BY ELEMENT (format='mixed').

    Why: with the default, pandas guesses ONE format from the first value and, with
    errors='coerce', silently turns every non-matching value into NaT (missing).
    That bug silently deleted 93% of requested departures in an early draft of this
    file.  The guard below stops the program if more than 1% of values fail to parse.
    """
    parsed = pd.to_datetime(series, utc=True, errors="coerce", format="mixed")
    bad = parsed.isna() & series.notna()
    if len(series) and bad.sum() / max(1, series.notna().sum()) > max_bad_frac:
        raise ValueError(f"{name}: {int(bad.sum())} timestamps failed to parse "
                         f"({bad.sum() / max(1, series.notna().sum()):.1%}) -- refusing to continue")
    return parsed


def parse_user_inputs(x):
    """Return (entries, status).  entries = list of dicts (possibly empty).

    status: 'no_userInputs' | 'parse_error' | 'empty' | 'ok'
    """
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return [], "no_userInputs"
    if isinstance(x, (list, tuple)):
        v = list(x)
    elif isinstance(x, dict):
        v = [x]
    else:
        try:
            v = ast.literal_eval(str(x))
        except Exception:
            return [], "parse_error"
    if isinstance(v, dict):
        v = [v]
    if not isinstance(v, list):
        return [], "parse_error"
    v = [e for e in v if isinstance(e, dict)]
    return (v, "ok") if v else ([], "empty")


def build_request_table(user_inputs):
    """Vectorised: collapse every row's LIST of user edits into one row of request info.

    Returns (status, table), both indexed like `user_inputs`.

    Rule (documented design decision):
      * Sort a session's edits by `modifiedAt`.
      * kWhRequested       = the LAST edit with a positive kWhRequested  (what the user finally asked for)
      * kWhRequested_first = the FIRST such edit                         (what they asked at the start)
      * requestedDeparture / minutesAvailable / miles / WhPerMile come from the final edit.
    """
    status, recs = [], []
    for i, x in enumerate(user_inputs.tolist()):
        entries, st = parse_user_inputs(x)
        status.append(st)
        for j, e in enumerate(entries):
            recs.append((i, j, e.get("kWhRequested"), e.get("modifiedAt"), e.get("requestedDeparture"),
                         e.get("minutesAvailable"), e.get("milesRequested"), e.get("WhPerMile")))
    status = pd.Series(status, index=user_inputs.index, dtype=object)
    n = len(user_inputs)
    cols = ["row", "j", "kwh", "mod", "dep", "minutes", "miles", "whpm"]
    E = pd.DataFrame(recs, columns=cols)
    E["kwh"] = pd.to_numeric(E["kwh"], errors="coerce")
    E["minutes"] = pd.to_numeric(E["minutes"], errors="coerce")
    E["miles"] = pd.to_numeric(E["miles"], errors="coerce")
    E["whpm"] = pd.to_numeric(E["whpm"], errors="coerce")
    E["mod"] = to_utc(E["mod"], "userInputs.modifiedAt")
    E["dep"] = to_utc(E["dep"], "userInputs.requestedDeparture")

    table = pd.DataFrame(index=range(n))
    table["n_inputs"] = E.groupby("row").size().reindex(range(n)).fillna(0).astype(int)
    V = E[E["kwh"] > 0].sort_values(["row", "mod", "j"], na_position="last")
    table["valid_request_entries"] = V.groupby("row").size().reindex(range(n)).fillna(0).astype(int)
    first, final = V.groupby("row").first(), V.groupby("row").last()
    table["kWhRequested"] = final["kwh"].reindex(range(n))
    table["kWhRequested_first"] = first["kwh"].reindex(range(n))
    table["requestedDeparture"] = final["dep"].reindex(range(n))
    table["minutesAvailable"] = final["minutes"].reindex(range(n))
    table["milesRequested"] = final["miles"].reindex(range(n))
    table["WhPerMile"] = final["whpm"].reindex(range(n))
    table["modifiedAt_first"] = first["mod"].reindex(range(n))
    table["modifiedAt_final"] = final["mod"].reindex(range(n))
    calc = table["milesRequested"] * table["WhPerMile"] / 1000.0
    ok = (table["kWhRequested"] - calc).abs() <= dp.REQUEST_CONSISTENCY_TOL_KWH
    table["request_consistent"] = ok.where(calc.notna() & table["kWhRequested"].notna())
    table.index = user_inputs.index
    return status, table


# ----------------------------------------------------------------------------
# 2. Session loading
# ----------------------------------------------------------------------------
def load_sessions(path, site, require_request=False):
    """Load one site's sessions with explicit derived columns and quality flags.

    require_request=True keeps only sessions that have a real user request
    (use this for experiments; the default keeps everything so you can audit).
    """
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{site}: missing columns: {missing}")

    for c in ["connectionTime", "disconnectTime", "doneChargingTime"]:
        df[c] = to_utc(df[c], c, max_bad_frac=0.2 if c == "doneChargingTime" else 0.01)
    df["kWhDelivered"] = pd.to_numeric(df["kWhDelivered"], errors="coerce")
    df = df.dropna(subset=["connectionTime", "disconnectTime", "kWhDelivered"]).copy()
    df = df[df["disconnectTime"] >= df["connectionTime"]].copy()
    df["site_name"] = site

    # --- durations: keep raw, never overwrite -----------------------------------
    df["session_hours_raw"] = (df["disconnectTime"] - df["connectionTime"]).dt.total_seconds() / 3600.0
    df["done_hours"] = (df["doneChargingTime"] - df["connectionTime"]).dt.total_seconds() / 3600.0

    # --- user inputs --------------------------------------------------------------
    status, summ = build_request_table(df["userInputs"])
    df["input_status"] = status
    for c in summ.columns:
        df[c] = summ[c]
    df["has_request"] = df["kWhRequested"].notna() & (df["kWhRequested"] > 0)

    # --- energy requirement (explicit about its source) --------------------------
    df["energy_source"] = np.where(df["has_request"], "requested", "delivered_fallback")
    df["energy_required"] = df["kWhRequested"].where(df["has_request"], df["kWhDelivered"])
    df["energy_required"] = df["energy_required"].clip(lower=0.1)
    df["energy_ratio"] = df["kWhDelivered"] / df["kWhRequested"].where(df["has_request"])

    # --- backward-compatible clipped duration (old code expects this name) -------
    df["session_hours"] = df["session_hours_raw"].clip(lower=0.05, upper=24)

    # --- requested window ---------------------------------------------------------
    df["window_hours_requested"] = (df["requestedDeparture"] - df["connectionTime"]).dt.total_seconds() / 3600.0
    stay = df["session_hours_raw"].clip(lower=0.05)
    df["implied_kw_actual"] = df["kWhRequested"] / stay            # power needed to meet the request in the ACTUAL stay
    df["request_entry_delay_min"] = (df["modifiedAt_first"] - df["connectionTime"]).dt.total_seconds() / 60.0

    # --- local-time columns (for hour-of-day analysis) ----------------------------
    local = df["connectionTime"].dt.tz_convert(dp.LOCAL_TZ)
    df["conn_local"] = local
    df["date_local"] = local.dt.tz_localize(None).dt.normalize()
    df["hour_local"] = local.dt.hour + local.dt.minute / 60.0
    df["dow"] = local.dt.dayofweek
    df["is_weekend"] = df["dow"] >= 5
    df["year_month"] = local.dt.strftime("%Y-%m")

    # --- explicit quality flags (True = PROBLEM) ----------------------------------
    df["f_no_request"] = ~df["has_request"]
    df["f_duration_short"] = df["session_hours_raw"] < dp.MIN_DURATION_H
    df["f_duration_long"] = df["session_hours_raw"] > dp.MAX_DURATION_H
    df["f_request_too_large"] = df["kWhRequested"] > dp.MAX_REQUEST_KWH
    df["f_window_invalid"] = df["window_hours_requested"].isna() | (df["window_hours_requested"] < dp.MIN_WINDOW_H)
    df["f_infeasible_evse"] = df["implied_kw_actual"] > dp.EVSE_MAX_KW
    df["eligible_core"] = ~(df["f_no_request"] | df["f_duration_short"] | df["f_duration_long"]
                            | df["f_request_too_large"] | df["f_window_invalid"])
    df["eligible_feasible"] = df["eligible_core"] & ~df["f_infeasible_evse"]

    # --- chronological split --------------------------------------------------------
    df["split"] = dp.assign_split(df["date_local"])

    if require_request:
        df = df[df["has_request"]].copy()
    return df.reset_index(drop=True)


def load_combined(caltech_path, jpl_path, require_request=False):
    cal = load_sessions(caltech_path, "caltech", require_request)
    jpl = load_sessions(jpl_path, "jpl", require_request)
    return pd.concat([cal, jpl], ignore_index=True)


if __name__ == "__main__":
    import sys
    cal = sys.argv[1] if len(sys.argv) > 1 else "caltech_local_sessions.csv"
    jpl = sys.argv[2] if len(sys.argv) > 2 else "jpl_local_sessions.csv"
    df = load_combined(cal, jpl)
    print(df[["site_name", "connectionTime", "kWhDelivered", "kWhRequested", "energy_source", "split"]].head())
    print("Rows:", len(df), "| with request:", int(df.has_request.sum()))
