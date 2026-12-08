"""
test_phase1.py  --  automated checks for Phase 1.   Run:   python -m pytest test_phase1.py -v

Each test protects against a specific defect found in the original code.
"""
import numpy as np
import pandas as pd
import pytest

import data_policy as dp
from acn_timeseries import ACNTimeSeriesStore, session_key
from config import DATA_PATHS, TIMESERIES_ROOT
from preprocess import build_request_table, load_sessions, parse_user_inputs, to_utc


@pytest.fixture(scope="module")
def caltech():
    return load_sessions(DATA_PATHS["caltech"], "caltech")


@pytest.fixture(scope="module")
def jpl():
    return load_sessions(DATA_PATHS["jpl"], "jpl")


# ---------------------------------------------------------------- userInputs
def test_userinputs_list_is_parsed():
    """Defect: old parser expected a dict, so every request was lost."""
    s = "[{'kWhRequested': 59.5, 'milesRequested': 170, 'WhPerMile': 350, " \
        "'modifiedAt': 'Mon, 30 Apr 2018 15:08:54 GMT', 'requestedDeparture': 'Tue, 01 May 2018 00:17:49 GMT'}]"
    entries, status = parse_user_inputs(s)
    assert status == "ok" and len(entries) == 1
    st, tb = build_request_table(pd.Series([s]))
    assert tb["kWhRequested"].iloc[0] == 59.5
    assert bool(tb["request_consistent"].iloc[0])           # 170 miles x 350 Wh/mile = 59.5 kWh


def test_last_edit_wins_by_modified_time_not_list_order():
    """Edits are sorted by modifiedAt; the list order in the file must not matter."""
    s = ("[{'kWhRequested': 8.0, 'modifiedAt': 'Wed, 05 Sep 2018 11:25:51 GMT', 'requestedDeparture': 'Wed, 05 Sep 2018 16:02:09 GMT'},"
         " {'kWhRequested': 24.0, 'modifiedAt': 'Wed, 05 Sep 2018 11:08:31 GMT', 'requestedDeparture': 'Wed, 05 Sep 2018 15:45:09 GMT'}]")
    _, tb = build_request_table(pd.Series([s]))
    assert tb["kWhRequested"].iloc[0] == 8.0 and tb["kWhRequested_first"].iloc[0] == 24.0


def test_bad_inputs_are_flagged_not_crashed():
    st, tb = build_request_table(pd.Series([np.nan, "garbage", "[]"]))
    assert st.tolist() == ["no_userInputs", "parse_error", "empty"]
    assert tb["kWhRequested"].isna().all()


def test_timestamp_guard_refuses_silent_data_loss():
    """Defect class: pandas silently turning unparseable dates into NaT."""
    with pytest.raises(ValueError):
        to_utc(pd.Series(["not a date"] * 50 + ["Tue, 01 May 2018 00:17:49 GMT"]), "x")


def test_all_requested_departures_parse(caltech, jpl):
    for d in (caltech, jpl):
        assert d.loc[d["has_request"], "requestedDeparture"].isna().sum() == 0


def test_request_counts_match_raw_csv(caltech, jpl):
    for site, d in (("caltech", caltech), ("jpl", jpl)):
        raw = pd.read_csv(DATA_PATHS[site])
        assert d["has_request"].sum() >= 0.99 * raw["userInputs"].notna().sum()


def test_requested_energy_is_not_silently_delivered(caltech):
    """No session may claim a 'requested' source unless it has a real request."""
    assert (caltech.loc[caltech["energy_source"] == "requested", "has_request"]).all()
    fb = caltech[caltech["energy_source"] == "delivered_fallback"]
    assert len(fb) > 0 and (fb["energy_required"] == fb["kWhDelivered"].clip(lower=0.1)).all()


# ---------------------------------------------------------------- keys
def test_session_key_format():
    assert session_key("2_39_123_23_2018-05-01 17:11:32.081386") == "2-39-123-23-2018-05-01T17-11-32-081386"
    assert session_key("2_39_123_23_2018-05-01 17:11:32") == "2-39-123-23-2018-05-01T17-11-32-000000"
    assert session_key("garbage") is None


def test_session_ids_unique_and_keys_unique(caltech, jpl):
    """Defect: old key gave 55 keys for 31,424 sessions."""
    for d in (caltech, jpl):
        keys = d["sessionID"].map(session_key)
        assert keys.notna().all()
        assert keys.nunique() == len(d)


# ---------------------------------------------------------------- splits
def test_splits_are_chronological_and_disjoint(caltech, jpl):
    for d in (caltech, jpl):
        assert (d["split"] != "unassigned").all()
        spans = [(d[d["split"] == s]["date_local"].min(), d[d["split"] == s]["date_local"].max()) for s in dp.SPLIT_ORDER]
        for (lo1, hi1), (lo2, hi2) in zip(spans[:-1], spans[1:]):
            assert hi1 < lo2, "a later split starts before an earlier split ends (leakage)"


def test_split_sizes_reasonable(caltech, jpl):
    for d in (caltech, jpl):
        for s in dp.SPLIT_ORDER:
            assert (d["split"] == s).sum() > 1000


# ---------------------------------------------------------------- time series (only if the dataset is present)
ts_present = (TIMESERIES_ROOT / "time series data").exists()


@pytest.mark.skipif(not ts_present, reason="ACN-Data-Static folder not found")
def test_trace_matches_its_own_session(caltech):
    """The matched trace must contain the SAME energy as the CSV row (max energy, not last sample)."""
    store = ACNTimeSeriesStore(TIMESERIES_ROOT)
    cov = store.coverage(caltech["sessionID"].astype(str))
    cand = caltech[cov & caltech["eligible_core"].to_numpy()]
    assert len(cand) > 0, "no eligible session has a trace file"
    sub = cand.sample(min(40, len(cand)), random_state=0)
    ok = 0
    for _, r in sub.iterrows():
        e = store.load(r.sessionID)["Energy Delivered (kWh)"].max()
        ok += abs(e - r.kWhDelivered) <= max(0.5, 0.02 * r.kWhDelivered)
    assert ok / len(sub) >= 0.95
