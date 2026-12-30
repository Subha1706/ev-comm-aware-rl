"""
test_phase3.py  --  automated checks for the grid.   Run:  python -m pytest test_phase3.py -v

The revised proposal: "controlled-load unit tests (known load -> known voltage drop / loss) before any RL run".
Tests 1-12 need no data.  The last tests replay real days and are skipped if Phase 1 outputs are missing.
"""
import collections
from pathlib import Path

import numpy as np
import pandapower.networks as pn
import pytest

from grid_ieee33 import (N_BUS, V_BASE_KV, S_BASE_MVA, Feeder, GridParams, bus_power_mw, map_stations_to_buses)

F = Feeder(GridParams(source_vm_pu=1.03, base_load_scale=0.7))


def inj(**buses):
    p = np.zeros(N_BUS)
    for k, v in buses.items():
        p[int(k[1:])] = v
    return p


# ------------------------------------------------------------------ the network itself
def test_feeder_is_a_connected_radial_tree():
    assert N_BUS == 33
    assert int(F.net.line.in_service.sum()) == 32 and int((~F.net.line.in_service).sum()) == 5
    assert F.parent[0] == -1 and np.all(F.parent[1:] >= 0)
    depth = F.D.sum(axis=0)                                            # lines on the path root -> bus j
    assert np.all(depth >= 1)


def test_classic_feeder_reproduces_published_baran_wu_numbers():
    r = Feeder(GridParams(source_vm_pu=1.0, base_load_scale=1.0)).solve_fast(np.zeros(N_BUS))
    assert r.v_min == pytest.approx(0.9131, abs=1e-3) and r.v_min_bus == 17
    assert 1000 * r.loss_mw == pytest.approx(202.7, abs=0.5)           # the well-known 202.7 kW of the 33-bus feeder
    assert r.p_import_mw == pytest.approx(3.715 + r.loss_mw, abs=1e-6)


def test_ratings_follow_the_documented_rule():
    classic = Feeder(GridParams(source_vm_pu=1.0, base_load_scale=1.0)).solve_fast(np.zeros(N_BUS))
    assert np.all(np.isfinite(F.rating_ka)) and F.rating_ka.max() < 1.0 and F.rating_ka.min() >= 0.15 - 1e-12
    assert classic.line_loading_max_pct == pytest.approx(100.0 / 1.25, abs=0.01)   # rated at 125 % of classic full load
    assert F.trafo_rating_mva == 6.0
    assert F.net.line.max_i_ka.max() < 1.0                                          # the old 99,999 kA rating is gone


# ------------------------------------------------------------------ controlled-load tests (known load -> known answer)
def _path_resistance_ohm(bus):
    """Independent of Feeder internals: straight from the raw pandapower line table."""
    L = pn.case33bw().line
    L = L[L.in_service]
    adj = collections.defaultdict(list)
    for _, r in L.iterrows():
        adj[int(r.from_bus)].append((int(r.to_bus), r.r_ohm_per_km * r.length_km))
        adj[int(r.to_bus)].append((int(r.from_bus), r.r_ohm_per_km * r.length_km))
    dist, q = {0: 0.0}, [0]
    while q:
        u = q.pop(0)
        for v, r in adj[u]:
            if v not in dist:
                dist[v] = dist[u] + r
                q.append(v)
    return dist[bus]


@pytest.mark.parametrize("bus", [2, 8, 17, 32])
def test_small_load_gives_the_hand_calculated_voltage_drop(bus):
    """First-order Ohm's law: dV = R_path * dP / V.  The solver may differ slightly because the constant-power
    base loads draw a little more current as the voltage falls (about +3.5 %), so we allow 6 %."""
    dP = 0.01                                                           # 10 kW
    a, b = F.solve_fast(np.zeros(N_BUS)), F.solve_fast(inj(**{f"b{bus}": dP}))
    predicted = (_path_resistance_ohm(bus) / (V_BASE_KV ** 2 / S_BASE_MVA)) * dP / S_BASE_MVA / a.vm[bus]
    assert (a.vm[bus] - b.vm[bus]) == pytest.approx(predicted, rel=0.06)


def test_adding_load_never_raises_any_voltage_and_ancestors_drop_less():
    a, b = F.solve_fast(np.zeros(N_BUS)), F.solve_fast(inj(b17=0.3))
    drop = a.vm - b.vm
    assert drop[0] == 0.0                                               # the source does not move
    assert np.all(drop >= -1e-12)
    k, anc = 17, []
    while F.parent[k] != -1:
        k = F.parent[k]; anc.append(k)
    assert all(drop[x] <= drop[17] + 1e-12 for x in anc)                # buses nearer the source sag less


def test_power_balance_import_equals_load_plus_losses():
    p = inj(b17=0.4, b24=0.3, b32=0.2)
    for r in (F.solve_fast(p), F.solve_pp(p)):
        load = 0.7 * F.P_base.sum() + p.sum()
        assert r.p_import_mw == pytest.approx(load + r.loss_mw, abs=1e-6)


def test_losses_grow_faster_than_the_load():
    l0 = F.solve_fast(np.zeros(N_BUS)).loss_mw
    l1 = F.solve_fast(inj(b17=0.3)).loss_mw - l0
    l2 = F.solve_fast(inj(b17=0.6)).loss_mw - l0
    assert l1 > 0 and l2 > 2.0 * l1                                     # I^2 R is convex


def test_fast_solver_matches_pandapower_on_random_cases():
    rng = np.random.default_rng(0)
    for _ in range(60):
        p = np.zeros(N_BUS)
        k = rng.integers(1, 12)
        p[rng.integers(1, 33, k)] = rng.uniform(0.05, 0.5, k)
        s = rng.uniform(0.4, 0.9)
        a, b = F.solve_fast(p, s), F.solve_pp(p, s)
        assert np.abs(a.vm - b.vm).max() < 1e-6
        assert np.abs(a.line_loading_pct - b.line_loading_pct).max() < 1e-3
        assert a.trafo_loading_pct == pytest.approx(b.trafo_loading_pct, abs=1e-3)
        assert a.loss_mw == pytest.approx(b.loss_mw, abs=1e-6)


def test_batch_solver_equals_step_by_step():
    P = np.zeros((20, N_BUS)); P[:, 17] = np.linspace(0, 0.4, 20); P[:, 24] = np.linspace(0.3, 0, 20)
    S = F.solve_fast_batch(P)
    for i in range(20):
        assert S.v_min[i] == pytest.approx(F.solve_fast(P[i]).v_min, abs=1e-12)


def test_voltage_collapse_is_flagged_and_does_not_poison_other_steps():
    P = np.zeros((3, N_BUS)); P[1, 17] = 80.0; P[2, 17] = 0.2
    S = F.solve_fast_batch(P)
    assert S.converged.tolist() == [True, False, True]
    assert F.check_batch(S)["violated"].tolist()[1] is True or bool(F.check_batch(S)["violated"][1])
    assert S.v_min[2] == pytest.approx(F.solve_fast(inj(b17=0.2)).v_min, abs=1e-12)


# ------------------------------------------------------------------ the constraint checker itself
def test_voltage_limit_detected():
    c = F.check_batch(F.solve_fast_batch(inj(b17=0.5)[None, :]))
    assert bool(c["violated"][0]) and c["v_low"][0] > 0 and c["line_over_pct"][0] == 0


def test_thermal_limits_are_detected_when_they_are_exceeded():
    """In our scenarios thermal limits never bind (see report), so prove the DETECTOR works with a huge head-of-feeder load."""
    c = F.check_batch(F.solve_fast_batch(inj(b1=5.0)[None, :]))
    assert c["line_over_pct"][0] > 0 and c["trafo_over_pct"][0] > 0 and c["v_low"][0] == 0


def test_no_violation_without_ev_in_every_scenario():
    from site_grid import SCENARIOS, feeder_for
    for scn in SCENARIOS.values():
        f = feeder_for(scn)
        assert not f.check_batch(f.solve_fast_batch(np.zeros((1, N_BUS))))["violated"][0]


# ------------------------------------------------------------------ EV-to-bus mapping
def test_mapping_is_deterministic_spreads_and_conserves_power():
    hosting = (13, 17, 21, 24, 32)
    ids = [f"2-39-{i}-{i}" for i in range(55)]
    a = map_stations_to_buses(ids, hosting)
    b = map_stations_to_buses(list(reversed(ids)), hosting)[::-1]
    assert np.array_equal(a, b)                                          # order independent
    assert set(a) <= set(hosting) and len(set(a)) == len(hosting)        # every hosting bus is used
    kw = np.random.default_rng(0).uniform(0, 7, 55)
    assert bus_power_mw(kw, a, 9.0).sum() == pytest.approx(kw.sum() * 9.0 / 1000.0)


# ------------------------------------------------------------------ real days (skipped if Phase 1 outputs are missing)
MASTER_OK = (Path(__file__).resolve().parent / "phase1_outputs" / "sessions_master_caltech.csv.gz").exists()
needs_data = pytest.mark.skipif(not MASTER_OK, reason="run phase1_data_report.py first")


def _weekday_train_days(site, n):
    import pandas as pd
    from charging_site import list_days, load_master
    m = load_master(site)
    days = [d for d in list_days(m, "train", 8) if pd.Timestamp(d).dayofweek < 5]
    return m, [days[i] for i in np.random.default_rng(3).choice(len(days), n, replace=False)]


@needs_data
@pytest.mark.parametrize("site", ["caltech", "jpl"])
def test_constraints_bind_and_get_stricter_across_scenarios(site):
    """The gate of the whole phase: uncontrolled charging violates limits (they BIND), more so as the feeder gets busier."""
    from charging_site import build_day
    from ev_model import load_params
    from site_grid import SCENARIOS, bus_assignment, feeder_for, fleet_multiplier, run_day
    prm = load_params()
    m, days = _weekday_train_days(site, 8)
    counts = {}
    for name, scn in SCENARIOS.items():
        f, w = feeder_for(scn), fleet_multiplier(scn, site, prm)
        counts[name] = sum(run_day(sc, f, bus_assignment(sc, scn), w, 1.0).check["violated"].any() for sc in (build_day(m, d, prm) for d in days))
    assert counts["moderate"] <= counts["high"] <= counts["stressed"]
    assert counts["stressed"] >= 3                                       # binds on at least 3 of 8 typical weekdays
    assert counts["moderate"] < 8                                        # not hopeless even in the mildest scenario


@needs_data
def test_throttle_search_is_safe_and_tight():
    from charging_site import build_day
    from ev_model import load_params
    from site_grid import SCENARIOS, bus_assignment, feeder_for, fleet_multiplier, max_safe_throttle, run_day
    prm, scn = load_params(), SCENARIOS["stressed"]
    f, w = feeder_for(scn), fleet_multiplier(scn, "caltech", prm)
    m, days = _weekday_train_days("caltech", 8)
    checked = 0
    for d in days:
        sc = build_day(m, d, prm); bus = bus_assignment(sc, scn)
        if not run_day(sc, f, bus, w, 1.0).check["violated"].any():
            assert max_safe_throttle(sc, f, bus, w) == 1.0
            continue
        a = max_safe_throttle(sc, f, bus, w)
        assert 0.0 < a < 1.0
        assert not run_day(sc, f, bus, w, a).check["violated"].any()                     # safe
        assert run_day(sc, f, bus, w, min(1.0, a + 0.05)).check["violated"].any()        # and tight
        checked += 1
    assert checked >= 2


@needs_data
def test_grid_does_not_change_how_cars_charge():
    from charging_site import build_day
    from ev_model import load_params
    from site_grid import SCENARIOS, bus_assignment, feeder_for, fleet_multiplier, run_day
    prm = load_params()
    m, days = _weekday_train_days("caltech", 1)
    sc = build_day(m, days[0], prm)
    e = [run_day(sc, feeder_for(s), bus_assignment(sc, s), fleet_multiplier(s, "caltech", prm), 0.8).sim.delivered.sum() for s in SCENARIOS.values()]
    assert e[0] == e[1] == e[2]


@needs_data
def test_real_day_solve_matches_pandapower_step_by_step():
    from charging_site import build_day
    from ev_model import load_params
    from site_grid import SCENARIOS, bus_assignment, feeder_for, fleet_multiplier, run_day
    prm, scn = load_params(), SCENARIOS["stressed"]
    f = feeder_for(scn)
    m, days = _weekday_train_days("jpl", 1)
    sc = build_day(m, days[0], prm)
    run = run_day(sc, f, bus_assignment(sc, scn), fleet_multiplier(scn, "jpl", prm), 1.0)
    for i in np.flatnonzero(run.p_bus_mw.sum(axis=1) > 0)[::15]:
        assert np.abs(f.solve_fast(run.p_bus_mw[i]).vm - f.solve_pp(run.p_bus_mw[i]).vm).max() < 1e-6
