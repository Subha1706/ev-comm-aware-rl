"""
test_phase2.py  --  automated checks for the EV environment.   Run:  python -m pytest test_phase2.py -v

Most tests use tiny hand-made scenarios whose correct answer we can compute by hand, so they do not
depend on your data.  The last tests replay real days and are skipped if Phase 1 outputs are missing.
"""
from pathlib import Path

import numpy as np
import pytest

from charging_site import (ChargingSiteSim, DayScenario, REQUIREMENTS, build_day, list_days, load_master)
from ev_model import EVModelParams, accept_power, make_vehicle, time_to_charge_h

PRM = EVModelParams()


def hand_scenario(cars, prm=PRM):
    """cars: list of dicts(arr, dep, e_req, p_max=6.6, cap=60, soc0=0.3)."""
    eta = prm.efficiency
    g = lambda k, d: np.array([c.get(k, d) for c in cars], dtype=float)
    cap, soc0, e = g("cap", 60.0), g("soc0", 0.3), g("e_req", 5.0)
    n = len(cars)
    return DayScenario(site="test", date=None, session_id=np.array([f"s{i}" for i in range(n)]),
                       arr_h=g("arr", 1.0), dep_h=g("dep", 9.0), decl_dep_h=g("dep", 9.0),
                       p_max=g("p_max", 6.6), capacity=cap, soc0=soc0, soc_final=soc0 + eta * e / cap,
                       e_req=e, e_raw=e, capped_batt=np.zeros(n, bool), capped_time=np.zeros(n, bool), params=prm)


def run_full(sc, u=1.0, **kw):
    sim = ChargingSiteSim(sc, **kw)
    while not sim.finished:
        sim.step(np.full(sc.n, u))
    return sim


# ------------------------------------------------------------------ battery physics
def test_acceptance_shape():
    assert accept_power(0.5, 6.6, PRM) == pytest.approx(6.6)
    assert accept_power(0.80, 6.6, PRM) == pytest.approx(6.6)
    assert accept_power(0.90, 6.6, PRM) == pytest.approx(3.3)          # (1-0.9)/(1-0.8) = 0.5
    assert accept_power(1.0, 6.6, PRM) == 0.0
    s = np.linspace(0.8, 0.999, 50)
    assert np.all(np.diff(accept_power(s, 6.6, PRM)) <= 1e-12)          # never increases in the taper


def test_closed_form_charge_time_matches_brute_force():
    C, p, eta = 60.0, 6.6, PRM.efficiency
    s, t, dt = 0.30, 0.0, 5 / 3600
    while s < 0.93:
        s += eta * float(accept_power(s, p, PRM)) * dt / C
        t += dt
    assert float(time_to_charge_h(0.30, 0.93, C, p, PRM)) == pytest.approx(t, rel=5e-3)


# ------------------------------------------------------------------ vehicle generation
def test_vehicle_is_reproducible_and_independent_of_other_sessions():
    a = make_vehicle("2_39_78_362_2018-04-25 11:08:04.400812", 12.0, 6.0, PRM, delivered_kwh=12.0)
    b = make_vehicle("2_39_78_362_2018-04-25 11:08:04.400812", 12.0, 6.0, PRM, delivered_kwh=12.0)
    c = make_vehicle("2_39_78_362_2018-04-25 11:08:04.400812", 12.0, 6.0, EVModelParams(seed=1), delivered_kwh=12.0)
    assert a == b
    assert (a.capacity_kwh, a.soc0) != (c.capacity_kwh, c.soc0)         # the seed matters


def test_vehicle_invariants_on_random_sessions():
    rng = np.random.default_rng(0)
    for i in range(400):
        raw, stay = rng.uniform(0.5, 100), rng.uniform(0.3, 14)
        v = make_vehicle(f"r{i}", raw, stay, PRM, delivered_kwh=min(raw, 20))
        assert PRM.min_pmax_kw <= v.p_max_kw <= PRM.evse_max_kw
        assert PRM.capacity_min_kwh <= v.capacity_kwh <= PRM.capacity_max_kwh
        assert PRM.soc_init_low - 1e-9 <= v.soc0 < v.soc_final <= PRM.soc_cap + 1e-9
        assert v.soc_final == pytest.approx(v.soc0 + PRM.efficiency * v.e_req_ac_kwh / v.capacity_kwh, abs=1e-9)
        assert v.e_req_ac_kwh <= v.e_req_raw_kwh + 1e-9 or v.e_req_ac_kwh == pytest.approx(0.1)
        need = float(time_to_charge_h(v.soc0, v.soc_final, v.capacity_kwh, v.p_max_kw, PRM))
        assert need <= PRM.feasibility_margin * stay + 1e-6 or v.e_req_ac_kwh == pytest.approx(0.1)


def test_time_cap_is_active_and_tight():
    v = make_vehicle("x", 80.0, 2.0, PRM)                               # 80 kWh in 2 h is impossible at 6.6 kW
    assert v.capped_time and v.e_req_ac_kwh < PRM.evse_max_kw * 2.0
    need = float(time_to_charge_h(v.soc0, v.soc_final, v.capacity_kwh, v.p_max_kw, PRM))
    assert need == pytest.approx(PRM.feasibility_margin * 2.0, rel=0.01)


def test_no_time_cap_keeps_infeasible_request():
    v = make_vehicle("x", 40.0, 2.0, EVModelParams(cap_by_time=False))
    assert not v.capped_time and v.e_req_ac_kwh > PRM.evse_max_kw * 2.0


# ------------------------------------------------------------------ simulator: timing
def test_zero_command_delivers_nothing():
    sim = run_full(hand_scenario([{"arr": 1, "dep": 4}]), u=0.0)
    assert sim.delivered.sum() == 0 and sim.summary()["served_frac"] == 0


def test_no_charging_outside_the_stay():
    sc = hand_scenario([{"arr": 1.0, "dep": 1.5, "e_req": 2.0}])
    sim = ChargingSiteSim(sc)
    for _ in range(12):                                                  # t = 0 .. 1 h : car not there yet
        sim.step(np.ones(1))
    assert sim.delivered[0] == 0.0
    while not sim.finished:
        sim.step(np.ones(1))
    assert 0 < sim.delivered[0] <= 6.6 * 0.5 + 1e-9                      # at most 30 min at 6.6 kW
    after = sim.delivered[0]
    for _ in range(20):
        sim.step(np.ones(1))
    assert sim.delivered[0] == after                                     # nothing after departure


def test_partial_step_arrival():
    sc = hand_scenario([{"arr": 0.03, "dep": 3.0}])                      # arrives 1.8 min into the first step
    sim = ChargingSiteSim(sc)
    sim.step(np.ones(1))
    assert sim.delivered[0] == pytest.approx(6.6 * (5 / 60 - 0.03), abs=1e-9)


# ------------------------------------------------------------------ simulator: bookkeeping
def test_energy_and_soc_bookkeeping_with_random_commands():
    rng = np.random.default_rng(1)
    sc = hand_scenario([{"arr": rng.uniform(0, 8), "dep": rng.uniform(9, 20), "e_req": rng.uniform(3, 20),
                         "soc0": rng.uniform(.1, .7)} for _ in range(10)])
    sim = ChargingSiteSim(sc)
    while not sim.finished:
        sim.step(rng.uniform(0, 1, sc.n))
        assert np.all(sim.soc <= 1.0 + 1e-12) and np.all(sim.delivered >= 0)
    expected = sc.soc0 + PRM.efficiency * sim.delivered / sc.capacity
    assert np.allclose(sim.soc, expected, atol=1e-12)
    assert sum(sim.site_power_history) * sim.dt_h == pytest.approx(sim.delivered.sum(), abs=1e-9)


def test_unmet_is_counted_exactly_once():
    """The original env.py added unmet energy at EVERY step after departure.  Here each car must be
    finalised exactly once, and extra steps after the end must change nothing."""
    sc = hand_scenario([{"arr": 1, "dep": 3, "e_req": 30.0}, {"arr": 2, "dep": 5, "e_req": 4.0}])
    sim = ChargingSiteSim(sc)
    departures = 0
    while not sim.finished:
        departures += sim.step(np.ones(sc.n))["n_departed_now"]
    assert departures == sc.n                                            # each car leaves exactly once
    first = sim.unmet.copy()
    assert first[0] > 0
    for _ in range(50):
        departures += sim.step(np.ones(sc.n))["n_departed_now"]
    assert departures == sc.n and np.array_equal(sim.unmet, first)
    assert sim.summary()["unmet_total_kwh"] == pytest.approx(float(first.sum()))   # total = sum, not repeated


def test_site_limit_is_respected():
    sc = hand_scenario([{"arr": 0.0, "dep": 6.0, "e_req": 20.0} for _ in range(8)])
    sim = run_full(sc, site_limit_kw=20.0)
    assert max(sim.site_power_history) <= 20.0 + 1e-9
    assert max(run_full(sc).site_power_history) > 20.0                   # without the limit it would exceed


def test_full_power_satisfies_every_generated_requirement():
    rng = np.random.default_rng(2)
    stay, arr = rng.uniform(0.5, 12, 60), rng.uniform(0, 10, 60)
    veh = [make_vehicle(f"c{i}", rng.uniform(2, 60), stay[i], PRM) for i in range(60)]
    sc = DayScenario("test", None, np.array([v.session_id for v in veh]), arr, arr + stay, arr + stay,
                     np.array([v.p_max_kw for v in veh]), np.array([v.capacity_kwh for v in veh]),
                     np.array([v.soc0 for v in veh]), np.array([v.soc_final for v in veh]),
                     np.array([v.e_req_ac_kwh for v in veh]), np.array([v.e_req_raw_kwh for v in veh]),
                     np.array([v.capped_battery for v in veh]), np.array([v.capped_time for v in veh]), PRM)
    assert run_full(sc).summary()["served_frac"] >= 0.98


def test_wrong_command_shape_is_rejected():
    sim = ChargingSiteSim(hand_scenario([{"arr": 1, "dep": 4}, {"arr": 2, "dep": 5}]))
    with pytest.raises(ValueError):
        sim.step(np.ones(3))


# ------------------------------------------------------------------ real data (skipped if Phase 1 outputs missing)
MASTER_OK = (Path(__file__).resolve().parent / "phase1_outputs" / "sessions_master_caltech.csv.gz").exists()
needs_data = pytest.mark.skipif(not MASTER_OK, reason="run phase1_data_report.py first")


@needs_data
@pytest.mark.parametrize("site", ["caltech", "jpl"])
def test_real_days_are_well_formed_and_serviceable(site):
    m = load_master(site)
    days = list_days(m, "train", 8)
    assert len(days) > 50
    for d in np.random.default_rng(0).choice(len(days), 6, replace=False):
        for req in REQUIREMENTS:
            sc = build_day(m, days[d], requirement=req)
            for arr in (sc.arr_h, sc.dep_h, sc.decl_dep_h, sc.e_req, sc.p_max, sc.capacity, sc.soc0):
                assert np.all(np.isfinite(arr))
            assert np.all(sc.dep_h > sc.arr_h) and np.all(sc.e_req > 0)
            assert run_full(sc).summary()["served_frac"] >= 0.98
            assert run_full(sc, u=0.0).summary()["served_frac"] <= 0.01


@needs_data
def test_true_and_declared_departures_differ_on_real_data():
    m = load_master("caltech")
    sc = build_day(m, list_days(m, "train", 8)[10])
    st = ChargingSiteSim(sc).true_state()
    assert np.all(np.isfinite(st["time_left_declared_h"])) and not np.allclose(sc.dep_h, sc.decl_dep_h)


def test_unknown_requirement_is_rejected():
    if not MASTER_OK:
        pytest.skip("no data")
    m = load_master("caltech")
    with pytest.raises(ValueError):
        build_day(m, list_days(m, "train", 8)[0], requirement="bogus")
