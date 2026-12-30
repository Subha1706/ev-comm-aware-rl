"""
test_phase4.py  --  automated checks for the communication emulator.   Run:  python -m pytest test_phase4.py -v

Gate 2 of the revised proposal: "unit tests pass; AoI/PDR match analytic values".
Every test below states the analytic fact it checks.  None needs your data except the last one.
"""
from pathlib import Path

import numpy as np
import pytest

from charging_site import ChargingSiteSim, DayScenario
from comm_model import (E_SUITE, MS_SUITE, OOD_SUITE, CommCondition, CommLayer, DelaySpec, FallbackSpec, LossSpec, OutageSpec)
from ev_model import EVModelParams

PRM = EVModelParams()
DT = 300.0


def long_scn(n=120, stay_h=40.0, spread_s=0.0, p_max=6.6):
    """n identical cars plugged in at t=0 (or spread by `spread_s`), staying a long time: steady-state statistics."""
    arr = np.linspace(0.0, spread_s / 3600.0, n)
    cap, soc0, e = np.full(n, 60.0), np.full(n, 0.3), np.full(n, 200.0)
    return DayScenario("t", None, np.array([f"s{i}" for i in range(n)]), arr, arr + stay_h, arr + stay_h, np.full(n, p_max),
                       cap, soc0, soc0 + 0.5, e, e, np.zeros(n, bool), np.zeros(n, bool), PRM,
                       station_id=np.array([f"st{i}" for i in range(n)]))


def run(sc, cond, controller=0.5, steps=250, seed=0, direct_u=None):
    """Closed loop through the communication layer.  controller: float, or f(obs)->u vector.
    direct_u: bypass the downlink and apply this pilot straight to the simulator (to test pure uplink effects)."""
    sim, comm, obs_list, applied = ChargingSiteSim(sc), CommLayer(sc, cond, seed=seed), [], []
    while not sim.finished and sim.k < steps:
        o = comm.observe(sim)
        obs_list.append(o)
        u = controller(o) if callable(controller) else np.full(sc.n, float(controller))
        U = comm.apply_commands(u)
        applied.append(U)
        sim.step(U if direct_u is None else np.full(sc.n, direct_u))
        comm.after_step(sim)
    return sim, comm, obs_list, applied


def cond(**kw):
    return CommCondition("x", **kw)


# =========================================================================== uplink: AoI and PDR
def test_ideal_channel_has_zero_age_of_information():
    """Original bug: AoI was 300 s on a perfect network.  Ideal = fresh packet at every control instant."""
    _, comm, obs, _ = run(long_scn(), E_SUITE["E0"], steps=60)
    A = np.concatenate([o.aoi_s[o.known] for o in obs])
    assert A.size > 0 and np.all(A == 0.0) and comm.stats()["pdr_true_uplink"] == 1.0


@pytest.mark.parametrize("lag", [1, 2, 3])
def test_fixed_lag_gives_age_of_exactly_lag_steps(lag):
    """sync + lag L steps, no loss:  AoI = L * dt exactly, for every EV, at every step after the first packet arrives."""
    _, _, obs, _ = run(long_scn(), cond(uplink_delay=DelaySpec("fixed", steps=lag)), steps=60)
    for o in obs[lag + 1:]:
        assert np.all(o.known) and np.allclose(o.aoi_s, lag * DT)


@pytest.mark.parametrize("p", [0.05, 0.10, 0.20])
def test_bernoulli_loss_mean_age_matches_theory(p):
    """AoI = dt * (1 + number of consecutive lost packets before the last received).  E = dt * p / (1 - p)."""
    sc = long_scn(n=300)
    _, comm, _, _ = run(sc, cond(uplink_loss=LossSpec("bernoulli", rate=p)), steps=300)
    s = comm.stats()
    assert s["mean_aoi_s"] == pytest.approx(DT * p / (1 - p), rel=0.08)
    assert s["pdr_true_uplink"] == pytest.approx(1 - p, abs=0.01)
    assert s["pdr_est_mean"] == pytest.approx(1 - p, abs=0.02)          # estimated from sequence numbers only


@pytest.mark.parametrize("period", [60.0, 300.0, 900.0])
def test_periodic_reporting_mean_age_is_half_the_period(period):
    """Free-running reports with random phase: the age of the freshest packet is uniform on [0, T] -> mean T/2."""
    sc = long_scn(n=200, spread_s=3000.0)
    _, comm, _, _ = run(sc, cond(mode="periodic", report_interval_s=period), steps=250)
    assert comm.stats()["mean_aoi_s"] == pytest.approx(period / 2.0, rel=0.06)


def test_periodic_reporting_with_delay_and_loss_matches_theory():
    """E[AoI] = delay + T/2 + T * p/(1-p)."""
    T, D, p = 300.0, 300.0, 0.10
    sc = long_scn(n=300, spread_s=3000.0)
    c = cond(mode="periodic", report_interval_s=T, uplink_delay=DelaySpec("fixed", steps=1), uplink_loss=LossSpec("bernoulli", rate=p))
    _, comm, _, _ = run(sc, c, steps=300)
    assert comm.stats()["mean_aoi_s"] == pytest.approx(D + T / 2 + T * p / (1 - p), rel=0.05)


# =========================================================================== bursty loss
def _runs(lost):
    """lengths of consecutive True runs"""
    x = np.r_[0, lost.astype(int), 0]
    d = np.diff(x)
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def test_gilbert_elliott_matches_requested_loss_rate_and_burst_length():
    sc = long_scn(n=80, stay_h=60.0)
    comm = CommLayer(sc, cond(uplink_loss=LossSpec("ge", rate=0.10, mean_burst=8)), seed=3)
    lost = [comm.up.lost[comm.up.src == i] for i in range(sc.n)]
    runs = np.concatenate([_runs(l) for l in lost])
    assert np.concatenate(lost).mean() == pytest.approx(0.10, abs=0.015)
    assert runs.mean() == pytest.approx(8.0, rel=0.15)                    # geometric sojourns, mean 1/P_BG
    bern = CommLayer(sc, cond(uplink_loss=LossSpec("bernoulli", rate=0.10)), seed=3)
    bruns = np.concatenate([_runs(bern.up.lost[bern.up.src == i]) for i in range(sc.n)])
    assert bruns.mean() < 1.3                                             # i.i.d. loss almost never comes in bursts


# =========================================================================== heavy tails, reordering
def test_heavy_tail_delay_reorders_packets_but_information_never_gets_older():
    sc = long_scn(n=60, stay_h=30.0)
    c = cond(uplink_delay=DelaySpec("pareto", steps=1.0, alpha=1.2, max_steps=3.0))
    _, comm, obs, _ = run(sc, c, steps=200)
    up = comm.up
    reordered = 0
    for i in range(sc.n):
        m = up.src == i
        a = up.arrival[m]
        reordered += int(np.sum(a[1:] < a[:-1]))
    assert reordered > 20                                                  # the model really does reorder (test is not vacuous)
    gen = np.array([o.gen_s for o in obs])                                 # (steps, n)
    aoi = np.array([o.aoi_s for o in obs])
    for i in range(sc.n):
        g = gen[:, i][~np.isnan(gen[:, i])]
        assert np.all(np.diff(g) >= 0)                                    # freshest packet only ever moves forward
    both = ~np.isnan(aoi[1:]) & ~np.isnan(aoi[:-1])
    assert np.all((aoi[1:] - aoi[:-1])[both] <= DT + 1e-6)                 # age grows by at most one step per step
    assert np.nanmin(aoi) >= 0.0


@pytest.mark.parametrize("kind", ["lognormal", "pareto"])
def test_random_delays_stay_inside_the_truncation(kind):
    sc = long_scn(n=50)
    comm = CommLayer(sc, cond(uplink_delay=DelaySpec(kind, steps=1.0, max_steps=3.0)), seed=1)
    fin = np.isfinite(comm.up.arrival)
    d = comm.up.arrival[fin] - comm.up.gen[fin]
    assert d.min() >= 0 and d.max() <= 3.0 * DT + 1e-9
    assert np.median(d) == pytest.approx(DT, rel=0.15)                     # median lag = 1 step as specified


# =========================================================================== outages
def test_blackout_makes_age_grow_linearly_then_recover():
    """30-min blackout from 11:00 (sync).  Packets generated in [11:00, 11:30) are lost, so at t the freshest packet is
    the one from 10:55:  AoI(t) = t - 10:55 for 11:00 <= t < 11:30, and AoI = 0 again at 11:30."""
    c = cond(outage=OutageSpec(1, 30, fixed_start_h=11.0))
    sc = long_scn(n=20, stay_h=20.0)
    _, comm, obs, _ = run(sc, c, steps=160)
    k0 = int(11 * 3600 / DT)                                               # step index of 11:00
    for k in range(k0 - 2, k0 + 8):
        o = obs[k]
        t = k * DT
        expected = 0.0 if (t < 11 * 3600 or t >= 11.5 * 3600) else t - (11 * 3600 - DT)
        assert np.allclose(o.aoi_s[o.known], expected), (k, expected)
    assert comm.stats()["pdr_true_uplink"] < 1.0


def test_blackout_also_blocks_commands_and_the_evse_falls_back_after_the_timeout():
    """Commands sent during the blackout are lost.  The EVSE holds the last command for `timeout`, then applies the safe pilot."""
    c = cond(outage=OutageSpec(1, 60, fixed_start_h=11.0), fallback=FallbackSpec(timeout_steps=3.0, safe_pilot_kw=1.4))
    sc = long_scn(n=5, stay_h=20.0)
    _, comm, _, applied = run(sc, c, controller=0.8, steps=160)
    k0 = int(11 * 3600 / DT)
    safe = 1.4 / 6.6
    # last command received was sent at 10:55 (arrives 10:55).  Fresh while age <= 900 s, i.e. through 11:10.
    assert np.allclose(applied[k0 - 1], 0.8)                              # step 10:55-11:00  (command from 10:55)
    assert np.allclose(applied[k0][0], 0.8)                               # 11:00  age 300 s
    U = applied[k0 + 2]                                                   # step starting 11:10
    assert np.allclose(U[0], 0.8)                                         # 11:10  age exactly 900 s: still fresh
    assert np.allclose(U[1:], safe)                                       # 11:11 onward: fall back to the safe pilot
    assert np.allclose(applied[k0 + 5], safe)                             # still on the safe pilot deep in the blackout
    assert np.allclose(applied[k0 + 12], 0.8)                             # blackout over at 12:00: commands flow again


# =========================================================================== truth vs observation
def test_payload_equals_the_true_state_at_generation_time():
    """Independent check: record the true delivered energy ourselves and compare with what the controller was told."""
    sc, lag = long_scn(n=10, stay_h=20.0), 2
    sim, comm = ChargingSiteSim(sc), CommLayer(sc, E_SUITE["E2"], seed=0)
    truth, obs = [sim.delivered.copy()], []
    for _ in range(60):
        o = comm.observe(sim); obs.append(o)
        sim.step(comm.apply_commands(np.full(sc.n, 0.5))); comm.after_step(sim); truth.append(sim.delivered.copy())
    for k in range(lag + 2, 60):
        assert np.allclose(obs[k].delivered_kwh, truth[k - lag], atol=1e-9)    # information is exactly `lag` steps old


def test_periodic_payload_is_exact_for_arbitrary_phases():
    """Constant power 3.3 kW from plug-in: delivered(g) = 3.3 * (g - arrival) exactly, even mid-sub-step."""
    sc = long_scn(n=40, stay_h=30.0, spread_s=1500.0)
    sim, comm = ChargingSiteSim(sc), CommLayer(sc, cond(mode="periodic", report_interval_s=137.0), seed=0)
    for _ in range(40):
        o = comm.observe(sim)
        sim.step(np.full(sc.n, 0.5)); comm.after_step(sim)
        ok = o.known
        expected = 3.3 * np.maximum(0.0, o.gen_s[ok] / 3600.0 - sc.arr_h[ok])
        assert np.allclose(o.delivered_kwh[ok], expected, atol=1e-9)


def test_observing_never_changes_the_physics():
    sc = long_scn(n=15, stay_h=10.0)
    a, b = ChargingSiteSim(sc), ChargingSiteSim(sc)
    comm = CommLayer(sc, E_SUITE["E8"], seed=0)
    for _ in range(80):
        comm.observe(a); comm.apply_commands(np.ones(sc.n))
        a.step(np.full(sc.n, 0.7)); comm.after_step(a); b.step(np.full(sc.n, 0.7))
    assert np.array_equal(a.delivered, b.delivered) and np.array_equal(a.soc, b.soc)


def test_information_from_the_future_is_never_visible():
    """A packet generated 1 s AFTER a control instant (arriving inside the 2 s collection window) must wait for the next instant."""
    sc = long_scn(n=1, stay_h=5.0)
    sc.arr_h[:] = (3 * DT + 1.0) / 3600.0                                   # plugs in 1 s after the instant t_3
    sc.dep_h[:] = sc.arr_h + 5.0
    sim, comm = ChargingSiteSim(sc), CommLayer(sc, cond(mode="periodic", report_interval_s=DT, phase_jitter_s=0.0), seed=0)
    seen = []
    for _ in range(6):
        o = comm.observe(sim); seen.append(o)
        sim.step(np.zeros(1)); comm.after_step(sim)
    assert not seen[3].known[0]                                            # packet exists (g = t_3 + 1 s) but is in the future
    assert seen[4].known[0] and seen[4].aoi_s[0] == pytest.approx(DT - 1.0)
    for o in seen:
        assert np.all(o.gen_s[o.known] <= o.t_s + 1e-9)


def test_minute_resolution_arrivals_do_not_create_a_fake_zero_age():
    """ACN arrival times are whole minutes.  Without a random sub-minute phase, 1-minute reports land exactly on the control
    grid and the age is 0; with the phase it is the expected T/2 = 30 s."""
    sc = long_scn(n=150, stay_h=20.0)
    sc.arr_h[:] = np.arange(150) % 5 / 60.0                                  # plug-ins on whole minutes only
    sc.dep_h[:] = sc.arr_h + 20.0
    _, aligned, _, _ = run(sc, cond(mode="periodic", report_interval_s=60.0, phase_jitter_s=0.0), steps=120)
    _, jittered, _, _ = run(sc, cond(mode="periodic", report_interval_s=60.0), steps=120)
    assert aligned.stats()["mean_aoi_s"] == pytest.approx(0.0, abs=1e-6)       # the artifact, reproduced on purpose
    assert jittered.stats()["mean_aoi_s"] == pytest.approx(30.0, rel=0.10)


def test_unknown_evs_are_invisible_and_get_the_safe_pilot():
    sc = long_scn(n=6, stay_h=10.0)
    _, comm, obs, applied = run(sc, cond(uplink_loss=LossSpec("bernoulli", rate=1.0)), steps=30)
    assert not any(o.known.any() for o in obs) and np.isnan(obs[5].delivered_kwh).all()
    assert all(np.allclose(U, 1.4 / 6.6) for U in applied)
    s = comm.stats()
    assert s["unknown_frac"] == pytest.approx(1.0) and s["fallback_frac"] == pytest.approx(1.0)


# =========================================================================== layer 1: milliseconds vs the control clock
def test_millisecond_delay_is_invisible_at_the_control_clock():
    """The original E1-E3 (50/100/200 ms) cannot change anything: the controller collects telemetry for 2 s."""
    sc = long_scn(n=30, stay_h=20.0)
    _, _, base, _ = run(sc, E_SUITE["E0"], steps=80)
    for name, c in MS_SUITE.items():
        _, _, o2, _ = run(sc, c, steps=80)
        assert all(np.array_equal(a.gen_s, b.gen_s, equal_nan=True) for a, b in zip(base, o2)), name


def test_delay_matters_once_it_exceeds_the_collection_window():
    sc = long_scn(n=30, stay_h=20.0)
    _, _, o_short, _ = run(sc, cond(uplink_delay=DelaySpec("fixed", offset_s=1.5)), steps=40)
    _, _, o_long, _ = run(sc, cond(uplink_delay=DelaySpec("fixed", offset_s=2.5)), steps=40)
    assert np.allclose(o_short[10].aoi_s, 0.0) and np.allclose(o_long[10].aoi_s, DT)


# =========================================================================== downlink + EVSE fallback
def test_ideal_downlink_applies_commands_immediately():
    sc = long_scn(n=8)
    _, _, _, applied = run(sc, E_SUITE["E0"], controller=lambda o: np.full(sc.n, 0.3 + 0.01 * (o.k % 50)), steps=60)
    for k in range(1, 60):
        assert np.allclose(applied[k], 0.3 + 0.01 * (k % 50))
    assert np.allclose(applied[0], 0.3)                                    # known at step 0 under E0, command effective at once


def test_downlink_lag_of_one_step_applies_the_previous_command():
    sc = long_scn(n=8)
    c = cond(downlink_delay=DelaySpec("fixed", steps=1))
    _, _, _, applied = run(sc, c, controller=lambda o: np.full(sc.n, 0.1 + 0.01 * (o.k % 50)), steps=60)
    assert np.allclose(applied[0], 1.4 / 6.6)                              # nothing received yet -> safe pilot
    for k in range(1, 60):
        assert np.allclose(applied[k], 0.1 + 0.01 * ((k - 1) % 50))


def test_millisecond_downlink_delay_does_not_matter_but_a_100_second_delay_does():
    sc = long_scn(n=4)
    ctrl = lambda o: np.full(sc.n, 0.2 + 0.02 * (o.k % 20))
    _, _, _, a_ms = run(sc, cond(downlink_delay=DelaySpec("fixed", offset_s=0.2)), controller=ctrl, steps=30)
    for k in range(30):
        assert np.allclose(a_ms[k], 0.2 + 0.02 * (k % 20))                 # 0.2 s rounds to 0 minutes
    _, _, _, a100 = run(sc, cond(downlink_delay=DelaySpec("fixed", offset_s=100.0)), controller=ctrl, steps=30)
    k = 10
    assert np.allclose(a100[k][:2], 0.2 + 0.02 * ((k - 1) % 20))           # 100 s -> effective 2 minutes late
    assert np.allclose(a100[k][2:], 0.2 + 0.02 * (k % 20))


def test_newest_command_wins_even_if_an_older_one_arrives_late():
    sc = long_scn(n=30, stay_h=30.0)
    c = cond(downlink_delay=DelaySpec("pareto", steps=1.0, alpha=1.2))
    sim, comm = ChargingSiteSim(sc), CommLayer(sc, c, seed=2)
    seq_hist = []
    for _ in range(150):
        o = comm.observe(sim)
        sim.step(comm.apply_commands(np.full(sc.n, 0.4))); comm.after_step(sim); seq_hist.append(comm.cmd_seq.copy())
    S = np.array(seq_hist)
    assert np.all(np.diff(S, axis=0) >= 0) and np.all(S <= np.arange(150)[:, None])


def test_safe_pilot_is_the_j1772_minimum_capped_by_vehicle_limit():
    sc = long_scn(n=3, p_max=1.4)
    assert np.allclose(CommLayer(sc, cond()).u_safe, 1.0)
    assert np.allclose(CommLayer(long_scn(n=3, p_max=6.6), cond()).u_safe, 1.4 / 6.6)


# =========================================================================== reproducibility
def test_same_seed_same_channel_different_seed_different_channel():
    sc = long_scn(n=20)
    c = cond(uplink_loss=LossSpec("ge", 0.1, 5), uplink_delay=DelaySpec("lognormal", steps=1.0))
    a, b, d = CommLayer(sc, c, seed=1), CommLayer(sc, c, seed=1), CommLayer(sc, c, seed=2)
    assert np.array_equal(a.up.arrival, b.up.arrival) and np.array_equal(a.dl.lost, b.dl.lost)
    assert not np.array_equal(a.up.arrival, d.up.arrival)


def test_loss_sets_are_nested_across_loss_rates():
    """Common random numbers: everything lost at 5 % is also lost at 10 %, and at 20 %  -> clean paired comparisons."""
    sc = long_scn(n=40)
    L = {p: CommLayer(sc, cond(uplink_loss=LossSpec("bernoulli", rate=p)), seed=4).up.lost for p in (0.05, 0.10, 0.20)}
    assert np.all(L[0.10][L[0.05]]) and np.all(L[0.20][L[0.10]])


def test_channel_does_not_depend_on_the_controller():
    sc = long_scn(n=25)
    c = E_SUITE["E7"]
    _, _, o1, _ = run(sc, c, controller=0.2, steps=60, seed=5)
    _, _, o2, _ = run(sc, c, controller=0.9, steps=60, seed=5)
    assert all(np.array_equal(a.gen_s, b.gen_s, equal_nan=True) and np.array_equal(a.known, b.known) for a, b in zip(o1, o2))


# =========================================================================== simulator extension
def test_simulator_accepts_a_pilot_that_changes_inside_a_step():
    sc = long_scn(n=2, stay_h=5.0)
    a, b = ChargingSiteSim(sc), ChargingSiteSim(sc)
    a.step(np.tile(np.array([0, 0, 1, 1, 1], float)[:, None], (1, 2)))        # 3 of the 5 minutes at full pilot
    b.step(np.ones(2))
    assert a.delivered[0] == pytest.approx(b.delivered[0] * 3 / 5, rel=1e-9)
    with pytest.raises(ValueError):
        a.step(np.ones((4, 2)))


def test_condition_suites_are_defined():
    assert list(E_SUITE) == [f"E{i}" for i in range(9)]
    assert len(OOD_SUITE) == 14 and set(MS_SUITE) == {"M50", "M100", "M200"}
    kinds = {c.uplink_loss.kind for c in OOD_SUITE.values()} | {c.uplink_delay.kind for c in OOD_SUITE.values()}
    assert {"ge", "lognormal", "pareto"} <= kinds                          # OOD uses families the training suite does not contain
    assert {c.uplink_loss.kind for c in TRAIN.values()} <= {"none", "bernoulli"}


TRAIN = E_SUITE


# =========================================================================== real data
MASTER_OK = (Path(__file__).resolve().parent / "phase1_outputs" / "sessions_master_caltech.csv.gz").exists()


@pytest.mark.skipif(not MASTER_OK, reason="run phase1_data_report.py first")
def test_real_day_runs_under_every_suite_condition():
    from charging_site import build_day, list_days, load_master
    from ev_model import load_params
    m = load_master("caltech")
    sc = build_day(m, list_days(m, "train", 8)[7], load_params())
    for c in list(E_SUITE.values()) + list(OOD_SUITE.values()):
        sim, comm = ChargingSiteSim(sc), CommLayer(sc, c, seed=0)
        while not sim.finished:
            o = comm.observe(sim)
            sim.step(comm.apply_commands(np.where(o.known, 1.0, 0.0))); comm.after_step(sim)
        s = comm.stats()
        assert np.isfinite(s["pdr_true_uplink"]) and 0 <= s["fallback_frac"] <= 1
        assert sim.summary()["meter_vs_per_ev_error_kwh"] < 1e-6
