"""
site_grid.py  --  PHASE 3: connect the charging-site simulator (Phase 2) to the feeder (grid_ieee33.py).

A "grid scenario" answers: HOW HARD IS THE FEEDER BEING PUSHED?
  * base_load_scale   how loaded the feeder already is (fraction of the classic Baran-Wu loads),
  * target_peak_mw    the median uncontrolled (full-power) day-peak of the REPLICATED fleet, in MW,
  * hosting_buses     where the charging sites connect (includes the weak far-end buses).

FLEET REPLICATION.  One simulated day has 10-60 EVs; a feeder-scale fleet needs thousands.  Each
simulated EV therefore stands for `multiplier` identical EVs.  The multiplier is chosen so that the
MEDIAN uncontrolled day-peak equals `target_peak_mw`; it is computed on TRAIN-split days only and is
different for Caltech and JPL, so both sites put the SAME stress on the grid (this keeps the
cross-site experiments of Phase 8 meaningful).

NO FEEDBACK (yet).  The grid does not change how the cars charge, so a day can be simulated first and
the grid solved afterwards for all time steps at once (fast).  Controllers that react to the grid are
handled step-by-step (Phase 5/6).
"""
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
import pandas as pd

from charging_site import ChargingSiteSim, build_day, list_days, load_master
from ev_model import EVModelParams
from grid_ieee33 import N_BUS, Feeder, GridParams, bus_power_mw, map_stations_to_buses

# charging sites connect at the weakest bus (17), the ends of the three laterals (21, 24, 32) and a mid-feeder bus (13)
HOSTING_FAR = (13, 17, 21, 24, 32)


@dataclass(frozen=True)
class GridScenario:
    name: str
    base_load_scale: float
    target_peak_mw: float
    hosting_buses: tuple = HOSTING_FAR


# SAME EV fleet in all three scenarios (typical weekday uncontrolled peak = 1.0 MW); only the feeder's own
# base loading changes.  Constants chosen with `phase3_validate.py --scan` on TRAIN days only -- never tune
# them on validation or test days.
SCENARIOS = {
    "moderate": GridScenario("moderate", 0.60, 1.0),
    "high":     GridScenario("high",     0.70, 1.0),
    "stressed": GridScenario("stressed", 0.80, 1.0),
}


@lru_cache(maxsize=None)
def feeder_for(scenario, base=None):
    base = base or GridParams()
    return Feeder(replace(base, base_load_scale=scenario.base_load_scale))


@lru_cache(maxsize=None)
def reference_peak_kw(site, prm, n_days=60):
    """Median full-power day-peak (kW) of ONE simulated WEEKDAY, over TRAIN days only.

    Weekdays only: quiet weekends would drag the median down differently at the two sites (JPL has almost
    no weekend sessions), so the same 'target MW' would mean different things at Caltech and JPL."""
    m = load_master(site)
    days = [d for d in list_days(m, "train", min_evs=5) if pd.Timestamp(d).dayofweek < 5]
    rng = np.random.default_rng(0)
    days = [days[i] for i in rng.choice(len(days), size=min(n_days, len(days)), replace=False)]
    peaks = []
    for d in days:
        sc = build_day(m, d, prm)
        sim = ChargingSiteSim(sc)
        while not sim.finished:
            sim.step(np.ones(sc.n))
        peaks.append(max(sim.site_power_history))
    return float(np.median(peaks))


def fleet_multiplier(scenario, site, prm=None):
    return scenario.target_peak_mw * 1000.0 / reference_peak_kw(site, prm or EVModelParams())


def bus_assignment(day, scenario):
    ids = day.station_id if day.station_id is not None else day.session_id
    return map_stations_to_buses(ids, scenario.hosting_buses)


# ----------------------------------------------------------------------------------------
@dataclass
class DayRun:
    sim: ChargingSiteSim
    series: object            # GridSeries
    check: dict               # arrays from Feeder.check_batch
    p_bus_mw: np.ndarray      # (T, 33)

    def summary(self):
        s, c, dt = self.series, self.check, self.sim.dt_h
        sc = self.sim.sc
        served_kwh = np.minimum(self.sim.delivered, sc.e_req).sum()
        with np.errstate(invalid="ignore"):
            return {
                "day_violated": bool(c["violated"].any()),
                "violation_minutes": float(c["violated"].sum() * dt * 60),
                "v_min_day": float(np.nanmin(s.v_min)) if np.isfinite(s.v_min).any() else float("nan"),
                "line_max_pct": float(np.nanmax(s.line_loading_max_pct)) if np.isfinite(s.line_loading_max_pct).any() else float("nan"),
                "trafo_max_pct": float(np.nanmax(s.trafo_loading_pct)) if np.isfinite(s.trafo_loading_pct).any() else float("nan"),
                "loss_mwh": float(np.nansum(s.loss_mw) * dt),
                "peak_ev_mw": float(self.p_bus_mw.sum(axis=1).max()),
                "collapsed_steps": int((~s.converged).sum()),
                "voltage_violated": bool(((c["v_low"] > 0) | (c["v_high"] > 0)).any()),
                "line_violated": bool((c["line_over_pct"] > 0).any()),
                "trafo_violated": bool((c["trafo_over_pct"] > 0).any()),
                "energy_served_pct": float(100.0 * served_kwh / sc.e_req.sum()),
                "evs_served_pct": 100.0 * self.sim.summary()["served_frac"],
            }


def run_day(day, feeder, bus_of_ev, multiplier, policy=1.0, dt_min=5.0, site_limit_kw=None):
    """Replay one day with `policy` (a number in [0,1] or a function sim -> u vector), then solve the grid."""
    sim = ChargingSiteSim(day, dt_min=dt_min, site_limit_kw=site_limit_kw)
    powers = []
    while not sim.finished:
        u = policy(sim) if callable(policy) else np.full(day.n, float(policy))
        sim.step(u)
        powers.append(sim.power_kw.copy())
    A = np.zeros((day.n, N_BUS))
    A[np.arange(day.n), bus_of_ev] = 1.0
    p_bus = np.array(powers) @ A * multiplier / 1000.0
    series = feeder.solve_fast_batch(p_bus)
    return DayRun(sim, series, feeder.check_batch(series), p_bus)


def max_safe_throttle(day, feeder, bus_of_ev, multiplier, tol=0.01):
    """alpha* = the LARGEST constant throttle u = alpha (all cars, all day) that keeps every grid limit.

    alpha* = 1    the limits do not bind (full-power charging is safe),
    alpha* < 1    the limits BIND; the smaller alpha*, the harder the scenario,
    alpha* ~ 0    infeasible: even gentle charging breaks the grid.
    A diagnostic instrument for choosing scenarios -- NOT the controller we propose.
    """
    if not run_day(day, feeder, bus_of_ev, multiplier, 1.0).check["violated"].any():
        return 1.0
    if run_day(day, feeder, bus_of_ev, multiplier, 0.0).check["violated"].any():
        return 0.0                                     # the base feeder itself violates (should never happen)
    lo, hi = 0.0, 1.0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if run_day(day, feeder, bus_of_ev, multiplier, mid).check["violated"].any():
            hi = mid
        else:
            lo = mid
    return lo
