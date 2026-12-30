"""
charging_site.py  --  PHASE 2: a charging site that replays one real day of ACN sessions.

WHAT THIS IS
------------
A *physics-only* simulator.  It knows the TRUE state of every car.  It does NOT know about
the grid (Phase 3), about network delay (Phase 4), or about learning (Phase 6).  Every later
phase plugs into the two methods below:

    sim.true_state()   -> the physical truth (Phase 4 will turn this into a stale observation)
    sim.step(u)        -> apply commands u_i in [0,1]  (P_i = u_i * P_max,i)

NON-REACTIVE REPLAY
-------------------
Arrival time, departure time and requested energy come from the data and are NOT changed by
what the controller does (a controller cannot make a driver arrive earlier).  Only the power
delivered inside the stay is controlled.

TIME
----
Local midnight = t = 0 h.  Control step = dt_min minutes (default 5).  Inside each control
step the simulator uses `substeps` smaller steps so the CC-CV taper is integrated accurately,
and a car that is only present for PART of a step only charges for that part.

ENERGY ACCOUNTING (checked by test_phase2.py)
---------------------------------------------
 delivered_ac[i]   : kWh through the meter for car i  (never charges outside its stay)
 soc[i]            : soc0 + eta * delivered_ac[i] / capacity      (exactly)
 unmet[i]          : max(0, e_req[i] - delivered_ac[i]) computed ONCE, the moment car i departs
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ev_model import EVModelParams, accept_power, make_vehicle


# ----------------------------------------------------------------------------------------
# Scenario = one site, one local day
# ----------------------------------------------------------------------------------------
@dataclass
class DayScenario:
    site: str
    date: pd.Timestamp
    session_id: np.ndarray
    arr_h: np.ndarray            # arrival, hours since local midnight
    dep_h: np.ndarray            # REAL departure (physical deadline)
    decl_dep_h: np.ndarray       # departure the DRIVER DECLARED (what a controller may know)
    p_max: np.ndarray
    capacity: np.ndarray
    soc0: np.ndarray
    soc_final: np.ndarray
    e_req: np.ndarray            # requirement (AC kWh)
    e_raw: np.ndarray            # original request before capping
    capped_batt: np.ndarray
    capped_time: np.ndarray
    params: EVModelParams
    station_id: np.ndarray = None   # charger ID (used by Phase 3 to place each EV on a feeder bus)

    @property
    def n(self):
        return len(self.session_id)


def load_master(site, folder=None):
    """Read the cleaned session table written by phase1_data_report.py."""
    from pathlib import Path
    folder = Path(folder) if folder else Path(__file__).resolve().parent / "phase1_outputs"
    df = pd.read_csv(folder / f"sessions_master_{site}.csv.gz", parse_dates=["date_local"])
    return df


def list_days(master, split=None, min_evs=5):
    """Dates having at least `min_evs` eligible sessions (optionally inside one split)."""
    m = master[master["eligible_core"]]
    if split is not None:
        m = m[m["split"] == split]
    counts = m.groupby("date_local").size()
    return list(counts[counts >= min_evs].index)


REQUIREMENTS = ("delivered", "request_final", "request_first")


def build_day(master, date, params=None, requirement="delivered", site=None):
    """Turn one local day of sessions into a DayScenario of reproducible vehicles.

    requirement  (decisions D1 and D6 -- one switch):
      'delivered'      historical kWhDelivered           [D1 option (c): default, most scheduling slack]
      'request_final'  driver's LAST request, capped to what is physically deliverable   [D1 option (b)]
      'request_first'  driver's FIRST request, capped    [D6 sensitivity]
    """
    if requirement not in REQUIREMENTS:
        raise ValueError(f"requirement must be one of {REQUIREMENTS}")
    prm = params or EVModelParams()
    m = master[(master["date_local"] == pd.Timestamp(date)) & master["eligible_core"]].sort_values("hour_local")
    if len(m) == 0:
        raise ValueError(f"no eligible sessions on {date}")
    col = {"delivered": "kWhDelivered", "request_final": "kWhRequested", "request_first": "kWhRequested_first"}[requirement]
    veh = []
    for _, r in m.iterrows():
        veh.append(make_vehicle(r["sessionID"], r[col], r["session_hours_raw"], prm, delivered_kwh=r["kWhDelivered"]))
    arr = m["hour_local"].to_numpy(float)
    return DayScenario(
        site=site or str(m["site_name"].iloc[0]), date=pd.Timestamp(date),
        session_id=m["sessionID"].to_numpy(str), arr_h=arr,
        dep_h=arr + m["session_hours_raw"].to_numpy(float),
        decl_dep_h=arr + m["window_hours_requested"].to_numpy(float),
        p_max=np.array([v.p_max_kw for v in veh]), capacity=np.array([v.capacity_kwh for v in veh]),
        soc0=np.array([v.soc0 for v in veh]), soc_final=np.array([v.soc_final for v in veh]),
        e_req=np.array([v.e_req_ac_kwh for v in veh]), e_raw=np.array([v.e_req_raw_kwh for v in veh]),
        capped_batt=np.array([v.capped_battery for v in veh]), capped_time=np.array([v.capped_time for v in veh]),
        params=prm, station_id=m["stationID"].to_numpy(str))


# ----------------------------------------------------------------------------------------
# The simulator
# ----------------------------------------------------------------------------------------
class ChargingSiteSim:
    def __init__(self, scenario, dt_min=5.0, substeps=5, site_limit_kw=None):
        self.sc = scenario
        self.dt_h = dt_min / 60.0
        self.substeps = int(substeps)
        self.site_limit_kw = site_limit_kw
        self.horizon_steps = int(np.ceil(scenario.dep_h.max() / self.dt_h))
        self.reset()

    # -- lifecycle ---------------------------------------------------------------------
    def reset(self):
        n = self.sc.n
        self.k = 0
        self.soc = self.sc.soc0.copy()
        self.delivered = np.zeros(n)               # AC kWh through the meter
        self.power_kw = np.zeros(n)                # average power in the LAST step
        self.unmet = np.full(n, np.nan)            # filled once, at departure
        self.done = np.zeros(n, dtype=bool)
        self.site_power_history = []
        return self.true_state()

    @property
    def t_h(self):
        return self.k * self.dt_h

    @property
    def finished(self):
        return self.k >= self.horizon_steps

    # -- physical truth ------------------------------------------------------------------
    def present(self, t_h=None):
        t = self.t_h if t_h is None else t_h
        return (self.sc.arr_h <= t) & (t < self.sc.dep_h)

    def true_state(self):
        t = self.t_h
        return {
            "t_h": t, "present": self.present(t),
            "delivered_kwh": self.delivered.copy(), "e_req_kwh": self.sc.e_req.copy(),
            "remaining_kwh": np.maximum(0.0, self.sc.e_req - self.delivered),
            "time_left_true_h": np.maximum(0.0, self.sc.dep_h - t),
            "time_left_declared_h": np.maximum(0.0, self.sc.decl_dep_h - t),
            "soc": self.soc.copy(), "p_max_kw": self.sc.p_max.copy(), "power_kw": self.power_kw.copy(),
        }

    # -- one control step ------------------------------------------------------------------
    def step(self, u):
        """Advance one control step.  u: shape (n,)  -> same pilot for the whole step, or
        shape (substeps, n) -> a pilot per 1-minute sub-step (used by the Phase 4 communication layer,
        because a delayed command can take effect part-way through a step)."""
        sc, prm = self.sc, self.sc.params
        u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
        if u.shape == (sc.n,):
            u_sub = np.broadcast_to(u, (self.substeps, sc.n))
        elif u.shape == (self.substeps, sc.n):
            u_sub = u
        else:
            raise ValueError(f"u must have shape ({sc.n},) or ({self.substeps}, {sc.n}), got {u.shape}")
        h = self.dt_h / self.substeps
        t0 = self.k * self.dt_h
        step_energy = np.zeros(sc.n)
        D_log, P_log = [self.delivered.copy()], []        # true-state log for the communication layer

        for j in range(self.substeps):
            a, b = t0 + j * h, t0 + (j + 1) * h
            overlap = np.clip(np.minimum(b, sc.dep_h) - np.maximum(a, sc.arr_h), 0.0, None)   # hours present
            p = np.minimum(u_sub[j] * sc.p_max, accept_power(self.soc, sc.p_max, prm)) * (overlap > 0)
            if self.site_limit_kw is not None:                       # proportional curtailment
                total = float((p * overlap / h).sum())
                if total > self.site_limit_kw:
                    p = p * (self.site_limit_kw / total)
            e = p * overlap                                           # kWh at the meter
            headroom = np.maximum(0.0, (1.0 - self.soc) * sc.capacity / prm.efficiency)
            e = np.minimum(e, headroom)                               # battery cannot exceed 100 %
            self.delivered += e
            self.soc += prm.efficiency * e / sc.capacity
            step_energy += e
            D_log.append(self.delivered.copy()); P_log.append(p.copy())

        self.last_step_log = {"D": np.array(D_log), "P": np.array(P_log)}   # (substeps+1, n) cumulative kWh, (substeps, n) kW
        self.power_kw = step_energy / self.dt_h
        self.site_power_history.append(float(self.power_kw.sum()))
        self.k += 1

        newly = (~self.done) & (self.k * self.dt_h >= sc.dep_h - 1e-12)      # departures completed
        self.unmet[newly] = np.maximum(0.0, sc.e_req[newly] - self.delivered[newly])   # counted ONCE
        self.done |= newly
        return {"energy_kwh": float(step_energy.sum()), "site_power_kw": self.site_power_history[-1],
                "n_present": int(self.present().sum()), "n_departed_now": int(newly.sum())}

    # -- end-of-episode metrics -------------------------------------------------------------------
    def summary(self, tol_frac=0.01, tol_kwh=0.05):
        sc = self.sc
        d = self.done
        unmet = np.where(d, self.unmet, np.nan)
        served = d & (self.unmet <= np.maximum(tol_kwh, tol_frac * sc.e_req))
        hist = np.array(self.site_power_history) if self.site_power_history else np.zeros(1)
        return {
            "n_evs": sc.n, "n_finished": int(d.sum()),
            "served_frac": float(served.sum() / max(1, d.sum())),
            "unmet_total_kwh": float(np.nansum(unmet)),
            "unmet_frac_of_required": float(np.nansum(unmet) / max(1e-9, sc.e_req[d].sum())),
            "energy_ac_kwh": float(self.delivered.sum()),
            "required_kwh": float(sc.e_req.sum()),
            "overshoot_kwh": float(np.maximum(0.0, self.delivered - sc.e_req)[d].sum()),
            "peak_site_kw": float(hist.max()),
            "meter_vs_per_ev_error_kwh": abs(float(hist.sum() * self.dt_h) - float(self.delivered.sum())),
        }
