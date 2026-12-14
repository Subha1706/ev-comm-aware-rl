"""
ev_model.py  --  PHASE 2: one electric vehicle's battery and charging physics.

THE BIG IDEA (read this first)
------------------------------
ACN-Data tells us WHEN a car plugged in, WHEN it left, and HOW MUCH energy it received.
It does NOT tell us the battery size or the state of charge (SoC).  So we must *invent*
a plausible battery for each car -- but we do it
    * reproducibly  (same session ID + same seed  ->  same battery, always),
    * with every assumption written down in EVModelParams below,
    * so that quantities taken from real data (timing, energy) stay grounded in data and
      quantities that are modelled (SoC, capacity) are clearly labelled as modelled.

HOW A CAR IS INVENTED (make_vehicle)
    1. draw battery capacity C0 and arrival SoC s0 (reproducibly, from the session ID);
    2. the energy E the car must receive comes from DATA (delivered or requested kWh);
    3. if E does not fit in C0, the battery is made big enough (up to capacity_max) -- a car
       that really received E kWh must have had room for it;
    4. if E cannot be delivered inside the stay even at full power, E is capped (D1);
    5. the end SoC is then s_final = s0 + eta*E/C.

CC-CV CHARGING (the "taper")
----------------------------
A real battery charges in two stages:
    Stage 1  CC (constant current/power): the car accepts full power until SoC ~ 80 %.
    Stage 2  CV (constant voltage)      : the car accepts less and less power until full.
We model stage 2 as acceptance falling linearly with the remaining empty fraction:
        P_accept(s) = P_max                         if s <= s_knee
        P_accept(s) = P_max * (1 - s)/(1 - s_knee)  if s >  s_knee
(similar in spirit to the two-stage linear battery in ACN-Sim; the knee value is an ASSUMPTION).

ENERGY BOOKKEEPING (one rule, used everywhere)
----------------------------------------------
All energies that we compare to the data are AC-SIDE (what the charger's meter shows, like
ACN's kWhDelivered).  The battery gains  eta * (AC energy).  Therefore
        d(SoC) = eta * P_ac * dt / Capacity
"""
import zlib
from dataclasses import dataclass

import numpy as np

import data_policy as dp


@dataclass(frozen=True)
class EVModelParams:
    # ---- charging physics (ASSUMPTIONS -- justify / run sensitivity on them) -------------
    evse_max_kw: float = dp.EVSE_MAX_KW     # port limit
    efficiency: float = 0.92                # AC -> battery efficiency (eta)
    transition_soc: float = 0.80            # CC -> CV knee
    min_accept_frac: float = 0.02           # floor on acceptance in the taper (numerical safety)
    min_pmax_kw: float = 1.4                # slowest plausible vehicle (6 A x 230 V)
    # ---- how we invent a battery for each car --------------------------------------------
    capacity_mean_kwh: float = 60.0
    capacity_sd_kwh: float = 15.0
    capacity_min_kwh: float = 30.0
    capacity_max_kwh: float = 120.0
    soc_init_low: float = 0.10              # arrival SoC ~ Uniform(low, high)   (same range as Zhou et al. 2025)
    soc_init_high: float = 0.60
    soc_cap: float = 0.95                   # a request never pushes the battery above this SoC
    # ---- requirement policy (decision D1) --------------------------------------------------
    cap_by_time: bool = True                # cap request at what is physically deliverable in the stay
    feasibility_margin: float = 0.98        # use at most 98 % of the stay (numerical slack)
    # ---- calibrated from ACN traces (calibrate_ev_model.py); None -> every car accepts evse_max_kw
    onboard_quantiles: tuple = None
    seed: int = 0


# ----------------------------------------------------------------------------------------
# Physics
# ----------------------------------------------------------------------------------------
def accept_power(soc, p_max, prm):
    """Maximum AC power (kW) the battery will accept at state of charge `soc` (vectorised)."""
    soc = np.asarray(soc, dtype=float)
    frac = np.clip((1.0 - soc) / (1.0 - prm.transition_soc), prm.min_accept_frac, 1.0)
    return np.where(soc >= 1.0 - 1e-12, 0.0, p_max * frac)


def time_to_charge_h(soc_a, soc_b, capacity, p_max, prm):
    """EXACT time (hours) to go from soc_a to soc_b at full command (u=1).  Closed form:

        CC part : time = (energy into battery) / (eta * P_max)
        CV part : 1 - s decays exponentially  ->  time = ln((1 - s_start)/(1 - s_end)) / k,
                  with k = eta * P_max / ((1 - s_knee) * C)
    Requires soc_b < 1.
    """
    soc_a, soc_b = np.asarray(soc_a, float), np.asarray(soc_b, float)
    eta, knee = prm.efficiency, prm.transition_soc
    cc_end = np.minimum(soc_b, knee)
    t_cc = np.maximum(cc_end - soc_a, 0.0) * capacity / (eta * p_max)
    start = np.maximum(soc_a, knee)
    k = eta * p_max / ((1.0 - knee) * capacity)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_cv = np.where(soc_b > start, np.log((1.0 - start) / (1.0 - soc_b)) / k, 0.0)
    return t_cc + t_cv


# ----------------------------------------------------------------------------------------
# One vehicle, built reproducibly from a session
# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Vehicle:
    session_id: str
    p_max_kw: float          # fastest AC power this car+port can take
    capacity_kwh: float      # battery size (MODELLED)
    soc0: float              # SoC at plug-in (MODELLED)
    soc_final: float         # SoC at which the request is satisfied (MODELLED)
    e_req_ac_kwh: float      # energy the car must receive, AC side (the requirement the controller is judged on)
    e_req_raw_kwh: float     # what the driver (or data) originally asked for
    capped_battery: bool     # request was larger than the battery could hold
    capped_time: bool        # request was larger than deliverable in the stay


def _rng(session_id, seed):
    return np.random.default_rng([zlib.crc32(str(session_id).encode("utf-8")), int(seed)])


def make_vehicle(session_id, e_request_kwh, stay_h, prm, delivered_kwh=None):
    """Invent a consistent, reproducible vehicle for one session.

    Order of the random draws is FIXED (capacity, soc_final, onboard) so that the same session
    always yields the same car no matter which other sessions are in the scenario.
    """
    rng = _rng(session_id, prm.seed)
    cap0 = prm.capacity_mean_kwh
    for _ in range(20):                                   # truncated normal by re-drawing
        cap0 = rng.normal(prm.capacity_mean_kwh, prm.capacity_sd_kwh)
        if prm.capacity_min_kwh <= cap0 <= prm.capacity_max_kwh:
            break
    cap0 = float(np.clip(cap0, prm.capacity_min_kwh, prm.capacity_max_kwh))
    soc0 = float(rng.uniform(prm.soc_init_low, prm.soc_init_high))
    u_onboard = float(rng.uniform())

    if prm.onboard_quantiles is None:
        onboard = prm.evse_max_kw
    else:
        q = np.asarray(prm.onboard_quantiles, dtype=float)
        onboard = float(np.interp(u_onboard, np.linspace(0, 1, len(q)), q))
    p_max = float(np.clip(min(onboard, prm.evse_max_kw), prm.min_pmax_kw, prm.evse_max_kw))
    if delivered_kwh is not None:
        # DATA-GROUNDED FLOOR: a car that really received X kWh during a stay of S hours must be able to
        # accept at least X/S kW on average, so its modelled power limit may not be lower than that.
        p_max = float(max(p_max, min(prm.evse_max_kw, float(delivered_kwh) / max(float(stay_h), 0.05))))

    eta = prm.efficiency
    room = prm.soc_cap - soc0                                       # SoC room above arrival

    def capacity_for(energy):                                       # battery grows to hold the energy
        return min(prm.capacity_max_kwh, max(cap0, eta * energy / room))

    def t_need(energy):                                             # full-power time to deliver `energy`
        c = capacity_for(energy)
        return float(time_to_charge_h(soc0, soc0 + eta * energy / c, c, p_max, prm))

    e_raw = float(e_request_kwh)
    e_batt_max = room * prm.capacity_max_kwh / eta                  # largest battery we allow
    e = min(e_raw, e_batt_max)
    capped_batt = e_raw > e_batt_max

    capped_time = False
    if prm.cap_by_time:
        budget = prm.feasibility_margin * float(stay_h)
        if t_need(e) > budget:                                      # t_need is monotone in energy -> bisection
            lo, hi = 0.0, e
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if t_need(mid) <= budget else (lo, mid)
            e, capped_time = lo, True
    e = max(e, 0.1)
    cap = capacity_for(e)
    soc_final = soc0 + eta * e / cap
    return Vehicle(str(session_id), p_max, float(cap), float(soc0), float(soc_final), float(e), e_raw, capped_batt, capped_time)


def load_params(calibration_path=None, seed=0, **overrides):
    """EVModelParams with the ACN-calibrated onboard-power quantiles if the calibration file exists."""
    import json
    from dataclasses import replace
    from pathlib import Path
    path = Path(calibration_path) if calibration_path else Path(__file__).resolve().parent / "phase2_outputs" / "ev_calibration.json"
    prm = EVModelParams(seed=seed)
    if path.exists():
        prm = replace(prm, onboard_quantiles=tuple(json.loads(path.read_text())["onboard_peak_kw_quantiles"]))
    return replace(prm, **overrides) if overrides else prm
