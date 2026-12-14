"""
phase2_validate.py  --  PHASE 2 GATE: does the EV environment behave like physics says it should?

    python phase2_validate.py                 # 40 random training days per site
    python phase2_validate.py --days 100

For each site and each energy-requirement option it replays real days with two trivial controllers:
    u = 1 for everybody   ("full power")   -> must satisfy every feasible requirement
    u = 0 for everybody   ("do nothing")   -> must satisfy (almost) nobody
and it checks the energy bookkeeping.  A row of the table that fails a rule is marked FAIL.
Outputs: phase2_outputs/phase2_validation.csv and fig_example_day.png
"""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from charging_site import ChargingSiteSim, REQUIREMENTS, build_day, list_days, load_master
from ev_model import load_params, time_to_charge_h

OUT = Path(__file__).resolve().parent / "phase2_outputs"


def run(sc, u_value, record=False):
    sim = ChargingSiteSim(sc)
    soc_hist = [sim.soc.copy()] if record else None
    while not sim.finished:
        sim.step(np.full(sc.n, float(u_value)))
        if record:
            soc_hist.append(sim.soc.copy())
    return sim, soc_hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=40)
    ap.add_argument("--split", default="train")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    prm = load_params()
    print("Onboard-power calibration:", "ACN-calibrated quantiles" if prm.onboard_quantiles else
          "NOT FOUND -> every car accepts the port limit (run calibrate_ev_model.py)")

    variants = [(r, prm) for r in REQUIREMENTS] + [("request_final (NO time cap)", replace(prm, cap_by_time=False))]
    rows, example = [], None
    for site in ("caltech", "jpl"):
        m = load_master(site)
        days = list_days(m, args.split, min_evs=5)
        rng = np.random.default_rng(0)
        days = [days[i] for i in rng.choice(len(days), size=min(args.days, len(days)), replace=False)]
        for name, p in variants:
            req = "request_final" if name.startswith("request_final (NO") else name
            agg = dict(n=0, capped_t=0, capped_b=0, srv_full=0, srv_zero=0, unmet_full=0.0, req_kwh=0.0,
                       err=0.0, soc_err=0.0, lax=[], peaks=[])
            for d in days:
                sc = build_day(m, d, p, requirement=req)
                full, hist = run(sc, 1.0, record=(example is None and name == "delivered" and site == "caltech" and sc.n >= 12))
                zero, _ = run(sc, 0.0)
                sf, sz = full.summary(), zero.summary()
                n = sc.n
                agg["n"] += n
                agg["capped_t"] += int(sc.capped_time.sum()); agg["capped_b"] += int(sc.capped_batt.sum())
                agg["srv_full"] += sf["served_frac"] * n; agg["srv_zero"] += sz["served_frac"] * n
                agg["unmet_full"] += sf["unmet_total_kwh"]; agg["req_kwh"] += sf["required_kwh"]
                agg["err"] = max(agg["err"], sf["meter_vs_per_ev_error_kwh"])
                agg["soc_err"] = max(agg["soc_err"], float(np.abs(full.soc - (sc.soc0 + p.efficiency * full.delivered / sc.capacity)).max()))
                stay = sc.dep_h - sc.arr_h
                agg["lax"] += list(1 - time_to_charge_h(sc.soc0, sc.soc_final, sc.capacity, sc.p_max, p) / stay)
                agg["peaks"].append(sf["peak_site_kw"])
                if hist is not None and example is None:
                    example = (sc, full, np.array(hist))
            lax = np.array(agg["lax"])
            row = {"site": site, "requirement": name, "days": len(days), "EVs": agg["n"],
                   "capped by time %": 100 * agg["capped_t"] / agg["n"], "capped by battery %": 100 * agg["capped_b"] / agg["n"],
                   "full power: served %": 100 * agg["srv_full"] / agg["n"], "do nothing: served %": 100 * agg["srv_zero"] / agg["n"],
                   "full power: unmet % of required": 100 * agg["unmet_full"] / agg["req_kwh"],
                   "median slack (1 - time needed/stay)": float(np.median(lax)), "% sessions slack < 10%": 100 * float((lax < 0.10).mean()),
                   "median day peak kW (full power)": float(np.median(agg["peaks"])),
                   "max meter error kWh": agg["err"], "max SoC bookkeeping error": agg["soc_err"]}
            gate = (name == "request_final (NO time cap)") or (row["full power: served %"] >= 98 and row["do nothing: served %"] <= 1.0)
            row["gate"] = "PASS" if gate and row["max meter error kWh"] < 1e-6 and row["max SoC bookkeeping error"] < 1e-9 else "FAIL"
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "phase2_validation.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(df.round(2).T.to_string())

    if example is not None:
        sc, sim, hist = example
        t = np.arange(len(hist)) * sim.dt_h
        fig, axs = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        for i in np.argsort(sc.arr_h)[:12]:
            axs[0].plot(t, hist[:, i], lw=1.2)
        axs[0].axhline(sc.params.transition_soc, color="k", ls=":", lw=1)
        axs[0].text(t[-1] * 0.7, sc.params.transition_soc + .01, "CC -> CV knee", fontsize=8)
        axs[0].set_ylabel("state of charge (modelled)"); axs[0].set_title(f"{sc.site} {sc.date.date()} -- full-power controller, first 12 cars")
        axs[1].step(np.arange(len(sim.site_power_history)) * sim.dt_h, sim.site_power_history, where="post")
        axs[1].set_ylabel("site power (kW)"); axs[1].set_xlabel("hours since local midnight")
        fig.tight_layout(); fig.savefig(OUT / "fig_example_day.png", dpi=130)
    print("\nWrote", OUT / "phase2_validation.csv")


if __name__ == "__main__":
    main()
