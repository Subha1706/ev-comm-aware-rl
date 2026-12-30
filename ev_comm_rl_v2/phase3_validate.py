"""
phase3_validate.py  --  PHASE 3 GATE: are the grid results trustworthy, and do the limits really bind?

    python phase3_validate.py                 # 20 days per site per split (about 2-4 minutes)
    python phase3_validate.py --days 40
    python phase3_validate.py --scan caltech  # how the scenario constants were chosen (TRAIN days only)

The revised proposal says: "do not use grid results until controlled-load tests pass and constraints
demonstrably bind".  This script shows both, in numbers:
  A  network facts and the base case (no EVs) of every scenario must be FEASIBLE,
  B  the fast solver must agree with pandapower,
  C  on real train AND validation days, uncontrolled charging must violate limits (they BIND) while a
     feasible, non-trivial throttle exists (alpha* > 0),
  D  the day-by-day solve must agree with pandapower step by step.
Outputs: phase3_outputs/phase3_*.csv, fig_stressed_day.png, fig_voltage_profile.png
"""
import argparse, time, warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from charging_site import ChargingSiteSim, build_day, list_days, load_master
from ev_model import load_params
from grid_ieee33 import N_BUS, Feeder, GridParams
from site_grid import (SCENARIOS, bus_assignment, feeder_for, fleet_multiplier, max_safe_throttle, reference_peak_kw, run_day)

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent / "phase3_outputs"
SITES = ("caltech", "jpl")


def pd_wk(d):
    return pd.Timestamp(d).dayofweek < 5


# ------------------------------------------------------------------------------ A
def part_a():
    f = Feeder()
    rows = []
    classic = Feeder(GridParams(source_vm_pu=1.0, base_load_scale=1.0))
    r = classic.solve_fast(np.zeros(N_BUS))
    rows.append({"case": "classic feeder as supplied (source 1.00, 100 % load)", "V_min": r.v_min, "V_min_bus": r.v_min_bus,
                 "max line loading %": r.line_loading_max_pct, "trafo loading %": r.trafo_loading_pct, "loss kW": 1000 * r.loss_mw})
    for name, sc in SCENARIOS.items():
        r = feeder_for(sc).solve_fast(np.zeros(N_BUS))
        rows.append({"case": f"scenario '{name}', NO EVs (base load {sc.base_load_scale:.0%})", "V_min": r.v_min, "V_min_bus": r.v_min_bus,
                     "max line loading %": r.line_loading_max_pct, "trafo loading %": r.trafo_loading_pct, "loss kW": 1000 * r.loss_mw})
    df = pd.DataFrame(rows)
    ok = all((df["V_min"].iloc[1:] >= 0.95) & (df["max line loading %"].iloc[1:] < 100) & (df["trafo loading %"].iloc[1:] < 100))
    facts = (f"buses {N_BUS}, lines in service {int(f.net.line.in_service.sum())}, tie lines out of service "
             f"{int((~f.net.line.in_service).sum())}, line ratings {f.rating_ka.min():.3f}-{f.rating_ka.max():.3f} kA, "
             f"substation transformer {f.trafo_rating_mva:.1f} MVA, source {f.v0:.2f} p.u.")
    return df, facts, ok


# ------------------------------------------------------------------------------ B
def part_b():
    f = Feeder()
    rng = np.random.default_rng(0)
    worst_v = worst_l = worst_loss = 0.0
    for _ in range(200):
        p = np.zeros(N_BUS)
        k = rng.integers(1, 12)
        p[rng.integers(1, 33, k)] = rng.uniform(0.05, 0.5, k)
        s = rng.uniform(0.4, 0.9)
        a, b = f.solve_fast(p, s), f.solve_pp(p, s)
        worst_v = max(worst_v, float(np.abs(a.vm - b.vm).max()))
        worst_l = max(worst_l, float(np.abs(a.line_loading_pct - b.line_loading_pct).max()))
        worst_loss = max(worst_loss, abs(a.loss_mw - b.loss_mw))
    p = np.zeros(N_BUS); p[17] = 0.5
    t = time.perf_counter(); [f.solve_fast(p) for _ in range(500)]; t_fast = (time.perf_counter() - t) / 500
    t = time.perf_counter(); [f.solve_pp(p) for _ in range(30)]; t_pp = (time.perf_counter() - t) / 30
    P = np.zeros((360, N_BUS)); P[:, 17] = np.linspace(0, 0.5, 360)
    t = time.perf_counter(); f.solve_fast_batch(P); t_batch = time.perf_counter() - t
    df = pd.DataFrame([{"worst |dV| p.u.": worst_v, "worst |d line loading| pts": worst_l, "worst |d loss| MW": worst_loss,
                        "pandapower ms/solve": 1e3 * t_pp, "fast ms/solve": 1e3 * t_fast, "fast ms/360-step day (batch)": 1e3 * t_batch}])
    return df, worst_v < 1e-6 and worst_l < 1e-3


# ------------------------------------------------------------------------------ C
def part_c(n_days, splits):
    prm = load_params()
    rows, example = [], None
    for site in SITES:
        m = load_master(site)
        for split in splits:
            days = list_days(m, split, 5)
            rng = np.random.default_rng(0)
            days = [days[i] for i in rng.choice(len(days), size=min(n_days, len(days)), replace=False)]
            acc = {n: [] for n in SCENARIOS}
            for d in days:
                sc = build_day(m, d, prm)
                for name, scn in SCENARIOS.items():
                    f, w, bus = feeder_for(scn), fleet_multiplier(scn, site, prm), bus_assignment(sc, scn)
                    full = run_day(sc, f, bus, w, 1.0)
                    s = full.summary()
                    a = max_safe_throttle(sc, f, bus, w)
                    st = run_day(sc, f, bus, w, a).summary() if a < 1.0 else s
                    acc[name].append({**s, "alpha_star": a, "served_at_alpha": st["energy_served_pct"], "weekday": pd_wk(d)})
                    if example is None and site == "caltech" and name == "stressed" and pd_wk(d) and s["day_violated"] and sc.n >= 15:
                        example = (sc, scn, f, w, bus, a)
            for name, lst in acc.items():
                df = pd.DataFrame(lst)
                wk, we = df[df.weekday], df[~df.weekday]
                viol = wk[wk.day_violated]
                rows.append({
                    "site": site, "split": split, "scenario": name, "days": len(df),
                    "weekday viol %": 100 * wk.day_violated.mean() if len(wk) else np.nan,
                    "weekend viol %": 100 * we.day_violated.mean() if len(we) else np.nan,
                    "viol minutes (violating wkdays, median)": viol.violation_minutes.median() if len(viol) else 0.0,
                    "V_min wkday median": wk.v_min_day.median(), "line max % wkday median": wk.line_max_pct.median(),
                    "trafo max % wkday median": wk.trafo_max_pct.median(),
                    "voltage limit hit % of viol days": 100 * viol.voltage_violated.mean() if len(viol) else np.nan,
                    "line limit hit %": 100 * viol.line_violated.mean() if len(viol) else np.nan,
                    "trafo limit hit %": 100 * viol.trafo_violated.mean() if len(viol) else np.nan,
                    "alpha* wkday median": wk.alpha_star.median(), "alpha* wkday P10": wk.alpha_star.quantile(.1),
                    "energy served % at alpha* (viol wkdays)": viol.served_at_alpha.median() if len(viol) else 100.0,
                    "peak EV MW wkday median": wk.peak_ev_mw.median(), "collapsed steps": int(df.collapsed_steps.sum())})
    return pd.DataFrame(rows), example


# ------------------------------------------------------------------------------ D
def part_d(example):
    sc, scn, f, w, bus, a = example
    run = run_day(sc, f, bus, w, 1.0)
    idx = np.flatnonzero(run.p_bus_mw.sum(axis=1) > 0)
    idx = idx[np.linspace(0, len(idx) - 1, min(60, len(idx))).astype(int)]
    worst = max(float(np.abs(f.solve_fast(run.p_bus_mw[i]).vm - f.solve_pp(run.p_bus_mw[i]).vm).max()) for i in idx)
    return worst, len(idx)


# ------------------------------------------------------------------------------ figures
def make_figures(example):
    sc, scn, f, w, bus, a = example
    full, thr = run_day(sc, f, bus, w, 1.0), run_day(sc, f, bus, w, a)
    t = np.arange(len(full.series.v_min)) * full.sim.dt_h
    fig, axs = plt.subplots(3, 1, figsize=(10, 8.5), sharex=True)
    axs[0].plot(t, full.series.v_min, label="uncontrolled (full power)")
    axs[0].plot(t, thr.series.v_min, label=f"constant throttle alpha*={a:.2f}")
    axs[0].axhline(0.95, color="r", ls="--", lw=1); axs[0].set_ylabel("lowest bus voltage (p.u.)"); axs[0].legend()
    axs[0].set_title(f"{sc.site} {sc.date.date()}, scenario '{scn.name}' (fleet x{w:.1f})")
    axs[1].plot(t, full.series.trafo_loading_pct, label="transformer, uncontrolled"); axs[1].plot(t, full.series.line_loading_max_pct, label="worst line, uncontrolled")
    axs[1].plot(t, thr.series.line_loading_max_pct, ls=":", label="worst line, throttled")
    axs[1].axhline(100, color="r", ls="--", lw=1); axs[1].set_ylabel("loading (%)"); axs[1].legend()
    axs[2].plot(t, full.p_bus_mw.sum(axis=1), label="uncontrolled"); axs[2].plot(t, thr.p_bus_mw.sum(axis=1), label="throttled")
    axs[2].set_ylabel("EV power at feeder (MW)"); axs[2].set_xlabel("hours since local midnight"); axs[2].legend()
    fig.tight_layout(); fig.savefig(OUT / "fig_stressed_day.png", dpi=130); plt.close(fig)

    k = int(np.argmax(full.p_bus_mw.sum(axis=1)))
    fz = f.solve_fast(np.zeros(N_BUS)); fp = f.solve_fast(full.p_bus_mw[k])
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(range(N_BUS), fz.vm, "o-", label="no EVs"); ax.plot(range(N_BUS), fp.vm, "s-", label="uncontrolled EV peak")
    for b in scn.hosting_buses:
        ax.axvline(b, color="gray", alpha=.25)
    ax.axhline(0.95, color="r", ls="--", lw=1); ax.set_xlabel("bus index (grey = EV hosting buses)"); ax.set_ylabel("voltage (p.u.)")
    ax.set_title(f"Voltage profile at the EV peak, scenario '{scn.name}'"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "fig_voltage_profile.png", dpi=130); plt.close(fig)


# ------------------------------------------------------------------------------ scenario scan (how constants were chosen)
def scan(site, n_days):
    prm = load_params()
    m = load_master(site)
    days = list_days(m, "train", 5)
    days = [days[i] for i in np.random.default_rng(1).choice(len(days), n_days, replace=False)]
    alphas = np.round(np.linspace(0.1, 1.0, 10), 2)
    from site_grid import HOSTING_FAR
    from grid_ieee33 import map_stations_to_buses
    data = []
    for d in days:
        sc = build_day(m, d, prm)
        A = np.zeros((sc.n, N_BUS)); A[np.arange(sc.n), map_stations_to_buses(sc.station_id, HOSTING_FAR)] = 1
        per = {}
        for al in alphas:
            sim = ChargingSiteSim(sc); pw = []
            while not sim.finished:
                sim.step(np.full(sc.n, al)); pw.append(sim.power_kw.copy())
            per[al] = np.array(pw) @ A / 1000.0
        data.append(per)
    wk = np.array([pd_wk(d) for d in days])
    ref = np.median([x[1.0].sum(1).max() for x, w_ in zip(data, wk) if w_]) * 1000
    rows = []
    for base in (0.6, 0.7, 0.8):
        f = Feeder(replace(GridParams(), base_load_scale=base))
        for pk in (0.4, 0.6, 0.8, 1.0, 1.2, 1.6, 2.0):
            w = pk * 1000 / ref
            viol, ast = [], []
            for x in data:
                ok = {al: not f.check_batch(f.solve_fast_batch(x[al] * w))["violated"].any() for al in alphas}
                viol.append(not ok[1.0]); ast.append(max([al for al in alphas if ok[al]], default=0.0))
            viol, ast = np.array(viol), np.array(ast)
            rows.append({"site": site, "base load": base, "typical weekday EV peak MW": pk, "fleet x": round(w, 1),
                         "weekday viol %": 100 * viol[wk].mean(), "alpha* weekday median": np.median(ast[wk]), "alpha* weekday P10": np.percentile(ast[wk], 10)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=20)
    ap.add_argument("--scan", default=None)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    if args.scan:
        df = scan(args.scan, args.days)
        print(df.round(2).to_string(index=False)); df.to_csv(OUT / f"phase3_scan_{args.scan}.csv", index=False); return

    print("=== A. Network and base case ===")
    dfa, facts, ok_a = part_a(); print(facts); print(dfa.round(4).to_string(index=False)); dfa.to_csv(OUT / "phase3_base_case.csv", index=False)
    print("\n=== B. Fast solver vs pandapower ===")
    dfb, ok_b = part_b(); print(dfb.to_string(index=False)); dfb.to_csv(OUT / "phase3_solver_validation.csv", index=False)
    print(f"\n=== C. Real days ({args.days} per site per split; uncontrolled = full power) ===")
    dfc, example = part_c(args.days, ("train", "val")); dfc.to_csv(OUT / "phase3_scenarios.csv", index=False)
    print(dfc.round(2).T.to_string())
    print("\n=== D. Day solve vs pandapower, step by step ===")
    worst_d, n_d = part_d(example); ok_d = worst_d < 1e-6; print(f"{n_d} steps of a stressed weekday: worst |dV| = {worst_d:.2e} p.u.")
    make_figures(example)

    gates = {"A base case feasible in every scenario": ok_a, "B fast solver == pandapower": ok_b, "D real-day solve == pandapower": ok_d}
    for (site, split), g in dfc.groupby(["site", "split"]):
        g = g.set_index("scenario")
        v = g["weekday viol %"]
        gates[f"C {site}/{split}: violation rate rises moderate<=high<=stressed"] = bool(v["moderate"] <= v["high"] + 1e-9 <= v["stressed"] + 2e-9)
        gates[f"C {site}/{split}: stressed binds (>= 50 % of weekdays violate)"] = bool(v["stressed"] >= 50)
        gates[f"C {site}/{split}: stressed is feasible (median alpha* >= 0.2)"] = bool(g.loc["stressed", "alpha* wkday median"] >= 0.2)
        a_ = g["alpha* wkday median"]
        gates[f"C {site}/{split}: safe throttle shrinks moderate>=high>=stressed"] = bool(a_["moderate"] + 1e-9 >= a_["high"] >= a_["stressed"] - 1e-9)
        gates[f"C {site}/{split}: no voltage collapse"] = bool(g["collapsed steps"].sum() == 0)
    print("\n=== GATE ===")
    for k, v in gates.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")
    print("\nPHASE 3 GATE:", "PASS" if all(gates.values()) else "FAIL")


if __name__ == "__main__":
    main()
