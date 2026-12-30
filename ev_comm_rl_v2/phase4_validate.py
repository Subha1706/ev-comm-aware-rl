"""
phase4_validate.py  --  PHASE 4 GATE: does the communication emulator match theory, and does it change what a controller can do?

    python phase4_validate.py                 # about 2-4 minutes
    python phase4_validate.py --days 20       # more real days in section E

A  GATE 2 (revised proposal): AoI and PDR must match ANALYTIC values (400 cars x 300 steps per condition).
B  Layer 1: the original 50/100/200 ms delays change NOTHING at a 5-minute clock; delay only starts to matter once it
   exceeds the 2 s the controller waits for telemetry.
C  Blackouts of 15 / 30 / 60 min: age of information grows linearly, then the EVSE falls back to the safe pilot.
D  Figures of the delay families and the loss patterns.
E  First look on REAL days: a deliberately simple 'stop when the delivered energy reaches the request' controller under every
   condition.  NOT a baseline and NOT our method -- only an early sign of whether communication matters.
Outputs: phase4_outputs/*.csv, fig_blackout.png, fig_channel_families.png
"""
import argparse, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from charging_site import ChargingSiteSim, DayScenario, build_day, list_days, load_master
from comm_model import (E_SUITE, MS_SUITE, OOD_SUITE, CommCondition, CommLayer, DelaySpec, LossSpec, OutageSpec, loss_flags, sample_delay_s)
from ev_model import EVModelParams, load_params

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent / "phase4_outputs"
DT = 300.0
PRM = EVModelParams()


def long_scn(n, stay_h=60.0, spread_s=0.0):
    arr = np.linspace(0.0, spread_s / 3600.0, n)
    cap, soc0, e = np.full(n, 60.0), np.full(n, 0.3), np.full(n, 200.0)
    return DayScenario("synthetic", None, np.array([f"s{i}" for i in range(n)]), arr, arr + stay_h, arr + stay_h, np.full(n, 6.6),
                       cap, soc0, soc0 + 0.5, e, e, np.zeros(n, bool), np.zeros(n, bool), PRM, station_id=np.array([f"st{i}" for i in range(n)]))


def run(sc, cond, controller=0.5, steps=None, seed=0):
    sim, comm, obs, applied = ChargingSiteSim(sc), CommLayer(sc, cond, seed=seed), [], []
    while not sim.finished and (steps is None or sim.k < steps):
        o = comm.observe(sim); obs.append(o)
        u = controller(o) if callable(controller) else np.full(sc.n, float(controller))
        U = comm.apply_commands(u); applied.append(U)
        sim.step(U); comm.after_step(sim)
    return sim, comm, obs, applied


def mean_run(lost):
    x = np.r_[0, lost.astype(int), 0]
    d = np.diff(x)
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


# --------------------------------------------------------------------------------------------- A
def part_a():
    n, steps = 400, 300
    sc_sync, sc_per = long_scn(n), long_scn(n, spread_s=3000.0)
    rows = []

    def add(label, sc, cond, aoi_theory, pdr_theory, tol_aoi=0.04):
        _, comm, obs, _ = run(sc, cond, steps=steps)
        s = comm.stats()
        # steady state: skip the first 100 steps (cars whose first packets were all lost are still 'unknown' there)
        meas = float(np.nanmean(np.array([o.aoi_s for o in obs[100:]])))
        err = 100 * (meas - aoi_theory) / aoi_theory if aoi_theory > 0 else meas
        ok = (abs(meas - aoi_theory) <= (tol_aoi * aoi_theory if aoi_theory > 0 else 1e-9)
              and abs(s["pdr_true_uplink"] - pdr_theory) < 0.01)
        rows.append({"condition": label, "AoI measured s": meas, "AoI analytic s": aoi_theory, "AoI error %": err,
                     "PDR measured": s["pdr_true_uplink"], "PDR analytic": pdr_theory, "PDR estimated (receiver)": s["pdr_est_mean"], "gate": "PASS" if ok else "FAIL"})

    add("ideal (E0)", sc_sync, E_SUITE["E0"], 0.0, 1.0)
    for L in (1, 2, 3):
        add(f"sync, lag {L} step", sc_sync, CommCondition("c", uplink_delay=DelaySpec("fixed", steps=L)), L * DT, 1.0)
    for p in (0.05, 0.10, 0.20):
        add(f"sync, Bernoulli loss {p:.0%}", sc_sync, CommCondition("c", uplink_loss=LossSpec("bernoulli", rate=p)), DT * p / (1 - p), 1 - p, tol_aoi=0.08)
    add("sync, lag 1 + loss 10%", sc_sync, E_SUITE["E7"], DT + DT * 0.1 / 0.9, 0.9, tol_aoi=0.06)
    for b in (5, 10):
        add(f"sync, Gilbert-Elliott 10%, burst {b}", sc_sync, CommCondition("c", uplink_loss=LossSpec("ge", 0.10, b)), DT * 0.10 * b, 0.9, tol_aoi=0.12)
    for T in (60.0, 300.0, 900.0):
        add(f"periodic every {T/60:.0f} min", sc_per, CommCondition("c", mode="periodic", report_interval_s=T), T / 2, 1.0, tol_aoi=0.06)
    add("periodic 5 min + lag 1 + loss 10%", sc_per, CommCondition("c", mode="periodic", report_interval_s=300.0, uplink_delay=DelaySpec("fixed", steps=1),
                                                                 uplink_loss=LossSpec("bernoulli", rate=0.10)), DT + DT / 2 + DT * 0.1 / 0.9, 0.9, tol_aoi=0.06)
    df = pd.DataFrame(rows)

    # Gilbert-Elliott: requested loss rate and burst length vs realised
    ge = []
    for rate, burst in ((0.10, 5), (0.10, 10), (0.20, 10)):
        comm = CommLayer(long_scn(100, stay_h=80.0), CommCondition("c", uplink_loss=LossSpec("ge", rate, burst)), seed=1)
        lost = [comm.up.lost[comm.up.src == i] for i in range(100)]
        runs = np.concatenate([mean_run(l) for l in lost])
        r_, b_ = np.concatenate(lost).mean(), runs.mean()
        ge.append({"GE requested": f"{rate:.0%} loss, burst {burst}", "loss measured": r_, "mean burst measured": b_,
                   "gate": "PASS" if abs(r_ - rate) < 0.015 and abs(b_ - burst) < 0.15 * burst else "FAIL"})
    return df, pd.DataFrame(ge)


# --------------------------------------------------------------------------------------------- B
def part_b():
    sc = long_scn(100, stay_h=30.0)
    _, _, base, _ = run(sc, E_SUITE["E0"], steps=60)
    rows = []
    for d in (0.05, 0.1, 0.2, 1.0, 1.9, 2.1, 5.0, 60.0, 300.0):
        _, comm, obs, _ = run(sc, CommCondition("c", uplink_delay=DelaySpec("fixed", offset_s=d)), steps=60)
        diff = np.mean([not np.array_equal(a.gen_s, b.gen_s, equal_nan=True) for a, b in zip(base, obs)])
        rows.append({"uplink delay": f"{d*1000:.0f} ms" if d < 1 else f"{d:g} s", "mean AoI s": comm.stats()["mean_aoi_s"],
                     "% of control steps where the controller's view differs from ideal": 100 * diff})
    df = pd.DataFrame(rows)
    ok = bool((df.iloc[:5, 2] == 0).all() and (df.iloc[5:, 2] == 100).all())
    return df, ok


# --------------------------------------------------------------------------------------------- C + figures
def part_c():
    sc = long_scn(20, stay_h=24.0)
    k0 = int(11 * 3600 / DT)
    rows = []
    fig, axs = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    ok = True
    for dur, col in ((15, "tab:blue"), (30, "tab:orange"), (60, "tab:red")):
        c = CommCondition("c", outage=OutageSpec(1, dur, fixed_start_h=11.0))
        _, comm, obs, applied = run(sc, c, controller=0.8, steps=180)
        aoi = np.array([np.nanmean(o.aoi_s) for o in obs]) / 60.0
        pilot = np.array([U[-1].mean() for U in applied])
        t = np.arange(len(obs)) * DT / 3600.0
        axs[0].plot(t, aoi, color=col, label=f"{dur}-min blackout"); axs[1].plot(t, pilot, color=col)
        peak_theory = dur + 5.0                                  # last good packet 5 min before the blackout began
        ok &= abs(aoi.max() - (dur - 5 + 5)) < 5.1               # AoI peaks just before the blackout ends
        rows.append({"blackout min": dur, "peak AoI min": float(aoi.max()), "analytic peak (last step inside) min": float(dur),
                     "min pilot applied": float(pilot.min()), "safe pilot": 1.4 / 6.6})
    axs[0].set_ylabel("mean age of information (min)"); axs[0].legend(); axs[0].set_xlim(10, 13.5)
    axs[1].set_ylabel("pilot applied / P_max"); axs[1].axhline(1.4 / 6.6, color="gray", ls=":"); axs[1].set_xlabel("hours since local midnight")
    axs[1].set_title("EVSE holds the last command for 15 min, then falls back to the safe 6 A pilot", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "fig_blackout.png", dpi=130); plt.close(fig)
    return pd.DataFrame(rows), bool(ok)


def part_d():
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    rng = np.random.default_rng(0)
    N = 20000
    z, u, uj = rng.standard_normal(N), rng.random(N), rng.random(N)
    for spec, lab in ((DelaySpec("fixed", steps=1), "fixed 1 step"), (DelaySpec("lognormal", steps=1.0, sigma=0.7), "log-normal (median 1 step)"),
                      (DelaySpec("pareto", steps=1.0, alpha=1.5), "Pareto-type heavy tail (median 1 step)")):
        d = sample_delay_s(spec, z, u, uj, DT) / DT
        axs[0].hist(d, bins=np.linspace(0, 3, 61), alpha=0.55, label=lab, density=True)
    axs[0].set_xlabel("delay (control steps)"); axs[0].set_title("Uplink delay families (truncated at 3 steps)"); axs[0].legend(fontsize=8)
    for row, (spec, lab) in enumerate(((LossSpec("bernoulli", rate=0.10), "Bernoulli 10 %"), (LossSpec("ge", 0.10, 8), "Gilbert-Elliott 10 %, burst 8"))):
        lost = loss_flags(spec, np.random.default_rng(3).random(160), np.random.default_rng(4), 160)
        axs[1].bar(np.arange(160), np.ones(160) * 0.8, bottom=row * 1.0, color=np.where(lost, "tab:red", "lightgray"), width=1.0)
        axs[1].text(0, row + 0.9, f"{lab}: lost {lost.mean():.0%}", fontsize=8)
    axs[1].set_yticks([]); axs[1].set_xlabel("packet index (red = lost)"); axs[1].set_title("Same average loss, very different pattern")
    fig.tight_layout(); fig.savefig(OUT / "fig_channel_families.png", dpi=130); plt.close(fig)


# --------------------------------------------------------------------------------------------- E
def stop_when_done(o):
    u = np.zeros(len(o.known))
    u[o.known & (o.delivered_kwh < o.e_req_kwh - 1e-9)] = 1.0       # unknown cars: no command can be sent
    return u


def part_e(n_days):
    prm = load_params()
    m = load_master("caltech")
    days = [d for d in list_days(m, "train", 8) if pd.Timestamp(d).dayofweek < 5]
    days = [days[i] for i in np.random.default_rng(0).choice(len(days), min(n_days, len(days)), replace=False)]
    scs = [build_day(m, d, prm) for d in days]
    suites = {**{k: ("E-suite", v) for k, v in E_SUITE.items()}, **{k: ("OOD", v) for k, v in OOD_SUITE.items()}}
    rows = []
    for name, (suite, cond) in suites.items():
        agg = {"served": 0.0, "n": 0, "unmet": 0.0, "req": 0.0, "over": 0.0, "aoi": [], "p95": [], "stale": [], "unk": [], "fb": [], "pdr": [], "dl": []}
        for sc in scs:
            sim, comm, _, _ = run(sc, cond, controller=stop_when_done, seed=0)
            s, c = sim.summary(), comm.stats()
            agg["served"] += s["served_frac"] * sc.n; agg["n"] += sc.n
            agg["unmet"] += s["unmet_total_kwh"]; agg["req"] += s["required_kwh"]; agg["over"] += s["overshoot_kwh"]
            for key, k2 in (("aoi", "mean_aoi_s"), ("p95", "p95_aoi_s"), ("stale", "stale_frac"), ("unk", "unknown_frac"), ("fb", "fallback_frac"),
                            ("pdr", "pdr_true_uplink"), ("dl", "downlink_delivered_frac")):
                agg[key].append(c[k2])
        rows.append({"condition": name, "suite": suite, "mean AoI s": np.nanmean(agg["aoi"]), "P95 AoI s": np.nanmean(agg["p95"]),
                     "stale % (AoI >= 1 step)": 100 * np.nanmean(agg["stale"]), "unknown car-steps %": 100 * np.nanmean(agg["unk"]),
                     "on safe pilot %": 100 * np.nanmean(agg["fb"]), "uplink PDR": np.nanmean(agg["pdr"]), "downlink delivered": np.nanmean(agg["dl"]),
                     "cars served %": 100 * agg["served"] / agg["n"], "unmet % of required": 100 * agg["unmet"] / agg["req"],
                     "overshoot % of required": 100 * agg["over"] / agg["req"]})
    return pd.DataFrame(rows), len(scs)


# --------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=10)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
    t0 = time.time()
    print("=== A. GATE 2: AoI and PDR against analytic values (400 cars x 300 steps each) ===")
    A, GE = part_a(); print(A.round(3).to_string(index=False)); print(); print(GE.round(3).to_string(index=False))
    A.to_csv(OUT / "phase4_analytic.csv", index=False); GE.to_csv(OUT / "phase4_gilbert_elliott.csv", index=False)
    print("\n=== B. Millisecond delay vs the 5-minute control clock (collection window 2 s) ===")
    B, ok_b = part_b(); print(B.round(2).to_string(index=False)); B.to_csv(OUT / "phase4_ms_layer.csv", index=False)
    print("\n=== C. Blackouts ===")
    C, ok_c = part_c(); print(C.round(3).to_string(index=False)); C.to_csv(OUT / "phase4_blackouts.csv", index=False)
    part_d()
    print(f"\n=== E. Real Caltech weekdays ({args.days} train days): simple 'stop-when-done' controller under every condition ===")
    E, nd = part_e(args.days); print(E.round(2).to_string(index=False)); E.to_csv(OUT / "phase4_real_days.csv", index=False)

    e = E.set_index("condition")
    gates = {"A AoI/PDR match theory (all rows)": bool((A.gate == "PASS").all()), "A Gilbert-Elliott loss rate and burst length": bool((GE.gate == "PASS").all()),
             "B ms-scale delay invisible, delay > 2 s visible": ok_b, "C blackout AoI peak and safe-pilot fall-back": ok_c,
             "E ideal channel has AoI 0": bool(e.loc["E0", "mean AoI s"] == 0.0),
             "E mean AoI rises with lag (E0<E1<E2<E3)": bool(e.loc["E0", "mean AoI s"] < e.loc["E1", "mean AoI s"] < e.loc["E2", "mean AoI s"] < e.loc["E3", "mean AoI s"]),
             "E mean AoI rises with loss (E0<E4<E5<E6)": bool(e.loc["E0", "mean AoI s"] < e.loc["E4", "mean AoI s"] < e.loc["E5", "mean AoI s"] < e.loc["E6", "mean AoI s"]),
             "E longer blackouts leave more cars on the safe pilot": bool(e.loc["O6_outage15", "on safe pilot %"] <= e.loc["O7_outage30", "on safe pilot %"] <= e.loc["O8_outage60", "on safe pilot %"])}
    print("\n=== GATE ===")
    for k, v in gates.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")
    print("\nPHASE 4 GATE:", "PASS" if all(gates.values()) else "FAIL", f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
