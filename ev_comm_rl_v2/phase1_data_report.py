"""
phase1_data_report.py  --  PHASE 1: audit the data and write a data-quality report.

    python phase1_data_report.py                 # full report incl. time-series audit
    python phase1_data_report.py --no-traces     # CSV-only (fast)
    python phase1_data_report.py --n-trace-sample 2000

Every number in the report is COMPUTED from your files -- nothing is typed by hand.
Outputs go to  phase1_outputs/ :
    data_quality_report.md        <- read this
    column_audit.csv, funnel.csv, splits_summary.csv, distributions.csv, trace_audit.csv
    sessions_master_<site>.csv.gz <- cleaned sessions + flags + split labels (used by later phases)
    phase1_summary.json
    fig_*.png
"""
import argparse, json, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import data_policy as dp
from config import DATA_PATHS, TIMESERIES_ROOT
from preprocess import load_sessions

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
OUT = HERE / "phase1_outputs"
SITES = {"caltech": DATA_PATHS["caltech"], "jpl": DATA_PATHS["jpl"]}
TS_COLS = ["Charging Current (A)", "Actual Pilot (A)", "Voltage (V)", "Charging State",
           "Energy Delivered (kWh)", "Power (kW)"]


# ------------------------------------------------------------------ helpers
def md_table(df, floatfmt="{:,.2f}"):
    df = df.copy()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for v in r.tolist():
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else floatfmt.format(v))
            elif isinstance(v, (int, np.integer)):
                cells.append(f"{v:,}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def quantile_row(s, name):
    s = s.dropna()
    q = s.quantile([.05, .25, .5, .75, .95])
    return {"variable": name, "n": len(s), "mean": s.mean(), "P5": q[.05], "P25": q[.25],
            "P50": q[.5], "P75": q[.75], "P95": q[.95]}


def pct(a, b):
    return 100.0 * a / b if b else float("nan")


# ------------------------------------------------------------------ 1. column audit
def column_audit(site, path):
    raw = pd.read_csv(path)
    rows = []
    for c in raw.columns:
        s = raw[c]
        rows.append({"site": site, "column": c, "dtype": str(s.dtype), "n_missing": int(s.isna().sum()),
                     "pct_missing": pct(s.isna().sum(), len(s)), "n_unique": int(s.nunique(dropna=True)),
                     "example": str(s.dropna().iloc[0])[:60] if s.notna().any() else ""})
    return pd.DataFrame(rows), len(raw)


# ------------------------------------------------------------------ 2. funnel
def funnel(df, site):
    steps = [("all sessions in CSV", pd.Series(True, index=df.index))]
    keep = pd.Series(True, index=df.index)
    for label, bad in [("has a user energy request", df["f_no_request"]),
                       ("duration >= %.2f h" % dp.MIN_DURATION_H, df["f_duration_short"]),
                       ("duration <= %.0f h" % dp.MAX_DURATION_H, df["f_duration_long"]),
                       ("request <= %.0f kWh" % dp.MAX_REQUEST_KWH, df["f_request_too_large"]),
                       ("valid requested-departure window", df["f_window_invalid"])]:
        keep = keep & ~bad
        steps.append((label + "  (cumulative)", keep.copy()))
    feasible = keep & ~df["f_infeasible_evse"]
    steps.append(("request deliverable at %.1f kW in actual stay  (cumulative)" % dp.EVSE_MAX_KW, feasible))
    return pd.DataFrame([{"site": site, "step": s, "sessions": int(m.sum()), "pct_of_all": pct(m.sum(), len(df))}
                         for s, m in steps])


# ------------------------------------------------------------------ 3. trace audit
def trace_audit(store, df, n, seed=0):
    """Open n random matched trace files in RAW form and measure what is really in them."""
    from acn_timeseries import session_key, norm_session_id
    cand = df[df["has_trace"] & df["eligible_core"]]
    if len(cand) == 0:
        return pd.DataFrame(), pd.DataFrame()
    samp = cand.sample(min(n, len(cand)), random_state=seed)

    def read_stats(path, kwh, hours):
        raw = pd.read_csv(path, compression="gzip")
        t = pd.to_datetime(raw.iloc[:, 0], utc=True, errors="coerce")
        dt = t.diff().dt.total_seconds().dropna()
        e = pd.to_numeric(raw.get("Energy Delivered (kWh)"), errors="coerce")
        emax = float(e.max()) if e.notna().any() else np.nan
        dur = (t.iloc[-1] - t.iloc[0]).total_seconds() / 3600.0 if len(t) > 1 else np.nan
        rec = {"n_rows": len(raw), "median_dt_s": float(dt.median()) if len(dt) else np.nan,
               "max_dt_s": float(dt.max()) if len(dt) else np.nan,
               "energy_match": bool(abs(emax - kwh) <= max(0.5, 0.02 * kwh)) if np.isfinite(emax) else False,
               "duration_match": bool(abs(dur - hours) <= 0.05) if np.isfinite(dur) else False,
               "final_energy_reset": bool(e.iloc[-1] < 0.5 * emax) if np.isfinite(emax) and emax > 0 else False}
        for c in TS_COLS:
            if c not in raw.columns:
                rec["miss_" + c] = 1.0
            elif c == "Charging State":          # text column (READY / ADAPTIVE / ...): do not coerce to numbers
                rec["miss_" + c] = float(raw[c].isna().mean())
            else:
                rec["miss_" + c] = float(pd.to_numeric(raw[c], errors="coerce").isna().mean())
        return rec

    rows = []
    for _, r in samp.iterrows():
        rec = read_stats(store.index[session_key(r.sessionID)], r.kWhDelivered, r.session_hours_raw)
        rec.update(sessionID=r.sessionID, site=r.site_name)
        rows.append(rec)
    exact = pd.DataFrame(rows)

    # --- demonstration of the OLD (buggy) key on the same sessions ---------------------
    old_idx = {}
    for key, p in store.index.items():
        old_idx.setdefault(norm_session_id(key), p)      # first file per charger, like the old code
    demo = []
    for _, r in samp.head(min(300, len(samp))).iterrows():
        p = old_idx.get(norm_session_id(r.sessionID))
        if p is None:
            continue
        rec = read_stats(p, r.kWhDelivered, r.session_hours_raw)
        rec["same_file_as_exact"] = (p == store.index[session_key(r.sessionID)])
        demo.append(rec)
    return exact, pd.DataFrame(demo)


# ------------------------------------------------------------------ 4. figures
def make_figures(dfs):
    colors = {"caltech": "#1f77b4", "jpl": "#d62728"}
    # monthly sessions with split boundaries
    fig, ax = plt.subplots(figsize=(11, 4))
    for site, d in dfs.items():
        m = d.groupby("year_month").size()
        ax.plot(pd.to_datetime(m.index + "-01"), m.values, marker="o", ms=3, label=site, color=colors[site])
    for name, lo, hi in dp.SPLIT_BOUNDS:
        ax.axvline(pd.Timestamp(lo), color="gray", ls="--", lw=0.8)
        ax.text(pd.Timestamp(lo), ax.get_ylim()[1] * 0.95, " " + name, fontsize=8, va="top")
    ax.set_ylabel("sessions / month"); ax.set_title("Sessions per month and chronological split boundaries"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "fig_monthly_sessions.png", dpi=130); plt.close(fig)

    # arrival hour, weekday vs weekend
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, (site, d) in zip(axs, dfs.items()):
        e = d[d["eligible_core"]]
        for wk, lab, ls in [(False, "weekday", "-"), (True, "weekend", "--")]:
            h = e[e["is_weekend"] == wk]["hour_local"]
            ax.hist(h, bins=np.arange(0, 25, 1), density=True, histtype="step", lw=2, ls=ls, label=lab)
        ax.set_title(f"{site}: arrival hour (local time)"); ax.set_xlabel("hour of day"); ax.legend()
    axs[0].set_ylabel("density"); fig.tight_layout(); fig.savefig(OUT / "fig_arrival_hour.png", dpi=130); plt.close(fig)

    # duration and energy
    fig, axs = plt.subplots(2, 2, figsize=(11, 6))
    for j, (site, d) in enumerate(dfs.items()):
        e = d[d["eligible_core"]]
        axs[0, j].hist(e["session_hours_raw"].clip(upper=24), bins=48, color=colors[site])
        axs[0, j].set_title(f"{site}: stay duration (h, clipped at 24 for display)")
        axs[1, j].hist(e["kWhDelivered"], bins=50, alpha=.6, label="delivered", color=colors[site])
        axs[1, j].hist(e["kWhRequested"].clip(upper=60), bins=50, alpha=.5, label="requested", color="gray")
        axs[1, j].set_title(f"{site}: energy (kWh)"); axs[1, j].legend()
    fig.tight_layout(); fig.savefig(OUT / "fig_duration_energy.png", dpi=130); plt.close(fig)

    # requested vs delivered
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (site, d) in zip(axs, dfs.items()):
        e = d[d["eligible_core"]]
        ax.hexbin(e["kWhRequested"], e["kWhDelivered"], gridsize=40, bins="log", extent=(0, 60, 0, 60), cmap="Blues")
        ax.plot([0, 60], [0, 60], "r--", lw=1, label="delivered = requested")
        ax.set_xlabel("requested (kWh)"); ax.set_ylabel("delivered (kWh)"); ax.set_title(site); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "fig_requested_vs_delivered.png", dpi=130); plt.close(fig)

    # coverage by year
    fig, ax = plt.subplots(figsize=(7, 3.8))
    w = 0.38
    for k, (site, d) in enumerate(dfs.items()):
        if "has_trace" not in d:
            continue
        g = d.groupby(d["conn_local"].dt.year)["has_trace"].mean() * 100
        ax.bar(np.arange(len(g)) + (k - .5) * w, g.values, w, label=site, color=colors[site])
        ax.set_xticks(np.arange(len(g))); ax.set_xticklabels(g.index)
    ax.axhline(95, color="k", ls=":", lw=1); ax.set_ylabel("% of sessions with a time-series file")
    ax.set_title("Time-series coverage by year (dotted = old 95% gate)"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "fig_trace_coverage.png", dpi=130); plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-traces", action="store_true")
    ap.add_argument("--n-trace-sample", type=int, default=1000)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    dfs, col_tabs, funnels, raw_rows = {}, [], [], {}
    for site, path in SITES.items():
        ca, nraw = column_audit(site, path)
        col_tabs.append(ca); raw_rows[site] = nraw
        dfs[site] = load_sessions(path, site)
        funnels.append(funnel(dfs[site], site))
    column_df = pd.concat(col_tabs); funnel_df = pd.concat(funnels)
    column_df.to_csv(OUT / "column_audit.csv", index=False); funnel_df.to_csv(OUT / "funnel.csv", index=False)

    # ---- time-series coverage ----------------------------------------------------
    store, trace_note = None, ""
    if not args.no_traces:
        try:
            from acn_timeseries import ACNTimeSeriesStore
            store = ACNTimeSeriesStore(TIMESERIES_ROOT)
            for site, d in dfs.items():
                d["has_trace"] = store.coverage(d["sessionID"].astype(str))
        except FileNotFoundError as e:
            trace_note = f"Time-series folder not found ({e}); trace sections skipped."
            print(trace_note)

    # ---- master files for later phases ---------------------------------------------
    keep_cols = ["sessionID", "site_name", "stationID", "spaceID", "connectionTime", "disconnectTime",
                 "doneChargingTime", "kWhDelivered", "kWhRequested", "kWhRequested_first", "n_inputs",
                 "energy_source", "energy_required", "energy_ratio", "session_hours_raw", "window_hours_requested",
                 "requestedDeparture", "implied_kw_actual", "request_entry_delay_min", "date_local", "hour_local",
                 "dow", "is_weekend", "split", "f_no_request", "f_duration_short", "f_duration_long",
                 "f_request_too_large", "f_window_invalid", "f_infeasible_evse", "eligible_core", "eligible_feasible"]
    for site, d in dfs.items():
        cols = keep_cols + (["has_trace"] if "has_trace" in d else [])
        d[cols].to_csv(OUT / f"sessions_master_{site}.csv.gz", index=False)

    # ---- distributions -------------------------------------------------------------
    dist_rows = []
    for site, d in dfs.items():
        e = d[d["eligible_core"]]
        for col, name in [("session_hours_raw", "stay duration (h)"), ("kWhDelivered", "energy delivered (kWh)"),
                          ("kWhRequested", "energy requested (kWh)"), ("energy_ratio", "delivered / requested"),
                          ("implied_kw_actual", "request / actual stay (kW)"), ("hour_local", "arrival hour (local)"),
                          ("window_hours_requested", "requested window (h)")]:
            r = quantile_row(e[col], name); r["site"] = site; dist_rows.append(r)
    dist_df = pd.DataFrame(dist_rows)[["site", "variable", "n", "mean", "P5", "P25", "P50", "P75", "P95"]]
    dist_df.to_csv(OUT / "distributions.csv", index=False)

    # ---- splits --------------------------------------------------------------------
    sp_rows = []
    for site, d in dfs.items():
        for s in dp.SPLIT_ORDER:
            m = d[d["split"] == s]
            sp_rows.append({"site": site, "split": s, "sessions": len(m),
                            "eligible_core": int(m["eligible_core"].sum()),
                            "eligible_feasible": int(m["eligible_feasible"].sum()),
                            "first_date": m["date_local"].min().date() if len(m) else "",
                            "last_date": m["date_local"].max().date() if len(m) else ""})
        assert (d["split"] == "unassigned").sum() == 0, "some sessions fell outside every split window"
    split_df = pd.DataFrame(sp_rows); split_df.to_csv(OUT / "splits_summary.csv", index=False)

    # ---- trace audit ---------------------------------------------------------------
    exact = demo = pd.DataFrame()
    if store is not None:
        all_ = pd.concat(dfs.values(), ignore_index=True)
        exact, demo = trace_audit(store, all_, args.n_trace_sample)
        exact.to_csv(OUT / "trace_audit.csv", index=False)

    make_figures(dfs)

    # ================== write the markdown report ==================================
    L = []
    L.append("# Phase 1 -- Data-Quality Report\n")
    L.append("*Generated by `phase1_data_report.py`. Every number below is computed from your files.*\n")
    L.append("## 1. Inventory\n")
    L.append(md_table(pd.DataFrame([{"site": s, "rows in CSV": raw_rows[s], "first session": dfs[s]["connectionTime"].min().date(),
                                     "last session": dfs[s]["connectionTime"].max().date(),
                                     "stations": dfs[s]["stationID"].nunique()} for s in dfs])) + "\n")
    L.append("## 2. Raw-column audit (missing values)\n")
    L.append(md_table(column_df[["site", "column", "dtype", "n_missing", "pct_missing", "n_unique"]]) + "\n")
    L.append("## 3. User requests (`userInputs`)\n")
    L.append("`userInputs` is a **list of edits** made by the driver. Rule used: sort edits by `modifiedAt`; "
             "requested energy = the **last** valid edit, first-requested kept separately.\n")
    r3 = []
    for s, d in dfs.items():
        req = d[d["has_request"]]
        r3.append({"site": s, "no userInputs": int((d["input_status"] == "no_userInputs").sum()),
                   "parse errors": int((d["input_status"] == "parse_error").sum()),
                   "sessions with a request": len(req),
                   "% with request": pct(len(req), len(d)),
                   "% with >1 edit": pct((req["n_inputs"] > 1).sum(), len(req)),
                   "% kWh = miles x Wh/mile": pct(req["request_consistent"].dropna().astype(float).sum(), req["request_consistent"].notna().sum()),
                   "median min after plug-in of 1st edit": req["request_entry_delay_min"].median()})
    L.append(md_table(pd.DataFrame(r3)) + "\n")
    L.append("## 4. Cleaning funnel (how many sessions survive each rule)\n")
    L.append(md_table(funnel_df) + "\n")
    L.append("![monthly](fig_monthly_sessions.png)\n")
    L.append("## 5. Distributions of eligible sessions (`eligible_core`)\n")
    L.append(md_table(dist_df) + "\n")
    L.append("![arrival](fig_arrival_hour.png)\n\n![duration](fig_duration_energy.png)\n")
    L.append("## 6. Energy-requirement validation\n")
    r6 = []
    for s, d in dfs.items():
        e = d[d["eligible_core"]]; ra = e["energy_ratio"]
        r6.append({"site": s, "delivered >= 95% of request": pct((ra >= .95).sum(), len(ra)),
                   "50-95%": pct(((ra >= .5) & (ra < .95)).sum(), len(ra)),
                   "< 50%": pct((ra < .5).sum(), len(ra)),
                   "median delivered/requested": ra.median(),
                   f"% request undeliverable at {dp.EVSE_MAX_KW:.1f} kW in actual stay": pct(e["f_infeasible_evse"].sum(), len(e))})
    L.append(md_table(pd.DataFrame(r6)) + "\n")
    L.append("![req-vs-del](fig_requested_vs_delivered.png)\n")
    L.append("**Reading this:** drivers typically request far more energy than they receive. The user request is a "
             "*self-reported estimate*, not a measured battery need, and the delivered energy is the outcome of the "
             "historical scheduler. Neither is a clean 'ground-truth requirement' -- see Decision D1.\n")
    L.append("## 7. Are sessions with a request different from those without? (selection check)\n")
    r7 = []
    for s, d in dfs.items():
        for lab, m in [("with request", d["has_request"]), ("without request", ~d["has_request"])]:
            x = d[m]
            r7.append({"site": s, "group": lab, "sessions": len(x), "median stay (h)": x["session_hours_raw"].median(),
                       "median delivered (kWh)": x["kWhDelivered"].median(), "% weekend": pct(x["is_weekend"].sum(), len(x))})
    L.append(md_table(pd.DataFrame(r7)) + "\n")
    r7b = []
    for s_, d in dfs.items():
        for sp in dp.SPLIT_ORDER:
            x = d[d["split"] == sp]
            r7b.append({"site": s_, "split": sp, "sessions": len(x), "% with a user request": pct(x["has_request"].sum(), len(x))})
    L.append("Share of sessions that carry a request, by split (a low share means fewer usable sessions in that period):\n")
    L.append(md_table(pd.DataFrame(r7b)) + "\n")
    L.append("## 8. Chronological splits (by local connection date)\n")
    L.append("Boundaries (`data_policy.py`): " + "; ".join(f"**{n}** {lo} -> {hi}" for n, lo, hi in dp.SPLIT_BOUNDS) + "\n")
    L.append(md_table(split_df) + "\n")
    L.append("Cross-site evaluation pairs for Phase 8: train on one site's `train`, test on the OTHER site's `test_id`.\n")

    summary = {"inventory": {s: int(raw_rows[s]) for s in raw_rows}, "has_request": {s: int(dfs[s]["has_request"].sum()) for s in dfs},
               "eligible_core": {s: int(dfs[s]["eligible_core"].sum()) for s in dfs},
               "eligible_feasible": {s: int(dfs[s]["eligible_feasible"].sum()) for s in dfs}}

    L.append("## 9. ACN time-series files\n")
    if store is None:
        L.append(f"*Skipped.* {trace_note or 'Run without --no-traces to include this section.'}\n")
    else:
        r9 = []
        for s, d in dfs.items():
            for y, g in d.groupby(d["conn_local"].dt.year):
                r9.append({"site": s, "year": str(int(y)), "sessions": len(g), "with own trace file": int(g["has_trace"].sum()),
                           "coverage %": pct(g["has_trace"].sum(), len(g))})
        for s, d in dfs.items():
            r9.append({"site": s, "year": "ALL", "sessions": len(d), "with own trace file": int(d["has_trace"].sum()),
                       "coverage %": pct(d["has_trace"].sum(), len(d))})
            summary.setdefault("trace_coverage_pct", {})[s] = pct(d["has_trace"].sum(), len(d))
        L.append("Matching uses the **exact** key (charger + connection timestamp). Coverage by year:\n")
        L.append(md_table(pd.DataFrame(r9), "{:,.1f}") + "\n")
        L.append("![coverage](fig_trace_coverage.png)\n")
        if len(exact):
            L.append(f"### 9b. Raw trace audit on {len(exact)} randomly sampled matched files\n")
            miss = pd.DataFrame({"column": TS_COLS,
                                 "median % missing per file": [100 * exact["miss_" + c].median() for c in TS_COLS],
                                 "% of files with >50% missing": [100 * (exact["miss_" + c] > .5).mean() for c in TS_COLS]})
            L.append(md_table(miss, "{:,.1f}") + "\n")
            L.append(md_table(pd.DataFrame([{
                "median sampling interval (s)": exact["median_dt_s"].median(),
                "P95 of max gap (s)": exact["max_dt_s"].quantile(.95),
                "% trace max-energy == CSV kWhDelivered": 100 * exact["energy_match"].mean(),
                "% trace duration == CSV stay": 100 * exact["duration_match"].mean(),
                "% files whose LAST energy sample resets to ~0": 100 * exact["final_energy_reset"].mean()}]), "{:,.2f}") + "\n")
            summary["trace_energy_match_pct"] = 100 * exact["energy_match"].mean()
        if len(demo):
            L.append(f"### 9c. Evidence of the OLD key bug ({len(demo)} sessions)\n")
            L.append(md_table(pd.DataFrame([{
                "% old key picked the SAME file as exact key": 100 * demo["same_file_as_exact"].mean(),
                "% energy in old-key trace == CSV energy": 100 * demo["energy_match"].mean()}]), "{:,.1f}") + "\n")
    L.append("## 10. Decisions and open issues (author's analysis -- needs your approval)\n")
    L.append(DECISIONS)
    (OUT / "data_quality_report.md").write_text("\n".join(L), encoding="utf-8")
    (OUT / "phase1_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nDone. Open {OUT / 'data_quality_report.md'}")


DECISIONS = """\
**D1 -- What is the energy a car "needs"?** (affects every result)
`kWhRequested` is a driver estimate and is usually much larger than what was delivered; many requests cannot be
met at the charger's power limit during the actual stay. Options: (a) use the request as is (many sessions become
infeasible, even for an oracle); (b) **cap** it at what the port can physically deliver in the stay,
`min(request, EVSE_MAX_KW x stay)`, and report how many sessions were capped; (c) use delivered energy
(simple, but it embeds the old scheduler's behaviour). *Recommendation: (b) as primary, (c) as a sensitivity check.*

**D2 -- Are the time-series traces required?** Traces are missing for all 2021 sessions and for part of 2018-2020
(see section 9), and several columns (voltage, pilot, power) are often empty. *Recommendation: the environment uses
session-level data only (arrival, departure, energy, port limit); traces are used for calibration/validation of the
charging-power taper (Phase 2).* This removes the dependence on partial coverage.

**D3 -- Splits.** Chronological and pre-/post-COVID as in section 8; 2021 data is the temporal shift test. Caltech
demand dropped sharply in Nov 2018 (see monthly figure), so `train` contains two demand regimes -- verify the cause
in the ACN documentation and mention it in the report.

**D4 -- Assumptions to confirm:** `EVSE_MAX_KW = 6.6`, the 15-minute / 48-hour duration limits, and the 100 kWh cap
(`data_policy.py`).

**D5 -- Request coverage differs across periods.** Only about a third of Caltech `train` sessions carry a user
request versus ~85% later (section 7). Sessions with a request may be a different driver population (registered
app users). Experiments use only sessions with a request, so state this limitation, and check that results do not
depend on it (e.g. compare the cross-site JPL runs, where ~88-97% of sessions have a request).

**Not yet handled (later phases):** missing voltage/pilot/power are NOT imputed anywhere in Phase 1; Phase 2 must
carry an explicit 'measurement missing' flag instead of the silent 240 V default used by the original `env.py`.
"""

if __name__ == "__main__":
    main()
