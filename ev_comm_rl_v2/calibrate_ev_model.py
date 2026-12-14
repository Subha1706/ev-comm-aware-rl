"""
calibrate_ev_model.py  --  PHASE 2: learn how fast real cars charge, from ACN traces.

    python calibrate_ev_model.py                  # 1500 Caltech TRAIN sessions
    python calibrate_ev_model.py --n 400          # quicker

WHAT IT USES THE TRACES FOR  (decision D2)
  * the distribution of each session's TYPICAL PEAK POWER (95th percentile of positive power)
    -> becomes `onboard_quantiles` in EVModelParams (how fast a random car can charge)
  * a picture of 'normalised power vs fraction of session energy delivered' to LOOK at the taper

WHAT IT DELIBERATELY DOES NOT DO
  * It uses the TRAIN split only (no test leakage).
  * It does not fit the taper from the traces.  The historical scheduler (ACN's adaptive algorithm)
    was throttling cars, so power in the traces reflects the scheduler as well as the battery
    ("behavioural coupling").  The CC-CV knee therefore stays an explicit, sensitivity-tested assumption.
  * Only Caltech has usable power columns (JPL traces have ~95 % missing power), so JPL cars use the
    Caltech-calibrated distribution -- state this limitation in your report.
"""
import argparse, json, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import data_policy as dp
from acn_timeseries import ACNTimeSeriesStore, session_key
from config import TIMESERIES_ROOT
from charging_site import load_master

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent / "phase2_outputs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--split", default="train")
    ap.add_argument("--site", default="caltech")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    m = load_master(args.site)
    if "has_trace" not in m:
        raise SystemExit("Run phase1_data_report.py first (without --no-traces).")
    cand = m[m["eligible_core"] & m["has_trace"] & ((m["split"] == args.split) if args.split != "any" else True)]
    if len(cand) == 0:
        raise SystemExit("no candidate sessions")
    samp = cand.sample(min(args.n, len(cand)), random_state=0)
    store = ACNTimeSeriesStore(TIMESERIES_ROOT)

    peaks, pairs = [], []
    for _, r in samp.iterrows():
        raw = pd.read_csv(store.index[session_key(r.sessionID)], compression="gzip")
        if "Power (kW)" not in raw or "Energy Delivered (kWh)" not in raw:
            continue
        p = pd.to_numeric(raw["Power (kW)"], errors="coerce")
        e = pd.to_numeric(raw["Energy Delivered (kWh)"], errors="coerce")
        charging = (p > 0.3) & e.notna()
        if charging.sum() < 10 or not np.isfinite(e.max()) or e.max() <= 0:
            continue
        peak = float(p[charging].quantile(0.95))
        peaks.append(peak)
        f = (e[charging] / e.max()).to_numpy()
        pairs.append(np.c_[f, (p[charging] / peak).to_numpy()])

    peaks = np.array(peaks)
    if len(peaks) < 20:
        raise SystemExit(f"only {len(peaks)} usable sessions -- too few to calibrate")
    q = np.percentile(np.clip(peaks, 1.4, dp.EVSE_MAX_KW * 1.2), np.linspace(0, 100, 101))
    (OUT / "ev_calibration.json").write_text(json.dumps({
        "onboard_peak_kw_quantiles": [round(float(x), 3) for x in q],
        "n_sessions_used": int(len(peaks)), "site": args.site, "split": args.split,
        "statistic": "per-session 95th percentile of positive Power (kW)",
        "note": "Biased LOW if the historical scheduler throttled a car for its whole stay."}, indent=2))

    allp = np.vstack(pairs)
    bins = np.linspace(0, 1, 21)
    idx = np.clip(np.digitize(allp[:, 0], bins) - 1, 0, 19)
    shape = pd.DataFrame({"energy_fraction": 0.5 * (bins[:-1] + bins[1:]),
                          "mean_norm_power": [allp[idx == i, 1].mean() for i in range(20)],
                          "n_samples": [int((idx == i).sum()) for i in range(20)]})
    shape.to_csv(OUT / "taper_shape.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(shape["energy_fraction"], shape["mean_norm_power"], "o-")
    ax.set_xlabel("fraction of the session's energy already delivered"); ax.set_ylabel("power / session peak power (mean)")
    ax.set_title("Observed power vs progress (reflects scheduler AND battery)"); ax.set_ylim(0, 1.2); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / "fig_taper_shape.png", dpi=130)

    print(f"Calibrated on {len(peaks)} {args.site} '{args.split}' sessions.")
    print("Typical peak power quantiles (kW):  P5 %.2f  P25 %.2f  P50 %.2f  P75 %.2f  P95 %.2f" %
          tuple(np.percentile(peaks, [5, 25, 50, 75, 95])))
    print("Share of sessions with peak >= 6.0 kW: %.1f%%" % (100 * (peaks >= 6.0).mean()))
    print(f"Wrote {OUT / 'ev_calibration.json'}")


if __name__ == "__main__":
    main()
