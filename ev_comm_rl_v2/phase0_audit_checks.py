"""
Phase 0 audit checks  --  READ-ONLY. Does not modify any project file.
Place this file inside  ev_comm_rl_v2/  and run:   python phase0_audit_checks.py
"""
import re, ast, warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
results = []

def report(name, ok, detail):
    results.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}\n        {detail}\n")

# CHECK 1: does packet DELAY change what the controller observes?
from communication import AsyncCommunication

def run_comm(delay_ms, loss=0.0, steps=3):
    c = AsyncCommunication(2, 300.0, delay_ms=delay_ms, packet_loss=loss, seed=1)
    c.reset(np.zeros((2, 1)))
    out = []
    for k in range(steps):
        obs, aoi, pdr, _ = c.step(np.full((2, 1), k + 1.0))
        out.append((float(obs[0, 0]), float(aoi[0])))
    return out

a, b = run_comm(0), run_comm(5000)
report("1. Delay affects observation/AoI", a != b,
       f"delay=0ms -> {a}\n        delay=5000ms -> {b}   (identical = delay is ignored)")

# CHECK 2: AoI under perfect communication should be ~0
aoi_ideal = run_comm(0, 0.0)[0][1]
report("2. AoI is ~0 under perfect communication", aoi_ideal < 1.0,
       f"AoI with 0% loss, 0 ms delay = {aoi_ideal} s (control step = 300 s)")

# CHECK 3: IEEE-33 grid constraints
try:
    import pandapower as pp, pandapower.networks as pn
    net = pn.case33bw(); pp.runpp(net)
    vmin = float(net.res_bus.vm_pu.min())
    report("3a. Base grid (no EVs) is inside 0.95-1.05 p.u.", vmin >= 0.95,
           f"base Vmin = {vmin:.4f} p.u.")
    report("3b. Line loading% is meaningful", float(net.line.max_i_ka.min()) < 100,
           f"line max_i_ka = {net.line.max_i_ka.unique()[:3]} kA")
    report("3c. Network has a transformer", len(net.trafo) > 0,
           f"transformers in case33bw = {len(net.trafo)}")
except Exception as e:
    report("3. pandapower grid checks", False, f"could not run: {e}")

# CHECK 4: are user-requested energies parsed?
from preprocess import load_sessions
for site in ("caltech", "jpl"):
    p = HERE / f"{site}_local_sessions.csv"
    if not p.exists():
        p = HERE.parent / f"{site}_local_sessions.csv"
    if not p.exists():
        print(f"(skipping {site}: CSV not found)\n"); continue
    raw = pd.read_csv(p)
    n_inputs = int(raw.userInputs.notna().sum())
    df = load_sessions(p, site)
    n_parsed = int(df.kWhRequested.notna().sum())
    report(f"4. {site}: kWhRequested parsed from userInputs", n_parsed > 0.9 * n_inputs,
           f"rows with userInputs = {n_inputs}, rows where kWhRequested was parsed = {n_parsed}")

# CHECK 5: time-series key identifies a session, not just a charger
from acn_timeseries import norm_session_id
p = HERE / "caltech_local_sessions.csv"
if not p.exists():
    p = HERE.parent / "caltech_local_sessions.csv"
if p.exists():
    sid = pd.read_csv(p).sessionID
    n_keys, n_rows = sid.map(norm_session_id).nunique(), len(sid)
    report("5a. Time-series key is unique per session", n_keys == n_rows,
           f"{n_rows} sessions map to only {n_keys} distinct keys")

    def full_key(s):
        m = re.match(r'^(\d+)_(\d+)_(\d+)_(\d+)_(\d{4})-(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d)(?:\.(\d+))?', str(s))
        if not m: return None
        g = m.groups(); us = (g[10] or '0').ljust(6, '0')
        return f"{g[0]}-{g[1]}-{g[2]}-{g[3]}-{g[4]}-{g[5]}-{g[6]}T{g[7]}-{g[8]}-{g[9]}-{us}"

    ts_root = HERE / "ACN-Data-Static" / "time series data"
    if ts_root.exists():
        stems = {f.name[:-7] for f in ts_root.rglob("*.csv.gz")}
        cov = sid.map(full_key).isin(stems).mean() * 100
        report("5b. True per-session time-series coverage >= 95%", cov >= 95,
               f"exact timestamp-matched coverage in YOUR local ACN-Data-Static = {cov:.1f}% "
               f"({len(stems)} files indexed)")
    else:
        print("(5b skipped: ACN-Data-Static not found next to this script.)\n")

print("=" * 60)
print(f"{sum(ok for _, ok in results)} passed, {sum(not ok for _, ok in results)} failed "
      f"(FAIL = a defect in the existing code, not in your setup)")