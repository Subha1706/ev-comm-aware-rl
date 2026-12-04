# Communication-Aware EV Charging RL — V2 Paper-Oriented Package

## What changed from V1

1. **Real IEEE-33-bus power flow** through `pandapower.networks.case33bw()` instead of the old surrogate.
2. **Explicit packet timestamps and AoI**; packet loss retains the last successfully received observation.
3. Communication delay is kept in **milliseconds/seconds**, not incorrectly converted into RL steps.
4. Added **PDR, AoI mean/P95, line loading, transformer loading, losses, and charging completion** metrics.
5. Added **3-seed ablation** (42, 123, 2024).
6. Added **checkpointing**.
7. Added **strict OOD evaluation**: train once, freeze checkpoint, evaluate unseen communication conditions without learning.
8. Dataset paths automatically search the package directory, its parent directory, and the current working directory.

## Important scientific point

Your ACN files are session-level exports. ACN-Data itself also provides time-series fields such as chargingCurrent and pilotSignal through its time-series endpoint. Because the two supplied CSVs do not contain those time-series columns, V2 does **not fabricate them**. The RL environment uses the supplied session information and models communication at the observation-packet level.

The ACN documentation confirms that each record is a charging session and that the full API can provide time-series current/pilot data. See: https://ev.caltech.edu/dataset

## Installation on Windows

Open PowerShell inside this folder:

```powershell
python -m pip install -r requirements.txt
```

If pandapower installation has an issue with your Python 3.14 environment, use a Python 3.11/3.12 virtual environment for this project. The package should not silently fall back to the old grid surrogate for paper experiments.

## Dataset

The code automatically searches for:

```text
caltech_local_sessions.csv
jpl_local_sessions.csv
```

in:

1. this folder,
2. the parent folder,
3. the current working directory.

Therefore your existing layout with the CSVs in `Desktop` and code in `Desktop\comm` is supported.

## First test

```powershell
python smoke_test.py
```

You should see both CSV files as `exists=True`, approximately 65k combined sessions, and `pandapower: OK`.

## Phase 1

```powershell
python run_phase1_v2.py
```

This runs TD3 under E0-E8 for seeds 42, 123 and 2024.

Results:

```text
results_v2/phase1/
```

## Main ablation

```powershell
python run_ablation_v2.py
```

Models:

- B1 TD3
- B2 CA-TD3
- B3 GRU-TD3
- B4 CA-GRU-TD3

Each is run for seeds 42, 123 and 2024 at 100 ms / 5% packet loss.

Summary:

```text
results_v2/ablation_summary.csv
```

## Strict OOD

```powershell
python run_ood_v2.py
```

Training is performed once at 100 ms / 5% loss. The saved CA-GRU-TD3 checkpoint is then frozen and evaluated at unseen conditions:

- 25 ms / 1%
- 75 ms / 3%
- 150 ms / 7%
- 200 ms / 10%
- 300 ms / 15%

No parameter updates occur during OOD evaluation.

## Dynamic communication

```powershell
python run_dynamic_v2.py
```

## Expected paper workflow

```text
ACN session data
      |
      v
EV environment
      |
      +---- communication emulator ----> stale observation + AoI/PDR
      |
      v
TD3 / CA-TD3 / GRU-TD3 / CA-GRU-TD3
      |
      v
IEEE-33-bus pandapower power flow
      |
      v
EV + grid + communication metrics
```

## Do not make these claims yet

Do not claim that CA-GRU-TD3 is the best model until the multi-seed ablation, proper OOD evaluation, and grid-power-flow validation are complete. The current V2 package is designed to make those experiments reproducible.

## V2.1: Real ACN time-series integration

This version now supports the ACN-Data Static per-session time series. The environment reads, when available:

- Charging Current (A)
- Actual Pilot (A)
- Voltage (V)
- Charging State
- Energy Delivered (kWh)
- Power (kW)

The measured charging current is **not** copied into the RL action. Instead, the historical trace is used as an observation/context signal and the real pilot signal is used as the EVSE physical current/power limit. The RL action remains a control fraction in [0, 1]. This avoids target leakage while preserving real EV/EVSE behavior.

### 1. Download the time-series snapshot

Install Git if necessary, then from this project directory run:

```powershell
python prepare_acn_static.py
```

The script uses Git sparse checkout and downloads the Caltech/JPL time-series directories needed by this project.

The expected structure is:

```text
comm/
  ev_comm_rl_v2/
    ACN-Data-Static/
      time series data/
        caltech/
          California_Garage_01/
          California_Garage_02/
          LIGO_01/
          N_Wilson_Garage_01/
          S_Wilson_Garage_01/
        jpl/
          Arroyo_Garage_01/
```

If you put ACN-Data-Static elsewhere, edit `TIMESERIES_ROOT` in `config.py`.

### 2. Verify coverage

Run:

```powershell
python smoke_test.py
```

The test reports the number of indexed time-series files and the percentage of your Caltech/JPL session CSV rows that have matching time-series files. The training scripts require at least 95% coverage when `timeseries_required=True`.

### 3. Run the experiments

After the smoke test passes:

```powershell
python run_phase1_v2.py
python run_ablation_v2.py
python run_ood_v2.py
python run_dynamic_v2.py
```

### Important methodological point

The ACN trace represents historical EV/EVSE behavior. It is used to condition the environment, while the RL agent still chooses charging control. This prevents simply replaying the historical current as if it were an RL decision.
