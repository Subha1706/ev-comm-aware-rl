# Communication-Aware TD3 for EV Charging

This is a first runnable implementation of the research design:
ACN Caltech/JPL session data -> EV environment -> asynchronous communication emulator
(delay/loss/AoI) -> TD3 baseline / CA-TD3 / GRU-TD3 / CA-GRU-TD3.

IMPORTANT:
1. Run the baseline and communication-impaired experiments first.
2. Do not claim CA-GRU-TD3 is better until the ablation experiments demonstrate it.
3. The uploaded Caltech/JPL CSV files are copied by path at runtime; the code defaults to:
   ../caltech_local_sessions.csv
   ../jpl_local_sessions.csv
   Edit DATA_PATHS in config.py if your files are elsewhere.

Recommended first command:
    python run_phase1.py

Then:
    python run_ablation.py
    python run_ood.py
    python run_dynamic.py

The implementation intentionally uses a compact IEEE-33-bus approximation layer so the communication/RL experiment can be tested without requiring a specialized power-flow package.
For a paper-ready version, replace grid_approx.py with a validated pandapower/OpenDSS/MATPOWER implementation and report that exact model.
