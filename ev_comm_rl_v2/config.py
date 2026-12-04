from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def _find_csv(name):
    candidates = [ROOT / name, ROOT.parent / name, Path.cwd() / name]
    for p in candidates:
        if p.exists():
            return p
    # Keep a deterministic path for the error message if not found.
    return ROOT / name

DATA_PATHS = {
    'caltech': _find_csv('caltech_local_sessions.csv'),
    'jpl': _find_csv('jpl_local_sessions.csv'),
}

# Point this to the cloned/downloaded ACN-Data-Static repository.
# Example on Windows: Path(r'C:/Users/HP/Desktop/ACN-Data-Static')
TIMESERIES_ROOT = ROOT / 'ACN-Data-Static'


@dataclass
class Config:
    dataset_site: str = 'caltech'
    n_evs: int = 20
    episode_hours: float = 8.0
    control_minutes: float = 5.0
    seed: int = 42

    # Communication
    delay_ms: float = 100.0
    packet_loss: float = 0.05
    comm_update_ms: float = 50.0
    max_aoi_seconds: float = 900.0
    use_acn_timeseries: bool = True
    timeseries_required: bool = True
    trace_voltage_default: float = 240.0

    # Training
    episodes: int = 80
    batch_size: int = 256
    replay_size: int = 100000
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 1e-3
    critic_lr: float = 1e-3
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    policy_delay: int = 2
    exploration_noise: float = 0.10

    # GRU
    history_len: int = 6
    hidden_dim: int = 128

    # Reward
    w_cost: float = 1.0
    w_peak: float = 2.0
    w_voltage: float = 20.0
    w_unmet: float = 8.0
    w_queue: float = 0.5
    w_comm: float = 0.2

    # IEEE-33 constraints
    v_min: float = 0.95
    v_max: float = 1.05
    power_factor: float = 0.98
    grid_base_scale: float = 1.0

    @property
    def timeseries_root(self):
        # Backward-compatible instance-level access used by the V2 environment.
        return TIMESERIES_ROOT

    @property
    def dt_hours(self):
        return self.control_minutes / 60.0

    @property
    def dt_seconds(self):
        return self.control_minutes * 60.0
