import numpy as np
import gymnasium as gym
from gymnasium import spaces

from communication import AsyncCommunication
from grid_pandapower import IEEE33PowerFlow
from acn_timeseries import ACNTimeSeriesStore


class EVCommEnv(gym.Env):
    """EV charging environment conditioned on real ACN per-session time series.

    The ACN trace supplies measured current, pilot limit, voltage, power and
    cumulative energy as state/context. The RL action remains the charging
    control command (0..1) and is NOT replaced by the historical measured
    current. This avoids leakage while retaining real EV/EVSE behavior.
    """
    metadata = {'render_modes': []}

    def __init__(self, sessions, cfg, seed=42, comm_delay_ms=None, packet_loss=None,
                 use_comm_features=False, use_history=False, dynamic_comm=False,
                 use_pandapower=True):
        super().__init__()
        self.df = sessions.reset_index(drop=True)
        self.cfg = cfg
        self.n = cfg.n_evs
        self.rng = np.random.default_rng(seed)
        self.comm_delay_ms = cfg.delay_ms if comm_delay_ms is None else comm_delay_ms
        self.packet_loss = cfg.packet_loss if packet_loss is None else packet_loss
        self.use_comm_features = use_comm_features
        self.use_history = use_history
        self.dynamic_comm = dynamic_comm
        self.use_pandapower = use_pandapower
        self.grid = IEEE33PowerFlow(v_min=cfg.v_min, v_max=cfg.v_max,
                                    base_scale=cfg.grid_base_scale,
                                    pf=cfg.power_factor)

        self.ts_store = None
        if cfg.use_acn_timeseries:
            try:
                self.ts_store = ACNTimeSeriesStore(cfg.timeseries_root)
            except Exception:
                if cfg.timeseries_required:
                    raise

        self.bus_ids = (np.arange(self.n) * 3 + 1) % 33
        self.bus_ids[self.bus_ids == 0] = 1

        # EV features: SoC, remaining demand fraction, time left, pilot limit,
        # measured current, measured power, measured voltage, charging state,
        # connected flag, measured cumulative energy fraction.
        self.feature_dim = 10
        self.comm_dim = 3
        obs_dim = self.n * self.feature_dim
        if use_comm_features:
            obs_dim += self.n * self.comm_dim
        obs_dim += 6
        self.obs_dim = obs_dim
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Box(0.0, 1.0, shape=(self.n,), dtype=np.float32)

    def _load_trace_context(self, d):
        self.trace_rows = []
        self.trace_max_pilot = np.zeros(self.n, dtype=float)
        self.trace_max_current = np.zeros(self.n, dtype=float)
        self.trace_has_data = np.zeros(self.n, dtype=np.float32)
        for i, sid in enumerate(d['sessionID'].astype(str).tolist()):
            if self.ts_store is None or not self.ts_store.has(sid):
                self.trace_rows.append(None)
                continue
            tr = self.ts_store.load(sid)
            self.trace_rows.append(tr)
            self.trace_has_data[i] = 1.0
            if 'Actual Pilot (A)' in tr:
                self.trace_max_pilot[i] = max(float(tr['Actual Pilot (A)'].max()), 1.0)
            if 'Charging Current (A)' in tr:
                self.trace_max_current[i] = max(float(tr['Charging Current (A)'].max()), 0.0)

    @staticmethod
    def _state_numeric(v):
        if pd_is_number(v):
            return float(v)
        s = str(v).lower()
        if 'charging' in s or 'active' in s:
            return 1.0
        if 'complete' in s or 'done' in s:
            return 0.5
        return 0.0

    def _trace_at(self, i):
        tr = self.trace_rows[i]
        if tr is None or tr.empty:
            return {'current_a': 0.0, 'pilot_a': self.pmax_a[i], 'voltage_v': self.cfg.trace_voltage_default,
                    'power_kw': 0.0, 'energy_kwh': 0.0, 'state': 0.0}
        t0 = tr['timestamp'].iloc[0]
        target = t0 + pd_to_timedelta(self.t)
        # nearest measurement at current episode time
        pos = int(np.argmin(np.abs((tr['timestamp'] - target).dt.total_seconds().to_numpy())))
        row = tr.iloc[pos]
        def num(col, default):
            x = row[col] if col in tr.columns else default
            try:
                return float(x) if np.isfinite(float(x)) else float(default)
            except Exception:
                return float(default)
        return {
            'current_a': num('Charging Current (A)', 0.0),
            'pilot_a': max(num('Actual Pilot (A)', self.pmax_a[i]), 0.0),
            'voltage_v': num('Voltage (V)', self.cfg.trace_voltage_default),
            'power_kw': max(num('Power (kW)', 0.0), 0.0),
            'energy_kwh': max(num('Energy Delivered (kWh)', 0.0), 0.0),
            'state': self._state_numeric(row['Charging State'] if 'Charging State' in tr.columns else 0.0),
        }

    def _sample_episode(self):
        if len(self.df) < self.n:
            raise ValueError('Not enough sessions.')
        idx = self.rng.choice(len(self.df), size=self.n, replace=False)
        d = self.df.iloc[idx].copy()
        self.session_ids = d['sessionID'].astype(str).to_numpy()
        self.energy_req = np.maximum(d['energy_required'].to_numpy(float), 0.1)
        self.cap = np.maximum(self.energy_req / 0.8, 10.0)
        self.soc_target = np.full(self.n, 0.80)
        self.soc = self.rng.uniform(0.20, 0.65, size=self.n)
        self.remaining = self.energy_req.copy()
        self.depart = np.clip(d['session_hours'].to_numpy(float), 0.5, self.cfg.episode_hours) * 3600.0
        self.connected = np.ones(self.n, dtype=np.float32)
        self.wait = np.zeros(self.n)
        self.t = 0.0
        self.price = 0.10
        self._load_trace_context(d)

        # Use real EVSE pilot limits to derive physically plausible per-EV caps.
        # If a trace is unavailable, fall back to session-derived 2--11 kW cap.
        fallback_pmax = np.clip(self.energy_req / np.maximum(d['session_hours'].to_numpy(float), 0.25), 2.0, 11.0)
        self.pmax_a = np.where(self.trace_max_pilot > 1.0, self.trace_max_pilot, fallback_pmax * 1000.0 / self.cfg.trace_voltage_default)
        self.pmax = np.clip(self.pmax_a * self.cfg.trace_voltage_default / 1000.0 * self.cfg.power_factor, 1.0, 11.0)

    def _true_ev_obs(self):
        rows = []
        for i in range(self.n):
            tr = self._trace_at(i)
            time_left = max(0.0, (self.depart[i] - self.t) / (self.cfg.episode_hours * 3600.0))
            energy_norm = np.clip(self.remaining[i] / max(self.energy_req[i], 0.1), 0, 1)
            pilot_norm = np.clip(tr['pilot_a'] / 32.0, 0, 2)
            current_norm = np.clip(tr['current_a'] / 32.0, 0, 2)
            power_norm = np.clip(tr['power_kw'] / 11.0, 0, 2)
            voltage_norm = np.clip(tr['voltage_v'] / 250.0, 0, 2)
            state = np.clip(tr['state'], 0, 2)
            measured_energy_frac = np.clip(tr['energy_kwh'] / max(self.energy_req[i], 0.1), 0, 2)
            rows.append([self.soc[i], energy_norm, time_left, pilot_norm,
                         current_norm, power_norm, voltage_norm, state,
                         self.connected[i], measured_energy_frac])
        return np.asarray(rows, dtype=np.float32)

    def _make_obs(self, ev_obs, aoi=None, pdr=None, delay_ms=0.0):
        g = self.last_grid
        grid_feat = np.array([
            np.clip(g.get('peak_ev_power', 0.0) / max(self.n * 11.0, 1), 0, 2),
            np.clip(g.get('v_min', 1.0), 0, 2),
            np.clip(g.get('line_loading_max', 0.0) / 100.0, 0, 10),
            np.clip(g.get('transformer_loading_max', 0.0) / 100.0, 0, 10),
            self.price,
            np.clip(g.get('grid_losses_mw', 0.0), 0, 10),
        ], dtype=np.float32)
        parts = [np.asarray(ev_obs, dtype=np.float32).reshape(-1)]
        if self.use_comm_features:
            aoi_norm = np.clip(np.asarray(aoi, dtype=np.float32) / max(self.cfg.max_aoi_seconds, 1.0), 0, 5)
            delay_norm = np.full(self.n, np.clip(delay_ms / 200.0, 0, 5), dtype=np.float32)
            cf = np.stack([aoi_norm, np.asarray(pdr, dtype=np.float32), delay_norm], axis=1).reshape(-1)
            parts.append(cf)
        parts.append(grid_feat)
        return np.concatenate(parts).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._sample_episode()
        self.last_grid = {'peak_ev_power': 0.0, 'v_min': 1.0, 'v_max': 1.0,
                          'line_loading_max': 0.0, 'transformer_loading_max': 0.0,
                          'voltage_dev': 0.0, 'grid_losses_mw': 0.0}
        self.grid.reset()
        true = self._true_ev_obs()
        self.comm = AsyncCommunication(self.n, self.cfg.dt_seconds, self.comm_delay_ms,
                                       self.packet_loss, seed=int(self.rng.integers(1_000_000)),
                                       comm_update_ms=self.cfg.comm_update_ms)
        recv = self.comm.reset(true)
        aoi = np.full(self.n, self.comm_delay_ms / 1000.0, dtype=np.float32)
        pdr = np.ones(self.n, dtype=np.float32)
        self.history = []
        obs = self._make_obs(recv, aoi, pdr, self.comm_delay_ms)
        return obs, {}

    def _dynamic_comm(self):
        if not self.dynamic_comm:
            return self.comm_delay_ms, self.packet_loss
        hour = self.t / 3600.0
        if hour < 2: return 20.0, 0.001
        if hour < 4: return 80.0, 0.02
        if hour < 5: return 200.0, 0.10
        if hour < 7: return 50.0, 0.01
        return 20.0, 0.001

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), 0, 1)
        # The real pilot signal defines the available EVSE current limit. The
        # RL policy chooses a fraction of that limit; measured current is kept
        # as an observation, not copied into the action, preventing leakage.
        pilot_kw = np.zeros(self.n)
        for i in range(self.n):
            pilot = self._trace_at(i)['pilot_a']
            pilot_kw[i] = max(pilot, 0.0) * self.cfg.trace_voltage_default / 1000.0 * self.cfg.power_factor
        pilot_kw = np.clip(pilot_kw, 0.5, 11.0)
        power = action * pilot_kw
        delivered = power * self.cfg.dt_hours
        eta = 0.90
        self.soc = np.clip(self.soc + eta * delivered / self.cap, 0, 1)
        self.remaining = np.maximum(0, self.remaining - delivered)
        self.t += self.cfg.dt_seconds
        self.wait += (power < 0.05).astype(float) * self.cfg.dt_hours

        self.last_grid = self.grid.step(power, self.bus_ids)
        dly, loss = self._dynamic_comm()
        true = self._true_ev_obs()
        recv, aoi, pdr, delay = self.comm.step(true, dynamic_delay_ms=dly, dynamic_packet_loss=loss)

        deadline = self.t >= self.depart
        unmet = np.where(deadline, np.maximum(0, self.remaining), 0).sum()
        cost = float(np.sum(power) * self.cfg.dt_hours * self.price)
        peak_pen = max(0.0, self.last_grid['peak_ev_power'] - self.n * 4.0) ** 2
        voltage_pen = max(0.0, self.cfg.v_min - self.last_grid['v_min']) ** 2 + max(0.0, self.last_grid['v_max'] - self.cfg.v_max) ** 2
        line_pen = max(0.0, self.last_grid.get('line_loading_max', 0.0) - 100.0) ** 2 / 10000.0
        queue = float(self.wait.sum())
        comm_pen = float(np.mean(aoi) / max(self.cfg.max_aoi_seconds, 1.0) + np.mean(1 - pdr) + delay / 200.0)
        reward = -(self.cfg.w_cost * cost + self.cfg.w_peak * peak_pen +
                   self.cfg.w_voltage * voltage_pen + self.cfg.w_unmet * unmet +
                   self.cfg.w_queue * queue + self.cfg.w_comm * comm_pen + line_pen)

        terminated = bool(self.t >= self.cfg.episode_hours * 3600)
        trace_current = np.array([self._trace_at(i)['current_a'] for i in range(self.n)])
        trace_power = np.array([self._trace_at(i)['power_kw'] for i in range(self.n)])
        trace_pilot = np.array([self._trace_at(i)['pilot_a'] for i in range(self.n)])
        info = {
            'cost': cost, 'peak_pen': peak_pen, 'voltage_pen': voltage_pen,
            'line_pen': line_pen, 'unmet_energy': float(unmet), 'queue': queue,
            'aoi_mean': float(np.mean(aoi)), 'aoi_p95': float(np.percentile(aoi, 95)),
            'pdr_mean': float(np.mean(pdr)), 'delay_ms': float(delay),
            'v_min': self.last_grid['v_min'], 'v_max': self.last_grid['v_max'],
            'line_loading_max': self.last_grid.get('line_loading_max', np.nan),
            'transformer_loading_max': self.last_grid.get('transformer_loading_max', np.nan),
            'grid_losses_mw': self.last_grid.get('grid_losses_mw', np.nan),
            'energy_delivered': float(np.sum(delivered)),
            'charging_completion_rate': float(np.mean(self.remaining <= 1e-3)),
            'trace_coverage': float(np.mean(self.trace_has_data)),
            'trace_current_mean_a': float(np.mean(trace_current)),
            'trace_power_mean_kw': float(np.mean(trace_power)),
            'trace_pilot_mean_a': float(np.mean(trace_pilot)),
        }
        obs = self._make_obs(recv, aoi, pdr, delay)
        return obs, float(reward), terminated, False, info


def pd_to_timedelta(seconds):
    import pandas as pd
    return pd.to_timedelta(float(seconds), unit='s')


def pd_is_number(v):
    try:
        return bool(np.isfinite(float(v)))
    except Exception:
        return False
