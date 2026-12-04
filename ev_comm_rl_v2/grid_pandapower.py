import numpy as np

class IEEE33PowerFlow:
    """IEEE-33-bus power-flow wrapper using pandapower.

    The network is created from pandapower.networks.case33bw(). EV chargers are
    represented as active-power loads distributed across non-slack buses.
    """
    def __init__(self, v_min=0.95, v_max=1.05, base_scale=1.0, pf=0.98):
        try:
            import pandapower as pp
            import pandapower.networks as pn
        except ImportError as e:
            raise ImportError('pandapower is required for the paper-ready grid model. Run: pip install pandapower') from e
        self.pp = pp
        self.pn = pn
        self.v_min = v_min
        self.v_max = v_max
        self.base_scale = base_scale
        self.pf = pf
        self.net = pn.case33bw()
        self.net.load.p_mw *= base_scale
        self.net.load.q_mvar *= base_scale
        self.ev_load_idx = []
        self.ev_buses = None
        self.reset()

    def reset(self):
        self.net = self.pn.case33bw()
        self.net.load.p_mw *= self.base_scale
        self.net.load.q_mvar *= self.base_scale
        self.ev_load_idx = []
        self.ev_buses = None
        try:
            self.pp.runpp(self.net, init='auto')
        except Exception:
            pass
        return self._metrics(0.0)

    def _ensure_ev_loads(self, buses):
        buses = np.asarray(buses, dtype=int)
        if self.ev_buses is not None and np.array_equal(self.ev_buses, buses):
            return
        self.ev_buses = buses.copy()
        self.ev_load_idx = []
        q_per_p = np.tan(np.arccos(self.pf))
        for b in buses:
            idx = self.pp.create_load(self.net, bus=int(b), p_mw=0.0,
                                      q_mvar=0.0, name='EV')
            self.ev_load_idx.append(idx)
        self.q_per_p = q_per_p

    def _metrics(self, peak_ev_power):
        vm = self.net.res_bus.vm_pu.to_numpy()
        line_loading = self.net.res_line.loading_percent.to_numpy() if len(self.net.line) else np.array([0.0])
        trafo_loading = self.net.res_trafo.loading_percent.to_numpy() if len(self.net.trafo) else np.array([0.0])
        return {
            'voltages': vm.astype(np.float32),
            'v_min': float(vm.min()),
            'v_max': float(vm.max()),
            'voltage_dev': float(np.mean((vm - 1.0) ** 2)),
            'line_loading_max': float(line_loading.max()),
            'transformer_loading_max': float(trafo_loading.max()),
            'grid_losses_mw': float(self.net.res_line.pl_mw.sum() + self.net.res_trafo.pl_mw.sum()) if len(self.net.res_trafo) else float(self.net.res_line.pl_mw.sum()),
            'peak_ev_power': float(peak_ev_power),
        }

    def step(self, ev_power, bus_ids):
        ev_power = np.asarray(ev_power, dtype=float)
        self._ensure_ev_loads(bus_ids)
        for idx, p_kw in zip(self.ev_load_idx, ev_power):
            p_mw = max(0.0, float(p_kw)) / 1000.0
            self.net.load.at[idx, 'p_mw'] = p_mw
            self.net.load.at[idx, 'q_mvar'] = p_mw * self.q_per_p
        try:
            self.pp.runpp(self.net, init='results')
        except Exception as e:
            return {'powerflow_failed': 1.0, 'v_min': 0.0, 'v_max': 0.0,
                    'voltage_dev': 1.0, 'line_loading_max': 999.0,
                    'transformer_loading_max': 999.0, 'grid_losses_mw': 999.0,
                    'peak_ev_power': float(ev_power.sum()), 'error': str(e)}
        return self._metrics(float(ev_power.sum()))
