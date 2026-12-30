"""
grid_ieee33.py  --  PHASE 3: the IEEE 33-bus distribution feeder with limits that actually bind.

WHAT THE ORIGINAL grid_pandapower.py GOT WRONG (found in the Phase 0 audit)
  * the classic feeder is already BELOW the 0.95 p.u. voltage limit with no EVs (Vmin = 0.913),
  * every line had a 99,999 kA rating, so "line loading" was always 0 %,
  * there was no transformer, so "transformer loading" was always 0,
  * 20 EVs of 11 kW on a 3.7 MW feeder can never stress anything.

WHAT THIS MODULE DOES
  1. Takes the classic Baran-Wu feeder (pandapower case33bw) and gives it a SOURCE VOLTAGE
     (substation tap setting), a base-load SCALE, thermal RATINGS for every line, and a
     SUBSTATION TRANSFORMER rating -- every choice is a documented parameter in GridParams.
  2. Solves the network two ways that must agree:
        solve_pp()    pandapower AC power flow        (reference; slower, ~ms)
        solve_fast()  backward/forward-sweep solver   (exact for radial feeders; ~0.3 ms, roughly 100x faster)
     The fast solver is NOT an approximation: it solves the same constant-power AC equations.
     test_phase3.py proves the two agree to ~1e-9 p.u.
  3. Maps EVs to buses and reports voltage, line loading, transformer loading and losses.

UNITS: P in MW, Q in MVAr, voltage in p.u. (base 12.66 kV), currents in kA, S_base = 1 MVA.
"""
import zlib
from collections import deque
from dataclasses import dataclass

import numpy as np
import pandapower as pp
import pandapower.networks as pn

V_BASE_KV = 12.66
S_BASE_MVA = 1.0
Z_BASE_OHM = V_BASE_KV ** 2 / S_BASE_MVA
I_BASE_KA = S_BASE_MVA / (np.sqrt(3.0) * V_BASE_KV)        # 0.0456 kA
N_BUS = 33


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class GridParams:
    """Every assumption about the grid, in one place (justify them in your report)."""
    source_vm_pu: float = 1.03          # substation on-load tap-changer setpoint (ASSUMPTION; classic data uses 1.00)
    base_load_scale: float = 0.7        # fraction of the classic Baran-Wu loads (set per scenario)
    ev_power_factor: float = 1.0        # EV chargers draw unity power factor (ASSUMPTION)
    vmin_pu: float = 0.95
    vmax_pu: float = 1.05
    rating_margin: float = 1.25         # line rating = 1.25 x classic full-load current (planning rule: <= 80 % at base peak)
    min_line_rating_ka: float = 0.15    # no feeder conductor is rated below 150 A (ASSUMPTION)
    trafo_rating_mva: float = 6.0       # substation transformer (classic peak demand is ~4.6 MVA -> 77 % loaded)


@dataclass
class GridResult:
    converged: bool
    vm: np.ndarray                      # (33,) voltage magnitude p.u.
    v_min: float
    v_min_bus: int
    v_max: float
    line_loading_pct: np.ndarray        # (32,) one per line, indexed by CHILD bus - 1
    line_loading_max_pct: float
    trafo_loading_pct: float
    loss_mw: float
    p_import_mw: float
    q_import_mvar: float


@dataclass
class GridSeries:
    """Power-flow results for T time steps (arrays with leading dimension T)."""
    converged: np.ndarray
    vm: np.ndarray
    v_min: np.ndarray
    v_min_bus: np.ndarray
    v_max: np.ndarray
    line_loading_pct: np.ndarray
    line_loading_max_pct: np.ndarray
    trafo_loading_pct: np.ndarray
    loss_mw: np.ndarray
    p_import_mw: np.ndarray
    q_import_mvar: np.ndarray

    def row(self, i):
        return GridResult(bool(self.converged[i]), self.vm[i], float(self.v_min[i]), int(self.v_min_bus[i]), float(self.v_max[i]),
                          self.line_loading_pct[i], float(self.line_loading_max_pct[i]), float(self.trafo_loading_pct[i]),
                          float(self.loss_mw[i]), float(self.p_import_mw[i]), float(self.q_import_mvar[i]))


# ----------------------------------------------------------------------------------------
class Feeder:
    def __init__(self, params=None):
        self.params = params or GridParams()
        prm = self.params
        base = pn.case33bw()
        lines = base.line[base.line.in_service]

        # ---- radial tree from the substation (bus 0), breadth-first -----------------------
        adj = {b: [] for b in range(N_BUS)}
        for li, r in lines.iterrows():
            adj[int(r.from_bus)].append((int(r.to_bus), li))
            adj[int(r.to_bus)].append((int(r.from_bus), li))
        self.parent = np.full(N_BUS, -1)
        self.line_of_bus = np.full(N_BUS, -1)           # pandapower line index feeding each bus
        seen, q = {0}, deque([0])
        while q:
            u = q.popleft()
            for v, li in adj[u]:
                if v not in seen:
                    seen.add(v); self.parent[v] = u; self.line_of_bus[v] = li; q.append(v)
        if len(seen) != N_BUS:
            raise RuntimeError("feeder is not connected")
        if len(lines) != N_BUS - 1:
            raise RuntimeError("feeder is not a tree (tie lines must be out of service)")

        rows = np.arange(1, N_BUS)                       # child buses 1..32  <->  rows 0..31
        r_ohm = np.array([lines.loc[self.line_of_bus[c], "r_ohm_per_km"] * lines.loc[self.line_of_bus[c], "length_km"] for c in rows])
        x_ohm = np.array([lines.loc[self.line_of_bus[c], "x_ohm_per_km"] * lines.loc[self.line_of_bus[c], "length_km"] for c in rows])
        self.z_pu = (r_ohm + 1j * x_ohm) / Z_BASE_OHM
        self.r_pu = self.z_pu.real

        # D[l, j] = 1 if bus j (1..32) lies downstream of the line that feeds bus l+1
        D = np.zeros((N_BUS - 1, N_BUS - 1))
        for j in rows:
            k = j
            while k != 0:
                D[k - 1, j - 1] = 1.0
                k = self.parent[k]
        self.D, self.DT = D, D.T.copy()
        self.root_children_rows = np.array([c - 1 for c in rows if self.parent[c] == 0])

        # ---- classic base loads (per bus) --------------------------------------------------
        self.P_base, self.Q_base = np.zeros(N_BUS), np.zeros(N_BUS)
        for _, r in base.load.iterrows():
            self.P_base[int(r.bus)] += r.p_mw
            self.Q_base[int(r.bus)] += r.q_mvar
        self.ev_tan = float(np.tan(np.arccos(prm.ev_power_factor)))
        self.v0 = prm.source_vm_pu

        # ---- thermal ratings, from the classic full-load flows -----------------------------
        _, I_classic, conv = self._sweep_batch(self.P_base[None, :], self.Q_base[None, :], v0=1.0)
        assert conv.all()
        self.rating_ka = np.maximum(prm.rating_margin * np.abs(I_classic[0]) * I_BASE_KA, prm.min_line_rating_ka)
        self.trafo_rating_mva = prm.trafo_rating_mva

        # ---- pandapower network (reference solver) -------------------------------------------
        self.net = pn.case33bw()
        self.net.ext_grid.vm_pu = self.v0
        for c in rows:
            self.net.line.loc[self.line_of_bus[c], "max_i_ka"] = self.rating_ka[c - 1]
        self.net.line.loc[~self.net.line.in_service, "max_i_ka"] = prm.min_line_rating_ka
        self._base_load_idx = list(self.net.load.index)
        self._ev_load_idx = [pp.create_load(self.net, bus=b, p_mw=0.0, q_mvar=0.0, name=f"ev_{b}") for b in range(1, N_BUS)]

    # ------------------------------------------------------------------------------------
    def _sweep_batch(self, P, Q, v0):
        """Backward/forward sweep for a RADIAL feeder with constant-power loads, for T cases at once.

        backward: branch current = sum of load currents downstream      I_l = D @ I_load
        forward : voltage = source - sum of drops along the path        V   = V0 - D^T @ (Z * I_l)
        repeat until the voltages stop changing (this is the exact AC solution).
        P, Q: arrays of shape (T, 33).  Every case is iterated independently; a case that diverges
        (voltage collapse) is flagged and does not disturb the others.
        """
        S = (np.asarray(P, float)[:, 1:] + 1j * np.asarray(Q, float)[:, 1:]) / S_BASE_MVA        # (T, 32)
        T = S.shape[0]
        V = np.full((T, N_BUS - 1), v0, dtype=complex)
        active = np.ones(T, bool)
        converged = np.zeros(T, bool)
        for _ in range(300):
            idx = np.flatnonzero(active)
            if idx.size == 0:
                break
            I_line = np.conj(S[idx] / V[idx]) @ self.D.T                  # backward sweep
            V_new = v0 - (self.z_pu * I_line) @ self.D                    # forward sweep
            bad = ~np.isfinite(V_new).all(axis=1) | (np.abs(V_new).min(axis=1) < 0.2)
            err = np.where(bad, np.inf, np.abs(V_new - V[idx]).max(axis=1))
            V[idx] = V_new
            active[idx[bad]] = False                                       # collapsed
            ok = err < 1e-10
            converged[idx[ok]] = True
            active[idx[ok]] = False
        I_pu = np.full((T, N_BUS - 1), np.nan, dtype=complex)
        good = np.flatnonzero(converged)
        if good.size:
            I_pu[good] = np.conj(S[good] / V[good]) @ self.D.T
        return V, I_pu, converged

    # ------------------------------------------------------------------------------------
    def solve_fast_batch(self, p_ev_mw, base_scale=None):
        """Exact radial AC power flow for T time steps at once.  p_ev_mw: shape (T, 33) EV demand per bus."""
        s = self.params.base_load_scale if base_scale is None else base_scale
        p_ev = np.atleast_2d(np.asarray(p_ev_mw, dtype=float))
        P = s * self.P_base[None, :] + p_ev
        Q = s * self.Q_base[None, :] + p_ev * self.ev_tan
        V, I, conv = self._sweep_batch(P, Q, self.v0)
        T = p_ev.shape[0]
        vm = np.full((T, N_BUS), np.nan)
        vm[:, 0] = self.v0
        vm[:, 1:] = np.abs(V)
        vm[~conv] = np.nan
        loading = 100.0 * np.abs(I) * I_BASE_KA / self.rating_ka[None, :]
        loss = S_BASE_MVA * np.sum(np.abs(I) ** 2 * self.r_pu[None, :], axis=1)
        S_sub = self.v0 * np.conj(I[:, self.root_children_rows].sum(axis=1)) * S_BASE_MVA
        with np.errstate(invalid="ignore"):
            vmin, vmax = np.nanmin(np.where(conv[:, None], vm, np.nan), axis=1), np.nanmax(np.where(conv[:, None], vm, np.nan), axis=1)
        vmin_bus = np.where(conv, np.nanargmin(np.where(conv[:, None], vm, 9.0), axis=1), -1)
        return GridSeries(conv, vm, vmin, vmin_bus, vmax, loading, np.nanmax(np.where(conv[:, None], loading, np.nan), axis=1),
                          100.0 * np.abs(S_sub) / self.trafo_rating_mva, loss, S_sub.real, S_sub.imag)

    def solve_fast(self, p_ev_mw, base_scale=None):
        """Single time step (same code path as the batch solver)."""
        return self.solve_fast_batch(np.asarray(p_ev_mw, float)[None, :], base_scale).row(0)

    def solve_pp(self, p_ev_mw, base_scale=None):
        """pandapower AC power flow (the reference the fast solver is validated against)."""
        s = self.params.base_load_scale if base_scale is None else base_scale
        net = self.net
        net.load.loc[self._base_load_idx, "scaling"] = s
        p_ev = np.asarray(p_ev_mw, dtype=float)
        net.load.loc[self._ev_load_idx, "p_mw"] = p_ev[1:]
        net.load.loc[self._ev_load_idx, "q_mvar"] = p_ev[1:] * self.ev_tan
        try:
            pp.runpp(net)
        except Exception:
            return self._failed()
        vm = net.res_bus.vm_pu.to_numpy()
        loading = np.array([net.res_line.loc[self.line_of_bus[c], "loading_percent"] for c in range(1, N_BUS)])
        p_imp, q_imp = float(net.res_ext_grid.p_mw.iloc[0]), float(net.res_ext_grid.q_mvar.iloc[0])
        return GridResult(True, vm, float(vm.min()), int(vm.argmin()), float(vm.max()), loading, float(loading.max()),
                          100.0 * np.hypot(p_imp, q_imp) / self.trafo_rating_mva, float(net.res_line.pl_mw.sum()), p_imp, q_imp)

    def check_batch(self, s):
        """Violations for a GridSeries.  A non-converged step counts as a violation (voltage collapse)."""
        prm = self.params
        conv = s.converged
        with np.errstate(invalid="ignore"):
            v_low = np.where(conv, np.maximum(0.0, prm.vmin_pu - s.v_min), np.inf)
            v_high = np.where(conv, np.maximum(0.0, s.v_max - prm.vmax_pu), 0.0)
            line_over = np.where(conv, np.maximum(0.0, s.line_loading_max_pct - 100.0), 0.0)
            trafo_over = np.where(conv, np.maximum(0.0, s.trafo_loading_pct - 100.0), 0.0)
        violated = (~conv) | (v_low > 0) | (v_high > 0) | (line_over > 0) | (trafo_over > 0)
        return {"violated": violated, "v_low": v_low, "v_high": v_high, "line_over_pct": line_over, "trafo_over_pct": trafo_over}

    @staticmethod
    def _failed():
        nan = np.full(N_BUS, np.nan)
        return GridResult(False, nan, np.nan, -1, np.nan, np.full(N_BUS - 1, np.nan), np.nan, np.nan, np.nan, np.nan, np.nan)

    # ------------------------------------------------------------------------------------
    def check(self, res):
        """Constraint violations of one power-flow result.  Non-convergence counts as a violation (voltage collapse)."""
        prm = self.params
        if not res.converged:
            return {"violated": True, "v_low": np.inf, "v_high": 0.0, "line_over_pct": 0.0, "trafo_over_pct": 0.0, "collapsed": True}
        v_low = max(0.0, prm.vmin_pu - res.v_min)
        v_high = max(0.0, res.v_max - prm.vmax_pu)
        line_over = max(0.0, res.line_loading_max_pct - 100.0)
        trafo_over = max(0.0, res.trafo_loading_pct - 100.0)
        return {"violated": bool(v_low > 0 or v_high > 0 or line_over > 0 or trafo_over > 0),
                "v_low": v_low, "v_high": v_high, "line_over_pct": line_over, "trafo_over_pct": trafo_over, "collapsed": False}


# ----------------------------------------------------------------------------------------
# EV-to-bus mapping
# ----------------------------------------------------------------------------------------
def map_stations_to_buses(station_ids, hosting_buses):
    """Deterministic: a station always lands on the same bus (CRC32 of its ID), spread over the hosting buses."""
    hb = np.asarray(hosting_buses, dtype=int)
    return np.array([hb[zlib.crc32(str(s).encode("utf-8")) % len(hb)] for s in station_ids], dtype=int)


def bus_power_mw(power_kw, bus_of_ev, multiplier=1.0):
    """Sum EV power per bus (MW).  `multiplier` = fleet replication factor (each simulated EV stands for `multiplier` EVs)."""
    return np.bincount(bus_of_ev, weights=np.asarray(power_kw, float), minlength=N_BUS) * multiplier / 1000.0
