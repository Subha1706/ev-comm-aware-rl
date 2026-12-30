"""
comm_model.py  --  PHASE 4: the communication emulator.

WHAT WAS WRONG IN THE ORIGINAL communication.py  (Phase 0 audit, verified)
  * packet delay was computed but NEVER used -> 0 ms and 5000 ms gave identical observations,
  * AoI was never zero (300 s even on a perfect network),
  * only the uplink existed (no command loss), loss was i.i.d. only, no outages, no reporting interval.

THE DESIGN  (two clocks, two directions)
  * TRUTH vs OBSERVATION.  ChargingSiteSim (Phase 2) holds the physical truth.  This layer sits between the
    truth and the controller.  The controller only ever sees an `Observation`; nothing here changes physics
    except the command the EVSE finally applies.
  * UPLINK (EVSE -> controller).  Each EVSE sends telemetry packets
        'sync'      : one packet at every control instant (the controller polls),
        'periodic'  : free-running every `report_interval_s`, starting at plug-in (the EVSE pushes).
    A packet is generated at time g, carries the TRUE state at g, and arrives at g + delay (or is lost).
    At each 5-minute control instant the controller reads its LATEST-SUCCESSFUL-PACKET buffer: for each EV the
    packet with the newest GENERATION time among those that have arrived.  Out-of-order arrivals (heavy-tailed
    delay) therefore never make the information older.
  * AGE OF INFORMATION.  AoI_i(t) = t - (generation time of the freshest packet received from EV i).
  * DOWNLINK (controller -> EVSE).  Commands can be delayed or lost.  The EVSE holds the last command until a
    TIMEOUT, then falls back to a SAFE PILOT (J1772 minimum, 6 A ~ 1.4 kW).
  * IMPAIRMENT FAMILIES (revised proposal): fixed / log-normal / Pareto-type heavy-tailed lag of 0-3 control steps
    plus ms jitter; Bernoulli and Gilbert-Elliott bursty loss; site-level blackouts; downlink loss; reporting intervals.
  * REPRODUCIBLE, CONTROLLER-INDEPENDENT.  The whole channel realisation is drawn from the seed at reset, so every
    controller sees IDENTICAL network traces (and the loss sets of different loss rates are nested).

CLOCK INTERFACE (one control step)
        obs     = comm.observe(sim)          # what the controller knows at t_k
        u_cmd   = controller(obs)            # controller sees ONLY obs
        u_pilot = comm.apply_commands(u_cmd) # downlink + EVSE fall-back  -> (substeps, n) pilots
        sim.step(u_pilot); comm.after_step(sim)
"""
import zlib
from dataclasses import dataclass

import numpy as np


# ----------------------------------------------------------------------------------------------------
# Impairment specifications
# ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class DelaySpec:
    kind: str = "none"         # 'none' | 'fixed' | 'lognormal' | 'pareto'
    steps: float = 0.0         # fixed lag, or MEDIAN lag, in control steps
    sigma: float = 0.5         # log-normal shape
    alpha: float = 1.5         # Pareto (Lomax) tail index: smaller = heavier tail
    max_steps: float = 3.0     # truncation (the proposal's 0-3 control steps)
    jitter_ms: float = 0.0     # mean of exponential ms-scale jitter
    offset_s: float = 0.0      # extra fixed seconds (used for the ms-scale layer-1 demonstration)


@dataclass(frozen=True)
class LossSpec:
    kind: str = "none"         # 'none' | 'bernoulli' | 'ge'  (Gilbert-Elliott)
    rate: float = 0.0          # long-run mean loss probability
    mean_burst: float = 5.0    # GE: mean burst length in PACKETS (geometric)
    loss_in_bad: float = 1.0   # GE: loss probability inside a burst


@dataclass(frozen=True)
class OutageSpec:
    n: int = 0                          # number of site-level blackouts
    duration_min: float = 0.0
    start_window_h: tuple = (9.0, 16.0)  # random start inside this window of the day
    fixed_start_h: float = None          # if set: deterministic start (blackouts spaced 2 durations apart)
    blocks_downlink: bool = True


@dataclass(frozen=True)
class FallbackSpec:
    timeout_steps: float = 3.0          # hold the last command for this many control steps, then fall back
    safe_pilot_kw: float = 1.4          # J1772 minimum 6 A  (~1.4 kW)


@dataclass(frozen=True)
class CommCondition:
    name: str
    mode: str = "sync"                  # 'sync' (poll at every control instant) | 'periodic'
    report_interval_s: float = 300.0    # used by 'periodic'
    uplink_delay: DelaySpec = DelaySpec()
    uplink_loss: LossSpec = LossSpec()
    outage: OutageSpec = OutageSpec()
    downlink_delay: DelaySpec = DelaySpec()
    downlink_loss: LossSpec = LossSpec()
    fallback: FallbackSpec = FallbackSpec()
    wait_s: float = 2.0                 # the controller collects telemetry this long after the control instant
    phase_jitter_s: float = 60.0        # 'periodic' only: random sub-minute phase of each charger's report clock.
                                        # ACN stores arrival times to the MINUTE, so without this every 1-minute
                                        # report would land exactly on the control grid (AoI = 0 -- a data artifact).


# ----------------------------------------------------------------------------------------------------
# Random building blocks (all vectorised, all seeded)
# ----------------------------------------------------------------------------------------------------
def sample_delay_s(spec, z, u, uj, dt_s):
    """Delay in SECONDS.  z ~ N(0,1), u,uj ~ U(0,1) come from fixed per-source streams."""
    z = np.asarray(z, float)
    if spec.kind == "none":
        d = np.zeros(z.shape)
    elif spec.kind == "fixed":
        d = np.full(z.shape, spec.steps * dt_s)
    elif spec.kind == "lognormal":
        d = np.minimum(spec.steps * dt_s * np.exp(spec.sigma * z), spec.max_steps * dt_s)
    elif spec.kind == "pareto":
        xm = spec.steps * dt_s / (2.0 ** (1.0 / spec.alpha) - 1.0)         # so that the MEDIAN equals `steps`
        d = np.minimum(xm * (np.maximum(u, 1e-12) ** (-1.0 / spec.alpha) - 1.0), spec.max_steps * dt_s)
    else:
        raise ValueError(f"unknown delay kind {spec.kind}")
    d = d + spec.offset_s
    if spec.jitter_ms > 0:
        d = d - np.log(np.maximum(uj, 1e-12)) * spec.jitter_ms / 1000.0
    return d


def _ge_states(J, p_gb, p_bg, pi_bad, rng):
    """Gilbert-Elliott good/bad state sequence of length J (True = bad), via geometric sojourn times."""
    out = np.empty(J, dtype=bool)
    pos, bad = 0, bool(rng.random() < pi_bad)                              # start in the stationary distribution
    while pos < J:
        run = int(rng.geometric(p_bg if bad else p_gb))
        out[pos:pos + run] = bad
        pos += run
        bad = not bad
    return out


def loss_flags(spec, u_loss, rng_ge, J):
    """True = packet lost."""
    if spec.kind == "none" or spec.rate <= 0 or J == 0:
        return np.zeros(J, dtype=bool)
    if spec.kind == "bernoulli":
        return np.asarray(u_loss) < spec.rate
    if spec.kind == "ge":
        pi_bad = spec.rate / spec.loss_in_bad
        if not 0 < pi_bad < 1:
            raise ValueError("GE: rate / loss_in_bad must lie in (0,1)")
        p_bg = 1.0 / spec.mean_burst
        p_gb = pi_bad * p_bg / (1.0 - pi_bad)
        if p_gb > 1:
            raise ValueError("GE: this loss rate with this burst length is not feasible")
        bad = _ge_states(J, p_gb, p_bg, pi_bad, rng_ge)
        return bad if spec.loss_in_bad >= 1 else bad & (np.asarray(u_loss) < spec.loss_in_bad)
    raise ValueError(f"unknown loss kind {spec.kind}")


def make_outages(spec, seed):
    """List of (start_s, end_s) site-level blackouts, seconds since local midnight."""
    if spec.n <= 0 or spec.duration_min <= 0:
        return []
    dur = spec.duration_min * 60.0
    if spec.fixed_start_h is not None:
        starts = [spec.fixed_start_h * 3600.0 + i * 2 * dur for i in range(spec.n)]
    else:
        rng = np.random.default_rng([int(seed), 33])
        starts = sorted(rng.uniform(spec.start_window_h[0] * 3600.0, spec.start_window_h[1] * 3600.0, spec.n))
    return [(float(s), float(s) + dur) for s in starts]


def packet_times_s(arr_s, dep_s, cond, dt_s, phase_s=0.0):
    """Generation times of one EV's telemetry packets (seconds since local midnight)."""
    if cond.mode == "sync":
        k0, k1 = int(np.ceil(arr_s / dt_s - 1e-9)), int(np.ceil(dep_s / dt_s - 1e-9))
        g = np.arange(k0, k1) * dt_s
        return g[(g >= arr_s - 1e-9) & (g < dep_s - 1e-9)]
    if cond.mode == "periodic":
        T = cond.report_interval_s
        g = arr_s + phase_s + np.arange(int(np.floor((dep_s - arr_s) / T)) + 1) * T
        return g[g < dep_s - 1e-9]
    raise ValueError(f"unknown mode {cond.mode}")


def _crc(x):
    return zlib.crc32(str(x).encode("utf-8"))


# ----------------------------------------------------------------------------------------------------
# Pre-drawn channel realisations
# ----------------------------------------------------------------------------------------------------
class _Uplink:
    """Every telemetry packet of the whole episode: when generated, whether lost, when it arrives."""

    def __init__(self, sc, cond, dt_s, seed, outages):
        gen, src, seq, arr, lost = [], [], [], [], []
        for i in range(sc.n):
            crc = _crc(sc.session_id[i])
            phase = np.random.default_rng([int(seed), 13, crc]).uniform(0.0, cond.phase_jitter_s) if cond.phase_jitter_s > 0 else 0.0
            g = packet_times_s(sc.arr_h[i] * 3600.0, sc.dep_h[i] * 3600.0, cond, dt_s, phase)
            J = len(g)
            if J == 0:
                continue
            rng = np.random.default_rng([int(seed), 11, crc])
            R, z = rng.random((J, 4)), rng.standard_normal(J)
            lo = loss_flags(cond.uplink_loss, R[:, 0], np.random.default_rng([int(seed), 12, crc]), J)
            for a, b in outages:
                lo = lo | ((g >= a) & (g < b))
            d = sample_delay_s(cond.uplink_delay, z, R[:, 2], R[:, 3], dt_s)
            gen.append(g); src.append(np.full(J, i)); seq.append(np.arange(J)); lost.append(lo)
            arr.append(np.where(lo, np.inf, g + d))
        cat = lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt)
        self.gen, self.src, self.seq = cat(gen, float), cat(src, int), cat(seq, int)
        self.arrival, self.lost = cat(arr, float), cat(lost, bool)
        fin = np.flatnonzero(np.isfinite(self.arrival))
        self.order = fin[np.argsort(self.arrival[fin], kind="stable")]


class _Downlink:
    """For every control step k and EV i: is the command lost, and how long does it take?"""

    def __init__(self, sc, cond, dt_s, H, seed, outages):
        n = sc.n
        self.lost, self.delay = np.zeros((H, n), dtype=bool), np.zeros((H, n))
        t = np.arange(H) * dt_s
        for i in range(n):
            crc = _crc(sc.session_id[i])
            rng = np.random.default_rng([int(seed), 22, crc])
            R, z = rng.random((H, 4)), rng.standard_normal(H)
            lo = loss_flags(cond.downlink_loss, R[:, 0], np.random.default_rng([int(seed), 23, crc]), H)
            if cond.outage.blocks_downlink:
                for a, b in outages:
                    lo = lo | ((t >= a) & (t < b))
            self.lost[:, i] = lo
            self.delay[:, i] = sample_delay_s(cond.downlink_delay, z, R[:, 2], R[:, 3], dt_s)


# ----------------------------------------------------------------------------------------------------
@dataclass
class Observation:
    """EVERYTHING the controller is allowed to know at control instant t_k."""
    t_s: float
    k: int
    known: np.ndarray                  # has ANY packet from this EV ever arrived?
    gen_s: np.ndarray                  # generation time of the freshest packet (nan if unknown)
    aoi_s: np.ndarray                  # age of information, seconds (nan if unknown)
    delivered_kwh: np.ndarray          # as of the freshest packet
    power_kw: np.ndarray               # measured power at that time
    pilot_kw: np.ndarray               # pilot limit in force at that time
    e_req_kwh: np.ndarray              # declared requirement (static, known after the first packet)
    p_max_kw: np.ndarray
    time_left_declared_h: np.ndarray   # declared departure - now (the controller's own clock)
    pdr_est: np.ndarray                # receiver-side PDR estimate from sequence numbers
    n_recv: np.ndarray

    def remaining_kwh(self):
        return np.maximum(0.0, self.e_req_kwh - self.delivered_kwh)


class CommLayer:
    def __init__(self, scenario, cond, dt_min=5.0, substeps=5, seed=0):
        self.sc, self.cond, self.seed = scenario, cond, int(seed)
        self.dt_s = dt_min * 60.0
        self.sub = int(substeps)
        self.h_s = self.dt_s / self.sub
        self.H = int(np.ceil(scenario.dep_h.max() * 3600.0 / self.dt_s))
        self.outages = make_outages(cond.outage, seed)
        self.up = _Uplink(scenario, cond, self.dt_s, seed, self.outages)
        self.dl = _Downlink(scenario, cond, self.dt_s, self.H, seed, self.outages)
        self.u_safe = np.minimum(1.0, cond.fallback.safe_pilot_kw / scenario.p_max)
        self.timeout_s = cond.fallback.timeout_steps * self.dt_s
        self.reset()

    # ------------------------------------------------------------------------------------------
    def reset(self):
        n, H, sub = self.sc.n, self.H, self.sub
        self.k = 0
        self._ptr, self._deferred = 0, []
        self.known = np.zeros(n, bool)
        self.gen_s = np.full(n, np.nan)
        self.b_delivered, self.b_power, self.b_pilot = np.zeros(n), np.zeros(n), np.zeros(n)
        self.n_recv, self.max_seq = np.zeros(n, int), np.full(n, -1)
        self.cmd_val, self.cmd_seq, self.cmd_rx = np.full(n, np.nan), np.full(n, -1), np.full(n, -np.inf)
        self._pending = []
        self.Dh, self.Ph = np.zeros((H + 1, sub + 1, n)), np.zeros((H + 1, sub, n))
        self.Uh = np.broadcast_to(self.u_safe, (H + 1, sub, n)).copy()
        self._aoi_obs, self._present_steps, self._unknown_steps = [], 0, 0
        self._cmd_sent = self._cmd_delivered = 0
        self._fb_substeps = self._present_substeps = 0
        self._pdr_est_samples = []

    # ------------------------------------------------------------------------------------------
    def _state_at(self, g, i):
        """TRUE (delivered kWh, power kW, pilot kW) of EV i at time g.  Exact: inside a 1-minute sub-step the
        power is constant, so delivered energy is piecewise linear with breakpoints only at arrival / departure."""
        dt, sub, h = self.dt_s, self.sub, self.h_s
        kk = np.maximum(np.ceil(g / dt - 1e-9).astype(int) - 1, 0)
        t0 = kk * dt
        s = np.clip(np.ceil((g - t0) / h - 1e-9).astype(int) - 1, 0, sub - 1)
        a = t0 + s * h
        arr, dep = self.sc.arr_h[i] * 3600.0, self.sc.dep_h[i] * 3600.0
        start, end = np.maximum(a, arr), np.minimum(a + h, dep)
        span = end - start
        frac = np.where(span > 1e-9, np.clip((g - start) / np.where(span > 1e-9, span, 1.0), 0.0, 1.0), 0.0)
        D0, D1 = self.Dh[kk, s, i], self.Dh[kk, s + 1, i]
        return D0 + (D1 - D0) * frac, self.Ph[kk, s, i], self.Uh[kk, s, i] * self.sc.p_max[i]

    # ------------------------------------------------------------------------------------------
    def observe(self, sim=None):
        k = self.k
        if sim is not None and sim.k != k:
            raise RuntimeError("comm layer and simulator are out of step (call after_step every step)")
        sc, up = self.sc, self.up
        t = k * self.dt_s
        cut = t + self.cond.wait_s

        cand, self._deferred = self._deferred, []
        while self._ptr < len(up.order) and up.arrival[up.order[self._ptr]] <= cut:
            cand.append(int(up.order[self._ptr]))
            self._ptr += 1
        if cand:
            idx = np.array(cand, dtype=int)
            vis = up.gen[idx] <= t + 1e-9                    # information from the FUTURE can never be seen
            self._deferred = idx[~vis].tolist()
            idx = idx[vis]
            if idx.size:
                src, gen, seq = up.src[idx], up.gen[idx], up.seq[idx]
                np.add.at(self.n_recv, src, 1)
                np.maximum.at(self.max_seq, src, seq)
                order = np.lexsort((gen, src))                # per source, newest GENERATION time last
                s_o, g_o = src[order], gen[order]
                last = np.r_[s_o[1:] != s_o[:-1], True]
                ws, wg = s_o[last], g_o[last]
                cur = np.where(np.isnan(self.gen_s[ws]), -np.inf, self.gen_s[ws])
                newer = wg > cur                              # an older packet arriving late never overwrites
                ws, wg = ws[newer], wg[newer]
                if ws.size:
                    d, p, pl = self._state_at(wg, ws)
                    self.gen_s[ws], self.b_delivered[ws], self.b_power[ws], self.b_pilot[ws] = wg, d, p, pl
                    self.known[ws] = True

        known = self.known
        aoi = np.where(known, t - self.gen_s, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            pdr = np.where(self.max_seq >= 0, self.n_recv / (self.max_seq + 1.0), np.nan)
        # ---- bookkeeping for the metrics (uses the truth, never shown to the controller) ----
        present = (sc.arr_h * 3600.0 <= t) & (t < sc.dep_h * 3600.0)
        self._present_steps += int(present.sum())
        self._unknown_steps += int((present & ~known).sum())
        if (present & known).any():
            self._aoi_obs.append(aoi[present & known])
            self._pdr_est_samples.append(pdr[present & known])
        nan = np.full(sc.n, np.nan)
        return Observation(
            t_s=t, k=k, known=known.copy(), gen_s=self.gen_s.copy(), aoi_s=aoi,
            delivered_kwh=np.where(known, self.b_delivered, np.nan), power_kw=np.where(known, self.b_power, np.nan),
            pilot_kw=np.where(known, self.b_pilot, np.nan),
            e_req_kwh=np.where(known, sc.e_req, np.nan), p_max_kw=np.where(known, sc.p_max, np.nan),
            time_left_declared_h=np.where(known, np.maximum(0.0, sc.decl_dep_h - t / 3600.0), nan),
            pdr_est=pdr, n_recv=self.n_recv.copy())

    # ------------------------------------------------------------------------------------------
    def apply_commands(self, u_cmd):
        """Send the controller's commands over the downlink; return the pilot the EVSEs really apply, shape (substeps, n)."""
        k, dt, h, n = self.k, self.dt_s, self.h_s, self.sc.n
        t0 = k * dt
        u_cmd = np.clip(np.asarray(u_cmd, float), 0.0, 1.0)
        if u_cmd.shape != (n,):
            raise ValueError(f"commands must have shape ({n},)")
        if k < self.H:
            send = np.flatnonzero(self.known)                  # the controller can only command EVs it knows about
            ok = send[~self.dl.lost[k, send]]
            for i in ok:
                eff = np.floor((t0 + self.dl.delay[k, i]) / h + 0.5) * h   # effective at the nearest minute (ms delays vanish)
                self._pending.append((eff, k, int(i), float(u_cmd[i])))
            self._cmd_sent += len(send)
            self._cmd_delivered += len(ok)
        U = np.empty((self.sub, n))
        arr_s, dep_s = self.sc.arr_h * 3600.0, self.sc.dep_h * 3600.0
        for s in range(self.sub):
            tau = t0 + s * h
            if self._pending:
                ready = [p for p in self._pending if p[0] <= tau + 1e-9]
                self._pending = [p for p in self._pending if p[0] > tau + 1e-9]
                for eff, seq, i, val in sorted(ready, key=lambda x: (x[0], x[1])):
                    self.cmd_rx[i] = max(self.cmd_rx[i], eff)
                    if seq > self.cmd_seq[i]:                  # the NEWEST command wins, late old ones are ignored
                        self.cmd_seq[i], self.cmd_val[i] = seq, val
            fresh = ((tau - self.cmd_rx) <= self.timeout_s + 1e-9) & (self.cmd_seq >= 0)
            U[s] = np.where(fresh, self.cmd_val, self.u_safe)  # hold-last until timeout, then safe pilot
            pres = (arr_s <= tau) & (tau < dep_s)
            self._present_substeps += int(pres.sum())
            self._fb_substeps += int((pres & ~fresh).sum())
        if k <= self.H:
            self.Uh[k] = U
        return U

    def after_step(self, sim):
        """Log the physical truth of the step that just finished (needed to build future packets)."""
        log = sim.last_step_log
        self.Dh[self.k], self.Ph[self.k] = log["D"], log["P"]
        self.k += 1

    # ------------------------------------------------------------------------------------------
    def stats(self):
        """Communication metrics of the episode so far (from the truth side)."""
        A = np.concatenate(self._aoi_obs) if self._aoi_obs else np.zeros(0)
        t_end = self.k * self.dt_s
        up = self.up
        sent = up.gen <= t_end + 1e-9
        pdr_est = np.concatenate(self._pdr_est_samples) if self._pdr_est_samples else np.zeros(0)
        return {
            "mean_aoi_s": float(A.mean()) if A.size else float("nan"),
            "p95_aoi_s": float(np.percentile(A, 95)) if A.size else float("nan"),
            "stale_frac": float((A >= self.dt_s - 1e-9).mean()) if A.size else float("nan"),
            "unknown_frac": self._unknown_steps / max(1, self._present_steps),
            "pdr_true_uplink": float(1.0 - up.lost[sent].mean()) if sent.any() else float("nan"),
            "pdr_est_mean": float(np.nanmean(pdr_est)) if pdr_est.size else float("nan"),
            "downlink_delivered_frac": self._cmd_delivered / max(1, self._cmd_sent),
            "fallback_frac": self._fb_substeps / max(1, self._present_substeps),
        }


# ----------------------------------------------------------------------------------------------------
# Named condition suites
# ----------------------------------------------------------------------------------------------------
def _c(name, **kw):
    return CommCondition(name, **kw)


_fix = lambda s: DelaySpec("fixed", steps=s)
_ber = lambda p: LossSpec("bernoulli", rate=p)

# E0-E8 of the original statement, re-expressed at the CONTROL timescale (lags in 5-min control steps)
E_SUITE = {
    "E0": _c("E0"),                                                         # ideal: AoI = 0
    "E1": _c("E1", uplink_delay=_fix(1)), "E2": _c("E2", uplink_delay=_fix(2)), "E3": _c("E3", uplink_delay=_fix(3)),
    "E4": _c("E4", uplink_loss=_ber(0.05)), "E5": _c("E5", uplink_loss=_ber(0.10)), "E6": _c("E6", uplink_loss=_ber(0.20)),
    "E7": _c("E7", uplink_delay=_fix(1), uplink_loss=_ber(0.10)),
    "E8": _c("E8", uplink_delay=_fix(2), uplink_loss=_ber(0.20)),           # severe combined
}
TRAIN_SUITE = dict(E_SUITE)          # fixed lag + Bernoulli loss: the families the controllers may train on

# the ORIGINAL ms-scale delays (layer 1): used to show explicitly that they do not matter at a 5-min clock
MS_SUITE = {f"M{int(ms)}": _c(f"M{int(ms)}", uplink_delay=DelaySpec("fixed", offset_s=ms / 1000.0)) for ms in (50, 100, 200)}

# unseen distribution FAMILIES for the out-of-distribution tests (never used for training)
OOD_SUITE = {
    "O1_ge10_b5": _c("O1_ge10_b5", uplink_loss=LossSpec("ge", 0.10, 5)),
    "O2_ge10_b10": _c("O2_ge10_b10", uplink_loss=LossSpec("ge", 0.10, 10)),
    "O3_ge20_b10": _c("O3_ge20_b10", uplink_loss=LossSpec("ge", 0.20, 10)),
    "O4_lognormal": _c("O4_lognormal", uplink_delay=DelaySpec("lognormal", steps=1.0, sigma=0.7)),
    "O5_pareto": _c("O5_pareto", uplink_delay=DelaySpec("pareto", steps=1.0, alpha=1.5)),
    "O6_outage15": _c("O6_outage15", outage=OutageSpec(1, 15, fixed_start_h=11.0)),
    "O7_outage30": _c("O7_outage30", outage=OutageSpec(1, 30, fixed_start_h=11.0)),
    "O8_outage60": _c("O8_outage60", outage=OutageSpec(1, 60, fixed_start_h=11.0)),
    "O9_dl_bern10": _c("O9_dl_bern10", downlink_loss=_ber(0.10)),
    "O10_dl_ge10": _c("O10_dl_ge10", downlink_loss=LossSpec("ge", 0.10, 5)),
    "O11_rep1min": _c("O11_rep1min", mode="periodic", report_interval_s=60.0),
    "O12_rep5min": _c("O12_rep5min", mode="periodic", report_interval_s=300.0),
    "O13_rep15min": _c("O13_rep15min", mode="periodic", report_interval_s=900.0),
    "O14_combined": _c("O14_combined", uplink_delay=DelaySpec("pareto", steps=1.0, alpha=1.5), uplink_loss=LossSpec("ge", 0.10, 5),
                       outage=OutageSpec(1, 30, fixed_start_h=11.0), downlink_loss=_ber(0.10)),
}
