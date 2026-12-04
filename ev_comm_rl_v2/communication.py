import numpy as np

class AsyncCommunication:
    """Packet-level communication emulator.

    Each observation packet has a generation timestamp. Packet loss leaves the
    last successfully received packet in place. Delay is represented explicitly
    in seconds and AoI is computed from the timestamp of the last successful
    packet. This avoids incorrectly converting milliseconds directly into RL
    time steps.
    """
    def __init__(self, n_evs, dt_seconds, delay_ms=0.0, packet_loss=0.0,
                 seed=42, comm_update_ms=50.0):
        self.n = n_evs
        self.dt_seconds = float(dt_seconds)
        self.delay_ms = float(delay_ms)
        self.packet_loss = float(packet_loss)
        self.comm_update_ms = float(comm_update_ms)
        self.rng = np.random.default_rng(seed)
        self.current_time = 0.0
        self.last_received = None
        self.last_generation = np.zeros(n_evs, dtype=float)
        self.last_arrival = np.zeros(n_evs, dtype=float)
        self.success_count = np.zeros(n_evs, dtype=int)
        self.attempt_count = np.zeros(n_evs, dtype=int)

    def reset(self, initial_obs):
        self.current_time = 0.0
        self.last_received = np.asarray(initial_obs, dtype=np.float32).copy()
        self.last_generation[:] = 0.0
        self.last_arrival[:] = 0.0
        self.success_count[:] = 0
        self.attempt_count[:] = 0
        return self.last_received.copy()

    def step(self, true_obs, dynamic_delay_ms=None, dynamic_packet_loss=None):
        delay = self.delay_ms if dynamic_delay_ms is None else float(dynamic_delay_ms)
        loss = self.packet_loss if dynamic_packet_loss is None else float(dynamic_packet_loss)
        true_obs = np.asarray(true_obs, dtype=np.float32)
        received = self.last_received.copy()
        generation = self.current_time

        for i in range(self.n):
            self.attempt_count[i] += 1
            if self.rng.random() >= loss:
                self.last_received[i] = true_obs[i]
                self.last_generation[i] = generation
                self.last_arrival[i] = generation + delay / 1000.0
                self.success_count[i] += 1

        # At an RL decision boundary, a packet generated sufficiently recently
        # is usable; the observation carries its actual age. Packet loss keeps
        # the older observation and therefore increases AoI.
        self.current_time += self.dt_seconds
        aoi = np.maximum(0.0, self.current_time - self.last_generation)
        pdr = self.success_count / np.maximum(self.attempt_count, 1)
        return (self.last_received.copy(), aoi.astype(np.float32),
                pdr.astype(np.float32), float(delay))
