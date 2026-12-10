"""
GPU version of one CupFlow time step (JAX), selected with device: gpu.

Same rules as update_state.py, compiled with jax.jit and run on the GPU.
The random numbers come from JAX's own generator, so the results agree with
the CPU versions statistically, not number by number. The program stops if
JAX is not installed or no GPU is found.
"""
from typing import NamedTuple

try:
    import jax
    import jax.numpy as jnp
except ImportError:
    print("Please install jax")
    exit()

has_gpu = any(d.platform == 'gpu' for d in jax.devices())
if not has_gpu:
    print("GPU not available")
    exit()


# ---------------------------------------------------------------------------
# Physics helpers (JIT compatible)
# ---------------------------------------------------------------------------

def apply_voltage_difference_jax(config, voltage_difference_net):
    """
    JAX version of apply_voltage_difference with NumPy-compatible semantics.

    Args:
        config: object with attributes
            - temperature (float, K)
            - overall_probability (float)
        voltage_difference_net: array-like, shape (N,) or (1, N)

    Returns:
        right, left: jnp.ndarray with shape (1, N), dtype float32
    """
    # ---- constants (float32) ----
    ion_charge = jnp.float32(1.0)          # +e
    thickness_device = jnp.float32(209.0) # nm, as DEVICE_THICKNESS_NM
    salto_entre_copas = thickness_device / jnp.float32(config.dim_x)  # hop distance (nm)
    kB = jnp.float32(8.6173e-5)            # eV/K

    # ---- inputs ----
    # Flatten to 1-D to avoid unintended 2-D broadcasting
    x = jnp.asarray(voltage_difference_net, dtype=jnp.float32).reshape(-1)  # (N,)
    T = jnp.asarray(config.temperature, dtype=jnp.float32)                   # scalar
    p0 = jnp.asarray(config.overall_probability, dtype=jnp.float32)          # scalar

    # ---- energy gap (eV) ----
    energy_gap = ion_charge * x * (salto_entre_copas / thickness_device)

    # ---- Boltzmann factor ----
    boltz = jnp.exp(-energy_gap / (kB * T))

    # ---- probabilities ----
    left  = p0 / (jnp.float32(1.0) + boltz)
    right = boltz * left

    # ---- shape (1, N), float32 ----
    left  = left.reshape(1, -1).astype(jnp.float32)
    right = right.reshape(1, -1).astype(jnp.float32)
    return right, left


def effective_voltage_jax(ions_density_per_step, effective_voltage_difference_factor):
    """
    JAX version (JIT compatible).
    Computes value[i] = factor * (rho[i-1] - rho[i+1]) with edge handling:
      i=0   -> factor * (rho[0]   - rho[1])
      i=N-1 -> factor * (rho[N-2] - rho[N-1])
    Returns shape (1, N).
    """
    x = jnp.asarray(ions_density_per_step, dtype=jnp.float32).reshape(-1)
    factor = jnp.asarray(effective_voltage_difference_factor, dtype=jnp.float32)

    N = x.shape[0]
    out = jnp.zeros((N,), dtype=jnp.float32)

    mid = x[:-2] - x[2:]
    out = out.at[1:-1].set(mid)
    out = out.at[0].set(x[0] - x[1])
    out = out.at[-1].set(x[-2] - x[-1])

    return (out * factor)[jnp.newaxis, :]


# ---------------------------------------------------------------------------
# Helpers to exactly match NumPy np.histogram binning
# NumPy semantics: bins are [e[i], e[i+1]) except the final bin is [e[-2], e[-1]]
# We can reproduce this via searchsorted(side='right') - 1 and clamping.
# ---------------------------------------------------------------------------

def _histogram_indices_like_numpy(x: jnp.ndarray, edges: jnp.ndarray) -> jnp.ndarray:
    """Bin index of each value with np.histogram's rules (last bin closed).
    Args: x (values), edges (bin edges). Returns: int array of bin indices."""
    idx = jnp.searchsorted(edges, x, side='right') - 1
    num_bins = edges.size - 1
    idx = jnp.clip(idx, 0, num_bins - 1)
    return idx

def _bincount_hist_from_edges(x: jnp.ndarray, edges: jnp.ndarray) -> jnp.ndarray:
    """Histogram of x over the given edges, equal to np.histogram's counts.
    Args: x (values), edges (bin edges). Returns: counts per bin."""
    idx = _histogram_indices_like_numpy(x, edges)  # 0..num_bins-1
    return jnp.bincount(idx, length=edges.size - 1)


# ---------------------------------------------------------------------------
# Static config & mutable state
# ---------------------------------------------------------------------------

class Cfg(NamedTuple):
    """Parameters that do not change during a run (static for jax.jit)."""
    dim_x: int
    dim_y: int
    ions_per_row: int
    vector_fractions_rho: tuple         # bin edges, length = num_bins + 1
    eff_factor: float                   # effective_voltage_difference_factor
    temperature: float
    overall_probability: float

class State(NamedTuple):
    """What changes from step to step: the random key and the ion positions."""
    key: jnp.ndarray                   # PRNG key
    ions: jnp.ndarray                   # [dim_y, ions_per_row], int32 positions (1..dim_x)


# ---------------------------------------------------------------------------
# One JIT-compiled step
# ---------------------------------------------------------------------------

def _step(cfg: Cfg, state: State, voltage_difference: float):
    """
    One time step on the GPU, with the rules of update_state.py.

    Args:
        cfg (Cfg): static parameters
        state (State): random key and ion positions
        voltage_difference (float): applied voltage at this step (V)

    Returns:
        new_state (State): advanced key and new positions
        outputs (tuple): ions per zone, effective voltage, net voltage, right
            and left hop probabilities per zone, and the new positions
    """
    key, k1, k2 = jax.random.split(state.key, 3)
    ions = state.ions  # int32, shape [Y, C]

    # Edges (bins) as JAX array (float32)
    edges = jnp.asarray(cfg.vector_fractions_rho, dtype=jnp.float32)

    # 1) Histogram via NumPy-compatible binning (independent from zone mapping)
    flat_ions = ions.reshape(-1).astype(jnp.float32)
    number_of_ions = _bincount_hist_from_edges(flat_ions, edges)  # [num_bins]

    # 2) Effective voltage (shape (1, num_bins))
    effective_voltage_difference = effective_voltage_jax(
        number_of_ions,
        cfg.eff_factor,
    )

    # 3) Net voltage; broadcast scalar over (1, num_bins)
    v = jnp.asarray(voltage_difference, dtype=jnp.float32)
    net_voltage_difference = v - effective_voltage_difference  # (1, num_bins)

    # 4) Spatial probabilities from voltage profile
    right_probability, left_probability = apply_voltage_difference_jax(cfg, net_voltage_difference)
    rp = right_probability[0, :]  # (num_bins,)
    lp = left_probability[0, :]   # (num_bins,)

    # 5) Map per-ion probs by zone index EXACTLY like NumPy:
    #    ceil(ions / (dim_x/10)) → 1..10  → index 0..9
    bin_width = jnp.asarray(cfg.dim_x, jnp.float32) / jnp.float32(10.0)
    zones_1based = jnp.ceil(ions.astype(jnp.float32) / bin_width).astype(jnp.int32)
    zones_1based = jnp.clip(zones_1based, 1, 10)
    zone_idx = zones_1based - 1  # 0..9

    right_prob_matrix = jnp.take(rp, zone_idx)  # [Y, C]
    left_prob_matrix  = jnp.take(lp, zone_idx)  # [Y, C]

    # 6) RNG: one number per ion (right, left or stay) and the order of
    #    the two half-steps (even-index ions first or odd-index first)
    rnd = jax.random.uniform(k1, shape=(cfg.dim_y, cfg.ions_per_row))
    first = (jax.random.uniform(k2) >= 0.5).astype(jnp.int32)
    go_right = rnd <= right_prob_matrix
    go_left = (~go_right) & (rnd <= right_prob_matrix + left_prob_matrix)
    parity_of_column = jnp.arange(cfg.ions_per_row) % 2

    # 7-8) Two half-steps; only one parity moves in each, with the free
    #      sites checked on the current positions
    def half_step(x, parity):
        d = x[:, 1:] - x[:, :-1]
        right_free = jnp.concatenate([d > 1, (x[:, -1] < cfg.dim_x)[:, None]], axis=1)
        left_free = jnp.concatenate([(x[:, 0] > 1)[:, None], d > 1], axis=1)
        moving = (parity_of_column == parity)[None, :]
        delta = ((go_right & right_free & moving).astype(jnp.int32)
                 - (go_left & left_free & moving).astype(jnp.int32))
        return x + delta

    new_ions = half_step(half_step(ions, first), 1 - first)

    new_state = State(key=key, ions=new_ions)

    # Outputs match original order
    outputs = (
        number_of_ions,             # [num_bins]
        effective_voltage_difference,  # (1, num_bins)
        net_voltage_difference,        # (1, num_bins)
        right_probability,             # (1, num_bins)
        left_probability,              # (1, num_bins)
        new_ions,                      # [Y, C]
    )
    return new_state, outputs


# JIT compile with static config
step = jax.jit(_step, static_argnums=0)


# ---------------------------------------------------------------------------
# Convenience wrapper to keep the NumPy API for a single step
# ---------------------------------------------------------------------------

_global_key = None


def update_state(config, voltage_difference, ions_occupancy_matrix):
    """
    Drop-in single-step wrapper returning the same tuple as the NumPy version:
        (
          number_of_ions,                # (num_bins,)
          effective_voltage_difference,  # (1, num_bins)
          net_voltage_difference,        # (1, num_bins)
          right_probability,             # (1, num_bins)
          left_probability,              # (1, num_bins)
          ions_occupancy_matrix_updated  # (dim_y, ions_per_row)
        )
    """
    global _global_key
    cfg = Cfg(
        dim_x=int(config['dimension_x']),
        dim_y=int(config['dimension_y']),
        ions_per_row=int(config['ions_per_row']),
        vector_fractions_rho=tuple(config['vector_fractions_rho']),
        eff_factor=float(config['effective_voltage_difference_factor']),
        temperature=float(config['Temperature']),
        overall_probability=float(config['overall_probability']),
    )

    if _global_key is None:
        _global_key = jax.random.PRNGKey(config['seed'])

    st = State(key=_global_key, ions=ions_occupancy_matrix.astype(jnp.int32))
    st2, outs = step(cfg, st, float(voltage_difference))
    _global_key = st2.key  # advance RNG
    return outs
