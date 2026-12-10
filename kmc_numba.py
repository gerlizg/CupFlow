"""
Compiled CPU version of the CupFlow time loop (Numba).

The physics is the same as update_state.py: per step, count ions in 10
zones, apply the space-charge correction, turn the net voltage into
left/right hop probabilities, and let every ion try one right and one left
hop. Each ion draws one random number per step (right, left or stay) and
the ions of a rail move in two half-steps, even and odd index, in a
random order, so two ions never land on the same site.

What changes is how the work is done:
  - the whole time loop runs in compiled code (no Python per step);
  - each rail is updated in a single pass, with no temporary arrays;
  - rails are split into a fixed number of blocks run in parallel, each
    block with its own random stream (xoshiro256**), so a given seed gives
    the same result on any number of cores. The random numbers are not
    the ones np.random.rand would give, so runs agree with the original
    code statistically, not number by number.
"""
import numpy as np
from numba import njit, prange

from apply_voltage_difference import KB_EV, ION_CHARGE
# Only physical constants are imported: Numba caches the compiled kernels and
# would not notice a change in a constant of another file. The geometry
# enters through dimension_x (d_hop / t_device = 1 / dimension_x).

N_ZONES = 10   # zones used for the space charge and the hop probabilities
N_BLOCKS = 64  # blocks of rails; fixed, so results do not depend on the number of threads


@njit(cache=True)
def _splitmix64(x):
    """One splitmix64 step, used only to seed the generators.
    Args: x (uint64) state. Returns: (new state, output) as uint64."""
    x = (x + np.uint64(0x9E3779B97F4A7C15))
    z = x
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x, z ^ (z >> np.uint64(31))


@njit(cache=True)
def _seed_states(seed, n_blocks):
    """Independent xoshiro256** states, one per block of rails.
    Args: seed (int), n_blocks (int). Returns: uint64 array (n_blocks, 4)."""
    s = np.empty((n_blocks, 4), dtype=np.uint64)
    x = np.uint64(seed)
    for b in range(n_blocks):
        for k in range(4):
            x, s[b, k] = _splitmix64(x)
    return s


@njit(cache=True, inline='always')
def _rotl(x, k):
    """Rotate a uint64 left by k bits."""
    return (x << np.uint64(k)) | (x >> np.uint64(64 - k))


@njit(cache=True, inline='always')
def _uniform(s, b):
    """Next uniform number in [0, 1) from the xoshiro256** state s[b].
    Args: s (uint64 array, n_blocks x 4), b (block index). Returns: float64."""
    result = _rotl(s[b, 1] * np.uint64(5), 7) * np.uint64(9)
    t = s[b, 1] << np.uint64(17)
    s[b, 2] ^= s[b, 0]
    s[b, 3] ^= s[b, 1]
    s[b, 1] ^= s[b, 2]
    s[b, 0] ^= s[b, 3]
    s[b, 2] ^= t
    s[b, 3] = _rotl(s[b, 3], 45)
    return (result >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(cache=True)
def _count_zones(X, zone_width):
    """Ions per zone; zone z holds sites z*w+1 .. (z+1)*w, the zones of
    the hop probabilities.
    Args: X (int32 rails x ions), zone_width (sites per zone).
    Returns: int64 array of length 10."""
    counts = np.zeros(N_ZONES, dtype=np.int64)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            counts[(X[i, j] - 1) // zone_width] += 1
    return counts


@njit(cache=True)
def _probabilities(counts, voltage, factor, temperature, p0, n_sites, eff, net, p_right, p_left):
    """Space-charge voltage and hop probabilities per zone, as in
    effective_voltage.py and apply_voltage_difference.py (float32 results).
    Args: counts (ions per zone), voltage (applied, V), factor (V per ion),
    temperature (K), p0 (base hop probability), n_sites (sites per rail,
    so that d_hop / t_device = 1 / n_sites); eff, net, p_right, p_left
    are float32 arrays of length 10 filled in place."""
    n = counts.astype(np.float32)
    for z in range(N_ZONES):
        if z == 0:
            eff[z] = np.float32((n[0] - n[1]) * factor)
        elif z == N_ZONES - 1:
            eff[z] = np.float32((n[8] - n[9]) * factor)
        else:
            eff[z] = np.float32((n[z - 1] - n[z + 1]) * factor)
        net[z] = np.float32(voltage) - eff[z]
        gap = np.float32(ION_CHARGE * net[z] / n_sites)   # q V_net d_hop / t_device
        boltz = np.float32(np.exp(-gap / (KB_EV * temperature)))
        p_left[z] = np.float32(p0 / (1.0 + boltz))
        p_right[z] = np.float32(boltz * p_left[z])


@njit(cache=True, parallel=True)
def run_steps(X, voltages, dimension_x, temperature, p0, factor, seed):
    """
    Run the CupFlow time loop for len(voltages) steps.

    Args:
        X (ndarray int32, rails x ions): sorted ion positions in 1..dimension_x;
            updated in place and returned
        voltages (ndarray float32): applied voltage at each step (V)
        dimension_x (int): sites per rail
        temperature (float): temperature (K)
        p0 (float): base hop probability per step
        factor (float): space-charge voltage per ion difference (V)
        seed (int): seed of the random streams

    Returns:
        X (ndarray): final positions
        counts (int32, steps x 10): ions per zone before each step
        eff, net, p_right, p_left (float32, steps x 10): per-zone effective
            voltage (V), net voltage (V) and hop probabilities at each step
    """
    n_steps = voltages.shape[0]
    n_rails, n_ions = X.shape
    zone_width = dimension_x // N_ZONES
    rng = _seed_states(seed, N_BLOCKS)
    rails_per_block = (n_rails + N_BLOCKS - 1) // N_BLOCKS

    counts_out = np.zeros((n_steps, N_ZONES), dtype=np.int32)
    eff = np.zeros((n_steps, N_ZONES), dtype=np.float32)
    net = np.zeros((n_steps, N_ZONES), dtype=np.float32)
    p_right = np.zeros((n_steps, N_ZONES), dtype=np.float32)
    p_left = np.zeros((n_steps, N_ZONES), dtype=np.float32)
    block_counts = np.zeros((N_BLOCKS, N_ZONES), dtype=np.int64)

    counts = _count_zones(X, zone_width)
    for step in range(n_steps):
        for z in range(N_ZONES):
            counts_out[step, z] = counts[z]
        _probabilities(counts, voltages[step], factor, temperature, p0, dimension_x,
                       eff[step], net[step], p_right[step], p_left[step])
        pr = p_right[step]
        pl = p_left[step]

        for b in prange(N_BLOCKS):
            for z in range(N_ZONES):
                block_counts[b, z] = 0
            u = np.empty(n_ions)
            for i in range(b * rails_per_block, min((b + 1) * rails_per_block, n_rails)):
                # one random number per ion, then the order of the halves
                for j in range(n_ions):
                    u[j] = _uniform(rng, b)
                first = 0 if _uniform(rng, b) < 0.5 else 1
                for half in range(2):
                    parity = first if half == 0 else 1 - first
                    for j in range(parity, n_ions, 2):
                        x = X[i, j]
                        zone = (x - 1) // zone_width
                        if u[j] <= pr[zone]:
                            if j < n_ions - 1:
                                free = X[i, j + 1] - x > 1
                            else:
                                free = x < dimension_x
                            if free:
                                X[i, j] = x + 1
                        elif u[j] <= pr[zone] + pl[zone]:
                            if j > 0:
                                free = x - X[i, j - 1] > 1
                            else:
                                free = x > 1
                            if free:
                                X[i, j] = x - 1
                for j in range(n_ions):
                    block_counts[b, (X[i, j] - 1) // zone_width] += 1

        for z in range(N_ZONES):
            counts[z] = 0
            for b in range(N_BLOCKS):
                counts[z] += block_counts[b, z]

    return X, counts_out, eff, net, p_right, p_left
