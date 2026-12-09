"""
Bulk (mean-field) description of CupFlow, the analogue of DAISY's bulk mode.

Instead of following every ion on every rail, the bulk description keeps
the probability rho[x] that site x of a rail is occupied. All rails are
statistically the same, so one array of dimension_x numbers describes the
whole device, and the cost does not depend on the number of rails.

Each step replaces the random draws of update_state.py by their average.
An ion on site x passes its right test with probability p_right(zone) and
finds the next site free with probability 1 - rho[x+1] (mean-field
assumption: neighbouring sites are uncorrelated). It also tries to hop
left, and if both tests pass it stays, as in the stochastic code. So

    a_R[x] = p_right * (1 - rho[x+1]),   a_L[x] = p_left * (1 - rho[x-1])
    move right: a_R (1 - a_L),           move left: a_L (1 - a_R)

with the same walls as the stochastic code: no ion moves below site 1 or
above site dimension_x - 1. The space charge uses the expected number of
ions per zone, n_rails * sum(rho), so the number of rails still matters
through the space-charge factor, but only as a number, not as a cost.

What is lost: fluctuations (the bulk curve is the infinite-sample mean) and
correlations between neighbouring ions beyond mean field.
"""
import numpy as np
from numba import njit

from kmc_numba import N_ZONES, _probabilities


@njit(cache=True)
def run_steps_bulk(rho, voltages, dimension_x, temperature, p0, factor, n_rails):
    """
    Run the bulk CupFlow time loop for len(voltages) steps.

    Args:
        rho (ndarray float64, length dimension_x + 1): occupation probability
            of sites 0..dimension_x (index = site; site 0 is never occupied);
            updated in place and returned
        voltages (ndarray float32): applied voltage at each step (V)
        dimension_x (int): sites per rail
        temperature (float): temperature (K)
        p0 (float): base hop probability per step
        factor (float): space-charge voltage per ion difference (V)
        n_rails (int): number of rails, to turn rho into numbers of ions

    Returns:
        rho (ndarray): final occupation probabilities
        counts (float64, steps x 10): expected ions per zone before each step
            (same bins as np.histogram in update_state.py)
        eff, net, p_right, p_left (float32, steps x 10): per-zone effective
            voltage (V), net voltage (V) and hop probabilities at each step
    """
    n_steps = voltages.shape[0]
    zone_width = dimension_x // N_ZONES
    counts_out = np.zeros((n_steps, N_ZONES))
    eff = np.zeros((n_steps, N_ZONES), dtype=np.float32)
    net = np.zeros((n_steps, N_ZONES), dtype=np.float32)
    p_right = np.zeros((n_steps, N_ZONES), dtype=np.float32)
    p_left = np.zeros((n_steps, N_ZONES), dtype=np.float32)
    counts = np.zeros(N_ZONES)
    move_r = np.zeros(dimension_x + 2)
    move_l = np.zeros(dimension_x + 2)
    new = np.zeros(dimension_x + 1)

    for step in range(n_steps):
        # expected ions per zone (histogram bins, site dimension_x in zone 9)
        for z in range(N_ZONES):
            counts[z] = 0.0
        for x in range(1, dimension_x + 1):
            z = min(x // zone_width, N_ZONES - 1)
            counts[z] += rho[x] * n_rails
        for z in range(N_ZONES):
            counts_out[step, z] = counts[z]
        _probabilities(counts, voltages[step], factor, temperature, p0,
                       eff[step], net[step], p_right[step], p_left[step])

        # probability that an ion on site x moves right or left this step
        for x in range(1, dimension_x + 1):
            zone = (x - 1) // zone_width  # probability zone, as in the original
            a_r = 0.0
            if x + 1 <= dimension_x - 1:
                a_r = p_right[step, zone] * (1.0 - rho[x + 1])
            a_l = 0.0
            if x - 1 >= 1:
                a_l = p_left[step, zone] * (1.0 - rho[x - 1])
            move_r[x] = a_r * (1.0 - a_l)
            move_l[x] = a_l * (1.0 - a_r)

        # flux balance: what stays, plus what arrives from both neighbours
        for x in range(1, dimension_x + 1):
            value = rho[x] * (1.0 - move_r[x] - move_l[x])
            value += rho[x - 1] * move_r[x - 1]
            if x + 1 <= dimension_x:
                value += rho[x + 1] * move_l[x + 1]
            new[x] = value
        for x in range(1, dimension_x + 1):
            rho[x] = new[x]

    return rho, counts_out, eff, net, p_right, p_left


def uniform_rho(dimension_x, ions_per_row, starting_mode=1.0):
    """Initial occupation of initial_state.py: ions spread at random over
    sites 1..dimension_x * starting_mode, i.e. a uniform probability.
    Returns: float64 array of length dimension_x + 1 (index = site)."""
    rho = np.zeros(dimension_x + 1)
    n_sites = int(dimension_x * starting_mode)
    rho[1:n_sites + 1] = ions_per_row / n_sites
    return rho
