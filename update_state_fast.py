import numpy as np
from effective_voltage import effective_voltage
from apply_voltage_difference import apply_voltage_difference


def update_state(config, voltage_difference, ions_occupancy_matrix):
    """
    One simulation step of ion motion, faster version of update_state.py.

    Gives exactly the same result as update_state.py for the same random
    stream (same np.random.rand calls in the same order), but counts the
    ions per zone with np.bincount on the integer zone index instead of
    np.histogram, which sorts all positions every step.

    Each ion draws one random number r per step: it tries to hop right if
    r <= p_right, left if p_right < r <= p_right + p_left, and otherwise
    stays. A hop succeeds only if the target site is free. The ions of a
    rail are updated in two half-steps, those with even index and those
    with odd index, in an order drawn at random each step; neighbours never
    move in the same half-step, so two ions can never land on the same
    site. (Up to version 2.0.3 each ion made two independent tries, one in
    each direction, from the positions at the start of the step.)

    Args:
        config (dict): simulation configuration from `processing_data`
        voltage_difference (float): applied voltage at this time step (V)
        ions_occupancy_matrix (ndarray, int): ion positions, one row per rail,
            sorted along the row, values in 1..dimension_x

    Returns:
        number_of_ions (ndarray): ions per zone before the move (10 zones)
        effective_voltage_difference (ndarray): space-charge voltage per zone (V)
        net_voltage_difference (ndarray): applied minus effective voltage (V)
        right_probability (ndarray): right-hop probability per zone
        left_probability (ndarray): left-hop probability per zone
        ions_occupancy_matrix (ndarray): ion positions after this step
    """
    X = ions_occupancy_matrix
    Lx = config['dimension_x']
    zone_width = Lx // 10

    # Step 1: ions per zone; zone j holds sites j*w+1 .. (j+1)*w, the
    # same zones as the hop probabilities of steps 6-7.
    hist_zone = (X - 1) // zone_width
    number_of_ions = np.bincount(hist_zone.ravel(), minlength=10)

    # Steps 2-4: space-charge correction and hop probabilities (10 values).
    effective_voltage_difference = effective_voltage(
        number_of_ions, config['effective_voltage_difference_factor'])
    net_voltage_difference = voltage_difference - effective_voltage_difference
    right_probability, left_probability = apply_voltage_difference(
        config, net_voltage_difference)

    # Steps 6-7: zone of each ion for the probabilities, ceil(X/20) - 1.
    # This is (X - 1) // 20 for X >= 1, the zones of step 1.
    prob_zone = (X - 1) // zone_width
    right_prob_matrix = right_probability[0, :][prob_zone]
    left_prob_matrix = left_probability[0, :][prob_zone]

    # One random number per ion: right if r <= p_right, left if
    # p_right < r <= p_right + p_left, otherwise stay. Then a random order
    # for the two half-steps (even-index ions first or odd-index first).
    r = np.random.rand(config['dimension_y'], config['ions_per_row'])
    first = 0 if np.random.rand() < 0.5 else 1
    go_right = r <= right_prob_matrix
    go_left = ~go_right & (r <= right_prob_matrix + left_prob_matrix)

    # Two half-steps; in each, only ions of one parity move, and the free
    # sites are checked on the current positions. The last ion stops at
    # dimension_x and the first one at site 1.
    columns = np.arange(config['ions_per_row'])
    for parity in (first, 1 - first):
        moving = (columns % 2) == parity
        right_free = np.empty(X.shape, dtype=bool)
        right_free[:, :-1] = (X[:, 1:] - X[:, :-1]) > 1
        right_free[:, -1] = X[:, -1] < config['dimension_x']
        left_free = np.empty(X.shape, dtype=bool)
        left_free[:, 1:] = (X[:, 1:] - X[:, :-1]) > 1
        left_free[:, 0] = X[:, 0] > 1
        X = (X + (go_right & right_free & moving).astype(np.int32)
             - (go_left & left_free & moving).astype(np.int32))
    ions_occupancy_matrix = X

    return (number_of_ions, effective_voltage_difference, net_voltage_difference,
            right_probability, left_probability, ions_occupancy_matrix)
