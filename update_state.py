import numpy as np
from effective_voltage import effective_voltage
from apply_voltage_difference import apply_voltage_difference


def update_state(config, voltage_difference, ions_occupancy_matrix):
    """
    One time step of ion motion: reference implementation.

    Kept as the readable reference that update_state_fast.py is checked
    against; the program itself uses update_state_fast.py, which gives
    identical numbers. The step of the paper is that of version 1.0.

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
        ions_occupancy_matrix (ndarray int, rails x ions per rail): sorted ion
            positions along each rail, values in 1..dimension_x

    Returns:
        number_of_ions (ndarray): ions in each of the 10 zones before the move
        effective_voltage_difference (ndarray): space-charge voltage per zone (V)
        net_voltage_difference (ndarray): applied minus effective voltage (V)
        right_probability (ndarray): right-hop probability per zone
        left_probability (ndarray): left-hop probability per zone
        ions_occupancy_matrix (ndarray): ion positions after this step
    """
    # Ions per zone
    number_of_ions, _ = np.histogram(
        ions_occupancy_matrix.flatten(),
        bins=config['vector_fractions_rho']
    )

    # Space charge, net voltage and hop probabilities per zone
    effective_voltage_difference = effective_voltage(
        number_of_ions, config['effective_voltage_difference_factor'])
    net_voltage_difference = voltage_difference - effective_voltage_difference
    right_probability, left_probability = apply_voltage_difference(
        config, net_voltage_difference)

    # Zone of each ion (1..10) and its hop probabilities
    column_zones = np.ceil(
        ions_occupancy_matrix.astype(float) / (config['dimension_x'] / 10)
    ).astype(int)
    right_prob_matrix = right_probability[0, :][column_zones - 1]
    left_prob_matrix = left_probability[0, :][column_zones - 1]

    X = np.asarray(ions_occupancy_matrix, dtype=np.int32)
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
