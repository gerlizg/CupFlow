import numpy as np
from effective_voltage import effective_voltage
from apply_voltage_difference import apply_voltage_difference


def update_state(config, voltage_difference, ions_occupancy_matrix):
    """
    One simulation step of ion motion, faster version of update_state.py.

    Gives exactly the same result as update_state.py for the same random
    stream (same np.random.rand calls in the same order), but avoids the
    work that does not change the physics:
      - np.histogram with array bins sorts all positions every step;
        np.bincount on the integer zone index counts them directly.
      - zones are computed with integer arithmetic instead of float + ceil.
      - the neighbour gaps are compared in place instead of building new
        arrays with np.diff + np.hstack.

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

    # Step 1: ions per zone. np.histogram bins are [0,20), [20,40), ...,
    # [180,200] (last bin closed), so a position at x = Lx goes to zone 9.
    hist_zone = X // zone_width
    np.minimum(hist_zone, 9, out=hist_zone)
    number_of_ions = np.bincount(hist_zone.ravel(), minlength=10)

    # Steps 2-4: space-charge correction and hop probabilities (10 values).
    effective_voltage_difference = effective_voltage(
        number_of_ions, config['effective_voltage_difference_factor'])
    net_voltage_difference = voltage_difference - effective_voltage_difference
    right_probability, left_probability = apply_voltage_difference(
        config, net_voltage_difference)

    # Step 5: random numbers, same calls and order as the original.
    random_n_right = np.random.rand(config['dimension_y'], config['ions_per_row'])
    random_n_left = np.random.rand(config['dimension_y'], config['ions_per_row'])

    # Steps 6-7: zone of each ion for the probabilities, ceil(X/20) - 1.
    # This is (X - 1) // 20 for X >= 1 (not the same binning as step 1,
    # kept as in the original code).
    prob_zone = (X - 1) // zone_width
    right_prob_matrix = right_probability[0, :][prob_zone]
    left_prob_matrix = left_probability[0, :][prob_zone]

    # Steps 8-9: an ion moves if its random number passes and the
    # neighbouring site in that direction is free (gap > 1), using the
    # positions before the step. The last ion stops at Lx - 1 and the
    # first ion at 1, as in the original.
    move_right = random_n_right <= right_prob_matrix
    move_right[:, :-1] &= (X[:, 1:] - X[:, :-1]) > 1
    move_right[:, -1] &= X[:, -1] < Lx - 1

    move_left = random_n_left <= left_prob_matrix
    move_left[:, 1:] &= (X[:, 1:] - X[:, :-1]) > 1
    move_left[:, 0] &= X[:, 0] > 1

    # Step 10: update positions.
    ions_occupancy_matrix = X + move_right.astype(np.int32) - move_left.astype(np.int32)

    return (number_of_ions, effective_voltage_difference, net_voltage_difference,
            right_probability, left_probability, ions_occupancy_matrix)
