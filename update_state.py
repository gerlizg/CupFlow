import numpy as np
from effective_voltage import effective_voltage
from apply_voltage_difference import apply_voltage_difference


def update_state(config, voltage_difference, ions_occupancy_matrix):
    """
    One time step of ion motion: reference implementation (version 1.0).

    This is the step used for the results of the paper. It is kept as the
    reference that update_state_fast.py is checked against; the program
    itself now uses update_state_fast.py, which gives identical numbers.

    Every ion tries one hop to the right and one to the left, each with the
    probability of its zone, and moves only if the neighbouring site in
    that direction was free at the start of the step. If both tries pass
    the ion stays where it is.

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

    # One random number per ion and direction
    random_n_right = np.random.rand(config['dimension_y'], config['ions_per_row'])
    random_n_left = np.random.rand(config['dimension_y'], config['ions_per_row'])

    # Zone of each ion (1..10) and its hop probabilities
    column_zones = np.ceil(
        ions_occupancy_matrix.astype(float) / (config['dimension_x'] / 10)
    ).astype(int)
    right_prob_matrix = right_probability[0, :][column_zones - 1]
    left_prob_matrix = left_probability[0, :][column_zones - 1]

    # Distance to the next ion on each side
    right_diff = np.diff(ions_occupancy_matrix, axis=1)
    right_diff = np.hstack([
        right_diff,
        (config['dimension_x'] + 1 - ions_occupancy_matrix[:, -1][:, np.newaxis])
    ])
    left_diff = np.diff(ions_occupancy_matrix, axis=1)
    left_diff = np.hstack([ions_occupancy_matrix[:, [0]], left_diff])

    # A hop needs a passing random number and a free site. The last ion
    # stops at dimension_x - 1 and the first one at site 1.
    move_right_conditions = (random_n_right <= right_prob_matrix) & (right_diff > 1)
    move_right_conditions[:, -1] = (
        (random_n_right[:, -1] <= right_prob_matrix[:, -1]) &
        (ions_occupancy_matrix[:, -1] < config['dimension_x'] - 1)
    )
    move_left_conditions = (random_n_left <= left_prob_matrix) & (left_diff > 1)
    move_left_conditions[:, 0] = (
        (random_n_left[:, 0] <= left_prob_matrix[:, 0]) &
        (ions_occupancy_matrix[:, 0] > 1)
    )

    ions_occupancy_matrix = ions_occupancy_matrix + move_right_conditions.astype(np.int32)
    ions_occupancy_matrix = ions_occupancy_matrix - move_left_conditions.astype(np.int32)

    return (number_of_ions, effective_voltage_difference, net_voltage_difference,
            right_probability, left_probability, ions_occupancy_matrix)
