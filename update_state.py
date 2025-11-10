import numpy as np
from effective_voltage import effective_voltage
from apply_voltage_difference import apply_voltage_difference

def update_state(config, voltage_difference, ions_occupancy_matrix):
    """
    Performs one simulation step of ion motion, updating occupancy matrix
    based on voltage difference and stochastic right/left movement probabilities.

    Args:
        config (dict): simulation configuration
        voltage_difference (float): applied voltage at this time step
        ions_occupancy_matrix (ndarray): current ion positions [dimension_y x ions_per_row]

    Returns:
        number_of_ions (ndarray): ion count histogram over x-axis zones
        effective_voltage_difference (ndarray): effective potential per zone
        net_voltage_difference (ndarray): applied minus effective field
        right_probability (ndarray): spatial right-move probabilities per zone
        left_probability (ndarray): spatial left-move probabilities per zone
        ions_occupancy_matrix (ndarray): updated ion positions after this step
    """

    #----------------------------------------------------------------------
    # Step 1: Compute number of ions in each zone using histogram bins
    #----------------------------------------------------------------------
    number_of_ions, _ = np.histogram(
        ions_occupancy_matrix.flatten(),
        bins=config['vector_fractions_rho']
    )

    #----------------------------------------------------------------------
    # Step 2: Compute effective voltage from ion distribution
    #----------------------------------------------------------------------
    effective_voltage_difference = effective_voltage(
        number_of_ions,
        config['effective_voltage_difference_factor']
    )

    #----------------------------------------------------------------------
    # Step 3: Compute net voltage difference
    #----------------------------------------------------------------------
    net_voltage_difference = voltage_difference - effective_voltage_difference

    #----------------------------------------------------------------------
    # Step 4: Compute probabilities from voltage profile
    #----------------------------------------------------------------------
    right_probability, left_probability = apply_voltage_difference(
        config, net_voltage_difference
    )

    #----------------------------------------------------------------------
    # Step 5: Generate random numbers for stochastic motion
    #----------------------------------------------------------------------
    random_n_right = np.random.rand(config['dimension_y'], config['ions_per_row'])
    random_n_left = np.random.rand(config['dimension_y'], config['ions_per_row'])

    #----------------------------------------------------------------------
    # Step 6: Determine spatial zone of each ion (1–10 for 10 zones)
    #----------------------------------------------------------------------
    column_zones = np.ceil(
        ions_occupancy_matrix.astype(float) / (config['dimension_x'] / 10)
    ).astype(int)  # same shape as occupancy

    #----------------------------------------------------------------------
    # Step 7: Get the spatially dependent probabilities for this time step
    #----------------------------------------------------------------------
    right_probability_step = right_probability[0, :]
    left_probability_step = left_probability[0, :]

    # Lookup probability for each ion's zone
    right_prob_matrix = right_probability_step[column_zones - 1]
    left_prob_matrix = left_probability_step[column_zones - 1]

    #----------------------------------------------------------------------
    # Step 8: Compute differences between adjacent ions (gaps)
    #----------------------------------------------------------------------
    right_diff = np.diff(ions_occupancy_matrix, axis=1)
    right_diff = np.hstack([
        right_diff,
        (config['dimension_x'] + 1 - ions_occupancy_matrix[:, -1][:, np.newaxis])
    ])

    left_diff = np.diff(ions_occupancy_matrix, axis=1)
    left_diff = np.hstack([
        ions_occupancy_matrix[:, [0]],
        left_diff
    ])

    #----------------------------------------------------------------------
    # Step 9: Apply stochastic movement conditions
    #----------------------------------------------------------------------
    # Movement to the right
    move_right_conditions = (random_n_right <= right_prob_matrix) & (right_diff > 1)
    move_right_conditions[:, -1] = (
        (random_n_right[:, -1] <= right_prob_matrix[:, -1]) &
        (ions_occupancy_matrix[:, -1] < config['dimension_x'] - 1)
    )

    # Movement to the left
    move_left_conditions = (random_n_left <= left_prob_matrix) & (left_diff > 1)
    move_left_conditions[:, 0] = (
        (random_n_left[:, 0] <= left_prob_matrix[:, 0]) &
        (ions_occupancy_matrix[:, 0] > 1)
    )

    #----------------------------------------------------------------------
    # Step 10: Update ion positions
    #----------------------------------------------------------------------
    ions_occupancy_matrix = ions_occupancy_matrix + move_right_conditions.astype(np.int32)
    ions_occupancy_matrix = ions_occupancy_matrix - move_left_conditions.astype(np.int32)

    #----------------------------------------------------------------------
    # Return results
    #----------------------------------------------------------------------
    return (
        number_of_ions,
        effective_voltage_difference,
        net_voltage_difference,
        right_probability,
        left_probability,
        ions_occupancy_matrix
    )
