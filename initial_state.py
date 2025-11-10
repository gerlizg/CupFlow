import numpy as np
from simulate_ions_occupancy import simulate_ions_occupancy


def initial_state(config):
    """
    Initializes the ion occupancy matrix and (optionally) calls the
    ion dynamics simulation for the "Relaxation decay" case.
    
    Args:
        config (dict): configuration dictionary from processing_data()

    Returns:
        ions_occupancy_matrix (ndarray): integer array tracking ions per row
        ions_density_per_step (ndarray): ion density evolution over time (if applicable)
        right_probability (ndarray): transition probabilities to the right (if applicable)
        left_probability (ndarray): transition probabilities to the left (if applicable)
        effective_voltage_difference (ndarray): effective field or potential difference
        net_voltage_difference (ndarray): total applied minus internal field
    """

    #-----------------------------------------------------------
    # Default outputs
    #-----------------------------------------------------------
    ions_density_per_step = None
    right_probability = None
    left_probability = None
    effective_voltage_difference = None
    net_voltage_difference = None

    #-----------------------------------------------------------
    # Create container for each ion during the simulation
    # Dimensions: [rows, ions per row]
    #-----------------------------------------------------------
    ions_occupancy_matrix = np.zeros((config['dimension_y'], config['ions_per_row']), dtype=np.int32)

    #-----------------------------------------------------------
    # Apply random distribution of ions
    #-----------------------------------------------------------
    # total_values = config.dimension_x * config.starting_mode
    total_values = int(config['dimension_x'] * config['starting_mode'])

    # Fill each row with randomly chosen, sorted occupancy positions
    for i in range(config['dimension_y']):
        # Equivalent of MATLAB: sort(randperm(total_values, ions_per_row))
        choices = np.random.choice(np.arange(1, total_values + 1), size=config['ions_per_row'], replace=False)
        ions_occupancy_matrix[i, :] = np.sort(choices)

    
    
    #-----------------------------------------------------------
    # If simulation type is "Relaxation decay", call the simulation routine
    #-----------------------------------------------------------
    if config['simulation_type'] == "Relaxation decay":
        # Here we call a placeholder function to represent the MATLAB call:
        # simulate_ions_occupancy(config, ions_occupancy_matrix, "yes", [])
        (
            ions_occupancy_matrix,
            ions_density_per_step,
            right_probability,
            left_probability,
            effective_voltage_difference,
            net_voltage_difference
        ) = simulate_ions_occupancy(config, ions_occupancy_matrix, "yes", voltage_difference=None)

    
    # Return all results
    return (
        ions_occupancy_matrix,
        ions_density_per_step,
        right_probability,
        left_probability,
        effective_voltage_difference,
        net_voltage_difference
    )
