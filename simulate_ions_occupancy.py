import numpy as np
from tqdm import tqdm
from colorama import Fore


def simulate_ions_occupancy(config, ions_occupancy_matrix, initial_state, voltage_difference):
    """
    Simulates the temporal evolution of ion occupancy in a device under
    given experimental conditions, computing effective voltages and 
    transition probabilities over multiple steps.

    Args:
        config (dict): simulation configuration from `processing_data`
        ions_occupancy_matrix (ndarray): initial ion positions
        initial_state (str): "yes" or "no" indicating first or later relaxation phase
        voltage_difference (ndarray or None): externally applied voltage array (if any)

    Returns:
        ions_occupancy_matrix (ndarray): final ion positions
        ions_density_per_step (ndarray): ion density at each time step
        right_probability (ndarray): probability of rightward motion
        left_probability (ndarray): probability of leftward motion
        effective_voltage_difference (ndarray): effective voltage across device
        net_voltage_difference (ndarray): total applied voltage difference
    """

    if config['device'] == 'cpu':
        from update_state import update_state
    elif config['device'] == 'gpu':
        from update_state_jax import update_state
    else:
        print("'device' must be either 'cpu' or 'gpu'")
        exit()

    #--------------------------------------------------------------------
    # Determine number of steps and assign voltage profile
    #--------------------------------------------------------------------
    if config['simulation_type'] == "Relaxation decay" and initial_state == "yes":
        steps = config['total_steps_initial_polarization']
        # Repeat polarization voltage across all steps
        voltage_difference = np.full(steps, config['polarization_voltage_applied'], dtype=np.float32)

    elif config['simulation_type'] == "Relaxation decay" and initial_state == "no":
        steps = config['total_steps']
        # Constant voltage across all steps
        voltage_difference = np.full(steps, config['constant_voltage'], dtype=np.float32)

    else:
        # For hysteresis or learning/forgetting
        steps = config['total_steps']
        # Ensure voltage_difference is in float32
        voltage_difference = np.array(voltage_difference, dtype=np.float32)

    #--------------------------------------------------------------------
    # Preallocate arrays
    #--------------------------------------------------------------------
    right_probability = np.zeros((steps, 10), dtype=np.float32)
    left_probability = np.zeros((steps, 10), dtype=np.float32)
    net_voltage_difference = np.zeros((steps, 10), dtype=np.float32)
    effective_voltage_difference = np.zeros((steps, 10), dtype=np.float32)
    ions_density_per_step = np.zeros((steps, len(config['vector_fractions_rho']) - 1), dtype=np.int32)
    


    #--------------------------------------------------------------------
    # Simulation loop
    #--------------------------------------------------------------------
    if initial_state == 'yes':
        loop = range(steps)
    else:
        loop = tqdm(range(steps), desc=Fore.LIGHTCYAN_EX + "Running")

    for i in loop:
        (
            ions_density_per_step[i, :],
            effective_voltage_difference[i, :],
            net_voltage_difference[i, :],
            right_probability[i, :],
            left_probability[i, :],
            ions_occupancy_matrix
        ) = update_state(config, voltage_difference[i], ions_occupancy_matrix)

    
    #--------------------------------------------------------------------
    # Return results
    #--------------------------------------------------------------------
    return (
        ions_occupancy_matrix,
        ions_density_per_step,
        right_probability,
        left_probability,
        effective_voltage_difference,
        net_voltage_difference
    )
