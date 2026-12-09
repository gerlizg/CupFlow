import numpy as np
from tqdm import tqdm
from colorama import Fore

DEVICES = ('cpu', 'numba', 'bulk', 'gpu')


def simulate_ions_occupancy(config, ions_occupancy_matrix, initial_state, voltage_difference):
    """
    Time evolution of the ions under a voltage protocol.

    The protocol depends on the experiment and on the phase:
      - "Relaxation decay", polarisation (initial_state == "yes"): constant
        `polarization_voltage_applied` during the polarisation steps;
      - "Relaxation decay", measurement (initial_state == "no"): constant
        `constant_voltage` during `total_steps`;
      - "Hysteresis" and "Learning/forgetting rate": the voltage profile
        built by processing_data().

    The engine is chosen with config['device']:
      'cpu'   NumPy, update_state_fast.py (same numbers as update_state.py);
      'numba' compiled loop on all CPU cores, kmc_numba.py (same statistics,
              different random numbers);
      'bulk'  occupation probabilities instead of ions, kmc_bulk.py
              (noise-free mean of the stochastic runs);
      'gpu'   JAX, update_state_jax.py.

    Args:
        config (dict): simulation configuration from `processing_data`
        ions_occupancy_matrix (ndarray int, rails x ions per rail): ion positions
        initial_state (str): "yes" for the polarisation before a relaxation
            experiment, "no" otherwise
        voltage_difference (ndarray or None): applied voltage at each step (V),
            for hysteresis and learning/forgetting

    Returns:
        ions_occupancy_matrix (ndarray): final ion positions (unchanged for 'bulk')
        ions_density_per_step (ndarray, steps x 10): ions per zone at each step
        right_probability, left_probability (ndarray, steps x 10): hop
            probabilities per zone at each step
        effective_voltage_difference (ndarray, steps x 10): space-charge
            voltage per zone (V)
        net_voltage_difference (ndarray, steps x 10): applied minus
            space-charge voltage per zone (V)
    """
    device = config['device']
    if device not in DEVICES:
        print(f"'device' must be one of {DEVICES}")
        exit()

    # Voltage at each step
    if config['simulation_type'] == "Relaxation decay" and initial_state == "yes":
        steps = config['total_steps_initial_polarization']
        voltage_difference = np.full(steps, config['polarization_voltage_applied'], dtype=np.float32)
    elif config['simulation_type'] == "Relaxation decay":
        steps = config['total_steps']
        voltage_difference = np.full(steps, config['constant_voltage'], dtype=np.float32)
    else:
        steps = config['total_steps']
        voltage_difference = np.array(voltage_difference, dtype=np.float32)

    physics = (config['dimension_x'], float(config['Temperature']),
               float(config['overall_probability']),
               float(config['effective_voltage_difference_factor']))

    if device == 'bulk':
        # The first call starts from the random initial positions; later
        # calls continue from the probabilities kept in config['bulk_rho'].
        from kmc_bulk import run_steps_bulk
        if initial_state == 'yes' or 'bulk_rho' not in config:
            rho = np.bincount(np.asarray(ions_occupancy_matrix).ravel(),
                              minlength=config['dimension_x'] + 1).astype(float)
            rho /= config['dimension_y']
        else:
            rho = config['bulk_rho']
        (rho, ions_density_per_step, effective_voltage_difference,
         net_voltage_difference, right_probability, left_probability) = run_steps_bulk(
            rho, np.ascontiguousarray(voltage_difference), *physics, config['dimension_y'])
        config['bulk_rho'] = rho

    elif device == 'numba':
        from kmc_numba import run_steps
        # Different random streams for the polarisation and the measurement
        seed = config.get('seed', 0) * 2 + (0 if initial_state == 'yes' else 1)
        (ions_occupancy_matrix, ions_density_per_step, effective_voltage_difference,
         net_voltage_difference, right_probability, left_probability) = run_steps(
            np.ascontiguousarray(ions_occupancy_matrix, dtype=np.int32),
            np.ascontiguousarray(voltage_difference), *physics, seed)

    else:
        if device == 'cpu':
            from update_state_fast import update_state
        else:
            from update_state_jax import update_state

        right_probability = np.zeros((steps, 10), dtype=np.float32)
        left_probability = np.zeros((steps, 10), dtype=np.float32)
        net_voltage_difference = np.zeros((steps, 10), dtype=np.float32)
        effective_voltage_difference = np.zeros((steps, 10), dtype=np.float32)
        ions_density_per_step = np.zeros((steps, len(config['vector_fractions_rho']) - 1), dtype=np.int32)

        loop = range(steps) if initial_state == 'yes' else tqdm(
            range(steps), desc=Fore.LIGHTCYAN_EX + "Running")
        for i in loop:
            (
                ions_density_per_step[i, :],
                effective_voltage_difference[i, :],
                net_voltage_difference[i, :],
                right_probability[i, :],
                left_probability[i, :],
                ions_occupancy_matrix
            ) = update_state(config, voltage_difference[i], ions_occupancy_matrix)

    return (
        ions_occupancy_matrix,
        ions_density_per_step,
        right_probability,
        left_probability,
        effective_voltage_difference,
        net_voltage_difference
    )
