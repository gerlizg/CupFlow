import numpy as np
from simulate_ions_occupancy import simulate_ions_occupancy


def initial_state(config):
    """
    Random initial positions of the ions and, for a relaxation experiment,
    the polarisation that precedes the measurement.

    Each rail receives `ions_per_row` ions on distinct sites chosen at random
    among the first dimension_x * starting_mode sites, sorted along the rail.
    For "Relaxation decay" the device is then polarised at
    `polarization_voltage_applied` during the polarisation steps, and the
    relaxation starts from the resulting distribution.

    Args:
        config (dict): configuration dictionary from processing_data()

    Returns:
        ions_occupancy_matrix (ndarray int32, rails x ions per rail): ion positions
        ions_density_per_step (ndarray or None): ions per zone during the
            polarisation (None if there is no polarisation)
        right_probability, left_probability (ndarray or None): hop
            probabilities per zone during the polarisation
        effective_voltage_difference, net_voltage_difference (ndarray or None):
            space-charge and net voltage per zone during the polarisation (V)
    """
    ions_density_per_step = None
    right_probability = None
    left_probability = None
    effective_voltage_difference = None
    net_voltage_difference = None

    ions_occupancy_matrix = np.zeros((config['dimension_y'], config['ions_per_row']), dtype=np.int32)
    total_values = int(config['dimension_x'] * config['starting_mode'])
    for i in range(config['dimension_y']):
        choices = np.random.choice(np.arange(1, total_values + 1),
                                   size=config['ions_per_row'], replace=False)
        ions_occupancy_matrix[i, :] = np.sort(choices)

    if config['simulation_type'] == "Relaxation decay":
        (
            ions_occupancy_matrix,
            ions_density_per_step,
            right_probability,
            left_probability,
            effective_voltage_difference,
            net_voltage_difference
        ) = simulate_ions_occupancy(config, ions_occupancy_matrix, "yes", voltage_difference=None)

    return (
        ions_occupancy_matrix,
        ions_density_per_step,
        right_probability,
        left_probability,
        effective_voltage_difference,
        net_voltage_difference
    )
