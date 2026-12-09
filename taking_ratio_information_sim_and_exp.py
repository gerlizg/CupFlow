import os
import numpy as np
import pandas as pd

EXPERIMENTAL_FILE = 'delaytime_curves_data.csv'


def _experimental_file():
    """Path of the measured relaxation data: the working folder first, then
    the folder of this program. Returns: path (str)."""
    if os.path.exists(EXPERIMENTAL_FILE):
        return EXPERIMENTAL_FILE
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), EXPERIMENTAL_FILE)


def taking_ratio_information_sim_and_exp(config, ions_density_per_step, voltage_difference):
    """
    Turn the ions per zone into the quantity measured in each experiment.

    The readout is the fraction of ions in the zone next to the left
    electrode (the first decile of the rail):
      - "Relaxation decay": that fraction against time, also rescaled onto
        the range of the measured current ratios in delaytime_curves_data.csv
        (columns 'delay time (s)' and 'ratio') for comparison;
      - "Hysteresis": current I = V * fraction, using the first decile for
        V >= 0 and the last one for V < 0, against the voltage;
      - "Learning/forgetting rate": the fraction against time, as a
        conductance in arbitrary units, with the applied voltage.

    Args:
        config (dict): simulation configuration from processing_data()
        ions_density_per_step (ndarray, steps x 10): ions per zone at each step
        voltage_difference (ndarray): applied voltage at each step (V)

    Returns:
        experimental_data (ndarray): measured (delay time, ratio) pairs, or empty
        simulated_data (ndarray): (V, I) for hysteresis or (t, G, V) for
            learning/forgetting, empty for relaxation
        simulated_data_normalized (ndarray): (t, rescaled fraction) for
            relaxation, empty otherwise
    """
    experimental_data = np.array([])
    simulated_data = np.array([])
    simulated_data_normalized = np.array([])

    if config['simulation_type'] == "Hysteresis":
        start = config['index_starting_plotting_point']
        voltage = voltage_difference[start:]
        density = ions_density_per_step[start:, :]

        fraction = np.where(voltage < 0, density[:, 9], density[:, 0]) / config['N_ions']
        current = voltage * fraction
        simulated_data = np.column_stack([voltage, current])

    elif config['simulation_type'] == "Relaxation decay":
        time_vector = config['time_vector']
        fraction = ions_density_per_step[:, 0] / config['N_ions']

        measured = pd.read_csv(_experimental_file())
        experimental_data = measured[['delay time (s)', 'ratio']].to_numpy()

        # Rescale the simulated fraction onto the measured range
        min_value, max_value = np.min(fraction), np.max(fraction)
        min_target = np.min(experimental_data[:, 1])
        max_target = np.max(experimental_data[:, 1])
        print(f"min_value (simulated data) = {min_value:.4f}")
        print(f"max_value (simulated data) = {max_value:.4f}")
        print(f"min_value_target (experimental data) = {min_target:.4f}")
        print(f"max_value_target (experimental data) = {max_target:.4f}")

        normalized = (fraction - min_value) / (max_value - min_value) * (max_target - min_target) + min_target
        simulated_data_normalized = np.column_stack([time_vector, normalized])

    else:
        fraction = ions_density_per_step[:, 0] / config['N_ions']
        simulated_data = np.column_stack([config['time_vector'], fraction, voltage_difference])

    return experimental_data, simulated_data, simulated_data_normalized
