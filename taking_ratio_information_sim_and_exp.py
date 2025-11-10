import numpy as np
import pandas as pd

def taking_ratio_information_sim_and_exp(config, ions_density_per_step, voltage_difference):
    """
    Processes ion densities to produce simulated and experimental ratios.
    """

    experimental_ratio_ions_decile_data = None
    simulated_ratio_ions_decile_data_original = None
    simulated_ratio_ions_decile_data_normalized = None

    # ----------------------------
    # Hysteresis simulation type
    # ----------------------------
    if config['simulation_type'] == "Hysteresis":
        time_vector = voltage_difference[config['index_starting_plotting_point']:]
        ions_density_per_step = ions_density_per_step[config['index_starting_plotting_point']:, :]
        voltage_difference_hyst = voltage_difference[config['index_starting_plotting_point']:]

        neg_mask = voltage_difference_hyst < 0

        ions_density_per_step_decile = np.zeros(len(time_vector), dtype=np.float64)

        # Logical indexing
        ions_density_per_step_decile[neg_mask] = ions_density_per_step[neg_mask, 9]  # MATLAB 10th column → Python index 9
        ions_density_per_step_decile[~neg_mask] = ions_density_per_step[~neg_mask, 0] # MATLAB 1st column → Python index 0

        ions_density_per_step_decile /= config['N_ions']

        experimental_ratio_ions_decile_data = np.array([])  # No experimental data in hysteresis
        simulated_ratio_ions_decile_data_normalized = np.array([])

        ions_density_per_step_decile = time_vector * ions_density_per_step_decile

        simulated_ratio_ions_decile_data_original = np.column_stack([time_vector, ions_density_per_step_decile])

    # ----------------------------
    # Relaxation decay simulation type
    # ----------------------------
    elif config['simulation_type'] == "Relaxation decay":
        ions_density_per_step_decile = ions_density_per_step[:, 0]  # MATLAB 1st column → Python index 0
        time_vector = config['time_vector']

        ions_density_per_step_decile = ions_density_per_step_decile / config['N_ions']

        # Load experimental data from CSV
        experimental_data = pd.read_csv('delaytime_curves_data.csv')
        experimental_ratio_ions_decile_data = experimental_data[['delay time (s)', 'ratio']].to_numpy()

        # Normalize simulated data to match experimental range
        min_value = np.min(ions_density_per_step_decile)
        max_value = np.max(ions_density_per_step_decile)
        min_value_target = np.min(experimental_ratio_ions_decile_data[:, 1])
        max_value_target = np.max(experimental_ratio_ions_decile_data[:, 1])

        print(f"min_value (simulated data) = {min_value:.4f}")
        print(f"max_value (simulated data) = {max_value:.4f}")
        print(f"min_value_target (experimental data) = {min_value_target:.4f}")
        print(f"max_value_target (experimental data) = {max_value_target:.4f}")

        ions_density_per_step_decile_normalized = (
            ((ions_density_per_step_decile - min_value) / (max_value - min_value)) *
            (max_value_target - min_value_target) + min_value_target
        )

        simulated_ratio_ions_decile_data_normalized = np.column_stack([time_vector, ions_density_per_step_decile_normalized])
        simulated_ratio_ions_decile_data_original = np.array([])

    # ----------------------------
    # Other simulation types (e.g., Learning/Forgetting)
    # ----------------------------
    else:
        time_vector = config['time_vector']

        ions_density_per_step_decile = ions_density_per_step[:, 0] / config['N_ions']

        experimental_ratio_ions_decile_data = np.array([])
        simulated_ratio_ions_decile_data_normalized = np.array([])

        simulated_ratio_ions_decile_data_original = np.column_stack([
            time_vector,
            ions_density_per_step_decile,
            voltage_difference
        ])

    return (experimental_ratio_ions_decile_data,
            simulated_ratio_ions_decile_data_original,
            simulated_ratio_ions_decile_data_normalized)
