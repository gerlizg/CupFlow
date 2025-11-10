import yaml
import numpy as np
import argparse

def processing_data():
    """
    Reads simulation parameters from a YAML file, processes configurations,
    and generates voltage profiles depending on the simulation type.
    Returns:
        config (dict): dictionary containing all simulation configurations
        voltage_difference (numpy.ndarray): voltage profile array
    """

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "config",
        nargs="?",
        default="user_configurations.yaml",
        help="Path to configuration file (default: user_configurations.yaml)"
    )
    args = parser.parse_args()
    config_filename = args.config

    #-------------------------------------
    # Reading experimental conditions from YAML
    #-------------------------------------
    with open(config_filename, 'r') as file:
        config_data = yaml.safe_load(file)

    #-------------------------------------
    # GENERAL CONFIGURATIONS
    #-------------------------------------
    config = {}
    config['ion_fraction'] = config_data['ion_fraction']                      # Ion occupancy factor (%)
    config['Temperature'] = config_data['Temperature']                        # Temperature in Kelvin
    config['save'] = config_data['save']                                      # Save results or not
    config['dimension_y'] = config_data['dimension_y']                        # Number of rows ("rails")
    config['dimension_x'] = config_data['dimension_x']                        # Number of columns ("holes")
    config['starting_mode'] = config_data['starting_mode'] / 100.0            # Initial ion occupancy distribution
    config['relaxation_time'] = config_data['relaxation_time']                # Relaxation time (s)
    config['effective_voltage_difference_factor'] = config_data['effective_voltage_difference_factor']
    config['device'] = config_data.get('device', 'cpu')
    config['seed'] = config_data.get('seed', 0)

    # Define available simulation types
    simulation_type_list = ["Relaxation decay", "Hysteresis", "Learning/forgetting rate"]
    config['simulation_type'] = simulation_type_list[config_data['simulation_type'] - 1]  # MATLAB indexing fix (1-based)

    #-----------------------------------------------------------------
    # Derived parameters
    #-----------------------------------------------------------------
    # Total number of ions in the device
    config['N_ions'] = config['ion_fraction'] * config['dimension_y'] * config['dimension_x'] / 100
    # Ions per rail
    config['ions_per_row'] = round(config['N_ions'] / config['dimension_y'])
    # Density analysis resolution factor
    config['rho_lit_factor'] = 0.1

    #-------------------------------------
    # EXPERIMENTAL PARAMETERS
    #-------------------------------------
    voltage_difference = np.array([])

    if config['simulation_type'] == "Relaxation decay":
        config['constant_voltage'] = config_data['constant_voltage']
#        config['maximum_voltage'] = config_data['maximum_voltage']
#        config['minimum_voltage'] = config_data['minimum_voltage']
        config['polarization_time'] = config_data['polarization_time']
        config['polarization_voltage_applied'] = config_data['polarization_voltage_applied']
        config['total_time'] = config_data['total_time']
        config['total_steps_initial_polarization'] = int(config['polarization_time'] / config['relaxation_time'])

    elif config['simulation_type'] == "Hysteresis":
        config['sweep_rate'] = config_data['sweep_rate']
        config['maximum_voltage'] = config_data['maximum_voltage_H']
        config['minimum_voltage'] = config_data['minimum_voltage_H']
        config['total_time'] = (config['maximum_voltage'] - config['minimum_voltage']) / config['sweep_rate']

    elif config['simulation_type'] == "Learning/forgetting rate":
        config['maximum_voltage'] = config_data['maximum_voltage_STDP']
        config['minimum_voltage'] = config_data['minimum_voltage_STDP']
        config['time_maximum_pulses'] = config_data['time_maximum_pulses']
        config['time_minimum_pulses'] = config_data['time_minimum_pulses']
        config['total_time'] = config['time_maximum_pulses'] + config['time_minimum_pulses']
        config['baseline_pulse'] = config_data['baseline_pulse']

        pulse_shape_list = ["Triangules", "Rectangules"]
        config['pulses_shape'] = pulse_shape_list[config_data['pulses_shape'] - 1]  # MATLAB indexing fix
        config['pulse_frequency'] = config_data['pulse_frequency']

    #-----------------------------------------------------------------
    # Time and probability setup
    #-----------------------------------------------------------------
    config['overall_probability'] = 0.095162582     # From Taylor expansion (as in STOSS)
    time_steps_factor = 10
    config['step_length'] = config['relaxation_time'] / time_steps_factor
    config['total_steps'] = round(config['total_time'] / config['relaxation_time']) * time_steps_factor

    print(f"Total steps for the simulation: {config['total_steps']}")

    config['time_vector'] = np.arange(config['total_steps']) * config['step_length']

    #-----------------------------------------------------------------
    # Hysteresis voltage profile
    #-----------------------------------------------------------------
    if config['simulation_type'] == "Hysteresis":
        if config['minimum_voltage'] != 0:
            config['index_starting_plotting_point'] = round(config['total_steps'] / 4)
            time_step_EF = config['maximum_voltage'] / config['index_starting_plotting_point']

            B_first = np.arange(0, config['maximum_voltage'] + time_step_EF, time_step_EF)
            B_middle = np.arange(config['maximum_voltage'], config['minimum_voltage'] - time_step_EF, -time_step_EF)
            B_final = np.arange(config['minimum_voltage'], 0 + time_step_EF, time_step_EF)
            voltage_difference = np.concatenate([B_first, B_middle[1:], B_final[1:]])

        else:
            config['index_starting_plotting_point'] = round(config['total_steps'] / 2)
            time_step_EF = config['maximum_voltage'] / config['index_starting_plotting_point']

            B_first = np.arange(0, config['maximum_voltage'] + time_step_EF, time_step_EF)
            B_final = np.flip(B_first[1:-1])
            voltage_difference = np.concatenate([B_first, B_final])

        config['total_steps'] = len(voltage_difference)
        config['total_time'] = config['step_length'] * config['total_steps']
        config['index_starting_plotting_point'] = 1

    #-----------------------------------------------------------------
    # Learning/forgetting rate voltage profile
    #-----------------------------------------------------------------
    if config['simulation_type'] == "Learning/forgetting rate":
        pulse_period = 1 / config['pulse_frequency']
        half_period = pulse_period / 2

        t_mod = np.mod(config['time_vector'], pulse_period)
        voltage_difference = np.zeros_like(config['time_vector'])

        # Rising part of triangle
        rising = t_mod < half_period
        voltage_difference[rising] = t_mod[rising] / half_period
        # Falling part
        voltage_difference[~rising] = (pulse_period - t_mod[~rising]) / half_period

        # Apply scaling according to phase
        voltage_scaled = np.zeros_like(config['time_vector'])
        first_s = config['time_vector'] < config['time_maximum_pulses']
        last_s = config['time_vector'] >= config['time_minimum_pulses']

        voltage_scaled[first_s] = voltage_difference[first_s] * config['maximum_voltage']
        voltage_scaled[last_s] = voltage_difference[last_s] * config['minimum_voltage']
        voltage_difference = voltage_scaled

    #-----------------------------------------------------------------
    # For density calculation
    #-----------------------------------------------------------------
    config['number_rows_matrix_density'] = np.arange(0, config['total_steps'] + config['total_steps'] / 10, config['total_steps'] / 10)
    config['number_rows_matrix_density'][0] = 0
    config['number_rows_matrix_density'][10] = config['number_rows_matrix_density'][10] - 1
    config['number_percents_for_density_analysis'] = 1 / config['rho_lit_factor']
    config['vector_fractions_rho'] = np.arange(0, config['dimension_x'] + 1, config['rho_lit_factor'] * config['dimension_x']).astype(int)
    config['percents_names_for_results_summary'] = np.arange(config['rho_lit_factor'] * 100, 101, config['rho_lit_factor'] * 100).astype(int)

    return config, voltage_difference
