import yaml
import numpy as np
import argparse

SIMULATION_TYPES = ["Relaxation decay", "Hysteresis", "Learning/forgetting rate"]
PULSE_SHAPES = ["Triangules", "Rectangules"]

# Base hop probability per time step, P0 = 1 - exp(-dt/tau) with dt = tau/10,
# as in STOSS. The time step is a tenth of the relaxation time.
OVERALL_PROBABILITY = 0.095162582
TIME_STEPS_FACTOR = 10


def processing_data():
    """
    Read the YAML configuration and build the simulation set-up.

    The configuration file is the first command-line argument (default
    user_configurations.yaml). Besides copying the parameters, this function
    derives the number of ions per rail, the time step and the number of
    steps, and builds the voltage profile of the hysteresis and
    learning/forgetting experiments.

    Returns:
        config (dict): all simulation parameters, read and derived
        voltage_difference (ndarray): applied voltage at each step (V);
            empty for "Relaxation decay", whose constant voltages are set in
            simulate_ions_occupancy()
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "config",
        nargs="?",
        default="user_configurations.yaml",
        help="Path to configuration file (default: user_configurations.yaml)"
    )
    args = parser.parse_args()

    with open(args.config, 'r') as file:
        config_data = yaml.safe_load(file)

    # ------------------------------------------------------------------
    # General parameters
    # ------------------------------------------------------------------
    config = {}
    config['ion_fraction'] = config_data['ion_fraction']              # occupied sites (%)
    config['Temperature'] = config_data['Temperature']                # K
    config['save'] = config_data['save']                              # 1: save results and plots
    config['dimension_y'] = config_data['dimension_y']                # number of rails
    config['dimension_x'] = config_data['dimension_x']                # sites per rail
    config['starting_mode'] = config_data['starting_mode'] / 100.0    # fraction of the rail filled at start
    config['relaxation_time'] = config_data['relaxation_time']        # s
    config['effective_voltage_difference_factor'] = config_data['effective_voltage_difference_factor']  # V per ion
    config['device'] = config_data.get('device', 'cpu')
    config['seed'] = config_data.get('seed', 0)
    config['simulation_type'] = SIMULATION_TYPES[config_data['simulation_type'] - 1]

    config['N_ions'] = config['ion_fraction'] * config['dimension_y'] * config['dimension_x'] / 100
    config['ions_per_row'] = round(config['N_ions'] / config['dimension_y'])
    config['rho_lit_factor'] = 0.1   # zones are tenths of the rail

    # ------------------------------------------------------------------
    # Parameters of each experiment
    # ------------------------------------------------------------------
    voltage_difference = np.array([])

    if config['simulation_type'] == "Relaxation decay":
        config['constant_voltage'] = config_data['constant_voltage']
        config['polarization_time'] = config_data['polarization_time']
        config['polarization_voltage_applied'] = config_data['polarization_voltage_applied']
        config['total_time'] = config_data['total_time']
        # Number of polarisation steps: steps of relaxation_time / 10, as in
        # the rest of the run, so the polarisation lasts polarization_time.
        # (Before 2.0.2 the factor TIME_STEPS_FACTOR was missing here and the
        # polarisation lasted a tenth of polarization_time.)
        config['total_steps_initial_polarization'] = round(config['polarization_time'] / config['relaxation_time']) * TIME_STEPS_FACTOR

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
        config['pulses_shape'] = PULSE_SHAPES[config_data['pulses_shape'] - 1]  # only triangles are implemented
        config['pulse_frequency'] = config_data['pulse_frequency']

    # ------------------------------------------------------------------
    # Time step and number of steps
    # ------------------------------------------------------------------
    config['overall_probability'] = OVERALL_PROBABILITY
    config['step_length'] = config['relaxation_time'] / TIME_STEPS_FACTOR
    config['total_steps'] = round(config['total_time'] / config['relaxation_time']) * TIME_STEPS_FACTOR
    print(f"Total steps for the simulation: {config['total_steps']}")
    config['time_vector'] = np.arange(config['total_steps']) * config['step_length']

    # ------------------------------------------------------------------
    # Hysteresis: 0 -> max -> min -> 0, or 0 -> max -> 0 if min = 0
    # ------------------------------------------------------------------
    if config['simulation_type'] == "Hysteresis":
        if config['minimum_voltage'] != 0:
            config['index_starting_plotting_point'] = round(config['total_steps'] / 4)
            dv = config['maximum_voltage'] / config['index_starting_plotting_point']
            up = np.arange(0, config['maximum_voltage'] + dv, dv)
            down = np.arange(config['maximum_voltage'], config['minimum_voltage'] - dv, -dv)
            back = np.arange(config['minimum_voltage'], 0 + dv, dv)
            voltage_difference = np.concatenate([up, down[1:], back[1:]])
        else:
            config['index_starting_plotting_point'] = round(config['total_steps'] / 2)
            dv = config['maximum_voltage'] / config['index_starting_plotting_point']
            up = np.arange(0, config['maximum_voltage'] + dv, dv)
            voltage_difference = np.concatenate([up, np.flip(up[1:-1])])

        config['total_steps'] = len(voltage_difference)
        config['total_time'] = config['step_length'] * config['total_steps']
        config['index_starting_plotting_point'] = 1

    # ------------------------------------------------------------------
    # Learning/forgetting: triangular pulses of amplitude maximum_voltage
    # during time_maximum_pulses, then of amplitude minimum_voltage
    # ------------------------------------------------------------------
    if config['simulation_type'] == "Learning/forgetting rate":
        pulse_period = 1 / config['pulse_frequency']
        half_period = pulse_period / 2

        t_mod = np.mod(config['time_vector'], pulse_period)
        triangle = np.where(t_mod < half_period,
                            t_mod / half_period,
                            (pulse_period - t_mod) / half_period)

        first_phase = config['time_vector'] < config['time_maximum_pulses']
        voltage_difference = np.where(first_phase,
                                      triangle * config['maximum_voltage'],
                                      triangle * config['minimum_voltage'])

    # ------------------------------------------------------------------
    # Output summary: ten evenly spaced steps and the zone edges
    # ------------------------------------------------------------------
    config['number_rows_matrix_density'] = np.arange(0, config['total_steps'] + config['total_steps'] / 10, config['total_steps'] / 10)
    config['number_rows_matrix_density'][0] = 0
    config['number_rows_matrix_density'][10] = config['number_rows_matrix_density'][10] - 1
    config['number_percents_for_density_analysis'] = 1 / config['rho_lit_factor']
    # Zone edges 0.5, 20.5, ..., 200.5: zone j holds sites 20(j-1)+1 .. 20j,
    # the same zones used for the hop probabilities.
    config['vector_fractions_rho'] = np.arange(0, config['dimension_x'] + 1, config['rho_lit_factor'] * config['dimension_x']) + 0.5
    config['percents_names_for_results_summary'] = np.arange(config['rho_lit_factor'] * 100, 101, config['rho_lit_factor'] * 100).astype(int)

    return config, voltage_difference
