import numpy as np
import matplotlib.pyplot as plt


def plotting(config, simulated_data, experimental_data=None):
    """
    Plot the result of a simulation and save it if config['save'] == 1.

    Args:
        config (dict): simulation configuration (needs 'time_str', set by main.py)
        simulated_data (ndarray): output of taking_ratio_information_sim_and_exp:
            (t, rescaled fraction) for relaxation, (V, I) for hysteresis,
            (t, G, V) for learning/forgetting
        experimental_data (ndarray or None): measured (delay time, ratio)
            pairs for relaxation

    Returns:
        None. The figure is shown and, if requested, saved as a PNG file.
    """
    sim_type = config["simulation_type"]
    header = (f'rails = {config["dimension_y"]}, sites = {config["dimension_x"]}, '
              f'relaxation time = {config["relaxation_time"]:.4f} s, run time = {config["time_str"]}')

    if sim_type == "Relaxation decay":
        plt.figure()
        plt.plot(experimental_data[:, 0], experimental_data[:, 1], linewidth=2, label='Experimental')
        plt.plot(simulated_data[:, 0], simulated_data[:, 1], linewidth=2, label='Simulated')
        plt.grid(True)
        plt.legend()
        plt.xlabel('Delay time (s)')
        plt.ylabel('Current ratio (simulation rescaled to the measured range)')
        plt.title(header + f'\npolarisation {config["polarization_time"]} s at '
                  f'{config["polarization_voltage_applied"]} V', fontsize=9)
        name = f'RD_rt_{config["relaxation_time"]}_dy_{config["dimension_y"]}.png'

    elif sim_type == "Hysteresis":
        mid = round(simulated_data.shape[0] / 2)
        plt.figure()
        plt.plot(simulated_data[:mid, 0], simulated_data[:mid, 1], linewidth=2, color="blue", label='forward')
        plt.plot(simulated_data[mid:, 0], simulated_data[mid:, 1], linewidth=2, color="red", label='backward')
        plt.grid(True)
        plt.xlim([config["minimum_voltage"], config["maximum_voltage"]])
        plt.legend()
        plt.xlabel('Voltage (V)')
        plt.ylabel('Current (a.u.)')
        plt.title(header, fontsize=9)
        name = f'H_rt_{config["relaxation_time"]}_dy_{config["dimension_y"]}.png'

    else:
        # Learning/forgetting: conductance during each phase, and the pulses
        t = simulated_data[:, 0]
        row = round(simulated_data.shape[0] * config["time_maximum_pulses"] / config["total_time"])
        t1, t2 = t[:row], t[row:-1]
        G1, G2 = simulated_data[:row, 1], simulated_data[row:-1, 1]
        V = simulated_data[:, 2]

        plt.figure(figsize=(8, 6))
        ax1 = plt.subplot(2, 1, 1)
        ax1.fill_between(t1, G1, color=[0.3010, 0.7450, 0.9330], alpha=0.5)
        ax1.fill_between(t2, G2, color=[0.8500, 0.3250, 0.0980], alpha=0.5)
        ax1.plot(t1, G1, color=[0, 0.4470, 0.7410], linewidth=1.5)
        ax1.plot(t2, G2, color=[0.6350, 0.0780, 0.1840], linewidth=1.5)
        ax1.set_ylabel('Conductance, G (a.u.)')
        ax1.grid(True)
        ax1.set_xlim([np.min(t), np.max(t)])
        ax1.set_ylim([0, 1.1 * max(np.max(G1), np.max(G2))])
        ax1.set_title(header, fontsize=9)

        ax2 = plt.subplot(2, 1, 2)
        ax2.plot(t, V, color=[0.4660, 0.6740, 0.1880], linewidth=1)
        ax2.set_xlabel('Time, t (s)')
        ax2.set_ylabel('Voltage, V (V)')
        ax2.grid(True)
        ax2.set_xlim([np.min(t), np.max(t)])
        name = f'L_F_rate_{config["relaxation_time"]}.png'

    if config.get("save", 0) == 1:
        plt.savefig(name, dpi=300)
        print(f"Plot saved as {name}")
    plt.show()
