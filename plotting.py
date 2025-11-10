import numpy as np
import matplotlib.pyplot as plt

def plotting(config, simulated_data, experimental_data=None):
    """
    Plots ion ratios or conductance vs time/voltage based on simulation type.
    """

    sim_type = config["simulation_type"]

    if sim_type == "Relaxation decay":
        plt.figure()
        # Experimental data
        plt.plot(experimental_data[:, 0], experimental_data[:, 1], linewidth=2, label='Experimental')
        # Simulated data
        plt.plot(simulated_data[:, 0], simulated_data[:, 1], linewidth=2, label='Simulated')
        plt.grid(True)
        plt.legend()
        plt.xlabel('Delay time (seconds)')
        plt.ylabel('Ratio (# ions in the first decile / # total ions)')
        plt.title(f'y = {config["dimension_y"]}, x = {config["dimension_x"]}, '
                  f'relaxation time = {config["relaxation_time"]:.4f} (s), '
                  f'time = {config["time_str"]}, '
                  f'Polarization Time = {config["polarization_time"]} (s) & voltage = {config["polarization_voltage_applied"]}')
        name = f'RD_rt_{config["relaxation_time"]}_dy_{config["dimension_y"]}.png'

    elif sim_type == "Hysteresis":
        n_rows = simulated_data.shape[0]
        mid = round(n_rows / 2)
        plt.figure()
        plt.plot(simulated_data[:mid, 0], simulated_data[:mid, 1], linewidth=2, color="blue")
        plt.plot(simulated_data[mid:, 0], simulated_data[mid:, 1], linewidth=2, color="red")
        plt.grid(True)
        plt.xlim([config["minimum_voltage"], config["maximum_voltage"]])
        plt.legend(['1', '2'])
        plt.xlabel('Voltage difference (V)')
        plt.ylabel('Intensidad de corriente (au.)')
        plt.title(f'y = {config["dimension_y"]}, x = {config["dimension_x"]}, '
                  f'relaxation time = {config["relaxation_time"]:.4f} (s), time = {config["time_str"]}')
        name = f'H_rt_{config["relaxation_time"]}_dy_{config["dimension_y"]}.png'

    elif sim_type == "STDP":
        plt.figure()
        plt.plot(simulated_data[:, 0], simulated_data[:, 1], linewidth=2)
        plt.grid(True)
        plt.xlabel('Delay time (seconds)')
        plt.ylabel('Ratio (# ions in the first decile / # total ions)')
        delta_t = config["delta_ts"][config["iteration_number"]]
        plt.title(f'y = {config["dimension_y"]}, x = {config["dimension_x"]}, '
                  f'relaxation time = {config["relaxation_time"]:.4f} (s), time = {config["time_str"]}, Δt(s) value = {delta_t:.4f}')
        name = f'STDP_{config["relaxation_time"]}.png'

    else:
        # Learning/Forgetting rate plotting
        t = simulated_data[:, 0]
        factor = config["time_maximum_pulses"] / config["total_time"]
        row = round(simulated_data.shape[0] * factor)
        t1 = t[:row]
        t2 = t[row:-1]
        G1 = simulated_data[:row, 1]
        G2 = simulated_data[row:-1, 1]
        V = simulated_data[:, 2]

        plt.figure(figsize=(8, 6))

        # Subplot 1: Conductance
        ax1 = plt.subplot(2, 1, 1)
        ax1.fill_between(t1, G1, color=[0.3010, 0.7450, 0.9330], alpha=0.5)
        ax1.fill_between(t2, G2, color=[0.8500, 0.3250, 0.0980], alpha=0.5)
        ax1.plot(t1, G1, color=[0, 0.4470, 0.7410], linewidth=1.5)
        ax1.plot(t2, G2, color=[0.6350, 0.0780, 0.1840], linewidth=1.5)
        ax1.set_ylabel('Conductance, G (μS)')
        ax1.grid(True)
        ax1.set_xlim([np.min(t), np.max(t)])
        ax1.set_ylim([0, 1.1 * max(np.max(G1), np.max(G2))])
        ax1.set_title('')
        ax1.text(-0.12, 1.05, 'b)', transform=ax1.transAxes, fontweight='bold', fontsize=12)

        # Subplot 2: Voltage
        ax2 = plt.subplot(2, 1, 2)
        ax2.plot(t, V, color=[0.4660, 0.6740, 0.1880], linewidth=1)
        ax2.set_xlabel('Time, t (s)')
        ax2.set_ylabel('Voltage, V (V)')
        ax2.grid(True)
        ax2.set_xlim([np.min(t), np.max(t)])
        ax2.set_title(f'relaxation time = {config["relaxation_time"]:.4f} (s)')
        ax2.text(-0.12, 1.05, 'c)', transform=ax2.transAxes, fontweight='bold', fontsize=12)

        name = f'L_F_rate_{config["relaxation_time"]}.png'

    # Save figure if requested
    if config.get("save", 0) == 1:
        plt.savefig(name, dpi=300)
        print(f"Plot saved as {name}")

    plt.show()
