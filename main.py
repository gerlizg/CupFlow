"""
CupFlow: kinetic Monte Carlo simulation of ion migration in polymer-based
memristive devices.

Usage:
    python main.py [configuration.yaml]

The configuration file (default user_configurations.yaml) chooses the
experiment (relaxation decay, current-voltage hysteresis or
learning/forgetting), the device geometry and the engine ('device').
The program prints a summary of the ions per zone, saves it as
density_of_ions_summary.xlsx and, if 'save' is 1, also saves the simulated
curves and the plot.
"""
import os
import time

import numpy as np
import pandas as pd

from processing_data import processing_data
from initial_state import initial_state
from simulate_ions_occupancy import simulate_ions_occupancy
from taking_ratio_information_sim_and_exp import taking_ratio_information_sim_and_exp
from plotting import plotting


# ---------------------------------------------------
#   Configuration
# ---------------------------------------------------
config, voltage_difference = processing_data()
np.random.seed(config['seed'])
start_time = time.time()

# ---------------------------------------------------
#   Initial positions (and polarisation, for relaxation)
# ---------------------------------------------------
ions_occupancy_matrix, *_ = initial_state(config)

# ---------------------------------------------------
#   Time evolution
# ---------------------------------------------------
(
    ions_occupancy_matrix,
    ions_density_per_step,
    right_probability,
    left_probability,
    effective_voltage_difference,
    net_voltage_difference
) = simulate_ions_occupancy(config, ions_occupancy_matrix, "no", voltage_difference)

# ---------------------------------------------------
#   Summary: ions per zone at ten evenly spaced times
# ---------------------------------------------------
rows = config["number_rows_matrix_density"].astype(int)
n_zones = int(round(1 / config["rho_lit_factor"]))
counts = np.rint(ions_density_per_step[rows, :]).astype(np.int64)  # 'bulk' gives expected numbers
columns = [f"{p}%" for p in config["percents_names_for_results_summary"]]
results_summary = pd.DataFrame(counts, columns=columns)
results_summary.insert(0, "Time (secs)", rows * config["step_length"])
results_summary["Total ions"] = counts.sum(axis=1)
print("Ions per zone:")
print(results_summary)

elapsed_time = time.time() - start_time
print("-------------------------------------------------")
if elapsed_time > 60:
    print(f"Time, minutes: {elapsed_time / 60:.2f}")
    config["time_str"] = f"{elapsed_time / 60:.2f} min"
else:
    print(f"Time, seconds: {elapsed_time:.2f}")
    config["time_str"] = f"{elapsed_time:.2f} s"

output_filename = "density_of_ions_summary.xlsx"
if os.path.exists(output_filename):
    os.remove(output_filename)
results_summary.to_excel(output_filename, index=False)
print(f"Results saved to {output_filename}")

# ---------------------------------------------------
#   Measured quantity and comparison with experiment
# ---------------------------------------------------
experimental_data, simulated_data, simulated_data_normalized = \
    taking_ratio_information_sim_and_exp(config, ions_density_per_step, voltage_difference)

if config["save"] != 0:
    if config["simulation_type"] == "Relaxation decay":
        filename = (f"Rd_sim_time_{config['polarization_time']}_volt_"
                    f"{config['polarization_voltage_applied']}.xlsx")
        pd.DataFrame(simulated_data_normalized[::100, :]).to_excel(filename, index=False)
        pd.DataFrame(experimental_data).to_excel("Rd_exp_data.xlsx", index=False)
    elif config["simulation_type"] == "Hysteresis":
        pd.DataFrame(simulated_data).to_excel("H_sim_data.xlsx", index=False)
    else:
        filename = f"L-F_rate_sim_data_{config['relaxation_time']}.xlsx"
        pd.DataFrame(simulated_data).to_excel(filename, index=False)

# ---------------------------------------------------
#   Plot
# ---------------------------------------------------
if config["simulation_type"] == "Relaxation decay":
    plotting(config, simulated_data_normalized, experimental_data)
else:
    plotting(config, simulated_data, None)
