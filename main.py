import numpy as np
import pandas as pd
import time
import os

# Import your previously converted simulation functions

from processing_data import processing_data
from initial_state import initial_state
from simulate_ions_occupancy import simulate_ions_occupancy
from taking_ratio_information_sim_and_exp import taking_ratio_information_sim_and_exp
from plotting import plotting

# ---------------------------------------------------
#   Initialize environment
# ---------------------------------------------------

# ---------------------------------------------------
#   Reading experimental conditions from YAML file
# ---------------------------------------------------
config, voltage_difference = processing_data()
np.random.seed(config['seed'])

# ---------------------------------------------------
#   Timer start
# ---------------------------------------------------
start_time = time.time()


# ---------------------------------------------------
#   Initial state
# ---------------------------------------------------
(
    ions_occupancy_matrix,
    ions_density_per_step_IP,
    right_probability_IP,
    left_probability_IP,
    effective_voltage_difference_IP,
    net_voltage_difference_IP
) = initial_state(config)


# ---------------------------------------------------
#   Time evolution simulation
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
#   Build results summary
# ---------------------------------------------------
num_rows = len(config["number_rows_matrix_density"])
num_cols = int(round(1 / config["rho_lit_factor"])) + 2
index_array_density = np.zeros((num_rows, num_cols), dtype=np.int32)

# Time indices
index_array_density[:, 0] = config["number_rows_matrix_density"]

# Densities
rows_to_copy = config["number_rows_matrix_density"].astype(int)


index_array_density[:, 1:-1] = ions_density_per_step[rows_to_copy, :]

# Total ions per time step
index_array_density[:, -1] = np.sum(ions_density_per_step[rows_to_copy, :], axis=1)

# ---------------------------------------------------
#   Display results summary
# ---------------------------------------------------
print("Density:")
varNames = ["Time (secs)"] + [
    f"{p}%" for p in config["percents_names_for_results_summary"]
] + ["Total ions"]

index_array_density[:, 0] = (
    index_array_density[:, 0].astype(np.float32) * config["step_length"]
)

print("%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%")
results_summary = pd.DataFrame(index_array_density, columns=varNames)
print(results_summary)
print("%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%")


# ---------------------------------------------------
#   Simulation runtime info
# ---------------------------------------------------
elapsed_time = time.time() - start_time
print("-------------------------------------------------")
print("Information about the simulation")
print("-------------------------------------------------")

if elapsed_time > 60:
    elapsed_time_min = elapsed_time / 60
    print(f"Time, minutes: {elapsed_time_min:.2f}")
    config["time_str"] = f"{elapsed_time_min:.2f} (min)"
else:
    print(f"Time, seconds: {elapsed_time:.2f}")
    config["time_str"] = f"{elapsed_time:.2f} (s)"

# ---------------------------------------------------
#   Save results summary
# ---------------------------------------------------
output_filename = "density_of_ions_summary.xlsx"
if os.path.exists(output_filename):
    os.remove(output_filename)

results_summary.to_excel(output_filename, index=False)
print(f"Results saved to {output_filename}")

# ---------------------------------------------------
#   Compute experimental vs simulated ratios
# ---------------------------------------------------
(
    experimental_data,
    simulated_data,
    simulated_data_normalized
) = taking_ratio_information_sim_and_exp(config, ions_density_per_step, voltage_difference)

# ---------------------------------------------------
#   Conditional data export based on simulation type
# ---------------------------------------------------
if config["save"] != 0:

    if config["simulation_type"] == "Relaxation decay":
        filtered = simulated_data_normalized[::100, :]
        filename = (
            f"Rd_sim_time_{config['polarization_time']}_volt_"
            f"{config['polarization_voltage_applied']}.xlsx"
        )
        pd.DataFrame(filtered).to_excel(filename, index=False)
        pd.DataFrame(experimental_data).to_excel("Rd_exp_data.xlsx", index=False)

    elif config["simulation_type"] == "Hysteresis":
        pd.DataFrame(simulated_data).to_excel("H_sim_data.xlsx", index=False)

    elif config["simulation_type"] == "Learning/forgetting rate":
        filename = f"L-F_rate_sim_data_{config['relaxation_time']}.xlsx"
        pd.DataFrame(simulated_data).to_excel(filename, index=False)

# ---------------------------------------------------
#   Plot results
# ---------------------------------------------------
if config["simulation_type"] == "Relaxation decay":
    plotting(config, simulated_data_normalized, experimental_data)
else:
    plotting(config, simulated_data, None)
