import numpy as np

def effective_voltage(ions_density_per_step, effective_voltage_difference_factor):
    """
    Computes the effective voltage difference across 10 spatial zones
    based on the ion density gradient.

    Args:
        ions_density_per_step (array-like): ion counts per zone (length 10)
        effective_voltage_difference_factor (float): proportionality constant

    Returns:
        value (ndarray): effective voltage per zone, shape (1, 10)
    """

    # Ensure input is numpy array and flattened
    ions_density_per_step = np.array(ions_density_per_step, dtype=np.float32).flatten()

    # Preallocate result as 1x10 single-precision float
    value = np.zeros((1, 10), dtype=np.float32)

    # Middle indices: zones 2–9 (MATLAB 2:9 → Python 1:9)
    value[0, 1:9] = (
        (ions_density_per_step[0:8] - ions_density_per_step[2:10])
        * effective_voltage_difference_factor
    )

    # Edge cases
    value[0, 0] = (
        (ions_density_per_step[0] - ions_density_per_step[1])
        * effective_voltage_difference_factor
    )
    value[0, 9] = (
        (ions_density_per_step[8] - ions_density_per_step[9])
        * effective_voltage_difference_factor
    )

    return value
