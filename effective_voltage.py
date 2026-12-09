import numpy as np


def effective_voltage(ions_density_per_step, effective_voltage_difference_factor):
    """
    Space-charge voltage in each of the 10 zones of the device.

    Ions piling up on one side of a zone oppose the applied field. The
    correction is proportional to the difference in the number of ions
    between the two neighbouring zones:
        V_eff[z] = f * (n[z-1] - n[z+1])   for the inner zones,
        V_eff[0] = f * (n[0] - n[1]),   V_eff[9] = f * (n[8] - n[9]).

    Args:
        ions_density_per_step (array-like, length 10): ions in each zone
        effective_voltage_difference_factor (float): f, voltage per ion of
            difference (V)

    Returns:
        value (ndarray float32, shape (1, 10)): effective voltage per zone (V)
    """
    n = np.array(ions_density_per_step, dtype=np.float32).flatten()
    f = effective_voltage_difference_factor

    value = np.zeros((1, 10), dtype=np.float32)
    value[0, 1:9] = (n[0:8] - n[2:10]) * f
    value[0, 0] = (n[0] - n[1]) * f
    value[0, 9] = (n[8] - n[9]) * f
    return value
