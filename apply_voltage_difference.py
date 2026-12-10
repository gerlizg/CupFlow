import numpy as np

# Geometry of a hop. A rail spans the device thickness, so the distance
# between neighbouring sites is DEVICE_THICKNESS_NM / dimension_x (about
# 1.05 nm for 200 sites) and the voltage across one hop is the voltage
# across the device divided by the number of sites.
ION_CHARGE = 1.0              # charge of the mobile ion, in units of e
DEVICE_THICKNESS_NM = 209.0   # thickness of the active layer (nm), by profilometry
KB_EV = 8.6173e-5             # Boltzmann constant (eV/K)


def hop_distance_nm(dimension_x):
    """Distance between neighbouring sites (nm) of a rail of dimension_x
    sites spanning the device. Args: dimension_x (int). Returns: float."""
    return DEVICE_THICKNESS_NM / dimension_x


def apply_voltage_difference(config, voltage_difference_net):
    """
    Hop probabilities per zone from the net voltage across the device.

    The voltage drop over one hop gives the energy difference
        Delta E = q * V_net * d_hop / t_device          (eV, q in units of e)
    with d_hop = t_device / dimension_x, i.e. Delta E = q * V_net / dimension_x,
    and the two directions share the base probability P0 in Boltzmann
    proportion, B = exp(-Delta E / k_B T):
        P_left = P0 / (1 + B),    P_right = B * P_left.
    A positive voltage gives B < 1, so cations drift to the left electrode.

    Args:
        config (dict): simulation configuration; uses 'Temperature' (K),
            'overall_probability' (P0, hop probability per time step) and
            'dimension_x' (sites per rail)
        voltage_difference_net (array-like): net voltage in each zone (V)

    Returns:
        right_probability (ndarray float32, shape (1, n_zones)): probability
            of a hop to the right in one time step
        left_probability (ndarray float32, shape (1, n_zones)): probability
            of a hop to the left in one time step
    """
    voltage_difference_net = np.array(voltage_difference_net, dtype=np.float32)

    d_hop = np.float32(hop_distance_nm(config['dimension_x']))
    energy_gap = ION_CHARGE * voltage_difference_net * d_hop / np.float32(DEVICE_THICKNESS_NM)
    boltzmann_factor = np.exp(-energy_gap / (KB_EV * config['Temperature']))

    left_probability = config['overall_probability'] / (1 + boltzmann_factor)
    right_probability = boltzmann_factor * left_probability

    return (right_probability.reshape(1, -1).astype(np.float32),
            left_probability.reshape(1, -1).astype(np.float32))
