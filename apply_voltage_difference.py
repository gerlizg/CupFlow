import numpy as np

# Geometry of a hop. A rail of 200 sites spans the device thickness.
ION_CHARGE = 1.0              # charge of the mobile ion, in units of e
HOP_DISTANCE_NM = 5.0         # distance between neighbouring sites (nm)
DEVICE_THICKNESS_NM = 1000.0  # thickness of the active layer (nm)
KB_EV = 8.6173e-5             # Boltzmann constant (eV/K)


def apply_voltage_difference(config, voltage_difference_net):
    """
    Hop probabilities per zone from the net voltage across the device.

    The voltage drop over one hop gives the energy difference
        Delta E = q * V_net * d_hop / t_device          (eV, q in units of e)
    and the two directions share the base probability P0 in Boltzmann
    proportion, B = exp(-Delta E / k_B T):
        P_left = P0 / (1 + B),    P_right = B * P_left.
    A positive voltage gives B < 1, so cations drift to the left electrode.

    Args:
        config (dict): simulation configuration; uses 'Temperature' (K) and
            'overall_probability' (P0, hop probability per time step)
        voltage_difference_net (array-like): net voltage in each zone (V)

    Returns:
        right_probability (ndarray float32, shape (1, n_zones)): probability
            of a hop to the right in one time step
        left_probability (ndarray float32, shape (1, n_zones)): probability
            of a hop to the left in one time step
    """
    voltage_difference_net = np.array(voltage_difference_net, dtype=np.float32)

    energy_gap = ION_CHARGE * voltage_difference_net * HOP_DISTANCE_NM / DEVICE_THICKNESS_NM
    boltzmann_factor = np.exp(-energy_gap / (KB_EV * config['Temperature']))

    left_probability = config['overall_probability'] / (1 + boltzmann_factor)
    right_probability = boltzmann_factor * left_probability

    return (right_probability.reshape(1, -1).astype(np.float32),
            left_probability.reshape(1, -1).astype(np.float32))
