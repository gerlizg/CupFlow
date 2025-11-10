import numpy as np

def apply_voltage_difference(config, voltage_difference_net):
    """
    Computes the rightward and leftward ion hopping probabilities based on 
    the effective electric field (voltage difference), using a Boltzmann
    distribution model.

    Args:
        config (dict): simulation configuration (includes Temperature, overall_probability)
        voltage_difference_net (array-like): net voltage differences per zone

    Returns:
        right_probability (ndarray): probability of ion motion to the right
        left_probability (ndarray): probability of ion motion to the left
    """

    #--------------------------------------------------------------------
    # Physical constants (unit-consistent with MATLAB code)
    #--------------------------------------------------------------------
    ion_charge = 1.0                 # +e (elementary charge unit)
    salto_entre_copas = 5.0          # step distance between potential wells (nm)
    thickness_device = 1000.0        # total device thickness (nm)

    #--------------------------------------------------------------------
    # Convert to numpy array
    #--------------------------------------------------------------------
    voltage_difference_net = np.array(voltage_difference_net, dtype=np.float32)

    #--------------------------------------------------------------------
    # Energy gap calculation (in eV)
    #--------------------------------------------------------------------
    # 1 eV = e ⋅ 1 V, so no conversion factor needed in this simplified model
    energy_gap = ion_charge * voltage_difference_net * salto_entre_copas / thickness_device

    #--------------------------------------------------------------------
    # Boltzmann factor calculation
    #--------------------------------------------------------------------
    kB = 8.6173e-5  # Boltzmann constant in eV/K
    Boltzmann_distribution = np.exp(-energy_gap / (kB * config['Temperature']))

    #--------------------------------------------------------------------
    # Probability calculations
    #--------------------------------------------------------------------
    left_probability = config['overall_probability'] / (1 + Boltzmann_distribution)
    right_probability = Boltzmann_distribution * left_probability

    # Ensure results are 2D (1x10) like in MATLAB
    left_probability = left_probability.reshape(1, -1)
    right_probability = right_probability.reshape(1, -1)

    return right_probability.astype(np.float32), left_probability.astype(np.float32)


