# CupFlow

A scalable kinetic Monte Carlo platform for simulating charge transport and ion-driven dynamics in soft-matter and polymer systems. Modular, flexible, and optimized for large-scale studies, with tools for analyzing relaxation, nonlinear response, and transport pathways.

CupFlow follows mobile ions hopping between sites ("cups") along one-dimensional rails that join the two electrodes of a device. At every time step each ion draws one random number that decides whether it tries to hop to the next site on the right, on the left, or stays, with probabilities set by the voltage it feels and by the temperature, and it moves only if that site is free. The ions that pile up near the electrodes oppose the applied field (space charge), and the current is read from the fraction of ions next to an electrode. With this single mechanism the program reproduces three behaviours of polymer-based memristive devices: the relaxation of the current after the bias is removed, the current–voltage hysteresis, and the potentiation and depression under repeated pulses.

The method and its validation against experiments are described in

> G. M. Gutiérrez-Finol, K. Zinovjev, A. Gaita-Ariño and S. Cardona-Serra, *A scalable kinetic Monte Carlo platform for charge transport dynamics in polymer-based memristive systems*, Mater. Chem. Front. **10**, 1437–1445 (2026). [doi:10.1039/d5qm00811e](https://doi.org/10.1039/d5qm00811e)

Please cite this paper if you use CupFlow.

## What is new in version 2.0

- **Faster on an ordinary computer.** A compiled engine (`device: numba`) runs on all CPU cores, about 30 times faster than version 1.0. A 300 s relaxation of the paper's device (4000 rails × 200 sites) takes about 1.5 minutes on a laptop instead of about 50 (see [Speed](#speed)).
- **Bulk description** (`device: bulk`). As in the bulk mode of DAISY, the program can follow the average of the random draws instead of the draws themselves. It gives the noise-free curve in less than a second, whatever the number of rails.
- **Same physics.** The default `cpu` engine is about twice as fast as before and gives exactly the numbers of the reference step `update_state.py`. The other engines agree with it statistically (see [Checks](#checks)). Version 2.0.1 fixes the zones used to count the ions and the wall at the last site, so that a uniform device stays uniform at zero voltage (see `NEWS.md`).
- **Corrections since the paper.** Version 2.0.2 makes the polarisation of the relaxation experiment last `polarization_time` (it lasted a tenth of it), which changes the relaxation results. Version 2.0.3 uses the measured thickness of the active layer, 209 nm, with the hop length taken from it (the results do not change). Version 2.1.0 draws one random number per ion and step (right, left or stay) and moves neighbouring ions in separate half-steps, so that no two ions can share a site (the results change by less than 0.2 %). These corrections, and the results obtained with them, are discussed in the author's PhD thesis (Universitat de València, in preparation).
- **Ready to run.** The repository now includes an example configuration with the parameters of the paper, the measured relaxation data, a list of requirements and a script that checks all engines.

The full list of changes is in [NEWS.md](NEWS.md).

## Installation

CupFlow needs Python 3.9 or later.

```bash
git clone https://github.com/gerlizg/CupFlow.git
cd CupFlow
pip install -r requirements.txt
```

`numba` is needed for the `numba` and `bulk` engines. For the GPU engine, also install [JAX](https://jax.readthedocs.io/en/latest/installation.html) with GPU support.

## Running a simulation

```bash
python main.py user_configurations.yaml
```

Without an argument, `main.py` reads `user_configurations.yaml` from the current folder. The program prints the number of ions in each tenth of the device at ten times during the run, saves that table as `density_of_ions_summary.xlsx` and shows a plot. With `save: 1` it also saves the simulated curve (`.xlsx`) and the plot (`.png`).

### Experiments

| `simulation_type` | Experiment | What is computed |
|---|---|---|
| 1 | Relaxation decay | The device is polarised at `polarization_voltage_applied`, then held at `constant_voltage` for `total_time`. Output: fraction of ions next to the left electrode against time, also rescaled onto the range of the measured current ratios in `delaytime_curves_data.csv` for comparison. |
| 2 | Hysteresis | The voltage goes 0 → `maximum_voltage_H` → 0 (or 0 → max → `minimum_voltage_H` → 0 if the minimum is not zero) at `sweep_rate`. Output: current, voltage × fraction of ions next to the electrode, against voltage. |
| 3 | Learning/forgetting rate | Triangular pulses at `pulse_frequency`, of amplitude `maximum_voltage_STDP` during `time_maximum_pulses` and then `minimum_voltage_STDP` during `time_minimum_pulses`. Output: conductance (fraction of ions next to the electrode, a.u.) and voltage against time. |

### Configuration

All parameters are set in the YAML file. `user_configurations.yaml` contains the values used in the paper.

| Parameter | Meaning | Paper value |
|---|---|---|
| `device` | engine: `cpu`, `numba`, `bulk` or `gpu` (see below) | — |
| `seed` | random seed | 0 |
| `save` | 1 to save curves and plots | — |
| `ion_fraction` | occupied sites (%) | 30 |
| `Temperature` | temperature (K) | 300 |
| `dimension_y` | number of rails | 4000 |
| `dimension_x` | sites per rail | 200 |
| `starting_mode` | part of each rail where the ions are placed at random at the start (%) | 100 |
| `relaxation_time` | relaxation time τ (s); the time step is τ/10 | 0.016 |
| `effective_voltage_difference_factor` | space-charge voltage per ion of difference between neighbouring zones (V) | 5 × 10⁻⁵ |

The parameters of each experiment are listed, with their units, in `user_configurations.yaml`.

### Choosing an engine

| `device` | What it does | Speed, 4000 rails × 200 sites (10-core laptop) | Results |
|---|---|---|---|
| `cpu` (default) | NumPy, `update_state_fast.py` | about 130 steps/s | exactly those of `update_state.py` |
| `numba` | compiled loop on all CPU cores, `kmc_numba.py` | about 2000 steps/s | same statistics as `cpu`; different random numbers, reproducible for a given `seed` on any number of cores |
| `bulk` | occupation probability of each site instead of single ions, `kmc_bulk.py` | about 5 × 10⁵ steps/s, independent of the number of rails | the noise-free mean of the stochastic runs, within 1 % |
| `gpu` | JAX on a GPU, `update_state_jax.py` | see the paper | same statistics as `cpu` |

A 300 s relaxation with τ = 16 ms has 187 500 steps.

### Speed

Time for one relaxation of the paper's device (4000 rails × 200 sites, 60 ions per rail): polarisation of 4 s at 5 V and 300 s of decay, 190 000 steps. Measured on a laptop with an Intel Core i7-1355U (10 cores).

| Version | Engine | Time | Speed-up |
|---|---|---|---|
| 1.0 (paper) | NumPy | 49 min | 1 |
| 2.0.0 | `cpu` | 26 min | 2 |
| 2.0.0 | `numba` | 92 s | 32 |
| 2.0.0 | `bulk` | 0.4 s | ~7000 |
| 2.1.0 | `cpu` | 25 min | 2 |
| 2.1.0 | `numba` | 92 s | 32 |
| 2.1.0 | `bulk` | 0.4 s | ~8000 |

The `gpu` engine was benchmarked in the paper: up to 17 times faster than the processor, with more than seven times less energy, for the largest systems.

**When to use `bulk`.** The bulk description is the analogue of the bulk mode of DAISY. Instead of following each ion, it keeps the probability ρ(x) that site x of a rail is occupied. Since all rails behave in the same way on average, one array of `dimension_x` numbers describes the whole device. At each step, an ion on site x hops to the right with probability p→ (1 − ρ(x+1)) and to the left with probability p← (1 − ρ(x−1)), where p→ and p← are the hop probabilities of its zone, as in the stochastic engines. The number of rails still enters through the space charge, but it no longer affects the cost. Two things are lost. The curve has no noise, so the stochastic engines are still needed whenever the fluctuations matter, for instance to study the convergence with the number of rails. And neighbouring sites are treated as independent (mean field), which leaves a small systematic difference, below 1 % of the signal for the three experiments of the paper:

![Bulk and stochastic simulations of the three experiments](docs/bulk_vs_stochastic.png)

## Checks

```bash
python tests/check_devices.py            # about 3 minutes
python tests/check_devices.py --figure   # also redraws docs/bulk_vs_stochastic.png
```

The script checks that

1. `cpu` gives exactly the same numbers as the reference step (`update_state.py`) for the same random stream;
2. `numba` has the same statistics as `cpu` during a relaxation;
3. `bulk` follows the mean of `numba` runs within 2 % for relaxation, hysteresis and learning/forgetting;
4. a uniform device stays uniform at zero voltage, and returns to the uniform state after a polarisation (`bulk` and `numba`);
5. no two ions ever share a site, and all stay on the rail (`cpu` and `numba`);

and it prints the speed of each engine on your computer.

## Files

| File | Content |
|---|---|
| `main.py` | runs a simulation from a YAML file |
| `processing_data.py` | reads the configuration, builds the time steps and the voltage protocols |
| `initial_state.py` | random initial positions and the polarisation before a relaxation |
| `simulate_ions_occupancy.py` | time loop, dispatches to the chosen engine |
| `update_state.py` | reference step |
| `update_state_fast.py` | `cpu` engine |
| `kmc_numba.py` | `numba` engine |
| `kmc_bulk.py` | `bulk` engine |
| `update_state_jax.py` | `gpu` engine |
| `effective_voltage.py` | space-charge voltage per zone |
| `apply_voltage_difference.py` | hop probabilities from the net voltage |
| `taking_ratio_information_sim_and_exp.py` | turns ions per zone into the measured quantities |
| `plotting.py` | plots |
| `user_configurations.yaml` | example configuration with the paper parameters |
| `delaytime_curves_data.csv` | measured current ratio against delay time for device NM_V146 of Prado-Socorro *et al.*, *Adv. Electron. Mater.* **8**, 2101192 (2022), [doi:10.1002/aelm.202101192](https://doi.org/10.1002/aelm.202101192), used in the paper |
| `tests/check_devices.py` | checks and timings of the engines |

## Model in brief

- Each rail has `dimension_x` sites spanning the 209 nm active layer, so neighbouring sites are 209 nm / `dimension_x` apart (about 1.05 nm for 200 sites) and the voltage across one hop is the device voltage divided by `dimension_x`. The rail is divided into 10 zones of equal length (sites 1-20, 21-40, ...).
- The space charge in zone z is V_eff(z) = f (n(z−1) − n(z+1)), where n is the number of ions in a zone and f is `effective_voltage_difference_factor`. The net voltage is V − V_eff(z).
- A hop across the voltage drop of one site costs ΔE = q V_net d_hop / t_device. With B = exp(−ΔE / k_B T) and the base probability P0 = 1 − e^(−0.1) per time step of τ/10, the hop probabilities are P← = P0 / (1 + B) and P→ = B P←. A positive voltage drives cations to the left electrode.
- Each ion draws one random number r per step: it tries to hop right if r ≤ P→, left if P→ < r ≤ P→ + P←, and otherwise stays. The ions of a rail move in two half-steps, those with even index and those with odd index, in a random order, so neighbours never move at the same time and no two ions share a site. The first ion of a rail stops at site 1, and the last one at site `dimension_x`.
