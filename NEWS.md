# CupFlow news

## 2.1.0 (2026-12-10)

### Changes to the model
- Each ion now draws a single random number per step: it tries to hop right if `r <= P_right`, left if `P_right < r <= P_right + P_left`, and otherwise stays. A hop succeeds only if the target site is free. Before, each ion made two independent tries, one in each direction, and stayed if both passed. The new rule follows the hop probabilities exactly (total hop probability `P0`, split in the Boltzmann ratio), as in STOSS and kMC4eMCHA.
- The ions of a rail are moved in two half-steps, first those with even index and then those with odd index, or the reverse (drawn at random each step). Neighbouring ions never move at the same time, so two ions can no longer land on the same site. Before, the free sites were checked on the positions at the start of the step, so two ions two sites apart could both move into the site between them; about 0.6 % of the pairs of neighbouring ions shared a site at any time.
- The bulk engine follows the new rule: an ion moves right with probability `P_right (1 - rho(x+1))` and left with `P_left (1 - rho(x-1))`.
- The results barely change: the bulk curves of the paper's three experiments move by less than 0.2 % of the signal, and the stochastic ones by about their noise.

### Tests
- New check 6: no two ions ever share a site, and all stay on the rail (`cpu` and `numba`).

## 2.0.3 (2026-12-10)

### Changes
- The active layer is now 209 nm thick, the thickness of the measured device (profilometry), instead of 1000 nm.
- The distance between neighbouring sites is no longer fixed at 5 nm but follows from the geometry, `d_hop = DEVICE_THICKNESS_NM / dimension_x`, so a rail always spans the device. With 200 sites this gives about 1.05 nm. The energy of a hop, `q * V_net * d_hop / t_device`, is then `q * V_net / dimension_x`: the voltage across one hop is the voltage across the device divided by the number of sites, so the steps of a rail add up to the applied voltage.
- The results do not change: the paper used 5 nm hops on a 1000 nm layer, which also gives `V_net / 200` per hop. Only the geometry now matches the device.

### Fix
- The compiled engines (`numba`, `bulk`) read the thickness and the hop length as constants from `apply_voltage_difference.py`. Numba caches the compiled code and only recompiles when the file of the kernel changes, so a new value of these constants was silently ignored. The kernels now compute the energy of a hop from `dimension_x`, which they receive as an argument.

## 2.0.2 (2026-12-09)

### Fix
- The polarisation of the relaxation experiment now lasts `polarization_time`. It used to run `polarization_time / relaxation_time` steps, without the factor 10 of the rest of the simulation, while each step lasts a tenth of the relaxation time; a polarisation of 4 s therefore lasted 0.4 s. It now runs `10 * polarization_time / relaxation_time` steps.
- With the parameters of the paper this changes the relaxation results. At 5 V for 4 s the first zone fills completely, so it holds a third of the ions instead of 13.6 %, and stronger or longer polarisations no longer raise the signal but make it last longer: the time to lose half of the excess grows from about 3 s (2.5 V) to 9 s (10 V, or 5 V for 8 s). Before, it was about 2.7 s for every polarisation. The shape of the simulated decay is also slightly closer to the measured one. Hysteresis and learning/forgetting have no polarisation step and do not change.
- The figures of the paper were made with version 1.0 and the shorter polarisation.

## 2.0.1 (2026-12-09)

### Fixes
- Ions are now counted in the same zones that set their hop probabilities: zone *j* holds sites 20(*j*-1)+1 to 20*j*. Before, the count followed the `np.histogram` bins of version 1.0, so the first zone had sites 1-19 and the last one sites 180-200. At uniform density the space-charge term read this size difference as a real excess of ions and pushed them towards the first electrode.
- An ion can now hop into the last site of the rail. Before, it could leave that site but never enter it, so the site emptied for good.
- Together, these two effects left a device at zero voltage with about 1.2 percentage points too many ions in the first zone and 1.5 too few in the last one, instead of a uniform 30 %. With the fixes a uniform device stays uniform, and after a polarisation it returns to the uniform state. The change applies to all engines; `tests/check_devices.py` has a new check for it.
- The figures of the paper were made with version 1.0. Their shapes and trends do not change; the relaxation curves now settle at exactly the uniform value.

## 2.0.0 (2026-12-09)

### New engines
- `device: numba` (`kmc_numba.py`): the whole time loop runs as compiled code on all CPU cores, with each rail updated in a single pass. About 30 times faster than version 1.0 on a 12-core laptop. Each block of rails has its own random stream (xoshiro256**), so a given `seed` gives the same result on any number of cores. The random numbers differ from NumPy's, so results agree with the `cpu` engine statistically, not number by number.
- `device: bulk` (`kmc_bulk.py`): bulk (mean-field) description, the analogue of the bulk mode of DAISY. It follows the occupation probability of each site instead of single ions, so its cost does not depend on the number of rails and the result has no noise. It stays within 1 % of the mean of the stochastic runs for relaxation, hysteresis and learning/forgetting.

### Faster default engine
- `device: cpu` now uses `update_state_fast.py`, about twice as fast as before and identical, number by number, to version 1.0. Ions are counted per zone with `np.bincount` instead of `np.histogram`, zones are computed with integer arithmetic, and the neighbour gaps are compared in place. `update_state.py` is kept as the reference step.

### Ready to run
- `user_configurations.yaml`: example configuration with the parameters of the paper (SI, Table S1).
- `delaytime_curves_data.csv`: measured relaxation data (device NM_V146, SI Table S3), needed by the relaxation experiment. It is read from the working folder or, if absent there, from the program folder.
- `requirements.txt` and `.gitignore`.
- `tests/check_devices.py`: checks the engines against each other and times them.

### Clean-up
- Every function documented: purpose, arguments with units, return values.
- Physical constants named in one place (`apply_voltage_difference.py`) and shared by all engines.
- Learning/forgetting: the second phase now starts at `time_maximum_pulses`. Before, it started at `time_minimum_pulses`, which gives the same protocol only when both are equal, as in the paper.
- Plots: English labels; the conductance is labelled in arbitrary units (it is a fraction of ions); hysteresis legend "forward"/"backward"; unused plotting branch removed.
- Results summary keeps the times as decimals (they were truncated to integers).

## 1.0 (2025-11-10)

Version used in the paper: G. M. Gutiérrez-Finol, K. Zinovjev, A. Gaita-Ariño and S. Cardona-Serra, Mater. Chem. Front. 10, 1437–1445 (2026), doi:10.1039/d5qm00811e.
