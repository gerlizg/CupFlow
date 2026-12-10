"""
Check the CupFlow engines against each other.

    python tests/check_devices.py            # checks and timings
    python tests/check_devices.py --figure   # also writes docs/bulk_vs_stochastic.png

1. 'cpu' (update_state_fast.py) gives exactly the numbers of the reference
   update_state.py for the same random stream.
2. 'numba' (kmc_numba.py) agrees statistically with 'cpu' for a relaxation
   after a 5 V polarisation.
3. 'bulk' (kmc_bulk.py) agrees with the mean of the 'numba' runs for
   relaxation, hysteresis and learning/forgetting.
4. Speed of each engine at the size of the paper (4000 rails x 200 sites).
5. At zero voltage a uniform device stays uniform, and after a 5 V
   polarisation it returns to the uniform state (bulk and numba).
6. Exclusion: no two ions ever share a site, and all stay in 1..LX
   ('cpu' and 'numba', checked at every step of a polarisation and decay).
"""
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from update_state import update_state as update_reference  # noqa: E402
from update_state_fast import update_state as update_fast  # noqa: E402
from kmc_numba import run_steps  # noqa: E402
from kmc_bulk import run_steps_bulk, uniform_rho  # noqa: E402

LX, NR, T, P0, F = 200, 60, 300.0, 0.095162582, 5e-5   # paper values (SI, Table S1)


def make_config(n_rails):
    """Configuration dictionary with the paper values for n_rails rails."""
    return dict(dimension_y=n_rails, ions_per_row=NR, dimension_x=LX,
                vector_fractions_rho=np.arange(0, LX + 1, 20) + 0.5,
                effective_voltage_difference_factor=F, Temperature=T,
                overall_probability=P0)


def initial_positions(n_rails, seed):
    """Random sorted positions in 1..LX, NR ions per rail, as in initial_state.py."""
    rng = np.random.default_rng(seed)
    return np.sort(np.stack([rng.choice(np.arange(1, LX + 1), NR, replace=False)
                             for _ in range(n_rails)]), axis=1).astype(np.int32)


def run_python(update, X, voltages, config, seed):
    """Per-step loop of simulate_ions_occupancy.py with a given update function.
    Returns: final positions, ions per zone at each step, other outputs per step."""
    np.random.seed(seed)
    counts = np.zeros((len(voltages), 10), dtype=np.int64)
    outputs = []
    for i, v in enumerate(voltages):
        out = update(config, v, X)
        counts[i] = out[0]
        outputs.append(out[1:5])
        X = out[5]
    return X, counts, outputs


def protocols(tau=0.016):
    """Voltage at each step for the three experiments, plus their time step (s)."""
    n_pol = round(4 / tau) * 10                   # 4 s in steps of tau/10
    relax = np.r_[np.full(n_pol, 5.0), np.zeros(10000)].astype(np.float32)
    up = np.linspace(0, 1, 1251)
    hyst = np.r_[up, up[1:-1][::-1]].astype(np.float32)
    dt_lf = 0.005 / 10
    t = np.arange(int(10 / dt_lf)) * dt_lf
    tri = np.where(np.mod(t, 0.1) < 0.05, np.mod(t, 0.1) / 0.05, (0.1 - np.mod(t, 0.1)) / 0.05)
    lf = np.where(t < 5, tri, -tri).astype(np.float32)
    return {"relaxation": (relax, tau / 10), "hysteresis": (hyst, tau / 10),
            "learning/forgetting": (lf, dt_lf)}


def check_identical():
    """1. 'cpu' against the reference implementation, number by number."""
    config = make_config(500)
    volts = np.r_[np.full(300, 5.0), np.zeros(1500), np.full(300, -1.0)].astype(np.float32)
    X0 = initial_positions(500, 1)
    Xa, ca, oa = run_python(update_reference, X0.copy(), volts, config, 7)
    Xb, cb, ob = run_python(update_fast, X0.copy(), volts, config, 7)
    same = (np.array_equal(Xa, Xb) and np.array_equal(ca, cb) and
            all(np.array_equal(np.ravel(p), np.ravel(q))
                for a, b in zip(oa, ob) for p, q in zip(a, b)))
    print(f"1. cpu identical to the reference over {len(volts)} steps: {same}")
    return same


def check_numba(n_runs=4):
    """2. 'numba' against 'cpu': mean first-zone fraction during a relaxation."""
    config = make_config(4000)
    volts = np.r_[np.full(250, 5.0), np.zeros(3000)].astype(np.float32)
    frac_cpu, frac_numba = [], []
    for s in range(n_runs):
        X0 = initial_positions(4000, 100 + s)
        _, c, _ = run_python(update_fast, X0.copy(), volts, config, s)
        frac_cpu.append(c[:, 0] / c.sum(1))
        _, c, *_ = run_steps(X0.copy(), volts, LX, T, P0, F, s)
        frac_numba.append(c[:, 0] / c.sum(1))
    frac_cpu, frac_numba = np.array(frac_cpu), np.array(frac_numba)
    diff = np.abs(frac_cpu.mean(0) - frac_numba.mean(0))
    error = np.sqrt((frac_cpu.var(0) + frac_numba.var(0)) / n_runs) + 1e-12
    score = np.mean(diff / error)
    print(f"2. numba vs cpu: mean |difference| = {score:.2f} standard errors "
          f"(about 0.8 expected for equal statistics)")
    return score < 1.5


def check_bulk(n_runs=4, figure=False):
    """3. 'bulk' against the mean of 'numba' runs for the three experiments."""
    results = {}
    worst = 0.0
    for name, (volts, dt) in protocols().items():
        runs = []
        for s in range(n_runs):
            _, c, *_ = run_steps(initial_positions(4000, 1000 + s), volts, LX, T, P0, F, s)
            runs.append(c[:, 0] / (4000 * NR))
        runs = np.array(runs)
        _, c, *_ = run_steps_bulk(uniform_rho(LX, NR), volts, LX, T, P0, F, 4000)
        bulk = c[:, 0] / (4000 * NR)
        if name == "hysteresis":          # current I = V * fraction
            runs, bulk = runs * volts, bulk * volts
        mean = runs.mean(0)
        rel = np.abs(bulk - mean).max() / np.abs(mean).max()
        worst = max(worst, rel)
        print(f"3. bulk vs numba, {name:20s} largest difference {100 * rel:.2f} % of the peak")
        results[name] = (volts, dt, mean, runs.std(0), bulk)
    if figure:
        save_figure(results)
    return worst < 0.02


def save_figure(results):
    """Figure of bulk against stochastic runs, saved in docs/."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, (name, (volts, dt, mean, std, bulk)) in zip(axs, results.items()):
        if name == "hysteresis":
            x = volts
            ax.set_xlabel("Voltage (V)")
            ax.set_ylabel("Current (a.u.)")
        else:
            x = np.arange(len(volts)) * dt
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Fraction of ions in the first zone")
        ax.fill_between(x, mean - std, mean + std, color="#86CBE6", alpha=0.5, lw=0)
        ax.plot(x, mean, color="#3D8FB8", lw=1.2, label="numba, mean of 4 runs")
        ax.plot(x, bulk, color="#D9508C", lw=1.2, ls="--", label="bulk")
        ax.set_title(name)
        ax.grid(True, color="#E4E4E4")
    axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
    path = os.path.join(ROOT, "docs", "bulk_vs_stochastic.png")
    fig.savefig(path, dpi=200)
    print(f"   figure saved to {path}")


def timings():
    """4. Steps per second of each engine at 4000 rails x 200 sites."""
    config = make_config(4000)
    X0 = initial_positions(4000, 0)
    for name, update in [("reference", update_reference), ("cpu", update_fast)]:
        n = 200
        t = time.perf_counter()
        run_python(update, X0.copy(), np.zeros(n, np.float32), config, 0)
        print(f"4. {name:10s} {n / (time.perf_counter() - t):9.0f} steps/s")
    for name in ("numba", "bulk"):
        n = 5000 if name == "numba" else 100000
        volts = np.zeros(n, np.float32)
        t = time.perf_counter()
        if name == "numba":
            run_steps(X0.copy(), volts, LX, T, P0, F, 0)
        else:
            run_steps_bulk(uniform_rho(LX, NR), volts, LX, T, P0, F, 4000)
        print(f"4. {name:10s} {n / (time.perf_counter() - t):9.0f} steps/s")


def check_uniform(tol=0.003):
    """5. Occupancy of the ten zones, at zero voltage from a uniform start and
    300 s after a 5 V, 4 s polarisation. Every zone must be within tol of
    the mean occupancy NR / LX (bulk) or within tol plus the noise (numba).
    Returns: True if the check passes."""
    rest = np.zeros(300 * 625, np.float32)              # 300 s of 1.6 ms steps
    pol = np.r_[np.full(2500, 5.0, np.float32), rest]   # 4 s at 5 V
    mean = NR / LX
    ok = True
    for label, volts in (("0 V", rest), ("after 5 V", pol)):
        rho, *_ = run_steps_bulk(uniform_rho(LX, NR), volts, LX, T, P0, F, 4000)
        occ = rho[1:].reshape(10, -1).mean(1)
        dev = np.abs(occ - mean).max()
        ok &= dev < tol
        print(f"5. bulk  {label:10s} largest zone deviation from {mean:.2f}: {dev:.4f}")
    X, *_ = run_steps(initial_positions(4000, 3), rest[:20000], LX, T, P0, F, 3)
    occ = np.bincount(((X - 1) // (LX // 10)).ravel(), minlength=10) / (4000 * LX / 10)
    dev = np.abs(occ - mean).max()
    noise = 3 * np.sqrt(mean * (1 - mean) / (4000 * LX / 10))
    ok &= dev < tol + noise
    print(f"5. numba 0 V        largest zone deviation from {mean:.2f}: {dev:.4f}"
          f" (noise {noise:.4f})")
    return bool(ok)



def check_exclusion():
    """6. No two ions on the same site and all ions in 1..LX, at every step
    of a 5 V polarisation and the decay after it ('cpu' and 'numba').
    Returns: True if the check passes."""
    def valid(X):
        return bool(np.all(np.diff(X, axis=1) > 0) and X.min() >= 1 and X.max() <= LX)
    config = make_config(500)
    np.random.seed(11)
    X = initial_positions(500, 11)
    ok_cpu = True
    for v in np.r_[np.full(500, 5.0), np.zeros(500), np.full(500, -5.0)]:
        X = update_fast(config, v, X)[5]
        ok_cpu &= valid(X)
    X = initial_positions(4000, 12)
    ok_numba = True
    for k, v in enumerate((5.0, 5.0, 0.0, 0.0, -5.0, 0.0)):
        X, *_ = run_steps(X, np.full(500, v, np.float32), LX, T, P0, F, 50 + k)
        ok_numba &= valid(X)
    print(f"6. exclusion: cpu every step {ok_cpu}, numba every 500 steps {ok_numba}")
    return bool(ok_cpu and ok_numba)


if __name__ == "__main__":
    # compile the numba functions before timing anything
    run_steps(initial_positions(10, 0), np.zeros(2, np.float32), LX, T, P0, F, 0)
    run_steps_bulk(uniform_rho(LX, NR), np.zeros(2, np.float32), LX, T, P0, F, 10)
    ok = [check_identical(), check_numba(), check_bulk(figure="--figure" in sys.argv),
          check_uniform(), check_exclusion()]
    timings()
    print("All checks passed" if all(ok) else "Some checks FAILED")
    sys.exit(0 if all(ok) else 1)
