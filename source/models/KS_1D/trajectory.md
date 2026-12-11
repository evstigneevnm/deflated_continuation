# Symmetric KS1D trajectory

This command integrates the odd, zero-mean Fourier system on `[0,2*pi)` in
physical time using NMFD fixed-step RK45 and the KS operator's physical RHS
`-F`. No stationary archive, Newton solver, deflation, or continuation is used.
The first backend is double-precision CPU/OpenMP with FFTW. From the repository
root, run:

```bash
bash scripts/run_ks1d_trajectory.sh --grid 32 --lambda 133.73453694416582 \
    --end 0.5 --sample-dt 0.00025 --out build/ks1d_trajectory/run01
```

The script builds incrementally. Set `CONFIG_FILE` or `BUILD_DIR` to override
the Make defaults used by the launcher; `OMP_NUM_THREADS` defaults to 1 for
these small FFTs. `--out` must be a **new** directory. Run with `--help` for
all controls. Set `--dt` for a timestep refinement study: unlike `--sample-dt`
it changes the integration mesh. Without it, the timestep is chosen from the
linear Fourier scales; it is not an adaptive error or nonlinear stability bound.
Larger grids cost substantially more with explicit RK.

The example is motivated by the [ChaosBook antisymmetric KS example](https://chaosbook.org/version14/chapters/PDEs-2p.pdf#page=3).
In our convention `u_t = -lambda*a*u*u_x - lambda*u_xx - b*u_xxxx`;
rescaling time by `lambda` gives the fourth-derivative coefficient
`nu=b/lambda`. With `b=4` the example gives `nu=0.029910`. An irregular
finite trajectory is not proof of chaos or of a periodic orbit. Discard the
initial transient and check timestep and grid sensitivity before selecting returns.

## Monitor

From another terminal (Python with NumPy and Matplotlib):

```bash
python3 plot_scripts/ks1d_trajectory.py plot build/ks1d_trajectory/run01 --watch
```

This refreshes `trajectory.png` in the run directory and prints the latest
saved physical time. Add `--show` for a live graphical window; the default
works headlessly. Use `--window 0.1` to see just the last 0.1 time units,
or omit `--watch` to render once. Stopping the monitor does not stop the solver.
The four panels show the space-time field, latest spatial profile, spatial RMS,
and the first two Fourier modes. The RMS is that of the physical field, not
the archived stationary coefficient-vector norm. The plot thins long histories
to `--max-frames` for display only.

## Reuse a state

```bash
python3 plot_scripts/ks1d_trajectory.py extract build/ks1d_trajectory/run01 \
    --at 0.25 --output build/ks1d_trajectory/seed.txt
bash scripts/run_ks1d_trajectory.sh --grid 32 --lambda 133.73453694416582 \
    --initial build/ks1d_trajectory/seed.txt --end 0.05 --out build/ks1d_trajectory/from_seed
```

Extraction reports the actual nearest saved time, without interpolation or
overwriting an existing file. A new simulation starts its clock at zero.
An exported state is a candidate for later recurrence search, not a verified
periodic solution. Keep both return times if using a pair to estimate a period.

`trajectory.json` records the discretization, timestep, parameter and file
encoding. `frames.bin` contains rows of `N/2` binary64 numbers: time followed
by the imaginary parts of the unnormalized R2C coefficients for modes
`1..N/2-1` (zero DC and Nyquist). The specified sample times use RK dense
output; the final frame is the accepted state at the prescribed end time.
States stay in backend storage except at initialization and explicit snapshot
output. Only the monitor reconstructs physical fields. `status.json` records
completion or failure; interrupted runs may contain just a prefix, which can
still be inspected. One frame costs `4*N` bytes on disk.

## Fixed-parameter periodic deflation

From the repository root, using the snapshot and completed run above:

```bash
python3 scripts/run_ks1d_periodic_deflation.py \
    --trajectory build/ks1d_trajectory/run01 --seed build/ks1d_trajectory/seed.txt \
    --out build/ks1d_deflation/run01 --attempts 8
```

The launcher inherits the grid, coefficients, parameter and RK45 step from the
trajectory. Use a new output directory. It needs NumPy, not Matplotlib.
`--prepare-only` writes `input.json` for inspection without building or solving.
The snapshot must be an exported frame with later returns in the saved run.

A single oriented plane passes through the snapshot, normal to the local
trajectory chord. The snapshot is the first guess. Further guesses come from
consecutive positive crossings, ranked by Fourier-state return distance.
Coarsely sampled trajectories can miss crossings. Linear interpolation is only
used to seed Newton; the solver locates its own crossings by RK dense output.
This searches for fixed points of the **first** return to that section, not all
possible orbits or higher iterates of the return map.

An empty catalog uses ordinary Newton. Once an orbit passes matching, independent
full-period closure at `dt/4`, and catalog activation, subsequent guesses use
deflated Newton. No continuation runs. Follow `run.log` for per-attempt outcomes.
`discovery.json` reports the number of active exclusions before each attempt,
the outcomes, and verified periods; `orbit-<index>.txt` holds each accepted
Fourier state. A completed search with one orbit does **not** imply that later
guesses found another. A run with no verified orbit exits nonzero.

The archive counts spatial symmetry classes. For each new or restored class,
the worker applies the registered shift by `pi` (negate the odd Fourier modes)
and follows that image to the same oriented section. A distinct verified
crossing becomes another Newton exclusion, not another archived orbit. A
self-equivalent crossing adds no exclusion; a completed one-period search
without an oriented hit adds none either. A failed or truncated image flight
is an error. `symmetry_images` reports these decisions, and
`active_exclusions` counts chart roots, not classes. The shift and resection
use backend vectors only and are not recomputed inside Newton or Krylov.

### Continue discovery at the same parameter

```bash
python3 scripts/run_ks1d_periodic_deflation.py --resume build/ks1d_deflation/run01 \
    --attempts 8 --out build/ks1d_deflation/run02
```

Resume reads a **completed** run and inherits its trajectory, seed, equation
and oriented section. Keep those input files available. It first re-corrects
each saved crossing with ordinary Newton, checks its period, distance from the
archived crossing, matching and independent closure, and activates the
exclusion. A failed verification stops the batch before discovery. When reading
older archives, symmetry partners map to the first verified representative;
`restored_sources` maps old indices to new class indices. The new directory
contains the cumulative representatives and its own
attempt report; it never overwrites the previous run. For another batch,
resume the newest directory. `--attempts` is the maximum number of *additional*
untried returns, excluding previously failed attempts too. It is not a request
to continue the branch in the parameter.

Each completed Newton solve, including failures, restore and symmetry-image corrections, appends
one line to `newton_history.jsonl`. Read it during a run with
`tail -f build/ks1d_deflation/run02/newton_history.jsonl`. To plot it:

```bash
python3 plot_scripts/ks1d_newton_history.py build/ks1d_deflation/run02
```

The history contains the solver kind, seed time or restored root index, active
exclusions, convergence flag, tolerance, initial residual and one native norm
per completed Newton update (not individual backtracking trials). Ordinary
Newton monitors the matching residual; deflated Newton monitors the maximum
of the physical and deflation-weighted residual norms. The final norm on a
failed update can describe the restored best iterate. A `null` norm is
unavailable/nonfinite, not zero: NMFD does not retain the initial norm on some
zero-update exits. A section failure records its section/status instead of a
stale Newton status. Orbit verification and activation are reported separately
in `discovery.json`. Earlier runs without the history file must be replayed to
obtain their original search histories.

## Plot the discovered orbits

```bash
python3 plot_scripts/ks1d_periodic_orbits.py build/ks1d_deflation/run01
```

Using NumPy and Matplotlib, this command writes `figures/phase_space.png` (two-
and three-mode Fourier projections) and `figures/space_time.png` (physical
field over one period, with a shared color scale). Each dot in phase space is
the saved crossing. The script starts RK45 at that crossing, uses the saved
KS parameters and `dt/4`, and reports the measured coefficient-space closure;
it never forces the endpoint back to the initial state. The spatial display
samples the original Fourier polynomial on a finer grid, not a finer simulation.
Neither deflation nor continuation is rerun.

For example, add `--orbits 0 2 --modes 1 3 5 --samples 800 --out build/orbits_02`
to compare two entries without replacing the default plots. Larger catalogs
are split into pages of six orbits.
