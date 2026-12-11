# Add a periodic branch to a stationary KS1D diagram

Run from the same working directory as the stationary executable: its config's
`path_to_project` retains its existing meaning. Use the original config/grid and
coefficients. No change to the stationary or stability executables is required.

```bash
make KS1D_periodic_cpu_omp
python3 scripts/ks1d_bd.py periodic discover --config project.json --at 68 --curve 0 --point 0
python3 scripts/ks1d_bd.py plot --config project.json --envelope
```

The example assumes curve 0, source point 0 has a **saved stationary state
at exactly 68**. Use `metadata_curve.dat` to select a different saved point.
The point index is not the vector filename. With a custom `BUILD_DIR`, pass
`--worker DIR/KS1D_periodic_cpu_omp.bin` to discovery. The CPU worker uses
OpenMP and FFTW; set `OMP_NUM_THREADS` explicitly for larger grids.

* `--seeds unstable-stationary` (default) requires an exact unstable sample in
  the stationary stability export, or an exact zero equilibrium with a growing
  mode in the discrete physical evolution. `--seeds stationary` accepts a
  user-selected equilibrium without claiming instability. Both check its residual.
* The worker adds a deterministic perturbation `amplitude/k^2` to the saved
  Fourier state, integrates the transient, and looks for consecutive returns to
  the same oriented section. It builds the section layout from the measured
  period, corrects the orbit, and traces both arms with the ordinary production
  continuation driver. Publication requires matching, independent full-period
  closure on a finer mesh, and reaching the two requested boundaries.
* This is one seed search at one knot, not a full deflation sweep, a Hopf branch
  switch, or proof all cycles have been found. A failed search or trace returns
  nonzero and leaves diagnostics, not a published manifest.

The default bounds are `at +/- 0.001`; use `--bounds LOW HIGH` to override.
Existing JSON configs work unchanged. Optional top-level `periodic_orbit`
settings are `sections`, `dt`, `warmup`, `search_time`, `perturbation`,
`flight_steps`, `ds`, `branch_steps`, `lower` and `upper`. Here `dt` is a
physical RK45 timestep; `ds` is an arclength step, not a time interval.

Each invocation creates a new `periodic/runs/RUN_ID/` under the project.
`settings.json`, `discovery.json` and `run.log` identify the source and outcome.
Completed branches publish a `manifest.json` for the mixed plot. When several
runs exist, choose a completed one with `plot --run RUN_ID`. Plotting reads
the stationary scalar exports and the periodic branch JSON, not the Fourier
states or the numerical executable. It writes `mixed_bd.png` inside that run.
