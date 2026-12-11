# deflated_continuation
This is the project for deflated continuation and building skeleton of a bifurcation diagram for a large stationary nonlinear system. This skeleton is then used to identify bifurcation points by an eigenvalue solver.

For symmetric KS1D, see [adding a periodic branch to an existing stationary diagram](source/models/KS_1D/periodic_diagram.md).
To collect initial guesses directly from a time simulation instead, see
[running and monitoring a fixed-parameter KS1D trajectory](source/models/KS_1D/trajectory.md).

## C++ Formatting

The root `.clang-format` matches `source/contrib/scfd/.clang-format`.
Use clang-format 21 for consistent results:

```bash
make format
make format-check
```

Set `CLANG_FORMAT=/path/to/clang-format-21` to select the executable. These commands
format project-owned tracked and non-ignored new C/C++ and CUDA files, excluding
vendor/submodule code, generated data, and frozen `source/time_stepper/legacy/`.
The formatting command normalizes source line endings to LF.
