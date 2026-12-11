"""Short CPU trajectory, dense sampling, plotting and snapshot round-trip regression."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "plot_scripts"))
import ks1d_trajectory as trajectory


def check(executable, root):
    env = dict(os.environ, OMP_NUM_THREADS="1", MPLBACKEND="Agg", MPLCONFIGDIR=str(root / "mpl"))

    def call(*args, expected=0):
        r = subprocess.run(args, env=env, text=True, capture_output=True, timeout=60)
        assert r.returncode == expected, (r.returncode, r.stdout, r.stderr)

    # For a=0, Im FFT mode 1 grows as exp((lambda-b)t); the physical field is a sine.
    n = 16
    initial = root / "initial.txt"
    np.savetxt(initial, [-n / 2] + [0.] * (n // 2 - 2))
    run = root / "linear"
    common = [executable, "--grid", str(n), "--lambda", "5", "--a", "0", "--dt", ".04",
              "--end", ".113", "--sample-dt", ".017"]
    call(*common, "--initial", initial, "--out", run)
    meta, status, data = trajectory.frames(run)
    assert status["status"] == "complete" and status["final_time"] == .113 and status["steps"] == 3
    expected_times = np.r_[np.arange(7) * .017, .113]
    np.testing.assert_array_equal(data[:, 0], expected_times)
    np.testing.assert_allclose(data[:, 1], -n / 2 * np.exp(expected_times), rtol=2e-9)
    np.testing.assert_array_equal(data[:, 2:], 0.)
    field = trajectory.physical_field(data[:, 1:], n)
    np.testing.assert_allclose(field[0], np.sin(2*np.pi*np.arange(n)/n), atol=1e-14)
    fine = trajectory.physical_field(data[:, 1:], n, 4*n)
    np.testing.assert_allclose(fine[0], np.sin(2*np.pi*np.arange(4*n)/(4*n)), atol=1e-14)
    np.testing.assert_allclose(fine[:, ::4], field, atol=1e-14)
    call(*common, "--out", run, expected=1)
    tool = [sys.executable, ROOT / "plot_scripts/ks1d_trajectory.py"]
    call(*tool, "plot", run, "--watch", "--max-frames", "4", "--window", ".06")
    assert (run / "trajectory.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    snapshot = root / "extracted.txt"
    call(*tool, "extract", run, "--at", ".0511", "--output", snapshot)
    np.testing.assert_array_equal(np.loadtxt(snapshot), data[3, 1:])
    call(*common, "--initial", snapshot, "--out", root / "restart")
    _, _, replay = trajectory.frames(root / "restart")
    np.testing.assert_array_equal(replay[0, 1:], data[3, 1:])
    np.testing.assert_allclose(replay[-1, 1], -n/2 * np.exp(.051 + .113), rtol=2e-9)

    # A running reader ignores a partial frame. Completed archives must not accept one.
    failing = root / "capped"
    call(*common, "--initial", initial, "--out", failing, "--max-steps", "1", expected=1)
    assert trajectory.frames(failing)[1]["status"] == "failed"
    statusfile = failing / "status.json"
    statusfile.write_text(json.dumps({"status": "running"}))
    with (failing / "frames.bin").open("ab") as stream:
        stream.write(b"partial")
    assert len(trajectory.frames(failing)[2]) == 3
    statusfile.write_text(json.dumps({"status": "complete", "frames": 3}))
    try:
        trajectory.frames(failing)
    except ValueError:
        pass
    else:
        raise AssertionError("Incomplete trailing record accepted as a completed run")

    # An independently evaluated physical-space nonlinear term fixes both FFT scaling and RHS sign.
    nonlinear = root / "nonlinear"
    h = 1e-7
    call(executable, "--grid", str(n), "--lambda", "12", "--end", str(h), "--dt", str(h),
         "--sample-dt", ".1", "--out", nonlinear)
    _, _, states = trajectory.frames(nonlinear)
    q = states[0, 1:]
    k = np.arange(1, n // 2)
    spectrum = 1j * np.r_[0., q, 0.]
    u = np.fft.irfft(spectrum, n=n)
    ux = np.fft.irfft(1j * np.arange(n//2 + 1) * spectrum, n=n)
    rhs = (12*k**2 - 4*k**4)*q - 24*np.fft.rfft(u*ux).imag[1:-1]
    np.testing.assert_allclose((states[1, 1:]-q)/h, rhs, rtol=.001, atol=1e-5)
    print("KS1D trajectory: linear and nonlinear RHS, dense sample times, snapshot restart and renderer passed")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        check(Path(sys.argv[1]).resolve(), Path(directory))
