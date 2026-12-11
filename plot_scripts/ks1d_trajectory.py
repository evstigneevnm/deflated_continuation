#!/usr/bin/env python3
"""Monitor or extract full states from a symmetric KS1D physical-time trajectory."""
import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


def frames(run):
    status = json.loads((run / "status.json").read_text())
    if status["status"] == "failed" and not (run / "frames.bin").exists():
        raise ValueError(status.get("error", "integration failed before sampling"))
    meta = json.loads((run / "trajectory.json").read_text())
    if (meta["format"], meta["version"]) != ("ks1d_odd_fourier_trajectory", 1):
        raise ValueError("Unsupported trajectory format")
    n = meta["grid"]
    if n < 8 or n % 2 or meta["dtype"] not in ("<f8", ">f8"):
        raise ValueError("Invalid grid or frame encoding")
    path = run / "frames.bin"
    count, partial = divmod(path.stat().st_size, 8 * (n // 2))
    if status["status"] == "complete" and (partial or count != status["frames"] or not count):
        raise ValueError("Completed trajectory length does not match its status")
    if not count:
        raise FileNotFoundError("Waiting for the first complete frame")
    # Ignore an in-flight trailing record. A subsequent refresh maps the new length.
    return meta, status, np.memmap(path, dtype=meta["dtype"], mode="r", shape=(count, n // 2))


def visible_rows(data, window, limit):
    t = data[:, 0]
    start = int(t.searchsorted(t[-1] - window)) if window is not None else 0
    indices = np.linspace(start, len(t) - 1, num=min(len(t) - start, limit), dtype=np.intp)
    return data[indices]


def physical_field(coefficients, n, points=None):
    """Evaluate the same Fourier polynomial on the original or a finer display grid."""
    spectrum = np.zeros((len(coefficients), n // 2 + 1), dtype=complex)
    spectrum[:, 1:-1] = 1j * coefficients
    if points is None or points == n:
        return np.fft.irfft(spectrum, n=n, axis=1)
    if points < n:
        raise ValueError("Display grid must be at least as large as the simulation grid")
    return np.fft.irfft(spectrum, n=points, axis=1) * (points / n)


def draw(fig, rows, meta, status, count):
    fig.clear()
    t, im = rows[:, 0], rows[:, 1:]
    n = meta["grid"]
    x = np.arange(n) * (2 * np.pi / n)
    u = physical_field(im, n)
    rms = np.linalg.norm(im, axis=1) * (np.sqrt(2.) / n)
    grid = fig.add_gridspec(2, 2, width_ratios=(1.35, 1))
    field, profile = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    norm, phase = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    # Explicit time edges keep an off-cadence final sample at its actual time.
    edges = np.r_[t[0], t[:-1] + np.diff(t) / 2, t[-1]] if len(t) > 1 else np.array([t[0], t[0]+meta["sample_dt"]])
    bound = max(float(np.max(np.abs(u))), 1e-14)
    dx = 2*np.pi/n
    mesh = field.pcolormesh(edges, np.arange(n + 1)*dx-dx/2, u.T, cmap="RdBu_r", vmin=-bound, vmax=bound,
                            shading="flat", rasterized=True)
    fig.colorbar(mesh, ax=field, label="u(x,t)")
    field.set(title="Space-time field", xlabel="Physical time", ylabel="x")
    profile.plot(np.r_[x, 2*np.pi], np.r_[u[-1], u[-1, 0]], color="#087e78")
    profile.set(title=f"Latest field at t = {t[-1]:.7g}", xlabel="x", ylabel="u(x,t)", xlim=(0, 2*np.pi))
    norm.plot(t, rms, color="#ab4934")
    norm.set(title="Spatial RMS", ylabel=r"$\sqrt{\langle u^2\rangle_x}$", xlabel="Physical time")
    phase.plot(im[:, 0], im[:, 1], linewidth=.8, color="#45688d")
    phase.scatter(im[-1, 0], im[-1, 1], s=22, color="#ab4934", zorder=3)
    phase.set(title="Fourier phase portrait", xlabel="Im FFT mode 1", ylabel="Im FFT mode 2")
    for ax in (profile, norm, phase):
        ax.grid(alpha=.22)
    fig.suptitle(f"Symmetric KS1D    N={n}    λ={meta['lambda']:.8g}    "
                 f"{status['status']}    {count} saved states", fontsize=13)


def render(args):
    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(10.8, 6.8), constrained_layout=True)
    if args.show:
        plt.show(block=False)
    previous = None
    waiting_since = time.monotonic()
    output = args.run / "trajectory.png"
    try:
        while True:
            try:
                meta, status, data = frames(args.run)
            except FileNotFoundError:
                if not args.watch or time.monotonic() - waiting_since > 60:
                    raise
            else:
                key = len(data), status["status"]
                if key != previous:
                    draw(fig, visible_rows(data, args.window, args.max_frames), meta, status, len(data))
                    with tempfile.TemporaryDirectory(dir=args.run) as tmp:
                        image = Path(tmp) / output.name
                        fig.savefig(image, dpi=125)
                        image.replace(output)
                    if args.show:
                        fig.canvas.draw_idle()
                    print(f"{status['status']}: t={data[-1, 0]:.10g}/{meta['end']:g}  "
                          f"frames={len(data)}  {output}", flush=True)
                    previous = key
                del data
                if status["status"] == "failed":
                    raise ValueError(status["error"])
                if not args.watch or status["status"] == "complete":
                    if args.show:
                        plt.show(block=True)
                    break
            if args.show:
                if not plt.fignum_exists(fig.number):
                    break
                plt.pause(args.refresh)
            else:
                time.sleep(args.refresh)
    finally:
        plt.close(fig)


def extract(args):
    _, _, data = frames(args.run)
    times = data[:, 0]
    if not times[0] <= args.at <= times[-1]:
        raise ValueError(f"Requested time outside saved interval [{times[0]}, {times[-1]}]")
    i = int(times.searchsorted(args.at))
    if i > 0 and args.at - times[i-1] <= times[i] - args.at:
        i -= 1
    with args.output.open("x") as stream:
        np.savetxt(stream, data[i, 1:], fmt="%.17g")
    print(f"Extracted frame {i}, physical t={times[i]:.17g}, to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    plot = sub.add_parser("plot", help="Render the field, RMS and Fourier phase portrait")
    plot.add_argument("run", type=Path)
    plot.add_argument("--watch", action="store_true", help="Refresh trajectory.png until the run finishes (Ctrl-C to detach)")
    plot.add_argument("--show", action="store_true", help="Also open a GUI window (requires a graphical backend)")
    plot.add_argument("--refresh", type=float, default=2., help="Live refresh interval in seconds")
    plot.add_argument("--window", type=float, help="Display only the last W physical time units")
    plot.add_argument("--max-frames", type=int, default=1200, help="Limit plotted frames; raw data stays at full resolution")
    ext = sub.add_parser("extract", help="Export the nearest saved state in the KS1D initial-state format")
    ext.add_argument("run", type=Path)
    ext.add_argument("--at", type=float, required=True)
    ext.add_argument("--output", type=Path, required=True, help="New text file (one coefficient per line)")
    args = parser.parse_args()
    try:
        if args.action == "plot":
            if args.max_frames < 2 or not math.isfinite(args.refresh) or args.refresh <= 0 or (
                    args.window is not None and not 0 < args.window < math.inf):
                raise ValueError("Invalid plotting interval or frame limit")
            render(args)
        else:
            extract(args)
    except (OSError, KeyError, ValueError) as err:
        parser.exit(1, f"KS1D trajectory: {err}\n")
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
