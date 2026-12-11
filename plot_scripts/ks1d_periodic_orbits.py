#!/usr/bin/env python3
"""Replay and visualize the cycles saved by symmetric KS1D fixed-knot discovery."""
import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ks1d_trajectory import frames, physical_field

ROOT = Path(__file__).resolve().parents[1]


def replay(run, tmp, cfg, orbit, samples, modes, points):
    idx, period = orbit["index"], orbit["period"]
    if not math.isfinite(period) or period <= 0:
        raise ValueError(f"Orbit {idx}: invalid period {period}")
    path = tmp / f"orbit-{idx}"
    # Match the independent closure check: use the same physical RHS at h/4.
    cmd = ["bash", ROOT / "scripts/run_ks1d_trajectory.sh",
           "--grid", str(cfg["grid"]), "--lambda", str(cfg["at"]), "--a", str(cfg["a"]),
           "--b", str(cfg["b"]), "--dt", str(cfg["dt"] / 4), "--end", str(period),
           "--sample-dt", str(period / samples), "--initial", run / orbit["file"], "--out", path]
    subprocess.run(cmd, check=True)
    _, status, data = frames(path)
    if status["status"] != "complete" or data[0, 0] != 0 or data[-1, 0] != period:
        raise ValueError(f"Orbit {idx}: replay did not cover the recorded period")
    q = data[:, 1:]
    error = float(np.linalg.norm(q[-1] - q[0]))
    print(f"Orbit {idx}: T={period:.12g}, coefficient closure ||q(T)-q(0)||_2={error:.3e}", flush=True)
    return dict(index=idx, period=period, closure=error, time=data[:, 0].copy(),
                phase=q[:, np.asarray(modes)-1].copy(), field=physical_field(q, cfg["grid"], points))


def plot_phase(orbits, modes, title, path):
    fig = plt.figure(figsize=(11, 5))
    fig.subplots_adjust(left=.075, right=.93, bottom=.13, top=.80, wspace=.12)
    left = fig.add_subplot(121)
    right = fig.add_subplot(122, projection="3d")
    for orbit in orbits:
        x, y, z = orbit["phase"].T
        line, = left.plot(x, y, lw=1.5, label=f"Orbit {orbit['index']}")
        color = line.get_color()
        left.plot(x[0], y[0], "o", color=color, ms=5)
        right.plot(x, y, z, color=color, lw=1.3)
        right.scatter(x[0], y[0], z[0], color=color, s=18, depthshade=False)
    labels = [rf"$\mathrm{{Im}}\,\hat u_{{{k}}}$" for k in modes]
    left.set(xlabel=labels[0], ylabel=labels[1], title="Two-mode projection")
    left.set_aspect("equal", adjustable="datalim")
    left.legend()
    left.grid(alpha=.22)
    right.set(xlabel=labels[0], ylabel=labels[1], zlabel=labels[2], title="Three-mode projection")
    fig.suptitle(f"{title}\nFourier phase space  |  dots mark the saved section crossings")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_fields(orbits, title, path):
    cols = min(3, len(orbits))
    rows = math.ceil(len(orbits) / cols)
    fig, axes = plt.subplots(rows, cols, squeeze=False, figsize=(3.8*cols+1, 3.5*rows+0.7),
                             constrained_layout=True)
    bound = max(float(np.max(np.abs(o["field"]))) for o in orbits) or 1.
    for ax, orbit in zip(axes.flat, orbits):
        u, t = orbit["field"], orbit["time"]
        x = np.linspace(0, 2*np.pi, u.shape[1]+1)
        # Repeat x=0 at the periodic seam, but never substitute the first state for the last.
        mesh = ax.pcolormesh(x, t, np.column_stack((u, u[:, 0])), shading="nearest",
                             cmap="RdBu_r", vmin=-bound, vmax=bound, rasterized=True)
        ax.set(xlabel="Position x", ylabel="Physical time t", xlim=(0, 2*np.pi), ylim=(0, t[-1]),
               title=f"Orbit {orbit['index']}   |   T = {orbit['period']:.9g}")
        ax.set_xticks([0, np.pi, 2*np.pi], ["0", r"$\pi$", r"$2\pi$"])
    for ax in list(axes.flat)[len(orbits):]:
        ax.set_visible(False)
    fig.colorbar(mesh, ax=list(axes.flat)[:len(orbits)], label="u(x,t)", shrink=.88)
    fig.suptitle(f"{title}\nPhysical field over one period")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="directory containing discovery.json, input.json and saved crossings")
    parser.add_argument("--out", type=Path, help="figure directory (default: RUN/figures)")
    parser.add_argument("--orbits", nargs="+", type=int, help="select catalog indices (default: all)")
    parser.add_argument("--modes", type=int, nargs=3, default=(1, 2, 3), metavar=("K1", "K2", "K3"),
                        help="distinct positive Fourier mode numbers for phase projections (default: 1 2 3)")
    parser.add_argument("--samples", type=int, default=400, help="sampling intervals per period (default: 400)")
    args = parser.parse_args()
    run = args.run.resolve()
    try:
        cfg = json.loads((run / "input.json").read_text())
        report = json.loads((run / "discovery.json").read_text())
        if cfg["mode"] != "fixed-knot" or report["mode"] != "fixed-knot" or cfg["at"] != report["parameter"]:
            raise ValueError("Expected fixed-knot discovery records at a common parameter")
        n = cfg["grid"]
        if args.samples < 8 or len(set(args.modes)) != 3 or not all(0 < k < n//2 for k in args.modes):
            raise ValueError(f"Use at least eight intervals and three distinct modes in [1, {n//2-1}]")
        catalog = {o["index"]: o for o in report["orbits"]}
        ids = args.orbits or list(catalog)
        if not ids or len(set(ids)) != len(ids) or set(ids) - catalog.keys():
            raise ValueError(f"Select distinct saved orbit indices from {list(catalog)}")
        out = args.out or run / "figures"
        out.mkdir(parents=True, exist_ok=True)
        # Page larger catalogs to keep figures legible and replay storage bounded.
        for start in range(0, len(ids), 6):
            with tempfile.TemporaryDirectory() as tmp:
                orbits = [replay(run, Path(tmp), cfg, catalog[i], args.samples, args.modes, max(256, n))
                          for i in ids[start:start+6]]
            title = rf"Symmetric KS1D   |   $\lambda={cfg['at']:.9g}$   |   $N={n}$"
            suffix = "" if len(ids) <= 6 else f"-{start//6+1}"
            phase, field = out / f"phase_space{suffix}.png", out / f"space_time{suffix}.png"
            plot_phase(orbits, args.modes, title, phase)
            plot_fields(orbits, title, field)
            print(phase, field, sep="\n")
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as err:
        parser.exit(1, f"KS1D orbit visualization: {err}\n")


if __name__ == "__main__":
    main()
