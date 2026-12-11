#!/usr/bin/env python3
"""Find ordinary symmetric KS1D cycles at one parameter; do not trace branches."""
import argparse
import heapq
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from plot_scripts.ks1d_trajectory import frames


def prepare(run, seed_file, attempts, used=()):
    meta, status, rows = frames(run)
    if status["status"] != "complete":
        raise ValueError("Use a completed trajectory")
    seed = np.loadtxt(seed_file)
    if seed.shape != (rows.shape[1] - 1,) or not np.isfinite(seed).all():
        raise ValueError("Seed must contain one finite value per reduced Fourier mode")
    # Work in chunks; do not materialize a second trajectory to find a snapshot or crossings.
    chunk = max(1, min(4096, 262144 // rows.shape[1]))
    for lo in range(0, len(rows), chunk):
        hits = np.flatnonzero(np.all(rows[lo:lo+chunk, 1:] == seed, axis=1))
        if hits.size:
            i = lo + int(hits[0])
            break
    else:
        raise ValueError("Seed is not an exported frame of this trajectory")
    if i == len(rows) - 1:
        raise ValueError("Select an earlier seed: no later trajectory is available")
    normal = rows[i+1, 1:] - rows[max(0, i-1), 1:]
    speed = np.linalg.norm(normal)
    if not np.isfinite(speed) or not speed > 0:
        raise ValueError("Cannot orient a section at a stationary or invalid snapshot")
    normal /= speed
    previous, t0 = seed, float(rows[i, 0])
    used = set(used)
    best, count = [], 0
    for lo in range(i, len(rows)-1, chunk):
        block = rows[lo:lo+chunk+1]
        g = np.einsum("ij,j->i", block[:, 1:] - seed, normal)
        for j in np.flatnonzero((g[:-1] < 0) & (g[1:] >= 0)):
            hit = block[j] + (-g[j] / (g[j+1]-g[j])) * (block[j+1] - block[j])
            distance = float(np.linalg.norm(hit[1:] - previous))
            period = float(hit[0]) - t0
            if not (math.isfinite(distance) and period > 0):
                raise ValueError("Invalid oriented crossing")
            if t0 in used:
                used.remove(t0)
            else:
                # The original snapshot takes priority only if it has not already been tried.
                item = (count == 0, -distance, count, t0, period, previous)
                if len(best) < attempts:
                    heapq.heappush(best, item)
                else:
                    heapq.heappushpop(best, item)
            previous, t0, count = hit[1:], float(hit[0]), count + 1
    if used:
        raise ValueError("The trajectory no longer contains all previously attempted seed times")
    if not count:
        raise ValueError("No sampled positive return after this seed; use a longer or more finely sampled trajectory")
    if not best:
        raise ValueError("All available return seeds have already been attempted")
    candidates = [dict(state=x.tolist(), time=t, period=T, distance=-d)
                  for _, d, _, t, T, x in sorted(best, reverse=True)]
    h = meta["dt"]
    horizon = max(c["period"] for c in candidates)
    return dict(mode="fixed-knot", grid=meta["grid"], a=meta["a"], b=meta["b"], at=meta["lambda"],
                dt=h, expected_flight=horizon, flight_steps=max(128, math.ceil(8*horizon/h)+8),
                center=seed.tolist(), normal=normal.tolist(), seeds=candidates, crossings=count,
                trajectory=str(run.resolve()), seed_file=str(seed_file.resolve()))


def resume(parent, attempts):
    prior = json.loads((parent / "input.json").read_text())
    report = json.loads((parent / "discovery.json").read_text())
    if (prior["mode"] != "fixed-knot" or report["mode"] != "fixed-knot" or report["status"] != "complete"
            or report["parameter"] != prior["at"] or not report["orbits"]):
        raise ValueError("Resume requires a completed fixed-knot run with a verified catalog")
    times = [s["time"] for s in report["attempts"]]
    if times != [s["time"] for s in prior["seeds"]]:
        raise ValueError("Previous attempt report does not match the saved seed batch")
    used = sorted(set(prior.get("previous_seed_times", [])) | set(times))
    cfg = prepare(Path(prior["trajectory"]), Path(prior["seed_file"]), attempts, used)
    for key in ("grid", "at", "a", "b", "dt", "center", "normal"):
        if cfg[key] != prior[key]:
            raise ValueError(f"Cannot resume: trajectory or section changed ({key})")
    known = []
    for idx, orbit in enumerate(report["orbits"]):
        if orbit["index"] != idx or not 0 < orbit["period"] < math.inf:
            raise ValueError("Invalid catalog index or period")
        x = np.loadtxt(parent / orbit["file"])
        if x.shape != (cfg["grid"] // 2 - 1,) or not np.isfinite(x).all():
            raise ValueError(f"Invalid saved crossing for orbit {idx}")
        known.append(dict(index=idx, period=orbit["period"], state=x.tolist()))
    horizon = max(cfg["expected_flight"], prior["expected_flight"], *(o["period"] for o in known))
    cfg.update(resumed_from=str(parent.resolve()), known_orbits=known, previous_seed_times=used,
               expected_flight=horizon, flight_steps=max(prior["flight_steps"], math.ceil(8*horizon/cfg["dt"])+8))
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--trajectory", type=Path, help="directory containing trajectory.json and frames.bin")
    source.add_argument("--resume", type=Path, help="completed fixed-knot run: restore all exclusions and try unused returns")
    parser.add_argument("--seed", type=Path, help="Fourier snapshot from --trajectory (inherited with --resume)")
    parser.add_argument("--out", type=Path, required=True, help="new directory for inputs, solver log and verified roots")
    parser.add_argument("--attempts", type=int, default=8, help="maximum guesses (1-64): snapshot first, then closest returns")
    parser.add_argument("--prepare-only", action="store_true", help="write the numerical inputs without building or running Newton")
    args = parser.parse_args()
    if not 1 <= args.attempts <= 64:
        parser.error("--attempts must be between 1 and 64")
    out = args.out.resolve()
    if bool(args.trajectory) != bool(args.seed):
        parser.error("Use --trajectory with --seed, or --resume without --seed")
    cfg = resume(args.resume, args.attempts) if args.resume else prepare(args.trajectory, args.seed, args.attempts)
    out.mkdir(parents=True, exist_ok=False)
    input_file = out / "input.json"
    input_file.write_text(json.dumps(cfg, indent=2, allow_nan=False) + "\n")
    print(f"lambda={cfg['at']}, {cfg['crossings']} sampled returns, {len(cfg['seeds'])} guesses, "
          f"{len(cfg.get('known_orbits', []))} orbits to restore; output: {out}", flush=True)
    if args.prepare_only:
        return 0
    build = Path(os.environ.get("BUILD_DIR", ROOT / "build/ks1d_snapshot_deflation")).resolve()
    subprocess.run(["make", "-s", "-C", str(ROOT), "KS1D_periodic_cpu_omp", f"BUILD_DIR={build}"], check=True)
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "1")
    with input_file.open() as inp, (out / "run.log").open("w") as log:
        result = subprocess.run([build / "KS1D_periodic_cpu_omp.bin"], cwd=out, stdin=inp,
                                stdout=log, stderr=subprocess.STDOUT, env=env)
    path = out / "discovery.json"
    if path.exists():
        report = json.loads(path.read_text())
        exclusions = (f", {report['active_exclusions']} active chart exclusions"
                      if "active_exclusions" in report else "")
        print(f"{report['status']}: {len(report.get('orbits', []))} verified orbit class(es) "
              f"({report.get('restored', 0)} restored{exclusions}); {path}")
        if "error" in report:
            print(report["error"], file=sys.stderr)
    else:
        print(f"Solver did not write a report; see {out / 'run.log'}", file=sys.stderr)
    return result.returncode


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
