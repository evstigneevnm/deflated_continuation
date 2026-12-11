"""Exercise both launcher modes against a real stationary archive, not a scalar fixture."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]


def stationary_bytes(project):
    return {p.relative_to(project): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in project.rglob("*") if p.is_file() and p.relative_to(project).parts[0] != "periodic"}


def check(directory, stationary, worker):
    project = directory / "stationary"
    config = directory / "config.json"
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg")

    def call(*command, expect=0):
        result = subprocess.run(command, env=env, cwd=ROOT, capture_output=True, text=True)
        if result.returncode != expect:
            raise RuntimeError(f"{command} exited {result.returncode}:\n{result.stdout}{result.stderr}")
        return result

    call(sys.executable, "scripts/write_ks1d_ci_config.py", config, project, "--grid-size", "24",
         "--knots", "67.999", "68", "68.001", "--analytical-max-parameter-step", ".00025")
    call(stationary, config, "--seed-zero", "68", "--continue-seed-only", "--quiet")
    before = stationary_bytes(project)
    assert Path("bifurcation_diagram.dat") in before and Path("0/1") in before
    launcher = [sys.executable, "scripts/ks1d_bd.py"]
    discover = launcher + ["periodic", "discover", "--config", config, "--worker", worker]
    bad = call(*discover, "--at", "67.9999", expect=1)
    assert "not a saved state" in bad.stderr
    runs = project / "periodic/runs"
    assert not list(runs.glob("*/manifest.json"))
    capped = directory / "short-search.json"
    settings = json.loads(config.read_text())
    settings["periodic_orbit"] = {"warmup": .0002, "search_time": .0001}
    capped.write_text(json.dumps(settings))
    bad = call(*launcher, "periodic", "discover", "--config", capped, "--worker", worker, "--at", "68", expect=1)
    assert "No consecutive oriented recurrence" in bad.stderr
    assert not list(runs.glob("*/manifest.json"))
    assert stationary_bytes(project) == before
    call(*discover, "--at", "68")
    manifests = list(runs.glob("*/manifest.json"))
    assert len(manifests) == 1
    run = manifests[0].parent
    report = json.loads((run / "discovery.json").read_text())
    assert report["source"] == dict(curve=0, point=0, parameter=68., file="0/1")
    assert report["stability_source"] == "analytical_zero"
    assert report["status"] == "complete" and report["crossings"] >= 2 and len(report["branches"]) == 1
    archive = json.loads((run / report["branches"][0]).read_text())
    arms = archive["segments"]
    assert [arm["endpoint"] for arm in arms] == ["boundary_min", "boundary_max"]
    assert [arm["points"][-1]["parameter"] for arm in arms] == [67.999, 68.001]
    for arm in arms:
        anchor = arm["points"][0]
        assert anchor["parameter"] == 68. and abs(anchor["period"] - .015153690425) < 1e-9
        assert all(point["verified"] and point["closure_error"] < 1e-7 for point in arm["points"])
    assert stationary_bytes(project) == before
    # Separate process. Plotting consumes scalar archives; it is not given a numerical worker.
    call(*launcher, "plot", "--config", config, "--run", run.name, "--envelope")
    assert (run / "mixed_bd.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert stationary_bytes(project) == before
    print(f"KS1D mixed BD: {len(before)} stationary files unchanged, period {anchor['period']:.11g}, "
          f"both endpoints verified; rendered {run / 'mixed_bd.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stationary", type=Path)
    parser.add_argument("worker", type=Path)
    parser.add_argument("--output", type=Path, help="Keep results in a new directory (default: temporary)")
    args = parser.parse_args()
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        check(args.output.resolve(), args.stationary.resolve(), args.worker.resolve())
    else:
        with tempfile.TemporaryDirectory() as root:
            check(Path(root), args.stationary.resolve(), args.worker.resolve())
