"""Analyze an existing symmetric KS1D stationary diagram without reopening its writer."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from plot_scripts.plot_bd import read_stability_plot_file


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def project_settings(config):
    cfg = read(config)
    project = Path(cfg["path_to_project"]).resolve(strict=True)
    archive = cfg["bifurcaiton_diagram_file_name"]
    if not isinstance(archive, str) or not archive or Path(archive).name != archive:
        raise ValueError("Expected a stationary archive filename relative to the project")
    dims = cfg["nonlinear_operator"]["discrete_problem_dimensions"]
    if len(dims) != 1 or type(dims[0]) is not int or dims[0] < 6 or dims[0] % 2:
        raise ValueError("Expected one even symmetric KS1D grid size >= 6")
    params = cfg["nonlinear_operator"].get("problem_real_parameters_vector", [])
    a = params[0] if params else 2.
    b = params[1] if len(params) > 1 else 4.
    if not math.isfinite(a) or not math.isfinite(b) or b <= 0:
        raise ValueError("Expected finite KS coefficients and positive fourth-order dissipation")
    if (project / "legend.dat").read_text().split() != ["l2_norm", "mode_1", "mode_2"]:
        raise ValueError("Stationary legend does not match symmetric KS1D")
    # Shortest round-trip representation, with integer coefficients matching legacy IDs.
    discretization = f"N{dims[0]}:odd-R2C:a{number_id(a)}:b{number_id(b)}"
    return cfg, project, dict(grid=dims[0], a=a, b=b, archive=archive, discretization=discretization,
                              high_precision=cfg.get("use_high_precision_reduction", False))


def number_id(value):
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def runs_dir(project):
    runs = project / "periodic" / "runs"
    if runs.resolve() != runs:
        raise ValueError("Periodic output directory must not be a symbolic link")
    return runs


def classified_dimension(project, args):
    sidecar = project / str(args.curve) / "debug_curve_stability_plot.dat"
    if args.seeds == "stationary" or not sidecar.is_file():
        return None
    # Use exact stability samples, never labels extended across a plotted segment.
    records = [r for r in read_stability_plot_file(sidecar)
               if r.source_index == args.point and r.parameter == args.at]
    if not records:
        return None
    if any(r.point_type != "unstable" or r.unstable_real < 0 or r.unstable_complex_pairs < 0
           or r.unstable_dimension <= 0 for r in records) or len({r.unstable_dimension for r in records}) != 1:
        raise ValueError("Selected stationary point is not unambiguously classified as unstable")
    return records[0].unstable_dimension


def discover(args, cfg, project, identity):
    if not (project / identity["archive"]).is_file():
        raise ValueError(f"Missing stationary archive: {project / identity['archive']}")
    worker = args.worker.resolve(strict=True)
    p = args.at
    # The default is deliberately a short local branch, not the entire stationary parameter interval.
    controls = dict(lower=p - .001, upper=p + .001, ds=.001, branch_steps=40, sections=1,
                    warmup=3., search_time=.25, flight_steps=20000, perturbation=.5,
                    dt=min(2e-5, 1. / (identity["b"] * (identity["grid"] // 2 - 1)**4)))
    overrides = cfg.get("periodic_orbit", {})
    if not isinstance(overrides, dict) or set(overrides) - controls.keys():
        raise ValueError(f"Unknown periodic_orbit settings; supported keys: {', '.join(controls)}")
    controls.update(overrides)
    if args.bounds:
        controls["lower"], controls["upper"] = args.bounds
    if not all(type(v) in (int, float) and math.isfinite(v) for v in controls.values()):
        raise ValueError("Expected finite numerical periodic_orbit controls")
    if not controls["lower"] < p < controls["upper"] or min(args.curve, args.point) < 0:
        raise ValueError("Anchor must be interior to the bounds; curve and point must be nonnegative")
    for k in ("ds", "dt", "warmup", "search_time"):
        if controls[k] <= 0:
            raise ValueError(f"{k} must be positive")
    for k in ("sections", "flight_steps", "branch_steps"):
        if type(controls[k]) is not int or not 0 < controls[k] < 2**31:
            raise ValueError(f"{k} must be a positive integer")
    if controls["perturbation"] == 0:
        raise ValueError("Cannot integrate away from an unperturbed equilibrium")
    job = dict(identity, **controls, project=str(project), curve=args.curve, point=args.point, at=p,
               seeds=args.seeds, unstable_dimension=classified_dimension(project, args),
               warmup_steps=math.ceil(controls["warmup"] / controls["dt"]) + 4)
    runs = runs_dir(project)
    runs.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-"), dir=runs))
    write(run / "settings.json", job)
    print(f"Run: {run}", flush=True)
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "1")
    with (run / "run.log").open("x") as log:
        result = subprocess.run([worker], cwd=run, input=json.dumps(job), text=True,
                                stdout=log, stderr=subprocess.STDOUT, env=env)
    if not (run / "discovery.json").is_file():
        raise ValueError(f"Worker exited {result.returncode} without a report; see {run / 'run.log'}")
    report = read(run / "discovery.json")
    if result.returncode or report["status"] != "complete" or not report["branches"]:
        raise ValueError(f"{report.get('error', 'Incomplete discovery')}; see {run / 'run.log'}")
    stationary = dict(project=os.path.relpath(project, run), model="symmetric_KS1D", parameter="lambda",
                      discretization=identity["discretization"], observable="l2_norm", normalization="rms", column="l2_norm")
    write(run / "manifest.json", dict(format="mixed_branch_plot", version=1, stationary=stationary,
                                      periodic=report["branches"]))
    print(f"Verified branches: {len(report['branches'])}. Plot with --run {run.name}")


def plot(args, project, identity):
    runs = runs_dir(project)
    if args.run:
        if args.run in (".", "..") or Path(args.run).name != args.run:
            raise ValueError("--run must be a run ID in the current project")
        run = runs / args.run
    else:
        complete = sorted(path.parent for path in runs.glob("*/manifest.json"))
        if len(complete) != 1:
            raise ValueError(f"Found {len(complete)} published runs. Select one with --run RUN_ID")
        run = complete[0]
    manifest = run / "manifest.json"
    stationary = read(manifest)["stationary"]
    if (run.resolve() != run or (run / stationary["project"]).resolve() != project
            or stationary["discretization"] != identity["discretization"]):
        raise ValueError("Periodic run does not match this project's discretization")
    # A failed render leaves the previous figure intact; never follow an existing output link.
    with tempfile.TemporaryDirectory(dir=run) as directory:
        image = Path(directory) / "mixed_bd.png"
        subprocess.run([sys.executable, ROOT / "plot_scripts/plot_bd.py", "mixed", manifest, "--output",
                        image, *(["--envelope"] if args.envelope else [])], check=True)
        image.replace(run / image.name)
    print(f"Figure: {run / 'mixed_bd.png'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    periodic = commands.add_parser("periodic").add_subparsers(required=True)
    d = periodic.add_parser("discover", help="Generate a seed from an archived equilibrium and trace a verified cycle")
    d.add_argument("--config", type=Path, required=True)
    d.add_argument("--at", type=float, required=True, help="Physical parameter of the saved stationary point")
    d.add_argument("--curve", type=int, default=0, help="Stationary curve index (default: 0)")
    d.add_argument("--point", type=int, default=0, help="Source point index in that curve (default: 0)")
    d.add_argument("--seeds", choices=("unstable-stationary", "stationary"), default="unstable-stationary",
                   help="Require an unstable stationary sample (analytical check for zero), or use a selected equilibrium")
    d.add_argument("--bounds", type=float, nargs=2, metavar=("LOW", "HIGH"))
    d.add_argument("--worker", type=Path, default=ROOT / "build/KS1D_periodic_cpu_omp.bin",
                   help="Periodic executable built by make KS1D_periodic_cpu_omp")
    p = commands.add_parser("plot", help="Render an archived mixed diagram without a solver")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--run", help="Published run ID (optional when there is only one)")
    p.add_argument("--envelope", action="store_true")
    args = parser.parse_args()
    try:
        cfg, project, identity = project_settings(args.config)
        if args.command == "plot":
            plot(args, project, identity)
        else:
            discover(args, cfg, project, identity)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"KS1D diagram: {error}\n")


if __name__ == "__main__":
    main()
