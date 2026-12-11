"""Use a moving KS trajectory, then rediscover the known N=24 cycle at lambda=68."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from plot_scripts.ks1d_trajectory import frames
from scripts.run_ks1d_periodic_deflation import prepare, resume


def check(tmp, trajectory, worker):
    env = dict(os.environ, OMP_NUM_THREADS="1")
    run = tmp / "trajectory"
    seed = tmp / "seed.txt"
    # Independent LSODA seed at a maximum of mode 1 (ks1d_orbit_support.h).
    np.savetxt(seed, [3.4713118913, -3.0269991860, 52.9326530721, 4.7307271608,
                      -3.2242998383, 15.8220336620, 1.7723260826, -.7814574934,
                      1.8946420033, .3659630652, -.1943024199])
    subprocess.run([trajectory, "--lambda", "68", "--grid", "24", "--dt", ".00002",
                    "--initial", seed, "--end", ".06", "--sample-dt", ".0001", "--out", run], env=env, check=True)
    _, _, rows = frames(run)
    np.savetxt(seed, rows[-1, 1:], fmt="%.17g")
    try:
        prepare(run, seed, 2)
    except ValueError as error:
        assert "no later trajectory" in str(error)
    else:
        raise AssertionError("A final snapshot cannot supply a return")
    np.savetxt(seed, rows[100, 1:], fmt="%.17g")
    cfg = prepare(run, seed, 2)
    assert len(cfg["seeds"]) == 2 and cfg["seeds"][0]["time"] == rows[100, 0]
    # Replay the near-exact supplied seed: it must now see the verified exclusion.
    cfg["seeds"][1] = cfg["seeds"][0]
    subprocess.run([worker], input=json.dumps(cfg), text=True, cwd=tmp, env=env, check=True)
    report = json.loads((tmp / "discovery.json").read_text())
    assert report["status"] == "complete" and report["branches"] == []
    assert [a["active_before"] for a in report["attempts"]] == [0, 1]
    assert report["symmetry_actions"] == ["identity", "sine_half_period_shift"]
    assert report["active_exclusions"] == 1
    image, = report["symmetry_images"]
    assert image["status"] == "no_oriented_crossing" and image["root_index"] == 0
    orbit, = report["orbits"]
    assert abs(orbit["period"] - .015153690425) < 1e-8
    assert np.loadtxt(tmp / orbit["file"]).shape == (11,)
    (tmp / "input.json").write_text(json.dumps(cfg))
    def histories(path):
        return [json.loads(line) for line in (path / "newton_history.jsonl").read_text().splitlines()]
    fresh = histories(tmp)
    assert [r["solver"] for r in fresh] == ["ordinary", "deflated"]
    assert fresh[0]["converged"] and not fresh[1]["converged"]
    assert all("initial_residual" in r and isinstance(r["update_residuals"], list) for r in fresh)
    resumed = resume(tmp, 1)
    assert resumed["seeds"][0]["time"] not in resumed["previous_seed_times"]
    second = tmp / "pass2"
    second.mkdir()
    (second / "input.json").write_text(json.dumps(resumed))
    subprocess.run([worker], input=json.dumps(resumed), text=True, cwd=second, env=env, check=True)
    result = json.loads((second / "discovery.json").read_text())
    assert result["restored"] == 1 and result["attempts"][0]["active_before"] == 1 and not result["branches"]
    assert (second / orbit["file"]).read_bytes() == (tmp / orbit["file"]).read_bytes()
    restored, attempted = histories(second)
    assert restored["operation"] == "restore" and restored["converged"]
    assert attempted["operation"] == "discovery" and attempted["solver"] == "deflated"
    third = resume(second, 1)
    assert set(third["previous_seed_times"]) == {cfg["seeds"][0]["time"], resumed["seeds"][0]["time"]}
    assert third["seeds"][0]["time"] not in third["previous_seed_times"]
    bad = tmp / "wrong-period"
    bad.mkdir()
    resumed["known_orbits"][0]["period"] *= 1.1
    fail = subprocess.run([worker], input=json.dumps(resumed), text=True, cwd=bad, env=env)
    assert fail.returncode != 0 and not json.loads((bad / "discovery.json").read_text())["attempts"]
    assert [r["operation"] for r in histories(bad)] == ["restore"]
    subprocess.run([sys.executable, ROOT / "plot_scripts/ks1d_periodic_orbits.py", tmp, "--samples", "40"],
                   env=dict(env, BUILD_DIR=str(trajectory.parent), MPLCONFIGDIR=str(tmp / "mpl")), check=True)
    for name in ("phase_space", "space_time"):
        assert (tmp / "figures" / f"{name}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    print("Fixed-knot KS1D: known period recovered, second guess used deflation, no branch launched")


def check_half_shift(tmp, worker):
    """Three independently converged legacy crossings on one fixed N=32 section."""
    data = json.loads((Path(__file__).parent / "fixtures/half_shift_crossings.json").read_text())
    partner = data["known_orbits"][2]
    data.update(mode="fixed-knot", seeds=[dict(state=partner["state"], period=partner["period"], time=0, distance=0)])
    subprocess.run([worker], input=json.dumps(data), text=True, cwd=tmp, check=True,
                   env=dict(os.environ, OMP_NUM_THREADS="1"))
    report = json.loads((tmp / "discovery.json").read_text())
    assert report["status"] == "complete" and len(report["orbits"]) == report["restored"] == 2
    assert [r["root_index"] for r in report["restored_sources"]] == [0, 1, 0]
    added, same = report["symmetry_images"]
    assert (added["status"], same["status"]) == ("added_exclusion", "same_exclusion")
    assert abs(added["flight_time"] / partner["period"] - .5473) < 1e-4
    attempt, = report["attempts"]
    assert attempt["active_before"] == report["active_exclusions"] == 3
    assert attempt["outcome"] == "correction_failed"
    history = [json.loads(line) for line in (tmp / "newton_history.jsonl").read_text().splitlines()]
    assert history[-1]["solver"] == "deflated" and not history[-1]["update_residuals"]
    assert sum(h["operation"] == "symmetry_image" and h["converged"] for h in history) == 2


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        check(Path(directory), *(Path(arg).resolve() for arg in sys.argv[1:]))
    with tempfile.TemporaryDirectory() as directory:
        check_half_shift(Path(directory), Path(sys.argv[2]).resolve())
