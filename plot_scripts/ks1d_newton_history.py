#!/usr/bin/env python3
"""Plot recorded fixed-knot Newton residuals without rerunning the solver."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, help="default: RUN/newton_history.png")
    args = parser.parse_args()
    path = args.run / "newton_history.jsonl"
    if not path.is_file():
        parser.error(f"No recorded Newton histories in {args.run}")
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not records:
        parser.error("No completed solve to plot yet")
    groups = sorted({(r["operation"], r["solver"]) for r in records})
    fig, axes = plt.subplots(len(groups), 1, squeeze=False, figsize=(8, 3.4*len(groups)), constrained_layout=True)
    for (operation, solver), ax in zip(groups, axes[:, 0]):
        group = [r for r in records if (r["operation"], r["solver"]) == (operation, solver)]
        missing = 0
        for r in group:
            y = np.array([r["initial_residual"], *r["update_residuals"]], dtype=float)
            y[~(y > 0)] = np.nan  # Do not invent positive norms or substitute zeros for missing samples.
            if not np.isfinite(y).any():
                missing += 1
                continue
            index = r["attempt"] if operation == "discovery" else r.get("source_index", r.get("root_index"))
            label = f"#{index} " + (
                "converged" if r["converged"] else "failed")
            ax.plot(np.arange(len(y)), y, ".-" if r["converged"] else ".--", label=label)
        ax.axhline(group[0]["tolerance"], color="0.35", lw=.9, ls=":", label="Newton tolerance")
        ax.set(yscale="log", xlabel="Newton update (0 = initial)", ylabel="Assessed residual",
               title=f"{operation.capitalize()}: {solver} Newton ({len(group)} solves"
                     + (f", {missing} without positive samples)" if missing else ")"))
        ax.grid(alpha=.22)
        if len(group) <= 10:
            ax.legend(fontsize="small", ncol=2)
    out = args.out or args.run / "newton_history.png"
    fig.savefig(out, dpi=145)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
