"""Build the BTM (FEM membrane) training set of versions A and B: demos + filtered rollouts + soft-E expert demos.

The bimanual_tissue_manipulation counterpart of scripts/build_conditioned_dataset.py. The output directory has one
folder per trajectory, as the dataset loader expects. The .npz files are symlinks to the sources (nothing copied, the
sources are not changed). Every trajectory also gets log_young_modulus.npz (shape (T, 1)), the log of the membrane's
Young's modulus: --demo-young-modulus for the demos, from metadata.json for rollouts and expert demos.

Kept:
    demos (--demo-dir): all, each linked --demo-repeat times (default 1), to weight them up in training;
    rollouts (--rollout-dirs, scripts/collect_rollouts.py): successful and peak p99 strain <= --strain-cap;
    expert demos (--expert-dirs, scripts/record_btm_expert_demos.py, only successful ones are written): peak p99
        strain <= --strain-cap (from the summary.csv next to them), at most --max-expert-per-dir per directory
        (random, --seed).
sources.csv in the output directory lists every trajectory, its source and E.

Example:
    python scripts/build_btm_conditioned_dataset.py \
        --demo-dir data/bimanual_tissue_manipulation_fem_dart_train \
        --rollout-dirs data/bimanual_tissue_manipulation_fem_rollouts/baseline_wide_3.8_380_seed100 \
        --expert-dirs data/bimanual_tissue_manipulation_fem_expert_soft_E/E{3.8,5.4,7.6,11} \
        --out-dir data/bimanual_tissue_manipulation_fem_demos_rollouts_v1
"""

import argparse
import csv
import json

import numpy as np
import pandas as pd

from pathlib import Path


def link_trajectory(source: Path, target: Path, young_modulus: float) -> int:
    target.mkdir()
    for file in sorted(source.iterdir()):
        if file.suffix in (".npz", ".json") and file.name != "log_young_modulus.npz":
            (target / file.name).symlink_to(file.resolve())
    num_steps = len(np.load(source / "time.npz")["arr_0"])
    np.savez_compressed(target / "log_young_modulus.npz", np.full((num_steps, 1), np.log(young_modulus)))
    return num_steps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demo-dir", required=True)
    parser.add_argument("--demo-young-modulus", type=float, default=38.0)
    parser.add_argument("--demo-repeat", type=int, default=1, help="link every demo this many times")
    parser.add_argument("--rollout-dirs", nargs="*", default=[])
    parser.add_argument("--expert-dirs", nargs="*", default=[])
    parser.add_argument("--max-expert-per-dir", type=int, default=60)
    parser.add_argument("--strain-cap", type=float, default=4.555, help="p95 of the FEM baseline's peak p99 strain at E 38")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists. Use a new directory per dataset.")
    out_dir.mkdir(parents=True)
    rng = np.random.default_rng(args.seed)
    rows = []

    def add(source: Path, kind: str, young_modulus: float, **extra):
        name = f"trajectory_{len(rows):04d}"
        steps = link_trajectory(source, out_dir / name, young_modulus)
        rows.append({"name": name, "kind": kind, "source": str(source), "young_modulus": young_modulus, "steps": steps, **extra})

    for _ in range(args.demo_repeat):
        for source in sorted(path for path in Path(args.demo_dir).iterdir() if path.is_dir()):
            add(source, "demo", args.demo_young_modulus)

    for rollout_dir in args.rollout_dirs:
        rollouts = pd.read_csv(Path(rollout_dir) / "rollouts.csv")
        kept = rollouts[rollouts.successful.astype(bool) & (rollouts.peak_tissue_p99_strain <= args.strain_cap)]
        print(f"{rollout_dir}: {len(kept)} of {len(rollouts)} rollouts kept")
        for row in kept.itertuples():
            add(Path(rollout_dir) / row.name, "rollout", float(row.young_modulus), peak_p99_strain=float(row.peak_tissue_p99_strain))

    for expert_dir in args.expert_dirs:
        expert_dir = Path(expert_dir)
        summary = pd.read_csv(expert_dir / "summary.csv").set_index("source")
        candidates = []
        for path in sorted(p for p in expert_dir.iterdir() if p.is_dir()):
            metadata = json.loads((path / "metadata.json").read_text())
            peak = float(summary.loc[metadata["source_trajectory"], "peak_p99_strain"])
            if peak <= args.strain_cap:
                candidates.append((path, float(metadata["scene_kwargs"]["tissue_young_modulus"]), peak))
        chosen = [candidates[i] for i in sorted(rng.permutation(len(candidates))[: args.max_expert_per_dir])]
        print(f"{expert_dir}: {len(chosen)} of {len(candidates)} under the cap kept ({len(summary)} attempts)")
        for path, young_modulus, peak in chosen:
            add(path, "expert", young_modulus, peak_p99_strain=peak)

    with open(out_dir / "sources.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["name", "kind", "source", "young_modulus", "steps", "peak_p99_strain"], restval="")
        writer.writeheader()
        writer.writerows(rows)
    frame = pd.DataFrame(rows)
    print(frame.groupby("kind").agg(trajectories=("name", "size"), steps=("steps", "sum")).to_string())
    print(f"{len(frame)} trajectories, {frame.steps.sum()} steps; demos are {frame[frame.kind == 'demo'].steps.sum() / frame.steps.sum():.1%} of the steps")


if __name__ == "__main__":
    main()
