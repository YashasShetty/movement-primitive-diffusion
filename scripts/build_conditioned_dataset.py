"""Build a grasp_lift_touch training set from the original demonstrations plus filtered policy rollouts.

The output directory has one folder per trajectory, as the dataset loader expects. The .npz files are symlinks to the
source trajectories, so nothing is copied and the sources are not changed. Every trajectory also gets a
log_young_modulus.npz (shape (T, 1)): log of the gallbladder's Young's modulus. The demonstrations were recorded at the
scene default (--demo-young-modulus), the rollouts store their value in young_modulus.npz.

Rollouts are kept if they were successful and their peak p99 edge strain is at most --strain-cap (see
change_logs/2026-10-29_strain_metric.md). sources.csv in the output directory lists every trajectory and where it
comes from.

Example:
    python scripts/build_conditioned_dataset.py \
        --demo-dir data/grasp_lift_touch \
        --rollout-dirs data/grasp_lift_touch_rollouts/wide_150_15000_seed100 \
        --out-dir data/grasp_lift_touch_demos_rollouts_v1
"""

import argparse
import csv
import json

import numpy as np

from pathlib import Path


def link_trajectory(source: Path, target: Path, young_modulus: float) -> int:
    target.mkdir()
    for file in sorted(source.iterdir()):
        if file.suffix in (".npz", ".json") and file.name != "log_young_modulus.npz":
            (target / file.name).symlink_to(file.resolve())
    num_steps = len(np.load(source / "phase.npz")["arr_0"])
    np.savez_compressed(target / "log_young_modulus.npz", np.full((num_steps, 1), np.log(young_modulus)))
    return num_steps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demo-dir", required=True)
    parser.add_argument("--rollout-dirs", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--strain-cap", type=float, default=2.32)
    parser.add_argument("--demo-young-modulus", type=float, default=1500.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} already exists. Use a new directory.")
    out_dir.mkdir(parents=True)

    rows = []
    for demo in sorted(path for path in Path(args.demo_dir).iterdir() if path.is_dir()):
        num_steps = link_trajectory(demo, out_dir / f"demo_{demo.name}", args.demo_young_modulus)
        rows.append({"name": f"demo_{demo.name}", "source": str(demo), "young_modulus": args.demo_young_modulus, "num_steps": num_steps, "peak_gallbladder_p99_strain": ""})

    num_rejected = 0
    for rollout_dir in map(Path, args.rollout_dirs):
        for rollout in sorted(path for path in rollout_dir.iterdir() if path.is_dir()):
            metadata = json.loads((rollout / "metadata.json").read_text())
            if not metadata["successful"] or metadata["peak_gallbladder_p99_strain"] > args.strain_cap:
                num_rejected += 1
                continue
            young_modulus = float(np.load(rollout / "young_modulus.npz")["arr_0"][0, 0])
            if not np.isclose(young_modulus, metadata["young_modulus"]):
                raise ValueError(f"{rollout}: young_modulus.npz ({young_modulus}) does not match metadata.json ({metadata['young_modulus']}).")
            name = f"{rollout_dir.name}_{rollout.name}"
            num_steps = link_trajectory(rollout, out_dir / name, young_modulus)
            rows.append({"name": name, "source": str(rollout), "young_modulus": young_modulus, "num_steps": num_steps, "peak_gallbladder_p99_strain": metadata["peak_gallbladder_p99_strain"]})

    with open(out_dir / "sources.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    num_demos = sum(row["name"].startswith("demo_") for row in rows)
    print(f"{num_demos} demonstrations, {len(rows) - num_demos} rollouts kept, {num_rejected} rejected, {sum(row['num_steps'] for row in rows)} steps in total -> {out_dir}")


if __name__ == "__main__":
    main()
