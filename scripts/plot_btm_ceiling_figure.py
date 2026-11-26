"""Visual check of the static ceiling result (change_logs/2026-11-18_btm_static_ceiling.md): why val targets cannot be
held at E 3.8.

Renders the BTM FEM scene (mass 50, nu 0.45) headless:
    (a) E 38 at rest, (b) E 3.8 at rest (the sag),
    (c) E 38 at the end of the recorded expert demo for one target (data/bimanual_tissue_manipulation_fem_val),
    (d) E 3.8 at the gripper command of the static check's closest approach for the same target, after a slow move and
        a long hold (the grippers at their pan limits),
and plots (e) all 89 targets against the markers' rest positions at E 38 and E 3.8, coloured by whether the static
check could hold the target under the cap at E 3.8.

    python scripts/plot_btm_ceiling_figure.py --target trajectory_XXX --out outputs/2026-11-18_BTM_static_ceiling/figure.png
"""

import argparse
import ast
import glob
import sys

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from record_btm_expert_demos import gripper_state, markers  # noqa: E402
from sofa_env.scenes.bimanual_tissue_manipulation.bimanual_tissue_manipulation_env import ActionType, BimanualTissueManipulationEnv, ObservationType, RenderMode  # noqa: E402

VAL = Path("data/bimanual_tissue_manipulation_fem_val")
CEILING = Path("outputs/2026-11-18_BTM_static_ceiling")


def make_env(E, size):
    return BimanualTissueManipulationEnv(
        render_mode=RenderMode.HEADLESS,
        observation_type=ObservationType.STATE,
        action_type=ActionType.POSITION,
        create_scene_kwargs={"tissue_mass": 50, "tissue_material": "fem", "tissue_young_modulus": E, "tissue_poisson_ratio": 0.45},
        image_shape=(size, size),
        time_step=0.01,
        frame_skip=10,
        settle_steps=50,
        marker_radius=3.0,
        target_radius=3.0,
        randomize_marker=False,
        randomize_target=True,
    )


def hold(env, command, start, ramp_speed=0.5, steps_after=250):
    n = max(1, int(np.ceil(np.abs(command - start).max() / ramp_speed)))
    strain = []
    for t in range(n + steps_after):
        _, _, _, _, info = env.step((start + (command - start) * min(1.0, (t + 1) / n)).astype(np.float32))
        strain.append(float(info["tissue_p99_strain"]))
    return float(np.mean(strain[-60:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", required=True, help="val trajectory name, e.g. trajectory_013")
    parser.add_argument("--out", required=True)
    parser.add_argument("--size", type=int, default=480)
    args = parser.parse_args()

    target_positions = np.load(VAL / args.target / "target_positions.npz")["arr_0"][0]
    images, notes = {}, {}

    # rest states (with the chosen target shown)
    for E in (38, 3.8):
        env = make_env(E, args.size)
        env.reset(options={"target_positions": target_positions})
        hold(env, gripper_state(env), gripper_state(env), steps_after=200)
        images[f"rest{E}"] = np.asarray(env.render()).copy()
        notes[f"rest{E}"] = markers(env)
        env.close()

    # E 38: replay the recorded expert demo (noise-free, same env settings), then hold its last command
    env = make_env(38, args.size)
    env.reset(options={"target_positions": target_positions})
    commands = np.hstack([np.load(VAL / args.target / f"{side}_pd_state_action.npz")["arr_0"] for side in ("left", "right")])[:-1]
    for command in commands:
        _, _, terminated, _, info = env.step(command.astype(np.float32))
    images["demo38"] = np.asarray(env.render()).copy()
    target = env.target_positions[:, :2].ravel()
    notes["demo38"] = (np.linalg.norm((markers(env) - target).reshape(2, 2), axis=1).max(), float(info["tissue_p99_strain"]), gripper_state(env), bool(terminated))
    env.close()

    # E 3.8: the static check's closest approach for this target
    iterations = pd.concat([pd.read_csv(f) for f in glob.glob(str(CEILING / "E3.8/shard*/iterations.csv"))])
    rows = iterations[iterations.source == args.target]
    closest = rows.loc[rows.distance_max.idxmin()]
    u = np.array(ast.literal_eval(closest.u))
    env = make_env(3.8, args.size)
    env.reset(options={"target_positions": target_positions})
    strain = hold(env, u, gripper_state(env))
    images["ceil3.8"] = np.asarray(env.render()).copy()
    notes["ceil3.8"] = (np.linalg.norm((markers(env) - target).reshape(2, 2), axis=1).max(), strain, gripper_state(env))
    env.close()

    # all targets vs rest markers
    summary = pd.concat([pd.read_csv(f) for f in glob.glob(str(CEILING / "E3.8/shard*/summary.csv"))]).set_index("source")
    targets = {s: np.load(VAL / s / "target_positions.npz")["arr_0"][0].reshape(-1, 2)[:, :2] for s in summary.index}

    fig = plt.figure(figsize=(15, 9.5))
    grid = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.25])
    d38, s38, g38, ok38 = notes["demo38"]
    d3, s3, g3 = notes["ceil3.8"]
    panels = [
        ("rest38", "(a) E 38 at rest"),
        ("rest3.8", "(b) E 3.8 at rest: the sheet sags"),
        ("demo38", f"(c) E 38, expert demo end\nmarker-target distance {d38:.1f} (<3 = success), p99 {s38:.2f}\npan L {g38[0]:.0f}°, R {g38[2]:.0f}°"),
        ("ceil3.8", f"(d) E 3.8, closest the static check got\ndistance {d3:.1f}, settled p99 {s3:.2f} (cap 4.555)\npan L {g3[0]:.0f}°, R {g3[2]:.0f}° (limits ±45°)"),
    ]
    for k, (key, title) in enumerate(panels):
        ax = fig.add_subplot(grid[k // 2, k % 2])
        ax.imshow(images[key])
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    ax = fig.add_subplot(grid[:, 2])
    held = summary.holdable_under_cap
    for s, t in targets.items():
        ax.scatter(t[:, 0], t[:, 1], s=14, marker="o", color="#2a7ab0" if held[s] else "#c8553d", alpha=0.75, linewidths=0)
    for E, style in ((38, dict(marker="s", color="black")), (3.8, dict(marker="v", color="black"))):
        rest = notes[f"rest{E}"].reshape(2, 2)
        ax.scatter(rest[:, 0], rest[:, 1], s=90, facecolors="none", edgecolors=style["color"], marker=style["marker"], linewidths=1.5, label=f"markers at rest, E {E}")
    chosen = targets[args.target]
    ax.scatter(chosen[:, 0], chosen[:, 1], s=120, facecolors="none", edgecolors="#c8553d", linewidths=2, label=f"{args.target} (panels c, d)")
    ax.scatter([], [], s=14, color="#2a7ab0", label=f"target, held under cap at E 3.8 ({int(held.sum())})")
    ax.scatter([], [], s=14, color="#c8553d", label=f"target, not held under cap ({int((~held).sum())})")
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("(e) 89 val targets (both markers) vs marker rest positions", fontsize=10)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    ax.grid(alpha=0.3)
    fig.suptitle("BTM FEM membrane (mass 50, ν 0.45): val targets vs the sag at E 3.8", fontsize=12)
    fig.text(0.01, 0.005, "Renders: solid dots = targets (drawn on top), pale patches on the sheet = markers; green = left, blue = right. Same fixed camera in all four.", fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print("demo38", notes["demo38"], "ceil3.8", notes["ceil3.8"])
    print("rest markers E38", np.round(notes["rest38"], 1), "E3.8", np.round(notes["rest3.8"], 1))


if __name__ == "__main__":
    main()
