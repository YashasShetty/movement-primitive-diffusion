"""Train the BTM stiffness estimator (version C): log(E) of the FEM membrane from the last K steps of tracked tissue points.

The bimanual_tissue_manipulation counterpart of scripts/train_stiffness_estimator.py (grasp_lift_touch), with the same
model, training and saved format, so movement_primitive_diffusion.utils.stiffness_estimator.StiffnessEstimator loads it:
    - MLP 2x256, outputs mean and log variance of log(E), Gaussian negative log likelihood, best epoch on val NLL.
    - Tracking noise (Gaussian, --noise sim units) on the coordinates of --noise-keys, drawn anew for every training
      batch; val and test windows get noise drawn once per step, as the env does at run time.
    - Episodes split 70/15/15 within each rollout directory.
Differences: BTM has no phases, so errors are reported per episode step (and per stiffness third); the inputs are the
tracked tissue points (tissue_state, 10 points x (x, y)) recorded by the BTM compat layer.

Ablations (--ablations): the same model on other inputs, to show where the information comes from:
    markers_only: the 2 marker positions the policy already observes;
    tools_only: the gripper states and velocities.

Writes to --out-dir: estimator.npz, results.csv (error per evaluation point), error_vs_step.png, and with
--ablations ablations.csv.

Example:
    python scripts/train_btm_stiffness_estimator.py \
        --rollout-dirs data/bimanual_tissue_manipulation_fem_rollouts/baseline_wide_3.8_380_seed100 \
        --out-dir outputs/2026-11-12_btm_stiffness_estimator --ablations
"""

import argparse
import json

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from movement_primitive_diffusion.utils.stiffness_estimator import StiffnessEstimator

ABLATIONS = {
    "markers_only": ["marker_positions"],
    "tools_only": ["left_pd_state", "right_pd_state", "left_pd_velocity", "right_pd_velocity"],
}
TRACKED_KEYS = {"tissue_state", "marker_positions"}  # coordinates a camera would track: get the tracking noise
EVALUATION_STEPS = [0, 5, 10, 20, 30, 40, 60]


def load_episodes(rollout_dir, keys):
    episodes = []
    for path in sorted(p for p in Path(rollout_dir).iterdir() if p.is_dir()):
        episode = {key: np.load(path / f"{key}.npz")["arr_0"].astype(np.float32).reshape(len(np.load(path / "time.npz")["arr_0"]), -1) for key in keys}
        metadata = json.loads((path / "metadata.json").read_text())
        episode["log_young_modulus"] = float(np.log(metadata["young_modulus"]))
        episode["successful"] = bool(metadata["successful"])
        episode["source"] = Path(rollout_dir).name
        episodes.append(episode)
    return episodes


def make_windows(episodes, feature_keys, noise_keys, window, noise, stride, rng):
    """Flattened causal windows (padded with the first step), labels, step index and episode index."""
    features, labels, steps, episode_indices = [], [], [], []
    for index, episode in enumerate(episodes):
        observation = []
        for key in feature_keys:
            values = episode[key]
            if key in noise_keys and noise > 0:
                values = values + rng.normal(0.0, noise, size=values.shape).astype(np.float32)
            observation.append(values)
        observation = np.concatenate(observation, axis=1)
        padded = np.concatenate([np.repeat(observation[:1], window - 1, axis=0), observation], axis=0)
        for step in range(0, len(observation), stride):
            features.append(padded[step : step + window].ravel())
            labels.append(episode["log_young_modulus"])
            steps.append(step)
            episode_indices.append(index)
    return np.array(features, dtype=np.float32), np.array(labels, dtype=np.float32), np.array(steps), np.array(episode_indices)


def summarize(errors):
    factors = np.exp(np.abs(errors))
    return {"windows": len(errors), "median_factor": float(np.median(factors)), "p90_factor": float(np.percentile(factors, 90)), "within_1.5x": float(np.mean(factors <= 1.5)), "within_2x": float(np.mean(factors <= 2.0))}


def train(splits, feature_keys, noise_keys, args, device, epochs):
    rng = np.random.default_rng(args.seed)
    step_sizes = [splits["train"][0][key].shape[1] for key in feature_keys]
    step_mask = np.concatenate([np.full(size, key in noise_keys) for key, size in zip(feature_keys, step_sizes)])
    noise_mask = torch.as_tensor(np.tile(step_mask, args.window), device=device, dtype=torch.float32)

    x_train, y_train = make_windows(splits["train"], feature_keys, noise_keys, args.window, 0.0, args.stride, rng)[:2]
    x_val, y_val = make_windows(splits["val"], feature_keys, noise_keys, args.window, args.noise, args.stride, rng)[:2]
    x_test, y_test, steps, episode_indices = make_windows(splits["test"], feature_keys, noise_keys, args.window, args.noise, 1, rng)

    x_mean = x_train.mean(0)
    x_std = (np.sqrt(x_train.var(0) + args.noise**2 * np.tile(step_mask, args.window)) + 1e-6).astype(np.float32)
    y_mean, y_std = float(y_train.mean()), float(y_train.std())

    torch.manual_seed(args.seed)
    a = torch.as_tensor(x_train, device=device)
    b = torch.as_tensor((x_val - x_mean) / x_std, device=device)
    x_mean_t, x_std_t = torch.as_tensor(x_mean, device=device), torch.as_tensor(x_std, device=device)
    ya = torch.as_tensor((y_train - y_mean) / y_std, device=device)
    yb = torch.as_tensor((y_val - y_mean) / y_std, device=device)

    model = torch.nn.Sequential(torch.nn.Linear(a.shape[1], 256), torch.nn.ReLU(), torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 2)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    def nll(output, target):
        return torch.nn.functional.gaussian_nll_loss(output[:, 0], target, output[:, 1].clamp(-12, 6).exp())

    best = (float("inf"), None, -1)
    for epoch in range(epochs):
        model.train()
        for batch in torch.randperm(len(a), device=device).split(512):
            x = a[batch] + args.noise * torch.randn_like(a[batch]) * noise_mask
            optimizer.zero_grad()
            loss = nll(model((x - x_mean_t) / x_std_t), ya[batch])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = nll(model(b), yb).item()
        if val_loss < best[0]:
            best = (val_loss, {key: value.clone() for key, value in model.state_dict().items()}, epoch)
    model.load_state_dict(best[1])
    print(f"{'+'.join(feature_keys)}: {len(x_train)} train windows, best epoch {best[2]}, val NLL {best[0]:.3f}")
    scaling = dict(x_mean=x_mean, x_std=x_std, y_mean=y_mean, y_std=y_std, y_range=np.array([y_train.min(), y_train.max()]))
    return model, scaling, (x_test, y_test, steps, episode_indices)


def evaluation_masks(steps, episode_indices, episodes):
    masks = {f"step_{step}": steps == step for step in EVALUATION_STEPS}
    last = np.array([len(episodes[index]["time"]) - 1 for index in episode_indices])
    masks["final_step"] = steps == last
    masks["all_steps"] = np.ones(len(steps), dtype=bool)
    return masks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rollout-dirs", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--feature-keys", nargs="+", default=["tissue_state"])
    parser.add_argument("--window", type=int, default=30, help="history length K in steps")
    parser.add_argument("--noise", type=float, default=2.0, help="tracking noise std on tracked coordinates, sim units")
    parser.add_argument("--stride", type=int, default=2, help="use every n-th step as a window end (training and val)")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--ablations", action="store_true", help="also train markers_only and tools_only")
    parser.add_argument("--ablation-epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = sorted(set(args.feature_keys) | {key for keys in ABLATIONS.values() for key in keys} | {"time"})

    rng = np.random.default_rng(args.seed)
    splits = {"train": [], "val": [], "test": []}
    for rollout_dir in args.rollout_dirs:
        episodes = load_episodes(rollout_dir, keys)
        order = rng.permutation(len(episodes))
        n_train, n_val = int(0.7 * len(order)), int(0.15 * len(order))
        splits["train"] += [episodes[i] for i in order[:n_train]]
        splits["val"] += [episodes[i] for i in order[n_train : n_train + n_val]]
        splits["test"] += [episodes[i] for i in order[n_train + n_val :]]
    print(", ".join(f"{name} {len(episodes)}" for name, episodes in splits.items()) + f" episodes, device {device}")
    noise_keys = [key for key in args.feature_keys if key in TRACKED_KEYS]

    model, scaling, (x_test, y_test, steps, episode_indices) = train(splits, args.feature_keys, noise_keys, args, device, args.epochs)

    # Save for StiffnessEstimator
    linear_layers = [layer for layer in model if isinstance(layer, torch.nn.Linear)]
    arrays = {f"weight_{index}": layer.weight.detach().cpu().numpy().T for index, layer in enumerate(linear_layers)}
    arrays.update({f"bias_{index}": layer.bias.detach().cpu().numpy() for index, layer in enumerate(linear_layers)})
    np.savez(
        out_dir / "estimator.npz",
        num_layers=len(linear_layers),
        x_mean=scaling["x_mean"],
        x_std=scaling["x_std"],
        y_mean=scaling["y_mean"],
        y_std=scaling["y_std"],
        window=args.window,
        feature_keys=np.array(args.feature_keys),
        noise_keys=np.array(noise_keys),
        training_noise=args.noise,
        training_log_young_modulus_range=scaling["y_range"],
        **arrays,
    )

    # Evaluate the saved numpy model, so the env's code path is the one tested
    estimator = StiffnessEstimator(str(out_dir / "estimator.npz"))
    mean, log_variance = estimator.predict(x_test)
    errors, std = mean - y_test, np.exp(0.5 * log_variance)

    masks = evaluation_masks(steps, episode_indices, splits["test"])
    log_e = np.array([splits["test"][index]["log_young_modulus"] for index in episode_indices])
    edges = np.linspace(*scaling["y_range"], 4)  # the training range in log space, in thirds
    groups = {"all E": np.ones(len(log_e), dtype=bool)}
    for name, low, high in zip(["soft third", "middle third", "stiff third"], edges[:-1], edges[1:]):
        groups[f"{name} ({np.exp(low):.3g}-{np.exp(high):.3g})"] = (log_e >= low - 1e-6) & (log_e <= high + 1e-6)
    rows = []
    for group, in_group in groups.items():
        for point, mask in masks.items():
            selected = mask & in_group
            if not selected.any():
                continue
            rows.append(
                {
                    "group": group,
                    "point": point,
                    **summarize(errors[selected]),
                    "median_predicted_std_factor": float(np.median(np.exp(std[selected]))),
                    "within_1_std": float(np.mean(np.abs(errors[selected]) <= std[selected])),
                    "within_2_std": float(np.mean(np.abs(errors[selected]) <= 2 * std[selected])),
                }
            )
    results = pd.DataFrame(rows)
    results.to_csv(out_dir / "results.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(results.round(3).to_string(index=False))

    plot_error_vs_step(errors, std, steps, log_e, groups, args, out_dir)

    if args.ablations:
        rows = [{"inputs": "tissue_state", "point": point, **summarize(errors[mask])} for point, mask in masks.items()]
        for name, feature_keys in ABLATIONS.items():
            model, scaling_a, (x_test, y_test, steps_a, episode_indices_a) = train(splits, feature_keys, [key for key in feature_keys if key in TRACKED_KEYS], args, device, args.ablation_epochs)
            with torch.no_grad():
                output = model((torch.as_tensor(x_test, device=device) - torch.as_tensor(scaling_a["x_mean"], device=device)) / torch.as_tensor(scaling_a["x_std"], device=device)).cpu().numpy()
            errors_a = output[:, 0] * scaling_a["y_std"] + scaling_a["y_mean"] - y_test
            for point, mask in evaluation_masks(steps_a, episode_indices_a, splits["test"]).items():
                rows.append({"inputs": name, "point": point, **summarize(errors_a[mask])})
        ablations = pd.DataFrame(rows)
        ablations.to_csv(out_dir / "ablations.csv", index=False)
        print(ablations.pivot(index="point", columns="inputs", values="median_factor").round(3).to_string())


def plot_error_vs_step(errors, std, steps, log_e, groups, args, out_dir: Path) -> None:
    """Median error factor (solid) and median predicted std factor (dashed) vs episode step, per stiffness group."""
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for index, (group, in_group) in enumerate(groups.items()):
        color = f"C{index}"
        max_step = int(np.percentile(steps[in_group], 95))
        x = np.arange(0, max_step + 1)
        median_error = [np.median(np.exp(np.abs(errors[in_group & (steps == s)]))) for s in x]
        median_std = [np.median(np.exp(std[in_group & (steps == s)])) for s in x]
        ax.plot(x, median_error, color=color, label=f"{group}: error")
        ax.plot(x, median_std, color=color, linestyle="--", alpha=0.7)
    ax.axhline(2, color="#d55e00", linestyle=":", linewidth=1)
    ax.axhline(1.5, color="gray", linestyle=":", linewidth=1)
    ax.set_yscale("log")
    ax.set_yticks([1, 1.5, 2, 3, 5])
    ax.set_yticklabels(["×1", "×1.5", "×2", "×3", "×5"])
    ax.set_xlabel("Episode step")
    ax.set_ylabel("Error factor in E")
    ax.set_title(f"BTM estimator ({'+'.join(args.feature_keys)}, K = {args.window}, noise σ = {args.noise:g}); dashed: predicted std")
    ax.grid(True, which="major", linestyle=":", linewidth=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "error_vs_step.png", dpi=150)
    print(f"Wrote {out_dir / 'error_vs_step.png'}")


if __name__ == "__main__":
    main()
