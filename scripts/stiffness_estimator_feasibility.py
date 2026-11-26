"""Offline feasibility check for version C: can log(E) be estimated from a short history of observations?

Uses the recorded grasp_lift_touch rollouts (scripts/collect_rollouts.py), which store per step the gallbladder tracking
points, the tool states, the phase and the true Young's modulus. Episodes are split into train/val/test. For every
window of the last K steps (causal, padded with the first step at the start of an episode) a regressor predicts
log(E). The error is reported as a factor, exp(|log E_pred - log E_true|): 1.5 means off by 50% either way.

Gaussian noise of std --noise (sim units) is added independently to every tracking point coordinate at every step,
in training and in testing. Without it the settled shape at reset gives E away through differences of about 0.02
units, which no real tracker resolves.

Models: a constant (the mean log E of the training episodes), ridge regression and a small MLP.

Writes to --out-dir:
    results.csv: error statistics per (noise, window, features, model) and per evaluation point
    error_vs_step.png: median error factor vs step around the phase changes, for the MLP with all features
    error_by_young_modulus.png: error factor at the first TOUCH step vs true E

Example:
    python scripts/stiffness_estimator_feasibility.py \
        --rollout-dirs data/grasp_lift_touch_rollouts/wide_150_15000_seed100 \
        --out-dir outputs/2026-11-03_estimator_feasibility
"""

import argparse
import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from pathlib import Path

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
MARKERS = ["o", "s", "^", "D"]

# Observation groups, as stored in the rollouts. The policy observes the same quantities.
FEATURE_SETS = {
    "all": ["gallbladder_state", "gripper_tpsda_state", "gripper_tpsda_velocity", "cauter_tpsd_state", "phase"],
    "tools_only": ["gripper_tpsda_state", "gripper_tpsda_velocity", "cauter_tpsd_state", "phase"],
    "gallbladder_only": ["gallbladder_state", "phase"],
}
PHASES = {0: "GRASP", 1: "LIFT", 2: "TOUCH"}


def load_episodes(rollout_dirs):
    keys = sorted(set(itertools.chain(*FEATURE_SETS.values())))
    episodes = []
    for rollout_dir in rollout_dirs:
        for path in sorted(p for p in Path(rollout_dir).iterdir() if p.is_dir()):
            episode = {key: np.load(path / f"{key}.npz")["arr_0"].astype(np.float32).reshape(-1, 1 if key == "phase" else np.load(path / f"{key}.npz")["arr_0"].shape[-1]) for key in keys}
            episode["log_young_modulus"] = float(np.log(np.load(path / "young_modulus.npz")["arr_0"][0, 0]))
            episode["name"] = path.name
            episodes.append(episode)
    return episodes


def make_windows(episodes, feature_keys, window, noise, stride, rng):
    """Flattened causal windows, their labels, step index, phase and episode index."""
    features, labels, steps, phases, episode_indices = [], [], [], [], []
    for index, episode in enumerate(episodes):
        observation = []
        for key in feature_keys:
            values = episode[key]
            if key == "gallbladder_state" and noise > 0:
                values = values + rng.normal(0.0, noise, size=values.shape).astype(np.float32)
            observation.append(values)
        observation = np.concatenate(observation, axis=1)
        # Pad with the first step, so early windows have full length (the env starts from a settled scene)
        padded = np.concatenate([np.repeat(observation[:1], window - 1, axis=0), observation], axis=0)
        for step in range(0, len(observation), stride):
            features.append(padded[step : step + window].ravel())
            labels.append(episode["log_young_modulus"])
            steps.append(step)
            phases.append(int(episode["phase"][step, 0]))
            episode_indices.append(index)
    return np.array(features, dtype=np.float32), np.array(labels, dtype=np.float32), np.array(steps), np.array(phases), np.array(episode_indices)


def fit_ridge(x_train, y_train, x_val, y_val):
    mean, std = x_train.mean(0), x_train.std(0) + 1e-6
    a, b = (x_train - mean) / std, (x_val - mean) / std
    a1, b1 = np.hstack([a, np.ones((len(a), 1))]), np.hstack([b, np.ones((len(b), 1))])
    best = None
    for alpha in [1e-2, 1e-1, 1, 10, 100, 1000]:
        weights = np.linalg.solve(a1.T @ a1 + alpha * np.eye(a1.shape[1]), a1.T @ y_train)
        error = np.mean((b1 @ weights - y_val) ** 2)
        if best is None or error < best[0]:
            best = (error, weights)
    weights = best[1]
    return lambda x: np.hstack([(x - mean) / std, np.ones((len(x), 1))]) @ weights


def fit_mlp(x_train, y_train, x_val, y_val, seed, device):
    torch.manual_seed(seed)
    mean, std = x_train.mean(0), x_train.std(0) + 1e-6
    y_mean, y_std = y_train.mean(), y_train.std()
    to_tensor = lambda x: torch.as_tensor((x - mean) / std, device=device)
    a, b = to_tensor(x_train), to_tensor(x_val)
    ya, yb = torch.as_tensor((y_train - y_mean) / y_std, device=device), torch.as_tensor((y_val - y_mean) / y_std, device=device)
    model = torch.nn.Sequential(torch.nn.Linear(a.shape[1], 256), torch.nn.ReLU(), torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 1)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best = (float("inf"), None)
    for epoch in range(60):
        model.train()
        for batch in torch.randperm(len(a), device=device).split(512):
            optimizer.zero_grad()
            loss = torch.nn.functional.mse_loss(model(a[batch]).squeeze(-1), ya[batch])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = torch.nn.functional.mse_loss(model(b).squeeze(-1), yb).item()
        if val_loss < best[0]:
            best = (val_loss, {key: value.clone() for key, value in model.state_dict().items()})
    model.load_state_dict(best[1])
    model.eval()

    def predict(x):
        with torch.no_grad():
            return model(to_tensor(x)).squeeze(-1).cpu().numpy() * y_std + y_mean

    return predict


def evaluation_points(steps, phases, episode_indices, episodes):
    """Boolean masks of the windows to report on: all windows of a phase, and single events per episode."""
    first = {}
    for name, condition in [("first_lift", lambda p: p >= 1), ("first_touch", lambda p: p >= 2)]:
        mask = np.zeros(len(steps), dtype=bool)
        for index, episode in enumerate(episodes):
            phase = episode["phase"][:, 0]
            if condition(phase).any():
                event_step = int(np.argmax(condition(phase)))
                candidates = np.flatnonzero((episode_indices == index) & (steps <= event_step))
                if len(candidates):
                    mask[candidates[-1]] = True  # last window at or before the event (the stride may skip the exact step)
        first[name] = mask
    masks = {f"phase_{label}": phases == value for value, label in PHASES.items()}
    masks.update(first)
    masks["reset"] = steps == 0
    return masks


def summarize(errors):
    factors = np.exp(np.abs(errors))
    return {"windows": len(errors), "median_factor": float(np.median(factors)), "p90_factor": float(np.percentile(factors, 90)), "within_1.5x": float(np.mean(factors <= 1.5)), "within_2x": float(np.mean(factors <= 2.0))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rollout-dirs", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--noise", type=float, nargs="+", default=[0.0, 0.5, 2.0], help="tracking point noise std, sim units")
    parser.add_argument("--windows", type=int, nargs="+", default=[1, 10, 30], help="history length K in steps")
    parser.add_argument("--stride", type=int, default=2, help="use every n-th step as a window end")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes = load_episodes(args.rollout_dirs)

    # Split by episode: 70% train, 15% val (model selection), 15% test (reported)
    order = np.random.default_rng(args.seed).permutation(len(episodes))
    n_train, n_val = int(0.7 * len(order)), int(0.15 * len(order))
    splits = {"train": order[:n_train], "val": order[n_train : n_train + n_val], "test": order[n_train + n_val :]}
    print(f"{len(episodes)} episodes: " + ", ".join(f"{name} {len(indices)}" for name, indices in splits.items()) + f", device {device}")

    rows, curves = [], {}
    for noise, window, (feature_name, feature_keys) in itertools.product(args.noise, args.windows, FEATURE_SETS.items()):
        # Only the full feature set is run for every combination; the ablations only at the largest window
        if feature_name != "all" and window != max(args.windows):
            continue
        rng = np.random.default_rng(args.seed + 1)
        data = {name: make_windows([episodes[i] for i in indices], feature_keys, window, noise, args.stride, rng) for name, indices in splits.items()}
        x_train, y_train = data["train"][:2]
        x_val, y_val = data["val"][:2]
        x_test, y_test, steps, phases, episode_indices = data["test"]
        test_episodes = [episodes[i] for i in splits["test"]]
        masks = evaluation_points(steps, phases, episode_indices, test_episodes)

        models = {"constant": lambda x: np.full(len(x), y_train.mean()), "ridge": fit_ridge(x_train, y_train, x_val, y_val), "mlp": fit_mlp(x_train, y_train, x_val, y_val, args.seed, device)}
        for model_name, predict in models.items():
            errors = predict(x_test) - y_test
            for point, mask in masks.items():
                rows.append({"noise": noise, "window": window, "features": feature_name, "model": model_name, "point": point, **summarize(errors[mask])})
            if model_name == "mlp" and feature_name == "all":
                curves[(noise, window)] = (errors, steps, phases, episode_indices, test_episodes, y_test, masks["first_touch"])
        summary = {row["model"]: row["median_factor"] for row in rows[-3 * len(masks) :] if row["point"] == "first_touch"}
        print(f"noise={noise} window={window} features={feature_name}: median error factor at first TOUCH " + ", ".join(f"{name} {value:.2f}" for name, value in summary.items()))

    results = pd.DataFrame(rows)
    results.to_csv(out_dir / "results.csv", index=False)
    plot_error_vs_step(curves, args, out_dir)
    plot_error_by_young_modulus(curves, args, out_dir)


def plot_error_vs_step(curves, args, out_dir: Path) -> None:
    """Median error factor vs steps relative to the first LIFT and the first TOUCH step, one line per noise level."""
    window = max(args.windows)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, (event, phase_value) in zip(axes, [("first LIFT", 1), ("first TOUCH", 2)]):
        for index, noise in enumerate(args.noise):
            errors, steps, phases, episode_indices, test_episodes, _, _ = curves[(noise, window)]
            offsets, factors = [], []
            for episode_index, episode in enumerate(test_episodes):
                phase = episode["phase"][:, 0]
                if not (phase >= phase_value).any():
                    continue
                event_step = int(np.argmax(phase >= phase_value))
                mask = episode_indices == episode_index
                offsets.append(steps[mask] - event_step)
                factors.append(np.exp(np.abs(errors[mask])))
            offsets, factors = np.concatenate(offsets), np.concatenate(factors)
            bins = np.arange(-100, 101, 10)
            centers, medians = [], []
            for low in bins[:-1]:
                in_bin = (offsets >= low) & (offsets < low + 10)
                if in_bin.sum() >= 20:
                    centers.append(low + 5)
                    medians.append(np.median(factors[in_bin]))
            ax.plot(centers, medians, color=COLORS[index], marker=MARKERS[index], linewidth=2, markersize=6, label=f"noise σ = {noise}")
        ax.axvline(0, color="#6b6a64", linestyle="--", linewidth=1)
        ax.axhline(1.5, color="#6b6a64", linestyle=":", linewidth=1)
        ax.annotate("×1.5", (-100, 1.5), xytext=(2, 3), textcoords="offset points", fontsize=9, color="#3d3d3a")
        ax.set_title(f"Steps relative to the {event} step", fontsize=11, color="#1f1f1d")
        ax.set_xlabel("step − event step", color="#3d3d3a")
        ax.grid(True, color="#e0dfd9", linewidth=0.8)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].set_ylabel("median error factor exp(|Δ log E|)", color="#3d3d3a")
    axes[0].set_ylim(bottom=1)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(f"MLP, all features, window K = {window} steps, test episodes", fontsize=10, color="#3d3d3a")
    fig.tight_layout()
    fig.savefig(out_dir / "error_vs_step.png", dpi=150)
    print(f"Wrote {out_dir / 'error_vs_step.png'}")


def plot_error_by_young_modulus(curves, args, out_dir: Path) -> None:
    """Predicted vs true E at the first TOUCH step, one marker style per noise level."""
    window = max(args.windows)
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    for index, noise in enumerate(args.noise):
        errors, _, _, _, _, y_test, first_touch = curves[(noise, window)]
        true = np.exp(y_test[first_touch])
        predicted = np.exp(y_test[first_touch] + errors[first_touch])
        ax.scatter(true, predicted, s=22, color=COLORS[index], marker=MARKERS[index], alpha=0.8, label=f"noise σ = {noise}", zorder=3)
    limits = (100, 20000)
    ax.plot(limits, limits, color="#6b6a64", linewidth=1)
    ax.fill_between(limits, [limit / 1.5 for limit in limits], [limit * 1.5 for limit in limits], color="#e8e7e2", zorder=0, label="within ×1.5")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_xlabel("true E (sim units)", color="#3d3d3a")
    ax.set_ylabel("estimated E at the first TOUCH step", color="#3d3d3a")
    ax.set_title(f"MLP, all features, K = {window}, test episodes", fontsize=11, color="#1f1f1d")
    ax.grid(True, which="major", color="#e0dfd9", linewidth=0.8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / "error_by_young_modulus.png", dpi=150)
    print(f"Wrote {out_dir / 'error_by_young_modulus.png'}")


if __name__ == "__main__":
    main()
