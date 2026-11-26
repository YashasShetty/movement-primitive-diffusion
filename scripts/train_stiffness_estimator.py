"""Train the stiffness estimator of version C: log(E) from the last K steps of gallbladder tracking points and phase.

Builds on scripts/stiffness_estimator_feasibility.py (same data loading, windows and error factor). Differences:
    - The MLP outputs a mean and a log variance of log(E), trained with the Gaussian negative log likelihood.
    - Tracking noise is drawn anew for every training batch instead of once, so the model does not memorize it.
      Val and test windows get noise drawn once per step, as the env does at run time.
    - Episodes are split per rollout directory, so every source (e.g. baseline and B rollouts) is in every split.
    - The model is saved as an .npz for movement_primitive_diffusion.utils.stiffness_estimator.StiffnessEstimator,
      which the grasp_lift_touch compat layer loads with young_modulus_estimator_path.

Writes to --out-dir:
    estimator.npz: the model
    results.csv: error statistics per rollout directory and evaluation point, on the test episodes
    error_vs_step.png: median error factor and median predicted std (as a factor) around the phase changes

Example:
    python scripts/train_stiffness_estimator.py \
        --rollout-dirs data/grasp_lift_touch_rollouts/wide_150_15000_seed100 data/grasp_lift_touch_rollouts/B_last_wide_150_15000_seed101 \
        --out-dir outputs/2026-11-04_stiffness_estimator
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from pathlib import Path

from stiffness_estimator_feasibility import COLORS, MARKERS, evaluation_points, load_episodes, make_windows, summarize
from movement_primitive_diffusion.utils.stiffness_estimator import StiffnessEstimator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rollout-dirs", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--feature-keys", nargs="+", default=["gallbladder_state", "phase"])
    parser.add_argument("--window", type=int, default=30, help="history length K in steps")
    parser.add_argument("--noise", type=float, default=2.0, help="tracking point noise std, sim units")
    parser.add_argument("--stride", type=int, default=2, help="use every n-th step as a window end")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Split by episode, within each rollout directory: 70% train, 15% val (model selection), 15% test (reported)
    rng = np.random.default_rng(args.seed)
    splits = {"train": [], "val": [], "test": []}
    for rollout_dir in args.rollout_dirs:
        episodes = load_episodes([rollout_dir])
        for episode in episodes:
            episode["source"] = Path(rollout_dir).name
        order = rng.permutation(len(episodes))
        n_train, n_val = int(0.7 * len(order)), int(0.15 * len(order))
        splits["train"] += [episodes[i] for i in order[:n_train]]
        splits["val"] += [episodes[i] for i in order[n_train : n_train + n_val]]
        splits["test"] += [episodes[i] for i in order[n_train + n_val :]]
    print(", ".join(f"{name} {len(episodes)}" for name, episodes in splits.items()) + f" episodes, device {device}")

    # Columns of a flattened window that are tracking point coordinates (noise is added to these)
    step_sizes = [splits["train"][0][key].shape[1] for key in args.feature_keys]
    step_mask = np.concatenate([np.full(size, key == "gallbladder_state") for key, size in zip(args.feature_keys, step_sizes)])
    noise_mask = torch.as_tensor(np.tile(step_mask, args.window), device=device, dtype=torch.float32)

    x_train, y_train = make_windows(splits["train"], args.feature_keys, args.window, 0.0, args.stride, rng)[:2]
    x_val, y_val = make_windows(splits["val"], args.feature_keys, args.window, args.noise, args.stride, rng)[:2]
    x_test, y_test, steps, phases, episode_indices = make_windows(splits["test"], args.feature_keys, args.window, args.noise, args.stride, rng)

    # Input scaling from the noisy training distribution, so it matches what the model sees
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
    for epoch in range(args.epochs):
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
    print(f"best epoch {best[2]}, val NLL {best[0]:.3f}")

    # Save for StiffnessEstimator
    linear_layers = [layer for layer in model if isinstance(layer, torch.nn.Linear)]
    arrays = {f"weight_{index}": layer.weight.detach().cpu().numpy().T for index, layer in enumerate(linear_layers)}
    arrays.update({f"bias_{index}": layer.bias.detach().cpu().numpy() for index, layer in enumerate(linear_layers)})
    np.savez(
        out_dir / "estimator.npz",
        num_layers=len(linear_layers),
        x_mean=x_mean,
        x_std=x_std,
        y_mean=y_mean,
        y_std=y_std,
        window=args.window,
        feature_keys=np.array(args.feature_keys),
        training_noise=args.noise,
        training_log_young_modulus_range=np.array([y_train.min(), y_train.max()]),
        **arrays,
    )

    # Evaluate the saved numpy model, so the env's code path is the one tested
    estimator = StiffnessEstimator(str(out_dir / "estimator.npz"))
    mean, log_variance = estimator.predict(x_test)
    with torch.no_grad():
        torch_mean = model(torch.as_tensor((x_test - x_mean) / x_std, device=device))[:, 0].cpu().numpy() * y_std + y_mean
    print(f"numpy vs torch: max difference of the mean {np.abs(mean - torch_mean).max():.2e}")
    errors, std = mean - y_test, np.exp(0.5 * log_variance)

    masks = evaluation_points(steps, phases, episode_indices, splits["test"])
    sources = np.array([splits["test"][index]["source"] for index in episode_indices])
    rows = []
    for source in ["all"] + list(dict.fromkeys(sources)):
        in_source = np.ones(len(sources), dtype=bool) if source == "all" else sources == source
        for point, mask in masks.items():
            selected = mask & in_source
            rows.append(
                {
                    "source": source,
                    "point": point,
                    **summarize(errors[selected]),
                    "median_predicted_std_factor": float(np.median(np.exp(std[selected]))),
                    # Calibration: share of windows whose error is within 1 and 2 predicted std (68% and 95% if calibrated)
                    "within_1_std": float(np.mean(np.abs(errors[selected]) <= std[selected])),
                    "within_2_std": float(np.mean(np.abs(errors[selected]) <= 2 * std[selected])),
                }
            )
    results = pd.DataFrame(rows)
    results.to_csv(out_dir / "results.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(results.round(3).to_string(index=False))

    plot_error_vs_step(errors, std, steps, episode_indices, splits["test"], sources, args, out_dir)


def plot_error_vs_step(errors, std, steps, episode_indices, episodes, sources, args, out_dir: Path) -> None:
    """Median error factor (solid) and median predicted std factor (dashed) vs steps relative to the first LIFT and first TOUCH step, per source."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, (event, phase_value) in zip(axes, [("first LIFT", 1), ("first TOUCH", 2)]):
        for index, source in enumerate(dict.fromkeys(sources)):
            offsets, factors, std_factors = [], [], []
            for episode_index, episode in enumerate(episodes):
                phase = episode["phase"][:, 0]
                if episode["source"] != source or not (phase >= phase_value).any():
                    continue
                mask = episode_indices == episode_index
                offsets.append(steps[mask] - int(np.argmax(phase >= phase_value)))
                factors.append(np.exp(np.abs(errors[mask])))
                std_factors.append(np.exp(std[mask]))
            offsets, factors, std_factors = np.concatenate(offsets), np.concatenate(factors), np.concatenate(std_factors)
            centers, medians, std_medians = [], [], []
            for low in np.arange(-100, 100, 10):
                in_bin = (offsets >= low) & (offsets < low + 10)
                if in_bin.sum() >= 20:
                    centers.append(low + 5)
                    medians.append(np.median(factors[in_bin]))
                    std_medians.append(np.median(std_factors[in_bin]))
            ax.plot(centers, medians, color=COLORS[index], marker=MARKERS[index], linewidth=2, markersize=6, label=f"{source}: error")
            ax.plot(centers, std_medians, color=COLORS[index], linestyle="--", linewidth=1.5, label=f"{source}: predicted std")
        ax.axvline(0, color="#6b6a64", linestyle="--", linewidth=1)
        ax.axhline(1.5, color="#6b6a64", linestyle=":", linewidth=1)
        ax.annotate("×1.5", (-100, 1.5), xytext=(2, 3), textcoords="offset points", fontsize=9, color="#3d3d3a")
        ax.set_title(f"Steps relative to the {event} step", fontsize=11, color="#1f1f1d")
        ax.set_xlabel("step − event step", color="#3d3d3a")
        ax.grid(True, color="#e0dfd9", linewidth=0.8)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].set_ylabel("median factor, exp(|Δ log E|) or exp(std)", color="#3d3d3a")
    axes[0].set_ylim(bottom=1)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Estimator on test episodes: K = {args.window}, tracking noise σ = {args.noise}", fontsize=10, color="#3d3d3a")
    fig.tight_layout()
    fig.savefig(out_dir / "error_vs_step.png", dpi=150)
    print(f"Wrote {out_dir / 'error_vs_step.png'}")


if __name__ == "__main__":
    main()
