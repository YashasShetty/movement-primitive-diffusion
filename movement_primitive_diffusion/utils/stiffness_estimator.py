import numpy as np

from collections import deque
from typing import Dict, Optional, Tuple


class StiffnessEstimator:
    """Estimates log(E) of the gallbladder from the last `window` steps of observations (version C).

    Trained by scripts/train_stiffness_estimator.py, which saves an .npz with the MLP weights, the input and label
    scaling and the feature layout. Inference is plain numpy, so it can run inside the env processes.

    Per step, the features are the concatenation of `feature_keys` (unnormalized, as recorded by the compat layer).
    The window is time-major and padded with its first step at the start of an episode.
    The MLP outputs the mean and log variance of log(E).
    """

    def __init__(self, path: str, tracking_noise: float = 0.0, seed: Optional[int] = None):
        data = np.load(path)
        self.weights = [(data[f"weight_{index}"], data[f"bias_{index}"]) for index in range(int(data["num_layers"]))]
        self.x_mean, self.x_std = data["x_mean"], data["x_std"]
        self.y_mean, self.y_std = float(data["y_mean"]), float(data["y_std"])
        self.window = int(data["window"])
        self.feature_keys = [str(key) for key in data["feature_keys"]]
        # Gaussian noise added to every tracked coordinate once per step, as a stand-in for tracking noise. Estimators
        # saved before noise_keys existed (grasp_lift_touch) track gallbladder_state.
        self.noise_keys = [str(key) for key in data["noise_keys"]] if "noise_keys" in data else ["gallbladder_state"]
        self.tracking_noise = tracking_noise
        self.rng = np.random.default_rng(seed)
        self.history = deque(maxlen=self.window)

    def reset(self) -> None:
        self.history.clear()

    def append(self, observation: Dict[str, np.ndarray]) -> None:
        """Add one step. observation holds an unnormalized array for each of feature_keys."""
        values = []
        for key in self.feature_keys:
            value = np.asarray(observation[key], dtype=np.float32).ravel()
            if key in self.noise_keys and self.tracking_noise > 0:
                value = value + self.rng.normal(0.0, self.tracking_noise, size=value.shape).astype(np.float32)
            values.append(value)
        self.history.append(np.concatenate(values))

    def estimate(self) -> Tuple[float, float]:
        """Mean and standard deviation of log(E) from the current history."""
        steps = list(self.history)
        steps = [steps[0]] * (self.window - len(steps)) + steps
        mean, log_variance = self.predict(np.concatenate(steps)[None])
        return float(mean[0]), float(np.exp(0.5 * log_variance[0]))

    def predict(self, windows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Mean and log variance of log(E) for a batch of flattened windows, shape (N, window * features)."""
        x = (windows - self.x_mean) / self.x_std
        for index, (weight, bias) in enumerate(self.weights):
            x = x @ weight + bias
            if index < len(self.weights) - 1:
                x = np.maximum(x, 0.0)
        mean = x[:, 0] * self.y_std + self.y_mean
        log_variance = x[:, 1] + 2 * np.log(self.y_std)
        return mean, log_variance
