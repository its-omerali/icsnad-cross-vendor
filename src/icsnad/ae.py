"""Dense autoencoder for ICS-NAD, implemented with sklearn's MLPRegressor.

PyTorch cannot be installed on the device shell within the disk budget,
so the AE is implemented as a 60->32->60 MLP regressor trained to
reconstruct the standardised feature vector. The anomaly score is the
per-sample mean squared reconstruction error. The AE is trained on
benign training flows only, so the attack labels never enter the
objective: a flow is flagged when its reconstruction error exceeds a
validation-selected threshold.

The three sklearn solvers (lbfgs, sgd, adam) cover a representative
sample of the eight optimisers studied on HAI; the full HAI-style
8 x 7 grid is left as future work because sklearn's MLP does not
expose RMSprop, Adagrad, AdamW, Nesterov or momentum controls.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.neural_network import MLPRegressor


@dataclass
class AutoencoderConfig:
    hidden: int = 32
    solver: str = "adam"        # 'lbfgs', 'sgd', 'adam'
    learning_rate_init: float = 1e-3
    max_iter: int = 60
    batch_size: int = 256
    seed: int = 0


class AutoencoderDetector:
    """A 60->H->60 autoencoder trained on benign flows only."""

    def __init__(self, config: AutoencoderConfig | None = None) -> None:
        self.config = config or AutoencoderConfig()
        self.net: MLPRegressor | None = None

    def fit(self, X_benign: np.ndarray) -> "AutoencoderDetector":
        c = self.config
        self.net = MLPRegressor(
            hidden_layer_sizes=(c.hidden,),
            activation="relu",
            solver=c.solver,
            learning_rate_init=c.learning_rate_init,
            max_iter=c.max_iter,
            batch_size=c.batch_size,
            random_state=c.seed,
            early_stopping=(c.solver != "lbfgs"),
            validation_fraction=0.1,
            n_iter_no_change=5,
            verbose=False,
        )
        self.net.fit(X_benign, X_benign)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """Return per-sample reconstruction MSE (larger = more anomalous)."""
        if self.net is None:
            raise RuntimeError("fit the autoencoder first")
        recon = self.net.predict(X)
        return np.mean((recon - X) ** 2, axis=1)
