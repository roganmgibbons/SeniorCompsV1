# the pytorch version of the model, used by ml/train_ce.py
#
# WeightNet       the network: 351 numbers in -> 25 weights out, weights forced to sum to 1
# TorchPredictor  a thin wrapper with .predict(X) like sklearn, so the saved model works
#                 unchanged in real/backtest.py, real/experiments.py and experiments/exp06-07

import numpy as np
import torch
from torch import nn


class WeightNet(nn.Module):
    def __init__(self, n_in, n_out, hidden=(128, 64)):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        raw = self.net(x)
        # same sum-to-1 fix as train.py: spread the leftover evenly over all stocks
        return raw + (1.0 - raw.sum(dim=1, keepdim=True)) / raw.shape[1]


class TorchPredictor:
    """Looks like an sklearn model: .predict(X) takes scaled features, returns weights."""

    def __init__(self, net, n_iter, info=None):
        self.net = net.cpu().eval()
        self.n_iter_ = n_iter          # epochs trained, same name sklearn uses
        self.info = info or {}

    def predict(self, X):
        with torch.no_grad():
            return self.net(torch.as_tensor(np.asarray(X), dtype=torch.float32)).numpy()


# ---------------------------------------------------------------- experiment 6 (#4): formula answers as inputs
GAMMA = 3.0


def formula_weights(X, n_assets=25, clip=5.0, chunk=50_000):
    """Rebuild the measured mean and covariance from the 351 features and return
    the formula's answers: markowitz weights (25) and minimum-variance weights (25).

    Uses only what the model already sees, so nothing new leaks in. Markowitz weights
    can be wild on short histories, so they are clipped to +/- clip before scaling.
    """
    N = n_assets
    iu = np.triu_indices(N, k=1)
    out = []
    for s in range(0, len(X), chunk):
        x = np.asarray(X[s:s + chunk], dtype=float)
        mu, vol, cflat = x[:, :N], x[:, N:2 * N], x[:, 2 * N:2 * N + len(iu[0])]
        C = np.repeat(np.eye(N)[None], len(x), axis=0)
        C[:, iu[0], iu[1]] = cflat
        C[:, iu[1], iu[0]] = cflat
        S = C * vol[:, :, None] * vol[:, None, :]             # covariance = vol_i vol_j corr_ij
        rhs = np.stack([mu, np.ones_like(mu)], axis=2)        # (n, N, 2)
        sol = np.linalg.solve(S, rhs)
        a, b = sol[..., 0], sol[..., 1]                       # S^-1 mu, S^-1 1
        lam = (a.sum(1) - GAMMA) / b.sum(1)
        w_mk = (a - lam[:, None] * b) / GAMMA                 # same formula as src/optimize.py
        w_mv = b / b.sum(1, keepdims=True)                    # lowest-risk portfolio
        out.append(np.hstack([np.clip(w_mk, -clip, clip), w_mv]))
    return np.vstack(out)


class FormulaFeatures:
    """Stands in for the StandardScaler: 351 features -> 351 + 50 formula weights, all scaled.
    Saved as the bundle's "scaler", so real/ scripts and exp06/exp07 work unchanged."""

    def __init__(self, n_assets=25):
        from sklearn.preprocessing import StandardScaler
        self.n_assets = n_assets
        self.scaler = StandardScaler()

    def _build(self, X):
        X = np.asarray(X, dtype=float)
        return np.hstack([X, formula_weights(X, self.n_assets)])

    def fit(self, X):
        self.scaler.fit(self._build(X))
        return self

    def transform(self, X):
        return self.scaler.transform(self._build(X))
