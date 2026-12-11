# shared pieces for exp06-exp08, so every experiment scores portfolios
# exactly the way ml/train.py does
#
#   test_split(market_id)          same 80/20 market split as train.py
#   predict_weights(bundle, X)     scale -> predict -> fix so weights sum to 1
#   ce_losses(...)                 ce loss for model / markowitz / even split, all rows at once

from pathlib import Path

import numpy as np

from src.metrics import GAMMA

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"


def test_split(market_id, split_seed=0):
    """True for training rows. split_seed=0 reproduces train.py exactly."""
    n_markets = market_id.max() + 1
    shuffled = np.random.default_rng(split_seed).permutation(n_markets)
    train_markets = shuffled[: int(0.8 * n_markets)]
    return np.isin(market_id, train_markets)


def predict_weights(bundle, X):
    """bundle is the {"model", "scaler"} dict saved by train.py"""
    pred = bundle["model"].predict(bundle["scaler"].transform(X))
    n = pred.shape[1]
    return pred + (1.0 - pred.sum(axis=1, keepdims=True)) / n


def _ce(w, mu, Sigma, gamma=GAMMA):
    # w'mu - (gamma/2) w'Sigma w, one value per row
    return np.einsum("ij,ij->i", w, mu) - (gamma / 2) * np.einsum("ij,ijk,ik->i", w, Sigma, w)


def ce_losses(rows, w_model, d, chunk=20_000):
    """Monthly ce loss of model / markowitz / even split on the given rows.

    Same formula as src.metrics.ce_loss, just done for many rows at once.
    rows    : indices into the data file
    w_model : predicted weights for those rows, same order
    d       : the loaded npz (needs y, market_id, market_mu, market_Sigma, w_markowitz)
    """
    y, market_id = d["y"], d["market_id"]
    mu_all, Sigma_all, w_mk = d["market_mu"], d["market_Sigma"], d["w_markowitz"]
    n = y.shape[1]
    out = {"model": [], "markowitz": [], "even split": []}

    for start in range(0, len(rows), chunk):            # chunks keep memory small
        r = rows[start:start + chunk]
        m = market_id[r]
        mu, Sigma, w_star = mu_all[m], Sigma_all[m], y[r]
        best = _ce(w_star, mu, Sigma)
        out["model"].append(best - _ce(w_model[start:start + chunk], mu, Sigma))
        out["markowitz"].append(best - _ce(w_mk[r], mu, Sigma))
        out["even split"].append(best - _ce(np.full_like(w_star, 1.0 / n), mu, Sigma))

    return {k: np.concatenate(v) for k, v in out.items()}
