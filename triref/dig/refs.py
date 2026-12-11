"""Reference-law constructors for the three knowledge types.

historical  : Gaussian population law (full / Ledoit-Wolf shrinkage / diagonal), PDF eqs. 3-4
local       : feasible (truncated) box neighbourhoods and Gaussian neighbourhoods, PDF Sec. 3
contrastive : outcome-conditioned record weights with a hard/soft compatibility kernel,
              PDF eqs. 14-15, implemented by resampling whole records (PDF Sec. 4.3)
"""
from __future__ import annotations

import torch


class Gaussian:
    """N(mu, Sigma) sampler; ``kind`` in {'full', 'lw', 'diag'}."""

    def __init__(self, X, kind="full", jitter=1e-6):
        X = X.double()
        n, d = X.shape
        self.mu = X.mean(0)
        Xc = X - self.mu
        S = Xc.T @ Xc / (n - 1)
        if kind == "diag":
            S = torch.diag(torch.diag(S))
        elif kind == "lw":
            S = ledoit_wolf_shrink(Xc, S)
        self.Sigma = S
        eye = torch.eye(d, dtype=S.dtype, device=S.device)
        scale = torch.diag(S).mean().clamp_min(1e-12)
        for k in range(8):
            try:
                self.chol = torch.linalg.cholesky(S + jitter * scale * (10 ** k) * eye)
                break
            except RuntimeError:  # pragma: no cover - numerical fallback
                continue
        self.kind = kind
        self.dtype = X.dtype

    def sample(self, n, gen=None, dtype=torch.float32):
        z = torch.randn(n, self.mu.numel(), generator=gen, device=self.mu.device, dtype=torch.float64)
        return (self.mu + z @ self.chol.T).to(dtype)


def ledoit_wolf_shrink(Xc, S):
    """Ledoit-Wolf shrinkage of the sample covariance toward a scaled identity."""
    n, d = Xc.shape
    mu = torch.trace(S) / d
    delta2 = ((S - mu * torch.eye(d, dtype=S.dtype, device=S.device)) ** 2).sum() / d
    # beta^2 = (1/n^2) sum_k ||x_k x_k^T - S||_F^2 / d   (computed without forming x x^T)
    sq = (Xc ** 2).sum(1)
    beta2 = ((sq ** 2).sum() / n - (S ** 2).sum()) / (n * d)
    beta2 = torch.minimum(beta2, delta2)
    shrink = (beta2 / delta2).clamp(0, 1)
    return shrink * mu * torch.eye(d, dtype=S.dtype, device=S.device) + (1 - shrink) * S


def box_neighbourhood(x, r, n, lo, hi, mutable, gen=None):
    """B = x + r U with U ~ Uniform[-1,1]^d on mutable coordinates, truncated to [lo, hi].

    Independent coordinates, so truncation-by-rejection equals sampling each coordinate
    uniformly on [x_i - r, x_i + r] cap [lo_i, hi_i].  Immutable coordinates stay at x
    (PDF Sec. 3.1).  Note that truncation makes the law asymmetric near a bound.
    """
    a = torch.maximum(x - r, lo)
    b = torch.minimum(x + r, hi)
    u = torch.rand(n, x.numel(), generator=gen, device=x.device, dtype=x.dtype)
    B = a + (b - a) * u
    return torch.where(mutable.view(1, -1), B, x.view(1, -1))


def kernel_weights(outcome_mask, hard_pool=None, hard_x=None, soft_pool=None, soft_x=None,
                   bandwidth=None):
    """Normalised record weights w_j ∝ 1{y_j in Y*} K_c(b_j, x)   (PDF eqs. 14-15).

    hard_*  : (n,) / scalar integer context codes that must match exactly
    soft_*  : (n, m) / (m,) matched coordinates, Gaussian kernel with per-coordinate
              ``bandwidth`` (W = diag(1/h^2)).  bandwidth=None -> no soft matching.
    """
    w = outcome_mask.double()
    if hard_pool is not None:
        w = w * (hard_pool == hard_x).double()
    if soft_pool is not None and bandwidth is not None:
        h = torch.as_tensor(bandwidth, dtype=torch.float64, device=w.device)
        d2 = (((soft_pool.double() - soft_x.double()) / h) ** 2).sum(-1)
        w = w * torch.exp(-0.5 * d2)
    tot = w.sum()
    if tot <= 0:
        return None
    return w / tot


def ess(w):
    """Kish effective sample size of normalised weights."""
    return float(1.0 / (w ** 2).sum())


def resample(pool, w, n, gen=None):
    idx = torch.multinomial(w.float(), n, replacement=True, generator=gen)
    return pool[idx], idx
