"""Distributional Integrated Gradients (IG) engine.

Everything is written for a scalar score ``f`` that maps a batch ``(N, *shape)`` to ``(N,)``.
The central primitive is :func:`pair_ig`, which computes IG for many (input, baseline)
pairs at once with L-node midpoint quadrature (PDF eq. 22), keeping a *separate* path
quadrature for every baseline (PDF Sec. 6: one path point per baseline would add
path-sampling variance to the attribution variance).

A reference law P_k is represented by Monte Carlo draws B ~ P_k; the attribution law
L_k(x) = (T_x)_# P_k is represented by the matching draws Z = T_x(B) (PDF eq. 16).
"""
from __future__ import annotations

import torch

QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def _chunks(n, size):
    for s in range(0, n, size):
        yield s, min(n, s + size)


@torch.no_grad()
def evaluate(f, X, batch=16384):
    """f on a large batch, chunked, without gradients."""
    return torch.cat([f(X[s:e]) for s, e in _chunks(len(X), batch)])


def grad(f, X, batch=16384):
    """Gradient of f at every row of X (chunked)."""
    out = torch.empty_like(X)
    for s, e in _chunks(len(X), batch):
        xs = X[s:e].detach().requires_grad_(True)
        with torch.enable_grad():
            g, = torch.autograd.grad(f(xs).sum(), xs)
        out[s:e] = g
    return out


def pair_ig(f, X, B, L=32, batch=16384, return_grad=False):
    """IG of f at X[j] relative to baseline B[j], for every pair j.

    X, B : (P, *shape).  Returns Z (P, *shape) with
        Z_j = (X_j - B_j) * (1/L) sum_l grad f(B_j + (l-1/2)/L (X_j - B_j))
    and, if ``return_grad``, the path-average gradient Gbar (P, *shape) (PDF eq. 5).
    """
    P = X.shape[0]
    shp = X.shape[1:]
    nd = len(shp)
    alphas = ((torch.arange(L, device=X.device, dtype=X.dtype) + 0.5) / L).view(1, L, *([1] * nd))
    cb = max(1, batch // L)
    Z = torch.empty_like(B)
    G = torch.empty_like(B) if return_grad else None
    for s, e in _chunks(P, cb):
        b = B[s:e]
        diff = X[s:e] - b
        pts = (b.unsqueeze(1) + alphas * diff.unsqueeze(1)).reshape(-1, *shp).detach().requires_grad_(True)
        with torch.enable_grad():
            g, = torch.autograd.grad(f(pts).sum(), pts)
        gbar = g.view(e - s, L, *shp).mean(1)
        Z[s:e] = diff * gbar
        if return_grad:
            G[s:e] = gbar
    return (Z, G) if return_grad else Z


def dist_ig(f, x, B, L=32, batch=16384, return_grad=False):
    """Distributional IG at a single input x (shape) for baseline draws B (M, *shape).

    Returns a dict with draws ``Z`` (M, *shape), the completeness residual per draw
    ``resid`` = 1^T Z - (f(x) - f(B)) and the scores ``fx``, ``fB``.
    """
    X = x.unsqueeze(0).expand_as(B)
    out = pair_ig(f, X, B, L=L, batch=batch, return_grad=return_grad)
    Z, G = out if return_grad else (out, None)
    fx = evaluate(f, x.unsqueeze(0))[0]
    fB = evaluate(f, B, batch)
    resid = Z.flatten(1).sum(1) - (fx - fB)
    res = dict(Z=Z, fx=fx, fB=fB, resid=resid)
    if return_grad:
        res["G"] = G
    return res


def moments(Z, w=None, quantiles=True, cov=False, region_mat=None):
    """Summaries of an attribution law from draws Z (M, *shape) (PDF eqs. 17-18).

    mean m, variance v, RMS R = sqrt(m^2+v), E|Z|, Pr(Z>0), quantiles; full covariance
    if ``cov`` (small d only); ``region_mat`` (d, K) gives the covariance of region sums
    Z @ region_mat, which is the tractable object for images.
    """
    shp = Z.shape[1:]
    Zf = Z.flatten(1)
    M = Zf.shape[0]
    if w is None:
        m = Zf.mean(0)
        v = Zf.var(0, unbiased=True) if M > 1 else torch.zeros_like(m)
        absm = Zf.abs().mean(0)
        ppos = (Zf > 0).float().mean(0)
    else:
        w = w / w.sum()
        m = (w[:, None] * Zf).sum(0)
        v = (w[:, None] * (Zf - m) ** 2).sum(0)
        absm = (w[:, None] * Zf.abs()).sum(0)
        ppos = (w[:, None] * (Zf > 0).float()).sum(0)
    res = dict(mean=m.view(shp), var=v.view(shp), rms=torch.sqrt(m ** 2 + v).view(shp),
               absmean=absm.view(shp), ppos=ppos.view(shp))
    if quantiles and w is None and M > 1:
        q = torch.tensor(QUANTILES, device=Z.device, dtype=Z.dtype)
        res["quantiles"] = torch.quantile(Zf, q, dim=0).view(len(QUANTILES), *shp)
    if cov and M > 1:
        res["cov"] = torch.cov(Zf.T)
    if region_mat is not None and M > 1:
        A = Zf @ region_mat
        res["region_mean"] = A.mean(0)
        res["region_cov"] = torch.cov(A.T)
    return res


# ----------------------------------------------------------------------------------------
# Point-attribution baselines (all return a tensor shaped like x)
# ----------------------------------------------------------------------------------------

def saliency(f, x):
    return grad(f, x.unsqueeze(0))[0]


def grad_x_input(f, x, ref=None):
    """Gradient x (input - ref); ref=0 is the classical Gradient*Input."""
    g = saliency(f, x)
    return g * (x if ref is None else x - ref)


def ig_single(f, x, b, L=32):
    return pair_ig(f, x.unsqueeze(0), b.unsqueeze(0), L=L)[0]


def smoothgrad(f, x, noise, batch=16384):
    """SmoothGrad with an explicit perturbation sample ``noise`` (n, *shape).

    Returns (mean gradient, RMS gradient) over x + noise.
    """
    G = grad(f, x.unsqueeze(0) + noise, batch)
    return G.mean(0), torch.sqrt((G ** 2).mean(0))
