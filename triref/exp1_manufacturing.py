#!/usr/bin/env python
"""Experiment I (attribution part): knowledge-aware distributional IG on the synthetic
compliant-assembly regression of PDF Sec. 9.1.

    f*(x) = x1 + 3 tanh(k x2) + 2 x3 + 4 x4 sigmoid(-k x2) + 0.5 x1 x5

Sub-studies (each on the oracle f* and on an MLP f_hat trained on exploration data):
  H  historical reference : root-cause attribution vs. oracle restoration effects
  L  local reference      : finite-radius responsiveness vs. oracle feasible interventions
  C  contrastive reference: matched vs. unmatched outcome contrast, context leakage,
                            and an oracle feature-transplant test of the ranking
  D  distributional diagnostics at x0: A(x) matrices, convergence in M and L,
                            completeness identities, joint laws, pooled reference

Usage:  python exp1_manufacturing.py --seeds 10 --device cuda
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dig import ig as dig  # noqa: E402
from dig import plotting as P  # noqa: E402
from dig import refs  # noqa: E402
from dig import stats as st  # noqa: E402

NAMES = ["x1 position", "x2 fixture", "x3 joining", "x4 compens.", "x5 stiffness", "x6 nuisance"]
SHORT = ["x1", "x2", "x3", "x4", "x5", "x6"]
D = 6
MUT = [0, 1, 2, 3]
COST = np.array([5.0, 1.0, 0.5, 1.0])
INF = 1e6
LO = [-1.0, -4.0, 0.0, -3.0, -INF, -INF]
HI = [7.0, 4.0, 2.0, 3.0, INF, INF]
X0 = [4.0, 3.0, 1.0, 0.0, 1.0, 0.0]
DESIRED_TOL = 0.25
DEFECT = 8.0


# ----------------------------------------------------------------------------------------
# Oracle, data generator, predictor
# ----------------------------------------------------------------------------------------

def f_star(X, k=2.0):
    return (X[:, 0] + 3 * torch.tanh(k * X[:, 1]) + 2 * X[:, 2]
            + 4 * X[:, 3] * torch.sigmoid(-k * X[:, 1]) + 0.5 * X[:, 0] * X[:, 4])


class World:
    """Common stochastic generator X = (D, 3-6R, J, A, M, 0) + eps, eps ~ N(0, Sigma_X)."""

    def __init__(self, rho, device, gen):
        sd = torch.tensor([0.1, 0.1, 0.1, 0.1, 0.1, 1.0], dtype=torch.float64)
        C = torch.eye(D, dtype=torch.float64)
        for i, j in itertools.permutations(range(4), 2):  # correlated process noise x1..x4
            C[i, j] = rho
        self.Sigma = (sd[:, None] * C * sd[None, :])
        self.chol = torch.linalg.cholesky(self.Sigma).float().to(device)
        self.device = device
        self.gen = gen
        self.lo = torch.tensor(LO, device=device)
        self.hi = torch.tensor(HI, device=device)

    def U(self, n, a, b):
        return a + (b - a) * torch.rand(n, generator=self.gen, device=self.device)

    def bern(self, n, p):
        return (torch.rand(n, generator=self.gen, device=self.device) < p).float()

    def records(self, Dv, R, J, A, M):
        mean = torch.stack([Dv, 3 - 6 * R, J, A, M, torch.zeros_like(Dv)], 1)
        X = mean + torch.randn(len(Dv), D, generator=self.gen, device=self.device) @ self.chol.T
        for _ in range(100):  # physical bounds by rejection
            bad = ((X < self.lo) | (X > self.hi)).any(1)
            if not bad.any():
                break
            X[bad] = mean[bad] + torch.randn(int(bad.sum()), D, generator=self.gen,
                                             device=self.device) @ self.chol.T
        X[:, :4] = torch.maximum(torch.minimum(X[:, :4], self.hi[:4]), self.lo[:4])
        return X

    def routine(self, n, M=None):
        z = torch.zeros(n, device=self.device)
        M = self.bern(n, 0.5) if M is None else M
        return self.records(z, z, z + 1, z, M), M

    def disturbed(self, n):
        z = torch.zeros(n, device=self.device)
        M = self.bern(n, 0.5)
        return self.records(self.U(n, 2, 6), z, z + 1, z, M), M

    def alternative(self, n, p_m1=0.2, p_r1=0.8):
        """Alternative trials: mostly switched configuration R=1, varied joining/compensation;
        context imbalance P(M=1)=p_m1 (controlled, PDF Sec. 9.1)."""
        M = self.bern(n, p_m1)
        R = self.bern(n, p_r1)
        return self.records(self.U(n, 2, 6), R, self.U(n, 0, 2), self.U(n, -3, 0.5), M), M

    def exploration(self, n):
        X = torch.stack([self.U(n, -1, 7), self.U(n, -4, 4), self.U(n, 0, 2), self.U(n, -3, 3),
                         self.bern(n, 0.5) + 0.1 * torch.randn(n, generator=self.gen, device=self.device),
                         torch.randn(n, generator=self.gen, device=self.device)], 1)
        return X

    def observe(self, X, k):
        return f_star(X, k) + 0.05 * torch.randn(len(X), generator=self.gen, device=self.device)


class MLP(nn.Module):
    def __init__(self, mu, sd, width=128):
        super().__init__()
        self.register_buffer("mu", mu)
        self.register_buffer("sd", sd)
        self.net = nn.Sequential(nn.Linear(D, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, X):
        return self.net((X - self.mu) / self.sd).squeeze(-1)


def train_mlp(world, k, n_train, device, epochs, seed):
    torch.manual_seed(seed)
    X = world.exploration(n_train)
    Y = world.observe(X, k)
    Xv = world.exploration(2000)
    Yv = f_star(Xv, k)
    net = MLP(X.mean(0), X.std(0)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    steps = epochs * (n_train // 256)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for ep in range(epochs):
        perm = torch.randperm(n_train, device=device)
        for s in range(0, n_train - 255, 256):
            idx = perm[s:s + 256]
            loss = ((net(X[idx]) - Y[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        pv = net(Xv)
        rmse = float(torch.sqrt(((pv - Yv) ** 2).mean()))
        r2 = float(1 - ((pv - Yv) ** 2).sum() / ((Yv - Yv.mean()) ** 2).sum())
    return net, dict(val_rmse=rmse, val_r2=r2)


# ----------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------

def multi_dist_ig(f, X, Bs, L):
    """X (n, d), Bs (n, M, d) -> Z (n, M, d)."""
    n, M, d = Bs.shape
    Z = dig.pair_ig(f, X[:, None, :].expand(n, M, d).reshape(-1, d), Bs.reshape(-1, d), L=L,
                    batch=1 << 18)
    return Z.view(n, M, d)


def multi_grad(f, X):
    return dig.grad(f, X, batch=1 << 18)


def per_context(pool, Mlab, kind):
    return {m: refs.Gaussian(pool[Mlab == m], kind) for m in (0, 1)}


def sample_ctx(gauss, Mx, Mdraw, gen, device):
    """(n, Mdraw, d) Gaussian draws from the law of the matching context of each point."""
    out = torch.empty(len(Mx), Mdraw, D, device=device)
    for m in (0, 1):
        idx = (Mx == m).nonzero().squeeze(-1)
        if len(idx):
            out[idx] = gauss[m].sample(len(idx) * Mdraw, gen).to(device).view(len(idx), Mdraw, D)
    return out


def sample_pool_ctx(pool, Mlab, Mx, Mdraw, gen):
    out = torch.empty(len(Mx), Mdraw, D, device=pool.device)
    for m in (0, 1):
        idx = (Mx == m).nonzero().squeeze(-1)
        cand = (Mlab == m).nonzero().squeeze(-1)
        if len(idx):
            j = torch.randint(len(cand), (len(idx), Mdraw), generator=gen, device=pool.device)
            out[idx] = pool[cand[j]]
    return out


# ----------------------------------------------------------------------------------------
# H: historical reference
# ----------------------------------------------------------------------------------------

def study_historical(models, world, k, cfg, gen):
    dev = cfg.device
    n = cfg.n_points
    hist, hM = world.routine(5000)
    gfull = per_context(hist, hM, "full")
    gdiag = per_context(hist, hM, "diag")
    Xexp = world.exploration(5000)
    desired_pool, dM = world.alternative(5000)
    ydes = world.observe(desired_pool, k).abs() <= DESIRED_TOL

    # test points: routine + injected disturbances on a random non-empty subset of x1..x4
    X, Mx = world.routine(n)
    S = (torch.rand(n, 4, generator=gen, device=dev) < 0.5)
    S[S.sum(1) == 0, torch.randint(4, (1,), generator=gen, device=dev)] = True
    sgn = torch.where(torch.rand(n, 4, generator=gen, device=dev) < 0.5, -1.0, 1.0)
    mag = torch.stack([world.U(n, 2, 6), world.U(n, 0.5, 2.0), world.U(n, 0.3, 0.9), world.U(n, 0.5, 2.0)], 1)
    sgn[:, 0] = 1.0  # positioning disturbance D in [2,6]
    X[:, :4] = X[:, :4] + S.float() * sgn * mag
    X[:, :4] = torch.maximum(torch.minimum(X[:, :4], world.hi[:4]), world.lo[:4])
    Sfull = torch.cat([S, torch.zeros(n, 2, dtype=torch.bool, device=dev)], 1)

    # oracle restoration effect r_i = f*(x) - E_b f*(x with x_i <- b_i), b ~ matched history
    Bh = sample_pool_ctx(hist, hM, Mx, 256, gen)
    fx = f_star(X, k)
    rest = torch.zeros(n, D, device=dev)
    for i in range(D):
        Xi = X[:, None, :].repeat(1, 256, 1)
        Xi[:, :, i] = Bh[:, :, i]
        rest[:, i] = fx - f_star(Xi.view(-1, D), k).view(n, 256).mean(1)
    relevant = rest.abs() > 0.1

    Mdraw, L = cfg.M, cfg.L
    out = {}
    for mname, f in models.items():
        B_full = sample_ctx(gfull, Mx, Mdraw, gen, dev)
        B_diag = sample_ctx(gdiag, Mx, Mdraw, gen, dev)
        B_emp = sample_pool_ctx(hist, hM, Mx, Mdraw, gen)
        B_exp = Xexp[torch.randint(len(Xexp), (n, Mdraw), generator=gen, device=dev)]
        mu = torch.stack([gfull[int(m)].mu.float().to(dev) for m in Mx])
        sdv = torch.stack([torch.sqrt(torch.diag(gfull[int(m)].Sigma)).float().to(dev) for m in Mx])
        # pooled reference: equal mixture of historical, local box (r=.5) and desired outcomes
        nb = Mdraw // 3
        loc = X[:, None, :] + 0.5 * (2 * torch.rand(n, nb, D, generator=gen, device=dev) - 1) * \
            torch.tensor([1, 1, 1, 1, 0, 0.], device=dev)
        dpool = desired_pool[ydes]
        B_mix = torch.cat([B_full[:, :nb], loc,
                           dpool[torch.randint(len(dpool), (n, Mdraw - 2 * nb), generator=gen, device=dev)]], 1)
        Zf = multi_dist_ig(f, X, B_full, L)
        A = {
            "N dist-IG (Gauss full)": Zf.mean(1),
            "N dist-IG (Gauss diag)": multi_dist_ig(f, X, B_diag, L).mean(1),
            "N dist-IG (empirical)": multi_dist_ig(f, X, B_emp, L).mean(1),
            "IG mean-baseline": dig.pair_ig(f, X, mu, L=L),
            "IG zero-baseline": dig.pair_ig(f, X, torch.zeros_like(X), L=L),
            "Expected Gradients (explor.)": multi_dist_ig(f, X, B_exp, L).mean(1),
            "Pooled reference (N+C+O)": multi_dist_ig(f, X, B_mix, L).mean(1),
            "Gradient x Input": multi_grad(f, X) * X,
            "Gradient x (x - mu_N)": multi_grad(f, X) * (X - mu),
            "z-score (no model)": (X - mu) / sdv,
        }
        ours = {"N dist-IG (Gauss full)", "N dist-IG (Gauss diag)", "N dist-IG (empirical)"}
        res = {}
        Rn = rest.cpu().numpy()
        for name, a in A.items():
            an = a.detach().cpu().numpy()
            absn = np.abs(an)
            share_irrel = (absn * (~relevant).cpu().numpy()).sum(1) / (absn.sum(1) + 1e-12)
            top1 = (absn.argmax(1) == np.abs(Rn).argmax(1)).mean()
            # x4 shifted while gated off (x2 ~ 3): detected shift, not prediction-relevant
            m4 = (S[:, 3] & ~relevant[:, 3]).cpu().numpy()
            res[name] = dict(
                cosine_vs_restoration=float(np.nanmean(st.cosine_rows(an, Rn))),
                top1_vs_restoration=float(top1),
                blame_on_irrelevant=float(share_irrel.mean()),
                share_on_gated_x4_shift=float((absn[m4, 3] / (absn[m4].sum(1) + 1e-12)).mean()) if m4.any() else np.nan,
                auroc_shift_detection=st.auroc(absn[:, :4].ravel(), Sfull[:, :4].cpu().numpy().ravel()),
                auroc_relevance=st.auroc(absn.ravel(), relevant.cpu().numpy().ravel()),
            )
        # distributional extras for the proposed law
        Zn = Zf.detach()
        mo_ppos = (Zn > 0).float().mean(1)
        res["_dist"] = dict(
            completeness_resid=float((Zn.sum(2) - (f(X)[:, None] - dig.evaluate(f, B_full.view(-1, D)).view(n, Mdraw))).abs().max()),
            mean_sign_consistency_relevant=float(torch.maximum(mo_ppos, 1 - mo_ppos)[relevant].mean()),
            mean_sign_consistency_irrelevant=float(torch.maximum(mo_ppos, 1 - mo_ppos)[~relevant].mean()),
        )
        # Gaussian-vs-empirical covariance error (dependence matters when rho is large)
        sub = torch.arange(min(n, 100), device=dev)
        Bbig_emp = sample_pool_ctx(hist, hM, Mx[sub], 2048, gen)
        errs = {}
        for kind, g in (("full", gfull), ("diag", gdiag)):
            Bg = sample_ctx(g, Mx[sub], 2048, gen, dev)
            Zg = multi_dist_ig(f, X[sub], Bg, 16)
            Ze = multi_dist_ig(f, X[sub], Bbig_emp, 16)
            e = []
            for j in range(len(sub)):
                Cg, Ce = torch.cov(Zg[j].T), torch.cov(Ze[j].T)
                e.append(float(torch.linalg.norm(Cg - Ce) / (torch.linalg.norm(Ce) + 1e-12)))
            errs[kind] = float(np.mean(e))
        res["_dist"]["cov_relerr_gauss_full"] = errs["full"]
        res["_dist"]["cov_relerr_gauss_diag"] = errs["diag"]
        res["_ours"] = sorted(ours)
        out[mname] = res
    return out


# ----------------------------------------------------------------------------------------
# L: local reference
# ----------------------------------------------------------------------------------------

RADII = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0]


def local_points(world, n, stratum):
    if stratum == "saturated":
        x2 = world.U(n, 2.0, 3.8)
    else:
        x2 = world.U(n, -0.75, 0.75)
    return torch.stack([world.U(n, 0, 6), x2, world.U(n, 0.2, 1.8), world.U(n, -1.5, 1.5),
                        world.bern(n, 0.5), torch.randn(n, generator=world.gen, device=world.device)], 1)


def box_multi(X, r, Mdraw, gen, lo, hi):
    n = len(X)
    mut = torch.tensor([1, 1, 1, 1, 0, 0], dtype=torch.bool, device=X.device)
    a = torch.maximum(X - r, lo)
    b = torch.minimum(X + r, hi)
    u = torch.rand(n, Mdraw, D, generator=gen, device=X.device)
    B = a[:, None] + (b - a)[:, None] * u
    return torch.where(mut, B, X[:, None, :])


def local_scores(f, X, r, Mdraw, L, gen, lo, hi):
    n = len(X)
    B = box_multi(X, r, Mdraw, gen, lo, hi)
    Z, Gp = dig.pair_ig(f, X[:, None, :].expand_as(B).reshape(-1, D), B.reshape(-1, D), L=L,
                        batch=1 << 18, return_grad=True)
    Z = Z.view(n, Mdraw, D)
    Gp = Gp.view(n, Mdraw, D)
    disp2 = ((B - X[:, None]) ** 2).mean(1)
    S_C = torch.sqrt((Z ** 2).mean(1) / disp2.clamp_min(1e-30))
    m = Z.mean(1)
    R_C = torch.sqrt(m ** 2 + Z.var(1))
    g0 = multi_grad(f, X)
    Gn = multi_grad(f, B.reshape(-1, D)).view(n, Mdraw, D)
    # one-at-a-time finite differences at the same (truncated) scale
    fd = torch.zeros(n, D, device=X.device)
    for i in MUT:
        xp = X.clone()
        xm = X.clone()
        xp[:, i] = torch.minimum(X[:, i] + r, hi[i])
        xm[:, i] = torch.maximum(X[:, i] - r, lo[i])
        fd[:, i] = (f(xp) - f(xm)).abs() / (xp[:, i] - xm[:, i]).clamp_min(1e-12)
    return {
        "S_C local dist-IG (ours)": S_C,
        "RMS R_C local dist-IG (ours)": R_C,
        "|mean Z_C| local IG": m.abs(),
        "|Gradient|": g0.abs(),
        "SmoothGrad |E g|": Gn.mean(1).abs(),
        "SmoothGrad RMS sqrt(E g^2)": torch.sqrt((Gn ** 2).mean(1)),
        "Finite difference (1-at-a-time)": fd,
    }, dict(Z=Z, Gp=Gp, B=B)


def oracle_response(fo, X, r, Mdraw, gen, lo, hi):
    """T_i(r) = sqrt(E[(f(x + delta e_i) - f(x))^2] / E[delta^2]), delta from the same
    truncated one-coordinate law: response to permitted single-feature actions."""
    n = len(X)
    T = torch.zeros(n, D, device=X.device)
    fx = fo(X)
    for i in MUT:
        a = torch.maximum(X[:, i] - r, lo[i])
        b = torch.minimum(X[:, i] + r, hi[i])
        dl = a[:, None] + (b - a)[:, None] * torch.rand(n, Mdraw, generator=gen, device=X.device) - X[:, i:i + 1]
        Xi = X[:, None, :].repeat(1, Mdraw, 1)
        Xi[:, :, i] += dl
        df = fo(Xi.view(-1, D)).view(n, Mdraw) - fx[:, None]
        T[:, i] = torch.sqrt((df ** 2).mean(1) / (dl ** 2).mean(1).clamp_min(1e-30))
    return T


def study_local(models, world, k, cfg, gen):
    lo, hi = world.lo, world.hi
    fo = lambda Z: f_star(Z, k)
    out = {}
    for stratum in ("saturated", "responsive"):
        X = local_points(world, cfg.n_points // 2, stratum)
        for mname, f in models.items():
            per_r = {}
            for r in RADII:
                sc, _ = local_scores(f, X, r, cfg.M, cfg.L, gen, lo, hi)
                T = oracle_response(fo, X, r, cfg.M, gen, lo, hi)
                Tm = oracle_response(f, X, r, cfg.M, gen, lo, hi)
                per_r[r] = {}
                for name, s in sc.items():
                    sn = s[:, MUT].detach().cpu().numpy()
                    tn = T[:, MUT].cpu().numpy()
                    tm = Tm[:, MUT].detach().cpu().numpy()
                    per_r[r][name] = dict(
                        spearman_vs_oracle=float(np.nanmean(st.spearman_rows(sn, tn))),
                        top1_vs_oracle=float((sn.argmax(1) == tn.argmax(1)).mean()),
                        spearman_vs_model_response=float(np.nanmean(st.spearman_rows(sn, tm))),
                        cost_top1_vs_oracle=float(((sn / COST).argmax(1) == (tn / COST).argmax(1)).mean()),
                    )
            out[f"{stratum}/{mname}"] = per_r
    return out


# ----------------------------------------------------------------------------------------
# C: contrastive reference
# ----------------------------------------------------------------------------------------

BANDWIDTHS = [0.25, 0.5, 1.0, 2.0]


def study_contrastive(models, world, k, cfg, gen):
    dev = cfg.device
    hist, hM = world.routine(5000)
    alt, aM = world.alternative(5000)
    dist_, dMl = world.disturbed(2000)
    pool = torch.cat([hist, alt, dist_])
    pM = torch.cat([hM, aM, dMl]).long()
    Y = world.observe(pool, k)
    desired = Y.abs() <= DESIRED_TOL
    gfull = per_context(hist, hM, "full")
    Xexp = world.exploration(5000)

    n = cfg.n_points // 2
    X, Mx = world.disturbed(n)
    Mx = Mx.long()

    variants = {"O unmatched": dict(hard=False, h=None), "O hard ctx (M)": dict(hard=True, h=None)}
    for h in BANDWIDTHS:
        variants[f"O hard M + soft x1 (h={h})"] = dict(hard=True, h=h)
    MAIN = "O hard M + soft x1 (h=0.5)"

    # per-point weights for each variant
    W = {}
    diag = {v: dict(ess=[], bal_x1=[], bal_M=[], support=[]) for v in variants}
    for v, spec in variants.items():
        Wv = []
        for j in range(n):
            w = refs.kernel_weights(desired, pM if spec["hard"] else None, Mx[j] if spec["hard"] else None,
                                    pool[:, :1] if spec["h"] else None, X[j, :1] if spec["h"] else None,
                                    [spec["h"]] if spec["h"] else None)
            Wv.append(w)
            if w is None:
                diag[v]["support"].append(0.0)
                continue
            diag[v]["support"].append(1.0)
            diag[v]["ess"].append(refs.ess(w))
            diag[v]["bal_x1"].append(float(((w * pool[:, 0].double()).sum() - X[j, 0]).abs()))
            diag[v]["bal_M"].append(float(((w * pM.double()).sum() - Mx[j]).abs()))
        W[v] = Wv
    diag_s = {v: {kk: float(np.mean(vv)) if len(vv) else np.nan for kk, vv in d.items()} for v, d in diag.items()}

    def draws(v, Mdraw):
        out = torch.empty(n, Mdraw, D, device=dev)
        for j in range(n):
            w = W[v][j]
            if w is None:  # no compatible support: disclose; fall back to hard-only pool
                w = W["O hard ctx (M)"][j]
            out[j] = refs.resample(pool, w, Mdraw, gen)[0]
        return out

    res = {"_matching": diag_s}
    dest = draws(MAIN, 64)  # common transplant destinations for every ranking method
    fo = lambda Z: f_star(Z, k)
    base_loss = fo(X).abs()
    for mname, f in models.items():
        rankings = {}
        mo = {}
        for v in variants:
            B = draws(v, cfg.M)
            Z = multi_dist_ig(f, X, B, cfg.L)
            m = Z.mean(1)
            mo[v] = m
            absm = m.abs()
            tot = absm.sum(1) + 1e-12
            res.setdefault(mname, {})[v] = dict(
                share_x5_context=float((absm[:, 4] / tot).mean()),
                share_x1_disturbance=float((absm[:, 0] / tot).mean()),
                share_mechanism_x2x3x4=float((absm[:, 1:4].sum(1) / tot).mean()),
                sign_consistency_x2=float(torch.maximum((Z[:, :, 1] > 0).float().mean(1),
                                                        (Z[:, :, 1] <= 0).float().mean(1)).mean()),
            )
            rankings[v] = absm
        mu = torch.stack([gfull[int(m)].mu.float().to(dev) for m in Mx])
        Bh = sample_ctx(gfull, Mx, cfg.M, gen, dev)
        rankings["N historical dist-IG"] = multi_dist_ig(f, X, Bh, cfg.L).mean(1).abs()
        rankings["IG zero-baseline"] = dig.pair_ig(f, X, torch.zeros_like(X), L=cfg.L).abs()
        rankings["IG mean-baseline (mu_N)"] = dig.pair_ig(f, X, mu, L=cfg.L).abs()
        Bx = Xexp[torch.randint(len(Xexp), (n, cfg.M), generator=gen, device=dev)]
        rankings["Expected Gradients (explor.)"] = multi_dist_ig(f, X, Bx, cfg.L).mean(1).abs()
        g = multi_grad(f, X)
        rankings["Gradient x Input"] = (g * X).abs()
        rankings["|Gradient|"] = g.abs()
        noise = 0.25 * torch.randn(n, 128, D, generator=gen, device=dev) * torch.tensor([1, 1, 1, 1, 0, 0.], device=dev)
        rankings["SmoothGrad |E g|"] = multi_grad(f, (X[:, None] + noise).view(-1, D)).view(n, 128, D).mean(1).abs()
        rankings["Random order"] = torch.rand(n, D, generator=gen, device=dev)

        # transplant test: copy the top-k mutable features (by each ranking) from common
        # matched desired destinations; oracle |f*| after each k.  AUC normalised by |f*(x)|.
        def curve(order):
            vals = [base_loss]
            Xc = X[:, None, :].repeat(1, dest.shape[1], 1)
            for t in range(4):
                idx = order[:, t]
                Xc[torch.arange(n), :, idx] = dest[torch.arange(n), :, idx]
                vals.append(fo(Xc.view(-1, D)).view(n, -1).abs().mean(1))
            return torch.stack(vals, 1) / base_loss[:, None]

        tr = {}
        for name, s in rankings.items():
            order = torch.argsort(s[:, MUT], dim=1, descending=True)
            c = curve(order)
            tr[name] = dict(auc=float(c[:, :4].mean()), curve=c.mean(0).cpu().tolist())
        # oracle-best permutation (per point) as a floor
        best = None
        for perm in itertools.permutations(range(4)):
            c = curve(torch.tensor(perm, device=dev)[None].repeat(n, 1))
            a = c[:, :4].mean(1)
            best = a if best is None else torch.minimum(best, a)
        tr["Oracle-best order"] = dict(auc=float(best.mean()), curve=None)
        res[mname]["_transplant"] = tr
        res[mname]["_mean_attr_main"] = mo[MAIN].mean(0).cpu().tolist()
        res[mname]["_mean_attr_unmatched"] = mo["O unmatched"].mean(0).cpu().tolist()
    return res


# ----------------------------------------------------------------------------------------
# D: distributional diagnostics at x0 (single seed)
# ----------------------------------------------------------------------------------------

def study_x0(models, world, k, cfg, gen):
    dev = cfg.device
    x0 = torch.tensor(X0, device=dev)
    hist, hM = world.routine(5000)
    g1 = refs.Gaussian(hist[hM == 1], "full")
    alt, aM = world.alternative(5000)
    pool = torch.cat([hist, alt])
    pM = torch.cat([hM, aM]).long()
    Y = world.observe(pool, k)
    outcome_sets = {"desired |Y|<=.25": Y.abs() <= DESIRED_TOL, "defect Y>=8": Y >= DEFECT,
                    "defect Y<=-8": Y <= -DEFECT}
    out = {}
    for mname, f in models.items():
        laws = {}
        laws["N historical (Gauss, ctx M=1)"] = g1.sample(4096, gen).to(dev)
        for r in (0.1, 1.0, 3.0):
            laws[f"C local box r={r}"] = refs.box_neighbourhood(
                x0, r, 4096, world.lo, world.hi, torch.tensor([1, 1, 1, 1, 0, 0], dtype=torch.bool, device=dev), gen)
        ess_ = {}
        for oname, om in outcome_sets.items():
            w = refs.kernel_weights(om, pM, torch.tensor(1, device=dev), pool[:, :1], x0[:1], [0.5])
            if w is None:
                continue
            ess_[oname] = refs.ess(w)
            laws[f"O {oname} (matched)"] = refs.resample(pool, w, 4096, gen)[0]
        summ = {}
        Zs = {}
        for lname, B in laws.items():
            r_ = dig.dist_ig(f, x0, B, L=64)
            mo = dig.moments(r_["Z"], cov=True)
            Zs[lname] = r_["Z"].cpu().numpy()
            C = mo["cov"]
            summ[lname] = dict(
                mean=mo["mean"].cpu().tolist(), var=mo["var"].cpu().tolist(), rms=mo["rms"].cpu().tolist(),
                ppos=mo["ppos"].cpu().tolist(), q05=mo["quantiles"][0].cpu().tolist(),
                q95=mo["quantiles"][-1].cpu().tolist(), cov=C.cpu().tolist(),
                eq19_lhs=float(mo["mean"].sum()), eq19_rhs=float(r_["fx"] - r_["fB"].mean()),
                eq20_lhs=float(C.sum()), eq20_rhs=float(r_["fB"].var()),
                sum_marginal_var=float(torch.diag(C).sum()),
                max_completeness_resid=float(r_["resid"].abs().max()),
            )
        # pooled law (eq. 30) of N, C(r=1), O-desired with equal weights
        keys = ["N historical (Gauss, ctx M=1)", "C local box r=1.0", "O desired |Y|<=.25 (matched)"]
        keys = [kk for kk in keys if kk in Zs]
        Zmix = np.concatenate([Zs[kk][:1365] for kk in keys])
        summ["Pooled N+C+O (labels discarded)"] = dict(mean=Zmix.mean(0).tolist(), var=Zmix.var(0, ddof=1).tolist(),
                                                     rms=np.sqrt(Zmix.mean(0) ** 2 + Zmix.var(0, ddof=1)).tolist())
        out[mname] = dict(summary=summ, ess=ess_, fx0=float(f(x0[None])[0]),
                          Z_pairs={kk: Zs[kk][:1500, [1, 3]].tolist() for kk in Zs if kk.startswith("O desired")})
        # convergence in M and L (reference: M=8192, L=256) for the matched desired law
        if "O desired |Y|<=.25 (matched)" in laws:
            w = refs.kernel_weights(outcome_sets["desired |Y|<=.25"], pM, torch.tensor(1, device=dev),
                                    pool[:, :1], x0[:1], [0.5])
            Bbig = refs.resample(pool, w, 8192, gen)[0]
            Zref = dig.dist_ig(f, x0, Bbig, L=256)["Z"]
            mref, vref = Zref.mean(0), Zref.var(0)
            conv = {}
            for Mm in (32, 128, 512, 2048):
                for Ll in (4, 8, 16, 32, 64, 128):
                    errs_m, errs_v, res_ = [], [], []
                    for rep in range(10):
                        idx = torch.randint(8192, (Mm,), generator=gen, device=dev)
                        r_ = dig.dist_ig(f, x0, Bbig[idx], L=Ll)
                        Z = r_["Z"]
                        errs_m.append(float(torch.linalg.norm(Z.mean(0) - mref) / torch.linalg.norm(mref)))
                        errs_v.append(float(torch.linalg.norm(Z.var(0) - vref) / torch.linalg.norm(vref)))
                        res_.append(float(r_["resid"].abs().mean()))
                    conv[f"{Mm},{Ll}"] = dict(mean_relerr=np.mean(errs_m), var_relerr=np.mean(errs_v),
                                              completeness_resid=np.mean(res_))
            out[mname]["convergence"] = conv
    # local radius curves at x0 (oracle) for figure, also for several saturation k
    curves = {}
    for kk in (0.5, 1.0, 2.0, 4.0, 8.0):
        fo = lambda Z, kk=kk: f_star(Z, kk)
        rows = []
        for r in RADII:
            sc, _ = local_scores(fo, x0[None], r, 4096, 64, gen, world.lo, world.hi)
            T = oracle_response(fo, x0[None], r, 4096, gen, world.lo, world.hi)
            rows.append(dict(r=r, S_C=sc["S_C local dist-IG (ours)"][0].cpu().tolist(),
                             grad=sc["|Gradient|"][0].cpu().tolist(),
                             sg=sc["SmoothGrad |E g|"][0].cpu().tolist(), T=T[0].cpu().tolist()))
        curves[str(kk)] = rows
    out["local_curves_oracle"] = curves
    return out


# ----------------------------------------------------------------------------------------
# main + figures
# ----------------------------------------------------------------------------------------

def run(cfg):
    dev = cfg.device
    t0 = time.time()
    results = dict(config=vars(cfg), seeds={})
    for seed in range(cfg.seeds):
        gen = torch.Generator(device=dev).manual_seed(1000 + seed)
        world0 = World(0.0, dev, gen)
        net, fit = train_mlp(world0, cfg.k, cfg.n_train, dev, cfg.epochs, seed)
        models = {"oracle": lambda Z: f_star(Z, cfg.k), "trained": net}
        sres = dict(fit=fit, hist={})
        for rho in cfg.rhos:
            sres["hist"][str(rho)] = study_historical(models, World(rho, dev, gen), cfg.k, cfg, gen)
        sres["local"] = study_local(models, world0, cfg.k, cfg, gen)
        sres["contrastive"] = study_contrastive(models, world0, cfg.k, cfg, gen)
        if seed == 0:
            sres["x0"] = study_x0(models, world0, cfg.k, cfg, gen)
        results["seeds"][seed] = sres
        print(f"[exp1] seed {seed} done  fit={fit}  t={time.time() - t0:.0f}s", flush=True)
    st.dump(results, os.path.join(cfg.out, "exp1_raw.json"))
    summary = summarise(results, cfg)
    st.dump(summary, os.path.join(cfg.out, "exp1_summary.json"))
    figures(results, summary, cfg)
    print(f"[exp1] finished in {time.time() - t0:.0f}s")


def summarise(R, cfg):
    seeds = list(R["seeds"].values())
    S = dict(fit={kk: st.mean_ci([s["fit"][kk] for s in seeds]) for kk in seeds[0]["fit"]})
    S["hist"] = {}
    for rho in cfg.rhos:
        for mname in ("oracle", "trained"):
            d = {}
            for meth in seeds[0]["hist"][str(rho)][mname]:
                if meth.startswith("_"):
                    continue
                d[meth] = {kk: st.mean_ci([s["hist"][str(rho)][mname][meth][kk] for s in seeds])
                           for kk in seeds[0]["hist"][str(rho)][mname][meth]}
            d["_dist"] = {kk: st.mean_ci([s["hist"][str(rho)][mname]["_dist"][kk] for s in seeds])
                          for kk in seeds[0]["hist"][str(rho)][mname]["_dist"]}
            S["hist"][f"rho={rho}/{mname}"] = d
    S["local"] = {}
    for key in seeds[0]["local"]:
        S["local"][key] = {}
        for r in RADII:
            S["local"][key][str(r)] = {
                meth: {kk: st.mean_ci([s["local"][key][r][meth][kk] for s in seeds]) for kk in vals}
                for meth, vals in seeds[0]["local"][key][r].items()}
    S["contrastive"] = {"_matching": {v: {kk: st.mean_ci([s["contrastive"]["_matching"][v][kk] for s in seeds])
                                          for kk in d} for v, d in seeds[0]["contrastive"]["_matching"].items()}}
    for mname in ("oracle", "trained"):
        c0 = seeds[0]["contrastive"][mname]
        S["contrastive"][mname] = {v: {kk: st.mean_ci([s["contrastive"][mname][v][kk] for s in seeds]) for kk in d}
                                   for v, d in c0.items() if not v.startswith("_")}
        S["contrastive"][mname]["_transplant"] = {
            meth: dict(auc=st.mean_ci([s["contrastive"][mname]["_transplant"][meth]["auc"] for s in seeds]),
                       curve=(np.mean([s["contrastive"][mname]["_transplant"][meth]["curve"] for s in seeds], 0).tolist()
                              if c0["_transplant"][meth]["curve"] is not None else None))
            for meth in c0["_transplant"]}
        # paired difference: matched O ranking vs best baseline ranking (per seed)
        tr = lambda s, m: s["contrastive"][mname]["_transplant"][m]["auc"]
        S["contrastive"][mname]["_paired_diff_vs_unmatched"] = st.mean_ci(
            [tr(s, "O hard M + soft x1 (h=0.5)") - tr(s, "O unmatched") for s in seeds])
    return S


def figures(R, S, cfg):
    P.setup()
    import matplotlib.pyplot as plt
    fd = cfg.fig
    # --- H: historical root-cause metrics (trained model, each rho) -----------------------
    metrics = [("cosine_vs_restoration", "cosine to oracle restoration effect  (higher better)"),
               ("blame_on_irrelevant", "attribution share on prediction-irrelevant features  (lower better)"),
               ("auroc_shift_detection", "AUROC: detect injected shift (not the target of IG)")]
    for mname in ("trained", "oracle"):
        fig, axes = plt.subplots(len(cfg.rhos), 3, figsize=(15, 3.3 * len(cfg.rhos)), squeeze=False)
        for a, rho in enumerate(cfg.rhos):
            d = S["hist"][f"rho={rho}/{mname}"]
            meths = [m for m in d if not m.startswith("_")]
            ours = [m.startswith("N dist-IG") for m in meths]
            for b, (mk, lab) in enumerate(metrics):
                P.hbar(axes[a, b], meths, [d[m][mk][0] for m in meths], [d[m][mk][1] for m in meths], ours,
                       lab if a == len(cfg.rhos) - 1 else "", title=f"rho={rho}" if b == 0 else None)
                if b > 0:
                    axes[a, b].set_yticklabels([])
        fig.suptitle(f"Exp I-H  historical reference: root-cause attribution  ({mname} model, "
                     f"mean ± 95% CI over {cfg.seeds} seeds)", y=1.0)
        fig.savefig(os.path.join(fd, f"exp1_hist_{mname}.png"))
        plt.close(fig)

    # --- L: Spearman vs radius --------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    meths = ["S_C local dist-IG (ours)", "RMS R_C local dist-IG (ours)", "|Gradient|", "SmoothGrad |E g|",
             "SmoothGrad RMS sqrt(E g^2)", "Finite difference (1-at-a-time)"]
    cols = [P.CAT[0], P.CAT[6], P.CAT[1], P.CAT[2], P.CAT[3], P.CAT[4]]
    styles = ["-", "--", "-", "-", "--", ":"]
    for a, stratum in enumerate(("saturated", "responsive")):
        for b, mname in enumerate(("oracle", "trained")):
            ax = axes[a, b]
            d = S["local"][f"{stratum}/{mname}"]
            for m, c, ls in zip(meths, cols, styles):
                y = np.array([d[str(r)][m]["spearman_vs_oracle"][0] for r in RADII])
                e = np.array([d[str(r)][m]["spearman_vs_oracle"][1] for r in RADII])
                ax.plot(RADII, y, ls, color=c, marker="o", ms=4, label=m)
                ax.fill_between(RADII, y - e, y + e, color=c, alpha=0.12, lw=0)
            ax.set_xscale("log")
            ax.set_title(f"{stratum} points (x2 {'in [2,3.8]' if a == 0 else 'near 0'}), {mname} model")
            if a == 1:
                ax.set_xlabel("neighbourhood radius r")
            if b == 0:
                ax.set_ylabel("Spearman vs oracle feasible\nsingle-feature response")
    axes[0, 0].legend(loc="lower left", fontsize=7)
    fig.suptitle("Exp I-L  local reference: does the score rank features by finite-radius responsiveness?")
    fig.savefig(os.path.join(fd, "exp1_local_spearman.png"))
    plt.close(fig)

    # --- L: per-feature curves at x0 (oracle) ------------------------------------------------
    x0r = R["seeds"]["0"]["x0"] if "0" in R["seeds"] else R["seeds"][0]["x0"]
    curves = x0r["local_curves_oracle"]
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.4), sharey=True)
    for ax, kk in zip(axes, curves):
        rows = curves[kk]
        rr = [row["r"] for row in rows]
        for i in MUT:
            ax.plot(rr, [row["S_C"][i] for row in rows], "-", color=P.CAT[i], label=f"S_C {SHORT[i]}")
            ax.plot(rr, [row["T"][i] for row in rows], ":", color=P.CAT[i], lw=1.5)
            ax.scatter([rr[0] * 0.6], [rows[0]["grad"][i]], marker="<", color=P.CAT[i], s=25)
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=1e-2)
        ax.set_title(f"k = {kk}")
        ax.set_xlabel("radius r")
    axes[0].set_ylabel("S_C (solid) / oracle response (dotted)\n◄ = |gradient| at x0")
    axes[0].legend(fontsize=7)
    fig.suptitle("Exp I-L at x0=(4,3,1,0,1,0): saturated fixture x2 is invisible to the gradient but "
                 "responsive at finite radius")
    fig.savefig(os.path.join(fd, "exp1_local_x0_curves.png"))
    plt.close(fig)

    # --- C: matching diagnostics + transplant AUC -------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(19, 4.6), gridspec_kw=dict(wspace=0.75))
    for b, mname in enumerate(("oracle", "trained")):
        d = S["contrastive"][mname]["_transplant"]
        meths = sorted(d, key=lambda m: d[m]["auc"][0])
        ours = [m.startswith("O hard M + soft") for m in meths]
        P.hbar(axes[b], meths, [d[m]["auc"][0] for m in meths], [d[m]["auc"][1] for m in meths], ours,
               "normalised AUC of oracle |f*| while transplanting top-k\nfeatures from matched desired refs  (lower better)",
               title=f"Transplant test, rankings from {mname} model")
    d = S["contrastive"]["trained"]
    vs = [v for v in d if not v.startswith("_")]
    x = np.arange(len(vs))
    w = 0.27
    for j, (kk, lab, c) in enumerate((("share_x5_context", "x5 context share", P.CAT[1]),
                                       ("share_x1_disturbance", "x1 disturbance share", P.CAT[3]),
                                       ("share_mechanism_x2x3x4", "mechanism x2-x4 share", P.CAT[0]))):
        axes[2].bar(x + (j - 1) * w, [d[v][kk][0] for v in vs], w, yerr=[d[v][kk][1] for v in vs], color=c,
                    label=lab, edgecolor="white", linewidth=1)
    ms = S["contrastive"]["_matching"]
    axes[2].set_xticks(x)
    short = lambda v: (v.replace("O ", "").replace("hard M + soft x1 (h=", "M + x1\nh=").replace(")", "")
                       .replace("hard ctx (M", "hard M"))
    axes[2].set_xticklabels([short(v) + f"\nESS={ms[v]['ess'][0]:.0f}" for v in vs], fontsize=7)
    axes[2].set_ylabel("share of sum |mean IG|")
    axes[2].legend(fontsize=7)
    axes[2].set_title("Context leakage vs. matching (trained model)")
    fig.suptitle("Exp I-C  contrastive reference (desired |Y|<=0.25): matched within-context contrast")
    fig.savefig(os.path.join(fd, "exp1_contrastive.png"))
    plt.close(fig)

    # --- D: A(x0) feature-by-knowledge matrices ----------------------------------------------
    for mname in ("oracle", "trained"):
        summ = x0r[mname]["summary"]
        laws = list(summ)
        fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
        for ax, kk, title in zip(axes, ("mean", "var", "rms", "ppos"),
                                 ("signed mean m_k", "variance v_k", "RMS R_k", "Pr(Z_k,i > 0)")):
            Mx = np.array([summ[l].get(kk, [np.nan] * D) for l in laws]).T
            if kk == "ppos":  # Pr(Z>0) is undefined for a feature that the reference never moves
                V = np.array([summ[l].get("var", [np.nan] * D) for l in laws]).T
                Mm = np.array([summ[l].get("mean", [np.nan] * D) for l in laws]).T
                Mx = np.where((V < 1e-12) & (np.abs(Mm) < 1e-12), np.nan, Mx)
            if kk == "mean":
                im = P.signed_imshow(ax, Mx)
            elif kk == "ppos":
                im = ax.imshow(Mx, cmap=P.DIV, vmin=0, vmax=1)
                ax.grid(False)
            else:
                im = P.mag_imshow(ax, Mx, vmax=np.nanmax(Mx))
            ax.set_aspect("auto")
            ax.set_yticks(range(D))
            ax.set_yticklabels(SHORT)
            ax.set_xticks(range(len(laws)))
            ax.set_xticklabels(laws, rotation=60, ha="right", fontsize=6.5)
            ax.set_title(title)
            for i in range(D):
                for j in range(len(laws)):
                    if np.isfinite(Mx[i, j]):
                        ax.text(j, i, f"{Mx[i, j]:.2g}", ha="center", va="center", fontsize=5.5, color=P.TEXT)
            plt.colorbar(im, ax=ax, fraction=0.04)
        fig.suptitle(f"Exp I-D  knowledge-by-feature summary A(x0) at x0=(4,3,1,0,1,0), f(x0)={x0r[mname]['fx0']:.2f} "
                     f"({mname} model)")
        fig.savefig(os.path.join(fd, f"exp1_x0_matrix_{mname}.png"))
        plt.close(fig)

    # --- D: convergence ----------------------------------------------------------------------
    conv = x0r["trained"].get("convergence")
    if conv:
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
        Ms = (32, 128, 512, 2048)
        Ls = (4, 8, 16, 32, 64, 128)
        for ax, kk, lab in zip(axes, ("mean_relerr", "var_relerr", "completeness_resid"),
                               ("rel. error of mean m_O", "rel. error of variance v_O", "mean |completeness residual|")):
            for j, Mm in enumerate(Ms):
                ax.plot(Ls, [conv[f"{Mm},{Ll}"][kk] for Ll in Ls], "-o", color=P.CAT[j], label=f"M={Mm}")
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xlabel("quadrature nodes L")
            ax.set_title(lab)
        axes[0].legend(fontsize=7)
        fig.suptitle("Exp I-D  Monte Carlo (M) and quadrature (L) convergence, matched desired law at x0, trained model")
        fig.savefig(os.path.join(fd, "exp1_convergence.png"))
        plt.close(fig)

    # --- D: joint law of (Z_x2, Z_x4) under the matched desired reference ---------------------
    zp = x0r["trained"]["Z_pairs"]
    if zp:
        Z = np.array(list(zp.values())[0])
        fig, ax = plt.subplots(figsize=(4.6, 4.2))
        ax.scatter(Z[:, 0], Z[:, 1], s=8, color=P.OURS, alpha=0.4, edgecolors="none")
        ax.set_xlabel("Z_O, x2 fixture")
        ax.set_ylabel("Z_O, x4 compensation")
        ax.set_title(f"joint attribution law (corr={np.corrcoef(Z.T)[0, 1]:.2f})\ngated fixture/compensation contrast")
        fig.savefig(os.path.join(fd, "exp1_joint_x2_x4.png"))
        plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--k", type=float, default=2.0)
    ap.add_argument("--n_points", type=int, default=400)
    ap.add_argument("--n_train", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--M", type=int, default=256)
    ap.add_argument("--L", type=int, default=32)
    ap.add_argument("--rhos", type=float, nargs="+", default=[0.0, 0.5, 0.9])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--fig", default=os.path.join(HERE, "figures"))
    ap.add_argument("--replot", action="store_true", help="redraw figures from saved results only")
    cfg = ap.parse_args()
    os.makedirs(cfg.out, exist_ok=True)
    os.makedirs(cfg.fig, exist_ok=True)
    if cfg.replot:
        import json
        figures(json.load(open(os.path.join(cfg.out, "exp1_raw.json"))),
                json.load(open(os.path.join(cfg.out, "exp1_summary.json"))), cfg)
    else:
        run(cfg)
