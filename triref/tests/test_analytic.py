"""Analytic checks of the distributional-IG engine (PDF Experiment II + Sec. 3.3 / 5).

Run:  python triref/tests/test_analytic.py      (or with pytest)
Each check compares Monte Carlo estimates with closed-form truth.
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dig import ig as dig  # noqa: E402
from dig import refs  # noqa: E402

torch.set_default_dtype(torch.float64)
G = torch.Generator().manual_seed(0)


def test_IIA_equal_means_different_variability():
    """f = x1+x2+x3, x=(2,2,0), B ~ N(0, diag(.01,4,.01)) -> Z ~ N((2,2,0), same diag)."""
    f = lambda X: X.sum(1)
    x = torch.tensor([2.0, 2.0, 0.0])
    Sig = torch.diag(torch.tensor([0.01, 4.0, 0.01]))
    B = torch.randn(200000, 3, generator=G) @ torch.linalg.cholesky(Sig).T
    r = dig.dist_ig(f, x, B, L=8)
    mo = dig.moments(r["Z"])
    assert torch.allclose(mo["mean"], torch.tensor([2.0, 2.0, 0.0]), atol=0.02)
    assert torch.allclose(mo["var"], torch.diag(Sig), rtol=0.02)
    # sign consistency distinguishes x1 (Pr>0 ~ 1) from x2 (Pr>0 = Phi(1) ~ .841)
    assert abs(mo["ppos"][0] - 1.0) < 1e-3 and abs(mo["ppos"][1] - 0.8413) < 0.01
    # quantiles of x2: 2 + 2 * z_q
    q95 = mo["quantiles"][-1, 1]
    assert abs(q95 - (2 + 2 * 1.6449)) < 0.05
    assert r["resid"].abs().max() < 1e-9


def test_IIB_saturation_local_exact_components():
    """f = 3 tanh(x1) + 0.5 x2, x = (3,0), B = x + rU: Z1 = 3[tanh 3 - tanh B1], Z2 = -.5 r U2."""
    f = lambda X: 3 * torch.tanh(X[:, 0]) + 0.5 * X[:, 1]
    x = torch.tensor([3.0, 0.0])
    lo = torch.full((2,), -1e9)
    hi = torch.full((2,), 1e9)
    mut = torch.tensor([True, True])
    for r in [0.01, 0.5, 2.0, 6.0]:
        B = refs.box_neighbourhood(x, r, 4000, lo, hi, mut, G)
        r_ = dig.dist_ig(f, x, B, L=256, return_grad=True)
        Z = r_["Z"]
        exact1 = 3 * (math.tanh(3) - torch.tanh(B[:, 0]))
        exact2 = 0.5 * (x[1] - B[:, 1])
        assert torch.allclose(Z[:, 0], exact1, atol=2e-5 * max(1, r))
        assert torch.allclose(Z[:, 1], exact2, atol=1e-10)
        # scale-adjusted RMS sensitivity S_C (eq. 8) -> |grad| = 3 sech^2(3) as r->0
        U = (B - x) / r
        S1 = torch.sqrt((Z[:, 0] ** 2).mean() / (r ** 2 * (U[:, 0] ** 2).mean()))
        if r == 0.01:
            assert abs(S1 - 3 / math.cosh(3) ** 2) < 1e-3
        # eq. (6): E Z = -r {E U E G + Cov(U, G)}
        lhs = Z[:, 0].mean()
        Gp = r_["G"][:, 0]
        rhs = -r * (U[:, 0].mean() * Gp.mean() + ((U[:, 0] - U[:, 0].mean()) * (Gp - Gp.mean())).mean())
        assert abs(lhs - rhs) < 1e-8


def test_IIC_dependence_vs_interaction():
    """f = x1+x2+g x1 x2, x=(1,1), B ~ N(0, [[1,rho],[rho,1]]): exact components and eq. 20."""
    x = torch.tensor([1.0, 1.0])
    for rho in [-0.9, 0.0, 0.9]:
        for gam in [0.0, 2.0]:
            f = lambda X, g=gam: X[:, 0] + X[:, 1] + g * X[:, 0] * X[:, 1]
            S = torch.tensor([[1.0, rho], [rho, 1.0]])
            B = torch.randn(50000, 2, generator=G) @ torch.linalg.cholesky(S).T
            Z = dig.dist_ig(f, x, B, L=4)["Z"]
            e1 = (x[0] - B[:, 0]) * (1 + gam * (x[1] + B[:, 1]) / 2)
            e2 = (x[1] - B[:, 1]) * (1 + gam * (x[0] + B[:, 0]) / 2)
            assert torch.allclose(Z[:, 0], e1, atol=1e-9) and torch.allclose(Z[:, 1], e2, atol=1e-9)
            C = torch.cov(Z.T)
            vf = dig.evaluate(f, B).var()
            assert abs(C.sum() - vf) / vf < 1e-6  # eq. 20: 1^T C 1 = Var f(B)
            if gam == 0.0:  # no interaction, yet correlated attributions when rho != 0
                assert abs(C[0, 1] - rho) < 0.03


def test_linear_gaussian_exact_law():
    """Eq. 21: Z = D_a (x - B) -> m = D_a(x - mu), C = D_a Sigma D_a."""
    a = torch.tensor([1.0, -2.0, 0.5])
    f = lambda X: X @ a + 0.3
    x = torch.tensor([1.0, 2.0, 3.0])
    A = torch.randn(3, 3, generator=G)
    Sig = A @ A.T + 0.1 * torch.eye(3)
    H = torch.randn(20000, 3, generator=G) @ torch.linalg.cholesky(Sig).T + 0.5
    gauss = refs.Gaussian(H, "full")
    B = gauss.sample(200000, G, torch.float64)
    mo = dig.moments(dig.dist_ig(f, x, B, L=2)["Z"], cov=True)
    Da = torch.diag(a)
    assert torch.allclose(mo["mean"], a * (x - gauss.mu), atol=0.02)
    assert torch.allclose(mo["cov"], Da @ gauss.Sigma @ Da, atol=0.05)


def test_local_curvature_mean_eq13():
    """Eq. 13: centred U, E Z_i = -(r^2/2) sum_j H_ij E[U_i U_j] + o(r^2)."""
    f = lambda X: torch.sin(X[:, 0]) * torch.exp(0.3 * X[:, 1]) + X[:, 0] ** 2 * X[:, 1]
    x = torch.tensor([0.7, -0.4])
    H = torch.autograd.functional.hessian(lambda v: f(v[None])[0], x)
    r = 0.02
    U = torch.rand(400000, 2, generator=G) * 2 - 1
    U = torch.cat([U, -U])  # antithetic: exactly centred
    Z = dig.dist_ig(f, x, x + r * U, L=16)["Z"]
    EUU = (U[:, :, None] * U[:, None, :]).mean(0)
    pred = -(r ** 2) / 2 * (H * EUU).sum(1)
    assert torch.allclose(Z.mean(0), pred, rtol=0.03, atol=1e-7)


def test_ledoit_wolf_and_contrastive_weights():
    X = torch.randn(50, 200, generator=G)
    g = refs.Gaussian(X, "lw")
    assert torch.linalg.eigvalsh(g.Sigma).min() > 0  # shrinkage makes n<d covariance PD
    ymask = torch.tensor([1, 1, 0, 1], dtype=torch.bool)
    hard = torch.tensor([0, 1, 0, 0])
    soft = torch.tensor([[0.0], [0.0], [0.0], [1.0]])
    w = refs.kernel_weights(ymask, hard, 0, soft, torch.tensor([0.0]), torch.tensor([1.0]))
    e = math.exp(-0.5)
    assert torch.allclose(w, torch.tensor([1, 0, 0, e], dtype=torch.float64) / (1 + e))
    assert abs(refs.ess(w) - (1 + e) ** 2 / (1 + e ** 2)) < 1e-9


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"all {len(fns)} analytic checks passed")
