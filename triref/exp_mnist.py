#!/usr/bin/env python
"""MNIST attribution experiment with knowledge-aware distributional IG.

There are no physical masks on MNIST, so the evaluation relies on model-response tests:

  references (ours)
    N  population Gaussian of the training digits: Ledoit-Wolf full covariance, and diagonal
    C  local: pixel sensor noise, and small affine "handwriting" perturbations
       (rotation / translation / scale) rendered with grid_sample
    O  opposing class j (runner-up class): unmatched class-j digits, and class-j digits
       matched on style context (ink mass, centroid, slant, width, height)
  baselines: saliency, Gradient x Input, SmoothGrad, IG black, IG mean image,
    Expected Gradients (training digits)

  metrics
    deletion AUC of p_k when the top-ranked pixels are removed, with three fills
      (black / blurred digit / mean digit) to expose fill-baseline coupling
    contrastive flip test on the pairwise margin z_k - z_j: insert top-ranked pixels from
      class-j donors (matched and unmatched donor sets) and measure flips to j
    model-randomisation sanity check (Adebayo et al. 2018)
    reference-resampling stability (top-5% Jaccard) and cross-knowledge disagreement
    completeness residuals and the covariance identity (eq. 20)

Usage: python exp_mnist.py --seeds 3 --device cuda
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dig import ig as dig  # noqa: E402
from dig import plotting as P  # noqa: E402
from dig import refs  # noqa: E402
from dig import stats as st  # noqa: E402

DATA_DIR = os.path.join(HERE, "..", "sim", "data")
OURS = ["N Gauss full (LW)", "N Gauss diag", "C pixel noise", "C affine", "O class-j unmatched", "O class-j matched"]
BASELINES = ["Saliency abs(g)", "Gradient x Input", "SmoothGrad abs(E g)", "IG black", "IG mean image", "Expected Gradients"]
FRACS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5]
FILLS = ["black", "blur", "mean"]


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.SiLU(), nn.Conv2d(32, 64, 3, padding=1), nn.SiLU(),
                               nn.AvgPool2d(2), nn.Conv2d(64, 64, 3, padding=1), nn.SiLU(), nn.AvgPool2d(2),
                               nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.SiLU(), nn.Linear(128, 10))

    def forward(self, x):
        return self.f(x)


def load(dev):
    from torchvision import datasets
    tr = datasets.MNIST(DATA_DIR, train=True, download=False)
    te = datasets.MNIST(DATA_DIR, train=False, download=False)
    f = lambda d: (d.data.float().div(255).unsqueeze(1).to(dev), d.targets.to(dev))
    return f(tr) + f(te)


def train(Xtr, ytr, Xte, yte, epochs, seed, dev):
    torch.manual_seed(seed)
    net = Net().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xtr), device=dev)
        for s in range(0, len(Xtr), 128):
            idx = perm[s:s + 128]
            loss = F.cross_entropy(net(Xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        acc = float(torch.cat([(net(Xte[s:s + 5000]).argmax(1) == yte[s:s + 5000]) for s in range(0, len(Xte), 5000)]).float().mean())
    return net, acc


def context_features(X):
    """Style descriptors: ink mass, centroid (x, y), slant (mu11/mu02), width, height."""
    n = len(X)
    I = X.view(n, 28, 28)
    yy, xx = torch.meshgrid(torch.arange(28., device=X.device), torch.arange(28., device=X.device), indexing="ij")
    m = I.sum((1, 2)).clamp_min(1e-6)
    cx = (I * xx).sum((1, 2)) / m
    cy = (I * yy).sum((1, 2)) / m
    mu11 = (I * (xx - cx[:, None, None]) * (yy - cy[:, None, None])).sum((1, 2)) / m
    mu02 = (I * (yy - cy[:, None, None]) ** 2).sum((1, 2)) / m
    mu20 = (I * (xx - cx[:, None, None]) ** 2).sum((1, 2)) / m
    return torch.stack([m, cx, cy, mu11 / mu02.clamp_min(1e-6), mu20.sqrt(), mu02.sqrt()], 1)


def affine_perturb(x, M, gen, r=1.0):
    dev = x.device
    U = lambda: 2 * torch.rand(M, generator=gen, device=dev) - 1
    th = U() * math.radians(10) * r
    s = 1 + 0.1 * r * U()
    tx, ty = U() * 1.5 * r / 14, U() * 1.5 * r / 14
    A = torch.stack([torch.stack([s * torch.cos(th), -s * torch.sin(th), tx], 1),
                     torch.stack([s * torch.sin(th), s * torch.cos(th), ty], 1)], 1)
    grid = F.affine_grid(A, (M, 1, 28, 28), align_corners=False)
    return F.grid_sample(x[None].expand(M, 1, 28, 28), grid, align_corners=False, padding_mode="zeros")


def blur(x, sigma=2.0):
    k = torch.arange(-6, 7, dtype=x.dtype, device=x.device)
    k = torch.exp(-k ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    y = F.conv2d(F.pad(x[None], (6, 6, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    y = F.conv2d(F.pad(y, (0, 0, 6, 6), mode="replicate"), k.view(1, 1, -1, 1))
    return y[0]


def order_from(A):
    return torch.argsort(A.flatten(), descending=True)


def deletion_curve(fp, x, order, fill):
    """p_k after replacing the top fraction of pixels (by ``order``) with ``fill``."""
    xs = []
    for q in FRACS:
        k = int(round(q * 784))
        xd = x.flatten().clone()
        xd[order[:k]] = fill.flatten()[order[:k]]
        xs.append(xd.view(1, 28, 28))
    return dig.evaluate(fp, torch.stack(xs))


def insertion_flip(net, x, order, donors, k_cls, j_cls):
    """Insert top pixels from each donor (D,1,28,28): margin z_k - z_j and flip rate to j."""
    D = len(donors)
    xs = []
    for q in FRACS:
        k = int(round(q * 784))
        xd = x.flatten()[None].repeat(D, 1)
        xd[:, order[:k]] = donors.flatten(1)[:, order[:k]]
        xs.append(xd.view(D, 1, 28, 28))
    with torch.no_grad():
        Z = net(torch.cat(xs)).view(len(FRACS), D, 10)
    margin = (Z[..., k_cls] - Z[..., j_cls]).mean(1)
    flip = (Z.argmax(-1) == j_cls).float().mean(1)
    return margin, flip


def run(cfg):
    dev = cfg.device
    t0 = time.time()
    Xtr, ytr, Xte, yte = load(dev)
    ctx_tr = context_features(Xtr)
    ctx_sd = ctx_tr.std(0)
    gN_full = refs.Gaussian(Xtr.flatten(1), "lw")
    gN_diag = refs.Gaussian(Xtr.flatten(1), "diag")
    mean_img = Xtr.mean(0)
    results = dict(config=vars(cfg), seeds={})
    examples = []
    for seed in range(cfg.seeds):
        gen = torch.Generator(device=dev).manual_seed(9000 + seed)
        net, acc = train(Xtr, ytr, Xte, yte, cfg.epochs, seed, dev)
        rnd = Net().to(dev).eval()  # randomised model for the sanity check
        for p in rnd.parameters():
            p.requires_grad_(False)
        print(f"[mnist] seed {seed} test acc {acc:.4f}", flush=True)
        with torch.no_grad():
            logits = torch.cat([net(Xte[s:s + 5000]) for s in range(0, len(Xte), 5000)])
        pred = logits.argmax(1)
        ok = (pred == yte).nonzero().squeeze(-1)
        sel = ok[torch.randperm(len(ok), generator=gen, device=dev)[:cfg.n_img]]
        recs = []
        for jj, idx in enumerate(sel.tolist()):
            x = Xte[idx]
            k_cls = int(pred[idx])
            j_cls = int(logits[idx].topk(2).indices[1])
            fk = lambda T, m=net: m(T)[:, k_cls]
            fp = lambda T: F.softmax(net(T), 1)[:, k_cls]
            fmargin = lambda T: net(T)[:, k_cls] - net(T)[:, j_cls]
            M = cfg.M
            poolj = (ytr == j_cls).nonzero().squeeze(-1)
            cj = (ctx_tr[poolj] - context_features(x[None])[0]) / ctx_sd
            w = torch.exp(-0.5 * (cj / cfg.bandwidth).pow(2).sum(1))
            w = w / w.sum()
            ess = refs.ess(w)
            Bd = {
                "N Gauss full (LW)": gN_full.sample(M, gen).view(M, 1, 28, 28),
                "N Gauss diag": gN_diag.sample(M, gen).view(M, 1, 28, 28),
                "C pixel noise": x[None] + 0.15 * torch.randn(M, 1, 28, 28, generator=gen, device=dev),
                "C affine": affine_perturb(x, M, gen),
                "O class-j unmatched": Xtr[poolj[torch.randint(len(poolj), (M,), generator=gen, device=dev)]],
                "O class-j matched": Xtr[poolj[torch.multinomial(w.float(), M, replacement=True, generator=gen)]],
            }
            names = list(Bd)
            Ball = torch.cat([Bd[n] for n in names])
            rec = dict(ess=ess, k=k_cls, j=j_cls)
            maps, maps_margin, maps2 = {}, {}, {}
            for score, fsc, store in (("logit", fk, maps), ("margin", fmargin, maps_margin)):
                Zall = dig.pair_ig(fsc, x[None].expand_as(Ball), Ball, L=cfg.L, batch=cfg.batch)
                fx = dig.evaluate(fsc, x[None])[0]
                for i, n in enumerate(names):
                    Z = Zall[i * M:(i + 1) * M]
                    mo = dig.moments(Z, quantiles=False)
                    loc = n.startswith("C ")
                    store[n] = dict(abs=mo["rms"] if loc else mo["mean"].abs(), sgn=None if loc else mo["mean"],
                                    mean=mo["mean"], std=mo["var"].sqrt(), ppos=mo["ppos"])
                    if score == "logit":
                        fB = dig.evaluate(fsc, Bd[n])
                        rec[f"{n}|completeness_rel"] = float((Z.flatten(1).sum(1) - (fx - fB)).abs().mean()
                                                             / (fx - fB).abs().mean().clamp_min(1e-6))
                        Zf = Z.flatten(1)
                        rec[f"{n}|eq20_rel"] = float((torch.cov(Zf.T).sum() - fB.var()).abs() / fB.var().clamp_min(1e-12))
                        # stability: independent re-draw of the reference sample
                        if n.startswith("O"):
                            B2 = (Xtr[poolj[torch.randint(len(poolj), (M,), generator=gen, device=dev)]] if "unmatched" in n
                                  else Xtr[poolj[torch.multinomial(w.float(), M, replacement=True, generator=gen)]])
                        elif n.startswith("N"):
                            B2 = (gN_full if "full" in n else gN_diag).sample(M, gen).view(M, 1, 28, 28)
                        elif n == "C pixel noise":
                            B2 = x[None] + 0.15 * torch.randn(M, 1, 28, 28, generator=gen, device=dev)
                        else:
                            B2 = affine_perturb(x, M, gen)
                        mo2 = dig.moments(dig.dist_ig(fsc, x, B2, L=cfg.L, batch=cfg.batch)["Z"], quantiles=False)
                        a2 = mo2["rms"] if loc else mo2["mean"].abs()
                        top = int(0.05 * 784)
                        s1 = set(order_from(store[n]["abs"])[:top].tolist())
                        s2 = set(order_from(a2)[:top].tolist())
                        rec[f"{n}|stability_jaccard"] = len(s1 & s2) / len(s1 | s2)
                        maps2[n] = a2
            # baselines (logit)
            g = dig.saliency(fk, x)
            maps["Saliency abs(g)"] = dict(abs=g.abs(), sgn=None)
            maps["Gradient x Input"] = dict(abs=(g * x).abs(), sgn=g * x)
            sg, _ = dig.smoothgrad(fk, x, 0.15 * torch.randn(M, 1, 28, 28, generator=gen, device=dev), cfg.batch)
            maps["SmoothGrad abs(E g)"] = dict(abs=sg.abs(), sgn=None)
            a = dig.ig_single(fk, x, torch.zeros_like(x), L=cfg.L)
            maps["IG black"] = dict(abs=a.abs(), sgn=a)
            a = dig.ig_single(fk, x, mean_img, L=cfg.L)
            maps["IG mean image"] = dict(abs=a.abs(), sgn=a)
            Beg = Xtr[torch.randint(len(Xtr), (M,), generator=gen, device=dev)]
            a = dig.dist_ig(fk, x, Beg, L=cfg.L, batch=cfg.batch)["Z"].mean(0)
            maps["Expected Gradients"] = dict(abs=a.abs(), sgn=a)
            # baselines (margin)
            gm = dig.saliency(fmargin, x)
            maps_margin["Saliency abs(g)"] = dict(abs=gm.abs(), sgn=None)
            maps_margin["Gradient x Input"] = dict(abs=(gm * x).abs(), sgn=gm * x)
            a = dig.ig_single(fmargin, x, torch.zeros_like(x), L=cfg.L)
            maps_margin["IG black"] = dict(abs=a.abs(), sgn=a)
            a = dig.dist_ig(fmargin, x, Beg, L=cfg.L, batch=cfg.batch)["Z"].mean(0)
            maps_margin["Expected Gradients"] = dict(abs=a.abs(), sgn=a)
            rnd_order = torch.rand(1, 28, 28, generator=gen, device=dev)
            maps["Random"] = dict(abs=rnd_order, sgn=None)
            maps_margin["Random"] = dict(abs=rnd_order, sgn=None)

            # (a) deletion with three fills; ranking by signed attribution when available
            fills = dict(black=torch.zeros_like(x), blur=blur(x), mean=mean_img)
            p0 = float(fp(x[None])[0])
            for n, mp in maps.items():
                order = order_from(mp["sgn"] if mp["sgn"] is not None else mp["abs"])
                for fl, fv in fills.items():
                    c = deletion_curve(fp, x, order, fv) / p0
                    rec[f"{n}|del_auc_{fl}"] = float(c.mean())
            # (b) contrastive flip test on the margin: donors matched / unmatched
            don_m = Xtr[poolj[torch.multinomial(w.float(), 16, replacement=True, generator=gen)]]
            don_u = Xtr[poolj[torch.randint(len(poolj), (16,), generator=gen, device=dev)]]
            m0 = float(fmargin(x[None])[0])
            for n, mp in maps_margin.items():
                order = order_from(mp["sgn"] if mp["sgn"] is not None else mp["abs"])
                for dn, don in (("matched", don_m), ("unmatched", don_u)):
                    margin, flip = insertion_flip(net, x, order, don, k_cls, j_cls)
                    rec[f"{n}|flip_margin_auc_{dn}"] = float((margin / m0).mean())
                    rec[f"{n}|flip_rate_at10_{dn}"] = float(flip[FRACS.index(0.1)])
                    rec[f"{n}|flip_rate_at20_{dn}"] = float(flip[FRACS.index(0.2)])
            # (c) randomisation sanity check (first 25 images)
            if jj < 25:
                fr = lambda T: rnd(T)[:, k_cls]
                from scipy.stats import spearmanr
                rmaps = {}
                for n in ("N Gauss full (LW)", "C pixel noise", "O class-j matched"):
                    Z = dig.pair_ig(fr, x[None].expand_as(Bd[n]), Bd[n], L=cfg.L, batch=cfg.batch)
                    mo = dig.moments(Z, quantiles=False)
                    rmaps[n] = mo["rms"] if n.startswith("C") else mo["mean"].abs()
                gr = dig.saliency(fr, x)
                rmaps["Saliency abs(g)"] = gr.abs()
                rmaps["Gradient x Input"] = (gr * x).abs()
                rmaps["IG black"] = dig.ig_single(fr, x, torch.zeros_like(x), L=cfg.L).abs()
                rmaps["Expected Gradients"] = dig.dist_ig(fr, x, Beg, L=cfg.L, batch=cfg.batch)["Z"].mean(0).abs()
                for n, a in rmaps.items():
                    rec[f"{n}|rand_spearman"] = float(spearmanr(a.flatten().cpu(), maps[n]["abs"].flatten().cpu())[0])
            # (d) cross-knowledge disagreement
            from scipy.stats import spearmanr
            trio = ["N Gauss full (LW)", "C pixel noise", "C affine", "O class-j matched", "Expected Gradients", "IG black"]
            for a_ in range(len(trio)):
                for b_ in range(a_ + 1, len(trio)):
                    rec[f"rank|{trio[a_]}~{trio[b_]}"] = float(spearmanr(maps[trio[a_]]["abs"].flatten().cpu(),
                                                                         maps[trio[b_]]["abs"].flatten().cpu())[0])
            recs.append(rec)
            if seed == 0 and jj < 6:
                examples.append(dict(x=x[0].cpu().numpy(), k=k_cls, j=j_cls,
                                     maps={n: {kk: (v[0].cpu().numpy() if torch.is_tensor(v) else None) for kk, v in mp.items()}
                                           for n, mp in maps.items()},
                                     maps_margin={n: {kk: (v[0].cpu().numpy() if torch.is_tensor(v) else None)
                                                      for kk, v in mp.items()} for n, mp in maps_margin.items()}))
        agg = {}
        for key in recs[0]:
            vals = [r[key] for r in recs if key in r and np.isfinite(r[key])]
            agg[key] = float(np.mean(vals)) if vals else float("nan")
        results["seeds"][seed] = dict(acc=acc, metrics=agg)
        print(f"[mnist] seed {seed} done  t={time.time() - t0:.0f}s", flush=True)
    st.dump(results, os.path.join(cfg.out, "mnist_raw.json"))
    np.save(os.path.join(cfg.out, "mnist_examples.npy"), examples, allow_pickle=True)
    seeds = list(results["seeds"].values())
    keys = sorted({k for s in seeds for k in s["metrics"]})
    S = dict(acc=st.mean_ci([s["acc"] for s in seeds]),
             metrics={k: st.mean_ci([s["metrics"].get(k, np.nan) for s in seeds]) for k in keys})
    st.dump(S, os.path.join(cfg.out, "mnist_summary.json"))
    figures(S, examples, cfg)
    print(f"[mnist] finished in {time.time() - t0:.0f}s")


def figures(S, examples, cfg):
    P.setup()
    import matplotlib.pyplot as plt
    fd = cfg.fig
    m = S["metrics"]
    meths = OURS + BASELINES + ["Random"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, fl in zip(axes, FILLS):
        P.hbar(ax, meths, [m.get(f"{n}|del_auc_{fl}", (np.nan,))[0] for n in meths],
               np.nan_to_num([m.get(f"{n}|del_auc_{fl}", (0, 0))[1] for n in meths]), [n in OURS for n in meths],
               f"deletion AUC of p_k / p_k(x)  (lower better)", title=f"fill = {fl}")
    fig.suptitle(f"MNIST deletion test: the best method depends on the fill value (mean ± 95% CI, {cfg.seeds} seeds)")
    fig.savefig(os.path.join(fd, "mnist_deletion.png"))
    plt.close(fig)

    mm = ["O class-j matched", "O class-j unmatched", "N Gauss full (LW)", "N Gauss diag", "C pixel noise", "C affine",
          "Saliency abs(g)", "Gradient x Input", "IG black", "Expected Gradients", "Random"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, (key, lab) in zip(axes, (("flip_margin_auc_matched", "margin AUC, matched donors (lower better)"),
                                     ("flip_margin_auc_unmatched", "margin AUC, unmatched donors (lower better)"),
                                     ("flip_rate_at10_unmatched", "flip rate to j after 10% pixels, unmatched donors"))):
        P.hbar(ax, mm, [m.get(f"{n}|{key}", (np.nan,))[0] for n in mm],
               np.nan_to_num([m.get(f"{n}|{key}", (0, 0))[1] for n in mm]), [n in OURS for n in mm], lab)
    fig.suptitle("MNIST contrastive flip test on the margin z_k - z_j (pixels inserted from class-j donors)")
    fig.savefig(os.path.join(fd, "mnist_flip.png"))
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw=dict(wspace=0.55))
    rm = ["N Gauss full (LW)", "C pixel noise", "O class-j matched", "Saliency abs(g)", "Gradient x Input", "IG black",
          "Expected Gradients"]
    P.hbar(axes[0], rm, [m.get(f"{n}|rand_spearman", (np.nan,))[0] for n in rm],
           np.nan_to_num([m.get(f"{n}|rand_spearman", (0, 0))[1] for n in rm]), [n in OURS for n in rm],
           "Spearman(trained map, random-model map)\n(lower = more model-dependent)", title="Randomisation sanity check")
    sm = OURS
    P.hbar(axes[1], sm, [m.get(f"{n}|stability_jaccard", (np.nan,))[0] for n in sm],
           np.nan_to_num([m.get(f"{n}|stability_jaccard", (0, 0))[1] for n in sm]), [True] * len(sm),
           "top-5% Jaccard, two independent reference draws", title="Reference-resampling stability")
    fig.savefig(os.path.join(fd, "mnist_sanity_stability.png"))
    plt.close(fig)

    # disagreement matrix
    trio = ["N Gauss full (LW)", "C pixel noise", "C affine", "O class-j matched", "Expected Gradients", "IG black"]
    Mx = np.eye(len(trio))
    for a_ in range(len(trio)):
        for b_ in range(a_ + 1, len(trio)):
            v = m.get(f"rank|{trio[a_]}~{trio[b_]}", (np.nan,))[0]
            Mx[a_, b_] = Mx[b_, a_] = v
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(Mx, cmap=P.SEQ, vmin=0, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(len(trio)))
    ax.set_xticklabels(trio, rotation=45, ha="right")
    ax.set_yticks(range(len(trio)))
    ax.set_yticklabels(trio)
    for a_ in range(len(trio)):
        for b_ in range(len(trio)):
            ax.text(b_, a_, f"{Mx[a_, b_]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if Mx[a_, b_] > 0.6 else P.TEXT)
    plt.colorbar(im, ax=ax, fraction=0.045)
    ax.set_title("Spearman between |attribution| maps (MNIST)")
    fig.savefig(os.path.join(fd, "mnist_disagreement.png"))
    plt.close(fig)

    # examples
    show = ["N Gauss full (LW)", "C pixel noise", "C affine", "O class-j matched", "IG black", "Expected Gradients",
            "SmoothGrad abs(E g)"]
    fig, axes = plt.subplots(len(examples), len(show) + 2, figsize=(1.7 * (len(show) + 2), 1.9 * len(examples)), squeeze=False)
    for r, e in enumerate(examples):
        axes[r, 0].imshow(e["x"], cmap="gray")
        axes[r, 0].set_title(f"k={e['k']}, j={e['j']}", fontsize=7)
        for c, n in enumerate(show):
            mp = e["maps"][n]
            if n.startswith("C") or n.startswith("SmoothGrad"):
                P.mag_imshow(axes[r, c + 1], mp["abs"], title=__import__("textwrap").fill(n + (" RMS" if n.startswith("C") else ""), 14) if r == 0 else None)
            else:
                P.signed_imshow(axes[r, c + 1], mp["mean"] if mp.get("mean") is not None else mp["sgn"],
                                title=__import__("textwrap").fill(n + " mean", 14) if r == 0 else None)
        P.signed_imshow(axes[r, -1], e["maps_margin"]["O class-j matched"]["mean"],
                        title="O matched,\nmargin z_k-z_j" if r == 0 else None)
        axes[r, 0].set_xticks([])
        axes[r, 0].set_yticks([])
        axes[r, 0].grid(False)
    fig.suptitle("MNIST example attributions (logit z_k unless noted; red = +evidence for k)")
    fig.savefig(os.path.join(fd, "mnist_examples.png"))
    plt.close(fig)
    e = examples[0]
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 4.6))
    for r, n in enumerate(("N Gauss full (LW)", "O class-j matched")):
        mp = e["maps"][n]
        P.signed_imshow(axes[r, 0], mp["mean"], title="mean" if r == 0 else None)
        P.mag_imshow(axes[r, 1], mp["std"], title="std" if r == 0 else None)
        axes[r, 2].imshow(mp["ppos"], cmap=P.DIV, vmin=0, vmax=1)
        axes[r, 2].set_xticks([])
        axes[r, 2].set_yticks([])
        axes[r, 2].grid(False)
        if r == 0:
            axes[r, 2].set_title("Pr(Z>0)", fontsize=8)
        axes[r, 0].set_ylabel(n, fontsize=7)
    fig.suptitle(f"Distributional IG maps, digit k={e['k']}")
    fig.savefig(os.path.join(fd, "mnist_distributional_maps.png"))
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--n_img", type=int, default=100)
    ap.add_argument("--M", type=int, default=64)
    ap.add_argument("--L", type=int, default=32)
    ap.add_argument("--bandwidth", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--fig", default=os.path.join(HERE, "figures"))
    ap.add_argument("--replot", action="store_true", help="redraw figures from saved results only")
    cfg = ap.parse_args()
    os.makedirs(cfg.out, exist_ok=True)
    os.makedirs(cfg.fig, exist_ok=True)
    if cfg.replot:
        import json
        figures(json.load(open(os.path.join(cfg.out, "mnist_summary.json"))),
                list(np.load(os.path.join(cfg.out, "mnist_examples.npy"), allow_pickle=True)), cfg)
    else:
        run(cfg)
