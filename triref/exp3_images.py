#!/usr/bin/env python
"""Experiment III (attribution part): controlled defect-image classification (PDF Sec. 9.3).

64x64 procedural component images (acceptable / crack / pore) with exact latents and
defect masks.  Two CNNs per seed: one trained on a balanced set, one on a set where
background brightness is correlated with the crack class.  For correctly classified crack
images we explain the crack logit with

  ours (knowledge-aware references):
    N  historical acceptable production (latent-space generator) and a diagonal pixel Gaussian
    C  local: sensor noise, illumination, translation, physical defect adjustment
    O  contrastive acceptable references: unmatched, nuisance-matched (hard bg mode + soft
       kernel on geometry/lighting/background), and the exact defect-free counterfactual
  baselines: saliency, Gradient x Input, SmoothGrad, IG (black), IG (mean image),
    Expected Gradients (training images)

and evaluate localisation (defect masks), nuisance/background reliance, and region-level
faithfulness against controlled latent edits.  A second analysis explains the crack-vs-pore
logit margin with pore references.

Usage: python exp3_images.py --seeds 3 --device cuda
"""
from __future__ import annotations

import argparse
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
from renderer import CLASSES, NUISANCE_BANDWIDTH, Renderer  # noqa: E402

OURS_N = ["N hist. latent", "N hist. pixel-Gauss (diag)"]
OURS_C = ["C sensor noise", "C illumination", "C translation", "C defect adjust"]
OURS_O = ["O accept. unmatched", "O accept. matched", "O exact counterfactual"]
BASELINES = ["Saliency abs(g)", "Gradient x Input", "SmoothGrad abs(E g)", "IG black", "IG mean image",
             "Expected Gradients"]
OURS = OURS_N + OURS_C + OURS_O
EDITS = ["defect removal", "background change", "illumination change", "texture change"]


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(1, 32, 5, padding=2), nn.BatchNorm2d(32), nn.SiLU(), nn.AvgPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.SiLU(), nn.AvgPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.SiLU(), nn.AvgPool2d(2),
            nn.Flatten(), nn.Linear(64 * 8 * 8, 128), nn.SiLU(), nn.Linear(128, 3))

    def forward(self, x):
        return self.f((x - 0.35) / 0.2)  # fixed input standardisation (attribution stays in pixel units)


def bern(n, p, gen, dev):
    return (torch.rand(n, generator=gen, device=dev) < p).float()


cfg_bias = 0.97  # P(bright background | crack) in the biased training set


def make_set(R, n, kind, gen, cls=None):
    dev = R.device
    cls = torch.randint(3, (n,), generator=gen, device=dev) if cls is None else cls
    if kind == "balanced":
        bright = bern(n, 0.5, gen, dev)
    elif kind == "biased":
        bright = torch.where(cls == 1, bern(n, cfg_bias, gen, dev), bern(n, 1 - cfg_bias, gen, dev))
    elif kind == "shifted":
        bright = torch.where(cls == 1, bern(n, 1 - cfg_bias, gen, dev), bern(n, cfg_bias, gen, dev))
    else:
        raise ValueError(kind)
    z = R.sample(n, cls, bright, gen)
    X = torch.cat([R.render(R.index(z, slice(s, s + 2048))) for s in range(0, n, 2048)])
    return X, cls, z


def train_cnn(Xtr, ytr, Xva, yva, epochs, seed, dev):
    torch.manual_seed(seed)
    net = CNN().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * ((len(Xtr) + 127) // 128))
    n = len(Xtr)
    best, best_state = -1, None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, device=dev)
        for s in range(0, n, 128):
            idx = perm[s:s + 128]
            loss = F.cross_entropy(net(Xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            acc = float((net(Xva).argmax(1) == yva).float().mean())
        if acc > best:
            best, best_state = acc, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net, best


@torch.no_grad()
def accuracy(net, X, y):
    pr = torch.cat([net(X[s:s + 4096]).argmax(1) for s in range(0, len(X), 4096)])
    acc = float((pr == y).float().mean())
    per = {CLASSES[c]: float((pr[y == c] == c).float().mean()) for c in range(3)}
    return acc, per, pr


# ----------------------------------------------------------------------------------------
# references for one image
# ----------------------------------------------------------------------------------------

def build_references(R, z1, x, ctx, M, gen, score="crack"):
    """Return {method: baselines (M,1,64,64)} for the knowledge-aware references."""
    dev = R.device
    rep = lambda: R.index(z1, torch.zeros(M, dtype=torch.long, device=dev))
    N = lambda: torch.randn(M, generator=gen, device=dev)
    Ub = lambda a, b: a + (b - a) * torch.rand(M, generator=gen, device=dev)
    B = {}
    if score == "crack":
        # N: historical acceptable production (latent generator, balanced background)
        za = R.sample(M, torch.zeros(M, dtype=torch.long, device=dev), bern(M, 0.5, gen, dev), gen)
        B["N hist. latent"] = R.render(za)
        B["N hist. pixel-Gauss (diag)"] = (ctx["pix_mu"] + ctx["pix_sd"] * torch.randn(M, 1, 64, 64, generator=gen, device=dev))
        # C: local neighbourhoods
        B["C sensor noise"] = x[None] + 0.05 * torch.randn(M, 1, 64, 64, generator=gen, device=dev)
        z = rep()
        z["gain"] = z["gain"] + 0.05 * N()
        z["ill_s"] = (z["ill_s"] + 0.03 * N()).clamp_min(0)
        z["ill_th"] = z["ill_th"] + 0.3 * N()
        B["C illumination"] = R.render(z)
        z = rep()
        sx, sy = Ub(-2, 2), Ub(-2, 2)
        for kx, ky in (("cx", "cy"), ("ck_px", "ck_py"), ("po_px", "po_py")):
            z[kx] = z[kx] + sx
            z[ky] = z[ky] + sy
        B["C translation"] = R.render(z)
        z = rep()
        z["ck_k"] = z["ck_k"] * Ub(0.6, 1.4)
        z["ck_len"] = z["ck_len"] * Ub(0.8, 1.2)
        z["ck_phi"] = z["ck_phi"] + 0.1 * N()
        B["C defect adjust"] = R.render(z)
        target_pool = ctx["acc_pool"]
        names = ("O accept. unmatched", "O accept. matched", "O exact counterfactual")
    else:  # crack-vs-pore margin: opposing class pore
        target_pool = ctx["pore_pool"]
        names = ("O pore unmatched", "O pore matched", "O pore exact counterfactual")
    pool_z, pool_nv = target_pool
    idx = torch.randint(len(pool_nv), (M,), generator=gen, device=dev)
    B[names[0]] = R.render(R.index(pool_z, idx))
    w = refs.kernel_weights(torch.ones(len(pool_nv), dtype=torch.bool, device=dev), pool_z["bright"], z1["bright"][0],
                            pool_nv, R.nuisance_vector(z1)[0], NUISANCE_BANDWIDTH)
    ess = refs.ess(w) if w is not None else 0.0
    if w is None:
        w = torch.ones(len(pool_nv), device=dev) / len(pool_nv)
    _, idx = refs.resample(pool_nv, w, M, gen)
    B[names[1]] = R.render(R.index(pool_z, idx))
    zc = R.copy(z1)
    zc["ck_on"] = torch.zeros_like(zc["ck_on"])
    if score != "crack":
        zc["po_on"] = torch.ones_like(zc["po_on"])
        zc["po_px"], zc["po_py"] = zc["ck_px"], zc["ck_py"]
        zc["po_r"] = torch.full_like(zc["po_r"], 3.0)
        zc["po_k"] = zc["ck_k"]
    B[names[2]] = R.render(zc).expand(M, 1, 64, 64).contiguous()  # single baseline, repeated
    return B, ess


def edits(R, z1, gen):
    dev = R.device
    out = {}
    z = R.copy(z1)
    z["ck_on"] = torch.zeros_like(z["ck_on"])
    z["po_on"] = torch.zeros_like(z["po_on"])
    out["defect removal"] = z
    z = R.copy(z1)
    z["bright"] = 1 - z["bright"]
    u = torch.rand(1, generator=gen, device=dev)
    z["bg"] = torch.where(z["bright"] > 0.5, 0.30 + 0.15 * u, 0.05 + 0.15 * u)
    out["background change"] = z
    z = R.copy(z1)
    z["gain"] = (1 + 0.1 * torch.randn(1, generator=gen, device=dev)).clamp(0.7, 1.3)
    z["ill_s"] = 0.2 * torch.rand(1, generator=gen, device=dev)
    z["ill_th"] = 2 * np.pi * torch.rand(1, generator=gen, device=dev)
    out["illumination change"] = z
    z = R.copy(z1)
    z["tex_id"] = torch.randint(R.bank, (1,), generator=gen, device=dev)
    out["texture change"] = z
    return out


# ----------------------------------------------------------------------------------------
# attribution of one condition
# ----------------------------------------------------------------------------------------

def localisation(Aabs, Asgn, mask, bgmask):
    a = Aabs.flatten()
    m = mask.flatten()
    tot = a.sum() + 1e-12
    res = dict(mask_mass_abs=float(a[m].sum() / tot), bg_mass_abs=float(a[bgmask.flatten()].sum() / tot),
               pointing_game=float(m[a.argmax()]), mask_auroc=st.auroc(a.cpu().numpy(), m.cpu().numpy()))
    if Asgn is not None:
        p = Asgn.flatten().clamp_min(0)
        res["mask_mass_pos"] = float(p[m].sum() / (p.sum() + 1e-12))
    return res


def run_condition(R, net, X, z, ctx, cfg, gen, score="crack", keep_examples=0):
    dev = R.device
    if score == "crack":
        f = lambda T: net(T)[:, 1]
        dist_names = OURS
    else:
        f = lambda T: net(T)[:, 1] - net(T)[:, 2]
        dist_names = ["O pore unmatched", "O pore matched", "O pore exact counterfactual"]
    per_img = []
    examples = []
    for j in range(len(X)):
        x = X[j]
        z1 = R.index(z, torch.tensor([j], device=dev))
        img, masks = R.render(z1, with_masks=True)
        mask = masks["crack"][0]
        bgm = masks["background"][0]
        comp_nd = masks["component"][0] & ~mask
        region_mat = torch.stack([mask.flatten(), comp_nd.flatten(), bgm.flatten()], 1).float()
        Bd, ess = build_references(R, z1, x, ctx, cfg.M, gen, score)
        Bd = {k: v for k, v in Bd.items() if k in dist_names}
        names = list(Bd)
        Ball = torch.cat([Bd[k] for k in names])
        Xall = x[None].expand_as(Ball)
        Zall = dig.pair_ig(f, Xall, Ball, L=cfg.L, batch=cfg.batch)
        fx = dig.evaluate(f, x[None])[0]
        maps = {}
        rec = dict(ess=ess, fx=float(fx))
        for i, k in enumerate(names):
            Z = Zall[i * cfg.M:(i + 1) * cfg.M]  # (M, 1, 64, 64)
            fB = dig.evaluate(f, Bd[k])
            mo = dig.moments(Z, quantiles=False, region_mat=region_mat)
            is_local = k.startswith("C ")
            maps[k] = dict(mean=mo["mean"], std=mo["var"].sqrt(), rms=mo["rms"], ppos=mo["ppos"],
                           abs=(mo["rms"] if is_local else mo["mean"].abs()), sgn=mo["mean"])
            rc = mo["region_cov"]
            rec[f"{k}|completeness"] = float((Z.flatten(1).sum(1) - (fx - fB)).abs().mean() / (fx - fB).abs().mean().clamp_min(1e-6))
            rec[f"{k}|eq20_rel"] = (float((rc.sum() - fB.var()).abs() / fB.var()) if fB.var() > 1e-8 else float("nan"))
            rec[f"{k}|defect_region_mean"] = float(mo["region_mean"][0])
            rec[f"{k}|defect_region_sd"] = float(rc[0, 0].sqrt())
            rec[f"{k}|bg_region_sd"] = float(rc[2, 2].sqrt())
            rec[f"{k}|corr_defect_bg"] = float(rc[0, 2] / (rc[0, 0] * rc[2, 2]).sqrt().clamp_min(1e-12))
        if score == "crack":
            g = dig.saliency(f, x)
            maps["Saliency abs(g)"] = dict(abs=g.abs(), sgn=None)
            maps["Gradient x Input"] = dict(abs=(g * x).abs(), sgn=g * x)
            noise = 0.15 * torch.randn(cfg.M, 1, 64, 64, generator=gen, device=dev)
            sg, _ = dig.smoothgrad(f, x, noise, batch=cfg.batch)
            maps["SmoothGrad abs(E g)"] = dict(abs=sg.abs(), sgn=None)
            a = dig.ig_single(f, x, torch.zeros_like(x), L=cfg.L)
            maps["IG black"] = dict(abs=a.abs(), sgn=a)
            a = dig.ig_single(f, x, ctx["mean_img"], L=cfg.L)
            maps["IG mean image"] = dict(abs=a.abs(), sgn=a)
            Btr = ctx["train_X"][torch.randint(len(ctx["train_X"]), (cfg.M,), generator=gen, device=dev)]
            a = dig.dist_ig(f, x, Btr, L=cfg.L, batch=cfg.batch)["Z"].mean(0)
            maps["Expected Gradients"] = dict(abs=a.abs(), sgn=a)
        else:
            g = dig.saliency(f, x)
            maps["Gradient x Input"] = dict(abs=(g * x).abs(), sgn=g * x)
            a = dig.ig_single(f, x, torch.zeros_like(x), L=cfg.L)
            maps["IG black"] = dict(abs=a.abs(), sgn=a)
            Btr = ctx["train_X"][torch.randint(len(ctx["train_X"]), (cfg.M,), generator=gen, device=dev)]
            a = dig.dist_ig(f, x, Btr, L=cfg.L, batch=cfg.batch)["Z"].mean(0)
            maps["Expected Gradients"] = dict(abs=a.abs(), sgn=a)
        for k, mp in maps.items():
            for mk, mv in localisation(mp["abs"][0], None if mp["sgn"] is None else mp["sgn"][0], mask, bgm).items():
                rec[f"{k}|{mk}"] = mv
        # faithfulness against controlled latent edits
        if score == "crack":
            E = edits(R, z1, gen)
            for en, ze in E.items():
                xe = R.render(ze)[0]
                delta = float(fx - dig.evaluate(f, xe[None])[0])
                reg = ((x - xe).abs() > 0.01)[0]
                rec[f"edit|{en}|delta"] = delta
                for k, mp in maps.items():
                    rec[f"{k}|edit|{en}|abs"] = float(mp["abs"][0][reg].sum())
                    if mp["sgn"] is not None:
                        rec[f"{k}|edit|{en}|sgn"] = float(mp["sgn"][0][reg].sum())
            # disagreement between knowledge types (Spearman of |maps|)
            from scipy.stats import spearmanr
            trio = ["N hist. latent", "C sensor noise", "O accept. matched", "O accept. unmatched", "Expected Gradients"]
            for a_ in range(len(trio)):
                for b_ in range(a_ + 1, len(trio)):
                    rec[f"rank|{trio[a_]}~{trio[b_]}"] = float(spearmanr(maps[trio[a_]]["abs"].flatten().cpu(),
                                                                         maps[trio[b_]]["abs"].flatten().cpu())[0])
        per_img.append(rec)
        if j < keep_examples:
            examples.append(dict(x=x[0].cpu().numpy(), mask=mask.cpu().numpy(), bright=float(z1["bright"][0]),
                                 maps={k: {kk: (vv[0].cpu().numpy() if torch.is_tensor(vv) else None)
                                           for kk, vv in mp.items() if kk in ("mean", "std", "rms", "abs", "ppos")}
                                       for k, mp in maps.items()}))
    return per_img, examples


def aggregate(per_img):
    """Image-level records -> condition-level metrics for one seed."""
    keys = per_img[0].keys()
    out = {}
    for k in keys:
        if k.startswith("edit|") or "|edit|" in k:
            continue
        vals = [r[k] for r in per_img if np.isfinite(r[k])]
        out[k] = float(np.mean(vals)) if vals else float("nan")
    # faithfulness: for each edit type, correlate (across images) the attribution mass in the
    # edited region with the logit change caused by the edit; then average over edit types.
    # (Pooling edit types would be dominated by region size: background >> crack.)
    if any(k.startswith("edit|") for k in keys):
        from scipy.stats import pearsonr, spearmanr

        def corr(fn, a, d):
            return float(fn(a, d)[0]) if np.std(a) > 1e-12 and np.std(d) > 1e-12 else float("nan")

        methods = sorted({k.split("|")[0] for k in keys if "|edit|" in k})
        for m in methods:
            sp = []
            for e in EDITS:
                a = [r[f"{m}|edit|{e}|abs"] for r in per_img]
                d = [abs(r[f"edit|{e}|delta"]) for r in per_img]
                sp.append(corr(spearmanr, a, d))
                out[f"{m}|faith_abs|{e}"] = sp[-1]
            out[f"{m}|faith_spearman_abs"] = float(np.nanmean(sp)) if np.isfinite(sp).any() else float("nan")
            if f"{m}|edit|{EDITS[0]}|sgn" in per_img[0]:
                ps = []
                for e in EDITS:
                    a = [r[f"{m}|edit|{e}|sgn"] for r in per_img]
                    d = [r[f"edit|{e}|delta"] for r in per_img]
                    ps.append(corr(pearsonr, a, d))
                    out[f"{m}|faith_sgn|{e}"] = ps[-1]
                out[f"{m}|faith_pearson_sgn"] = float(np.nanmean(ps)) if np.isfinite(ps).any() else float("nan")
                out[f"{m}|bg_edit_pearson_sgn"] = out[f"{m}|faith_sgn|background change"]
        for e in EDITS:
            out[f"edit|{e}|mean_abs_delta"] = float(np.mean([abs(r[f"edit|{e}|delta"]) for r in per_img]))
    return out


# ----------------------------------------------------------------------------------------

def run(cfg):
    dev = cfg.device
    t0 = time.time()
    R = Renderer(dev, seed=0)
    results = dict(config=vars(cfg), seeds={})
    examples_all = {}
    for seed in range(cfg.seeds):
        gen = torch.Generator(device=dev).manual_seed(5000 + seed)
        sres = dict(models={}, conditions={})
        nets = {}
        Xbal_te, ybal_te, zbal_te = make_set(R, 3000, "balanced", gen)
        Xsh_te, ysh_te, zsh_te = make_set(R, 3000, "shifted", gen)
        train_sets = {}
        for kind in ("balanced", "biased"):
            Xtr, ytr, _ = make_set(R, cfg.n_train, kind, gen)
            Xva, yva, _ = make_set(R, 2000, kind, gen)
            net, va = train_cnn(Xtr, ytr, Xva, yva, cfg.epochs, seed, dev)
            nets[kind] = net
            train_sets[kind] = Xtr
            ab, pb, _ = accuracy(net, Xbal_te, ybal_te)
            ash, psh, _ = accuracy(net, Xsh_te, ysh_te)
            sres["models"][kind] = dict(val_acc=va, test_bal_acc=ab, test_bal_per_class=pb,
                                        test_shift_acc=ash, test_shift_per_class=psh)
            print(f"[exp3] seed {seed} {kind} model: val={va:.3f} bal={ab:.3f} shifted={ash:.3f} {psh}", flush=True)
        # reference pools (fixed per seed)
        nacc = 4000
        Xacc, _, _ = make_set(R, nacc, "balanced", gen, cls=torch.zeros(nacc, dtype=torch.long, device=dev))
        zpool = R.sample(cfg.pool, torch.zeros(cfg.pool, dtype=torch.long, device=dev), bern(cfg.pool, 0.5, gen, dev), gen)
        zpore = R.sample(cfg.pool, torch.full((cfg.pool,), 2, dtype=torch.long, device=dev), bern(cfg.pool, 0.5, gen, dev), gen)
        conds = [("balanced", "balanced", Xbal_te, ybal_te, zbal_te), ("biased", "balanced", Xbal_te, ybal_te, zbal_te),
                 ("biased", "shifted", Xsh_te, ysh_te, zsh_te)]
        for mkind, tkind, Xt, yt, zt in conds:
            net = nets[mkind]
            ctx = dict(pix_mu=Xacc.mean(0), pix_sd=Xacc.std(0), acc_pool=(zpool, R.nuisance_vector(zpool)),
                       pore_pool=(zpore, R.nuisance_vector(zpore)), mean_img=train_sets[mkind].mean(0),
                       train_X=train_sets[mkind])
            with torch.no_grad():
                pr = net(Xt).argmax(1)
            sel = ((yt == 1) & (pr == 1)).nonzero().squeeze(-1)[:cfg.n_img]
            name = f"{mkind} model / {tkind} test"
            per_img, ex = run_condition(R, net, Xt[sel], R.index(zt, sel), ctx, cfg, gen, "crack",
                                        keep_examples=4 if seed == 0 else 0)
            agg = aggregate(per_img)
            per_img_m, _ = run_condition(R, net, Xt[sel][: cfg.n_img // 2], R.index(zt, sel[: cfg.n_img // 2]), ctx,
                                         cfg, gen, "margin")
            agg_m = aggregate(per_img_m)
            sres["conditions"][name] = dict(n=len(sel), crack=agg, margin=agg_m,
                                            bright_frac=float(zt["bright"][sel].mean()))
            if seed == 0:
                examples_all[name] = ex
            print(f"[exp3] seed {seed} {name}: n={len(sel)}  t={time.time() - t0:.0f}s", flush=True)
        results["seeds"][seed] = sres
    st.dump(results, os.path.join(cfg.out, "exp3_raw.json"))
    np.save(os.path.join(cfg.out, "exp3_examples.npy"), examples_all, allow_pickle=True)
    S = summarise(results)
    st.dump(S, os.path.join(cfg.out, "exp3_summary.json"))
    figures(S, examples_all, cfg)
    print(f"[exp3] finished in {time.time() - t0:.0f}s")


def summarise(Rs):
    seeds = list(Rs["seeds"].values())
    S = dict(models={}, conditions={})
    for kind in seeds[0]["models"]:
        S["models"][kind] = {k: st.mean_ci([s["models"][kind][k] for s in seeds])
                             for k in ("val_acc", "test_bal_acc", "test_shift_acc")}
        S["models"][kind]["shift_per_class"] = {c: st.mean_ci([s["models"][kind]["test_shift_per_class"][c] for s in seeds])
                                                for c in CLASSES}
    for cond in seeds[0]["conditions"]:
        S["conditions"][cond] = {}
        for part in ("crack", "margin"):
            keys = seeds[0]["conditions"][cond][part].keys()
            S["conditions"][cond][part] = {k: st.mean_ci([s["conditions"][cond][part].get(k, np.nan) for s in seeds])
                                           for k in keys}
        S["conditions"][cond]["n"] = st.mean_ci([s["conditions"][cond]["n"] for s in seeds])
    return S


def figures(S, examples, cfg):
    P.setup()
    import matplotlib.pyplot as plt
    fd = cfg.fig
    conds = list(S["conditions"])
    methods = OURS + BASELINES
    panels = [("mask_mass_abs", "share of |attribution| inside crack mask"),
              ("mask_auroc", "AUROC of |attribution| for crack-mask pixels"),
              ("bg_mass_abs", "share of |attribution| on background"),
              ("faith_spearman_abs", "Spearman: region mass vs |logit change|\nunder latent edits")]
    fig, axes = plt.subplots(len(conds), len(panels), figsize=(19, 4.3 * len(conds)), squeeze=False)
    for a, cond in enumerate(conds):
        d = S["conditions"][cond]["crack"]
        for b, (mk, lab) in enumerate(panels):
            vals = [d.get(f"{m}|{mk}", (np.nan, np.nan))[0] for m in methods]
            cis = [d.get(f"{m}|{mk}", (np.nan, np.nan))[1] for m in methods]
            P.hbar(axes[a, b], methods, vals, np.nan_to_num(cis), [m in OURS for m in methods],
                   lab if a == len(conds) - 1 else "", title=cond if b == 0 else None)
            if b > 0:
                axes[a, b].set_yticklabels([])
    fig.suptitle(f"Exp III  crack-logit attribution on procedural defect images (mean ± 95% CI over {cfg.seeds} seeds); "
                 "blue = knowledge-aware references, grey = baselines", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(os.path.join(fd, "exp3_metrics.png"))
    plt.close(fig)

    # background reliance: signed bg-edit tracking, balanced vs biased model
    fig, ax = plt.subplots(figsize=(8, 5))
    ms = [m for m in methods if f"{m}|bg_edit_pearson_sgn" in S["conditions"][conds[0]]["crack"]]
    y = np.arange(len(ms))
    w = 0.27
    for j, cond in enumerate(conds):
        d = S["conditions"][cond]["crack"]
        ax.barh(y + (j - 1) * w, [d[f"{m}|bg_edit_pearson_sgn"][0] for m in ms], w,
                xerr=np.nan_to_num([d[f"{m}|bg_edit_pearson_sgn"][1] for m in ms]), color=P.CAT[j], label=cond,
                edgecolor="white", linewidth=1, error_kw=dict(ecolor="#444", elinewidth=0.8, capsize=1.5))
    ax.set_yticks(y)
    ax.set_yticklabels(ms)
    ax.invert_yaxis()
    ax.axvline(0, color=P.TEXT2, lw=1)
    ax.set_xlabel("Pearson( signed background attribution , logit change when background is flipped )")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    ax.set_title("Does the explanation reveal background reliance?")
    fig.savefig(os.path.join(fd, "exp3_background_reliance.png"))
    plt.close(fig)

    # example maps
    show = ["N hist. latent", "C sensor noise", "C defect adjust", "O accept. unmatched", "O accept. matched",
            "O exact counterfactual", "IG black", "Expected Gradients", "SmoothGrad abs(E g)"]
    for cond, ex in examples.items():
        if not ex:
            continue
        nrow = len(ex)
        fig, axes = plt.subplots(nrow, len(show) + 2, figsize=(1.75 * (len(show) + 2), 1.9 * nrow), squeeze=False)
        for r, e in enumerate(ex):
            axes[r, 0].imshow(e["x"], cmap="gray", vmin=0, vmax=1)
            axes[r, 0].set_title("image (bg " + ("bright" if e["bright"] else "dark") + ")", fontsize=7)
            axes[r, 1].imshow(e["mask"], cmap=P.SEQ)
            axes[r, 1].set_title("crack mask", fontsize=7)
            for c, m in enumerate(show):
                mp = e["maps"][m]
                A = mp["rms"] if m.startswith("C ") else (mp["mean"] if mp.get("mean") is not None else mp["abs"])
                if m.startswith("C ") or m.startswith("SmoothGrad"):
                    P.mag_imshow(axes[r, c + 2], A, title=(__import__("textwrap").fill(m, 13) + (" (RMS)" if m.startswith("C ") else "")) if r == 0 else None)
                else:
                    P.signed_imshow(axes[r, c + 2], A, title=(__import__("textwrap").fill(m, 13) + " (mean)") if r == 0 else None)
            for c in (0, 1):
                axes[r, c].set_xticks([])
                axes[r, c].set_yticks([])
                axes[r, c].grid(False)
        fig.suptitle(f"Exp III example attributions: {cond}  (signed maps: red=+crack evidence, blue=-)")
        fig.savefig(os.path.join(fd, "exp3_examples_" + cond.replace(" / ", "_").replace(" ", "_") + ".png"))
        plt.close(fig)
    # distributional maps (mean / std / Pr>0) for the matched contrastive reference
    cond = conds[0]
    ex = examples.get(cond, [])
    if ex:
        keys = ["N hist. latent", "O accept. unmatched", "O accept. matched"]
        fig, axes = plt.subplots(len(keys), 3, figsize=(6.5, 2.2 * len(keys)), squeeze=False)
        for r, k in enumerate(keys):
            mp = ex[0]["maps"][k]
            P.signed_imshow(axes[r, 0], mp["mean"], title="mean" if r == 0 else None)
            P.mag_imshow(axes[r, 1], mp["std"], title="std" if r == 0 else None)
            im = axes[r, 2].imshow(mp["ppos"], cmap=P.DIV, vmin=0, vmax=1)
            axes[r, 2].set_xticks([])
            axes[r, 2].set_yticks([])
            axes[r, 2].grid(False)
            if r == 0:
                axes[r, 2].set_title("Pr(Z>0)", fontsize=8)
            axes[r, 0].set_ylabel(k, fontsize=7)
        fig.suptitle("Distributional IG maps, one crack image")
        fig.savefig(os.path.join(fd, "exp3_distributional_maps.png"))
        plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n_train", type=int, default=12000)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--n_img", type=int, default=60)
    ap.add_argument("--pool", type=int, default=20000)
    ap.add_argument("--M", type=int, default=64)
    ap.add_argument("--L", type=int, default=32)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--fig", default=os.path.join(HERE, "figures"))
    ap.add_argument("--replot", action="store_true", help="redraw figures from saved results only")
    cfg = ap.parse_args()
    os.makedirs(cfg.out, exist_ok=True)
    os.makedirs(cfg.fig, exist_ok=True)
    if cfg.replot:
        import json
        figures(json.load(open(os.path.join(cfg.out, "exp3_summary.json"))),
                np.load(os.path.join(cfg.out, "exp3_examples.npy"), allow_pickle=True).item(), cfg)
    else:
        run(cfg)
