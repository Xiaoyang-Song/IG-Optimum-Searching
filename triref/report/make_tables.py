#!/usr/bin/env python
"""Generate LaTeX tables for the report directly from results/*_summary.json (no hand copying)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "tables")
os.makedirs(OUT, exist_ok=True)


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def fmt(v, d=2):
    if v is None:
        return "--"
    m, h = v[0], v[1]
    if m is None or m != m:
        return "--"
    if h is None or h != h:
        return f"{m:.{d}f}"
    return f"{m:.{d}f}\\,$\\pm$\\,{h:.{d}f}"


def esc(s):
    return s.replace("_", "\\_").replace("|", "$|$").replace("^", "\\^{}").replace("&", "\\&")


def table(path, header, rows, colspec, ours=()):
    with open(os.path.join(OUT, path), "w") as fh:
        fh.write("\\begin{tabular}{" + colspec + "}\n\\toprule\n")
        fh.write(" & ".join(header) + " \\\\\n\\midrule\n")
        for r in rows:
            name = r[0]
            cell = f"\\textbf{{{esc(name)}}}" if name in ours else esc(name)
            fh.write(" & ".join([cell] + list(r[1:])) + " \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")


# ------------------------------------------------------------------ Exp I
S = load("exp1_summary.json")
if S:
    ours = {"N dist-IG (Gauss full)", "N dist-IG (Gauss diag)", "N dist-IG (empirical)"}
    for rho in ("0.0", "0.9"):
        d = S["hist"][f"rho={rho}/trained"]
        rows = [[m, fmt(v["cosine_vs_restoration"]), fmt(v["top1_vs_restoration"]), fmt(v["blame_on_irrelevant"]),
                 fmt(v["share_on_gated_x4_shift"]), fmt(v["auroc_shift_detection"])]
                for m, v in d.items() if not m.startswith("_")]
        table(f"exp1_hist_rho{rho}.tex", ["Method", "cosine$\\uparrow$", "top-1$\\uparrow$", "irrelevant share$\\downarrow$",
                                          "gated-$x_4$ share$\\downarrow$", "shift AUROC"], rows, "lccccc", ours)
    dd = {rho: S["hist"][f"rho={rho}/trained"]["_dist"] for rho in ("0.0", "0.5", "0.9")}
    rows = [[f"$\\rho={rho}$", fmt(v["cov_relerr_gauss_full"]), fmt(v["cov_relerr_gauss_diag"]),
             fmt(v["mean_sign_consistency_relevant"]), fmt(v["mean_sign_consistency_irrelevant"]),
             fmt(v["completeness_resid"], 4)] for rho, v in dd.items()]
    table("exp1_hist_dist.tex", ["", "Cov err (full)", "Cov err (diag)", "sign cons. (relevant)", "sign cons. (irrelevant)",
                                 "max $|$compl. resid$|$"], rows, "lccccc")
    meths = ["S_C local dist-IG (ours)", "RMS R_C local dist-IG (ours)", "|mean Z_C| local IG", "|Gradient|",
             "SmoothGrad |E g|", "SmoothGrad RMS sqrt(E g^2)", "Finite difference (1-at-a-time)"]
    for stratum in ("saturated", "responsive"):
        d = S["local"][f"{stratum}/trained"]
        rs = ["0.01", "0.5", "1.0", "2.0", "3.0", "4.0"]
        rows = [[m] + [fmt(d[r][m]["spearman_vs_oracle"]) for r in rs] for m in meths]
        table(f"exp1_local_{stratum}.tex", ["Score"] + [f"$r={r}$" for r in rs], rows, "l" + "c" * len(rs),
              {"S_C local dist-IG (ours)", "RMS R_C local dist-IG (ours)"})
    c = S["contrastive"]
    rows = []
    for v, d in c["trained"].items():
        if v.startswith("_"):
            continue
        ms = c["_matching"][v]
        rows.append([v, fmt(ms["ess"], 0), fmt(ms["bal_x1"]), fmt(ms["bal_M"]), fmt(d["share_x5_context"]),
                     fmt(d["share_x1_disturbance"]), fmt(d["share_mechanism_x2x3x4"])])
    table("exp1_contrast_match.tex", ["Contrastive reference", "ESS", "$|\\Delta x_1|$", "$|\\Delta M|$", "$x_5$ share",
                                      "$x_1$ share", "$x_{2..4}$ share"], rows, "lcccccc")
    tr = c["trained"]["_transplant"]
    rows = [[m, fmt(v["auc"], 3)] for m, v in sorted(tr.items(), key=lambda kv: kv[1]["auc"][0])]
    table("exp1_transplant.tex", ["Ranking source", "transplant AUC$\\downarrow$"], rows, "lc",
          {m for m in tr if m.startswith("O hard M + soft")})

# ------------------------------------------------------------------ Exp III
S3 = load("exp3_summary.json")
if S3:
    meths = ["N hist. latent", "N hist. pixel-Gauss (diag)", "C sensor noise", "C illumination", "C translation",
             "C defect adjust", "O accept. unmatched", "O accept. matched", "O exact counterfactual", "Saliency abs(g)",
             "Gradient x Input", "SmoothGrad abs(E g)", "IG black", "IG mean image", "Expected Gradients"]
    ours = set(meths[:9])
    rows = [[k, fmt(v["val_acc"], 3), fmt(v["test_bal_acc"], 3), fmt(v["test_shift_acc"], 3)]
            for k, v in S3["models"].items()]
    table("exp3_models.tex", ["CNN", "val acc", "balanced test", "shifted test"], rows, "lccc")
    cond = "balanced model / balanced test"
    d = S3["conditions"][cond]["crack"]
    rows = [[m, fmt(d.get(f"{m}|mask_mass_abs")), fmt(d.get(f"{m}|mask_auroc")), fmt(d.get(f"{m}|pointing_game")),
             fmt(d.get(f"{m}|bg_mass_abs")), fmt(d.get(f"{m}|faith_spearman_abs"))] for m in meths]
    table("exp3_balanced.tex", ["Method", "mask share$\\uparrow$", "mask AUROC$\\uparrow$", "pointing$\\uparrow$",
                                "bg share", "edit faith.$\\uparrow$"], rows, "lccccc", ours)
    rows = []
    for m in meths:
        r = [m]
        for cond in S3["conditions"]:
            r.append(fmt(S3["conditions"][cond]["crack"].get(f"{m}|bg_edit_pearson_sgn")))
        rows.append(r)
    rows = [r for r in rows if any(x != "--" for x in r[1:])]
    table("exp3_bg.tex", ["Method", "balanced/balanced", "biased/balanced", "biased/shifted"], rows, "lccc", ours)
    rows = []
    for cond, dd in S3["conditions"].items():
        mg = dd["margin"]
        for m in ["O pore unmatched", "O pore matched", "O pore exact counterfactual", "Gradient x Input", "IG black",
                  "Expected Gradients"]:
            rows.append([f"{m}", cond.split(" / ")[0] + "/" + cond.split(" / ")[1].split()[0],
                         fmt(mg.get(f"{m}|mask_mass_abs")), fmt(mg.get(f"{m}|bg_mass_abs"))])
    rows = [r for r in rows if r[1].startswith("balanced")]
    table("exp3_margin.tex", ["Method (margin $z_{crack}-z_{pore}$)", "model/test", "mask share", "bg share"], rows,
          "llcc", {"O pore unmatched", "O pore matched", "O pore exact counterfactual"})

# ------------------------------------------------------------------ MNIST
SM = load("mnist_summary.json")
if SM:
    m = SM["metrics"]
    meths = ["N Gauss full (LW)", "N Gauss diag", "C pixel noise", "C affine", "O class-j unmatched", "O class-j matched",
             "Saliency abs(g)", "Gradient x Input", "SmoothGrad abs(E g)", "IG black", "IG mean image",
             "Expected Gradients", "Random"]
    ours = set(meths[:6])
    rows = [[n, fmt(m.get(f"{n}|del_auc_black"), 3), fmt(m.get(f"{n}|del_auc_blur"), 3),
             fmt(m.get(f"{n}|del_auc_mean"), 3), fmt(m.get(f"{n}|rand_spearman")), fmt(m.get(f"{n}|stability_jaccard"))]
            for n in meths]
    table("mnist_main.tex", ["Method", "del. black$\\downarrow$", "del. blur$\\downarrow$", "del. mean$\\downarrow$",
                             "rand. Spearman$\\downarrow$", "stability$\\uparrow$"], rows, "lccccc", ours)
    mm = ["O class-j matched", "O class-j unmatched", "N Gauss full (LW)", "N Gauss diag", "C pixel noise", "C affine",
          "Saliency abs(g)", "Gradient x Input", "IG black", "Expected Gradients", "Random"]
    rows = [[n, fmt(m.get(f"{n}|flip_margin_auc_matched"), 3), fmt(m.get(f"{n}|flip_margin_auc_unmatched"), 3),
             fmt(m.get(f"{n}|flip_rate_at10_matched")), fmt(m.get(f"{n}|flip_rate_at10_unmatched"))] for n in mm]
    table("mnist_flip.tex", ["Ranking (margin $z_k-z_j$)", "margin AUC, matched$\\downarrow$",
                             "margin AUC, unmatched$\\downarrow$", "flip@10\\%, matched$\\uparrow$",
                             "flip@10\\%, unmatched$\\uparrow$"], rows, "lcccc", ours)
    rows = [[n, fmt(m.get(f"{n}|completeness_rel"), 4), fmt(m.get(f"{n}|eq20_rel"), 4)] for n in meths[:6]]
    table("mnist_identities.tex", ["Reference", "rel. completeness resid.", "rel. eq.(20) error"], rows, "lcc")
print("tables written to", OUT)
