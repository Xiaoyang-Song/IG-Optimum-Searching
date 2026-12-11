# Triple-reference (knowledge-aware) distributional IG: attribution experiments

This folder implements the **attribution** part of *Knowledge-Aware Multi-Reference Distributional
Integrated Gradients* (`multi_reference_ig_extended.pdf`): the historical (N), local (C), and
contrastive (O) reference laws, the distributional summaries of their IG laws, and three experiments:

* **Experiment I**, a synthetic manufacturing regression (PDF §9.1, attribution validation only).
* **Experiment III**, controlled defect-image classification with a procedural renderer (PDF §9.3, attribution only).
* **MNIST**, an extra real-image experiment that is not in the PDF.

PDF Experiment II (the analytic cases A/B/C) runs as unit tests that check the estimator against
closed-form truth. The optimization extension (PDF §8) and the PPO controller are **not** implemented here.

```
triref/
  dig/ig.py            distributional IG engine: pairwise midpoint-quadrature IG (eq. 22), moments
                       (eqs. 17-18), region covariances, baselines (saliency, GxI, SmoothGrad, IG, EG)
  dig/refs.py          reference laws: Gaussian (full / Ledoit-Wolf / diag), truncated feasible
                       box neighbourhoods, outcome-conditioned kernel weights (eqs. 14-15), ESS, resampling
  dig/stats.py         seed-level 95% t-intervals, row-wise Spearman/cosine, AUROC
  dig/plotting.py      shared figure style
  tests/test_analytic.py   PDF Exp. II A/B/C + eqs. 6, 8, 12, 13, 20, 21 against closed form
  exp1_manufacturing.py    Experiment I
  renderer.py              differentiable procedural 64x64 component renderer G(theta)
  exp3_images.py           Experiment III
  exp_mnist.py             MNIST experiment
  results/                 *_summary.json (mean, 95% CI half-width, n seeds), *_raw.json, logs
  figures/                 all figures
```

## Running

All code uses the `RL` conda env (torch 2.5.1 + CUDA). Run it on a GPU node such as `gl1002`, not on the login node:

```bash
PY=/home/xysong/.conda/envs/RL/bin/python
cd triref
$PY tests/test_analytic.py          # ~7 s
$PY exp1_manufacturing.py --seeds 10   # ~9 min on a V100
$PY exp3_images.py --seeds 5           # ~19 min
$PY exp_mnist.py --seeds 3             # ~5 min
```

The V100 on gl1002 runs in exclusive-process mode, so the experiments must run **one after another**.
Every script takes `--device`, `--seeds`, `--M` (baseline draws), `--L` (quadrature nodes), `--out` and `--fig`.

## Shared machinery (what is computed)

For every reference law P_k, the scripts draw M baselines b ~ P_k and compute IG separately for
each baseline with L midpoint-quadrature nodes (eq. 22). The resulting draws Z = T_x(b) represent
the attribution law L_k(x). From these draws the scripts report:

* the signed mean m_k, variance v_k, RMS R_k = sqrt(m^2 + v), E|Z|, Pr(Z > 0) and quantiles (eqs. 17-18);
* the full covariance (tabular data) or region-level covariance (images);
* two completeness checks: the per-draw residual 1ᵀZ − (f(x) − f(b)), and the covariance identity 1ᵀC1 = Var f(B) (eq. 20);
* for local laws, the path-average gradient G_C and the scale-adjusted RMS sensitivity S_C(r) (eq. 8).

Contrastive laws use normalised record weights w_j ∝ 1{y_j ∈ Y*} K_c(b_j, x). K_c multiplies a hard
context match by a Gaussian soft kernel (eq. 15). Whole records are then resampled from w, and the
Kish ESS and the covariate balance are reported.

`tests/test_analytic.py` checks the engine against closed-form truth:

* Exp II-A: mean, variance, Pr(Z > 0) and the 95% quantile;
* Exp II-B: exact saturated-tanh components, S_C(r) → |g| as r → 0, and eq. (6);
* Exp II-C: exact interaction components, eq. (20), and correlated attributions without any interaction;
* the linear-Gaussian law of eq. (21);
* the curvature mean of eq. (13);
* Ledoit-Wolf positive-definiteness and the kernel weights and ESS.

All 6 checks pass.

## Where this implementation departs from, or fills gaps in, the PDF

The PDF's validation protocol is qualitative in places, so every metric below is a concrete choice
I made. Items marked ⚠ change something the PDF states.

1. **Concrete ground truths (Exp I).** The PDF says to "compare historical attribution with injected
   disturbances and oracle loss changes under restoration", and similarly for local and contrastive.
   I implemented:
   * *historical*: the oracle restoration effect r_i = f*(x) − E_b f*(x with x_i ← b_i), with b drawn
     from the context-matched history. Detecting a shift is scored separately (AUROC against the
     injected set) because the PDF insists the two are different questions.
   * *local*: the oracle response to feasible single-feature actions at the same truncated scale,
     T_i(r) = sqrt(E[(f*(x+δe_i) − f*(x))²] / E[δ²]).
   * *contrastive*: a **transplant test**. Rank the mutable features by each method, copy the top-k
     values from common matched desired references, and integrate the oracle |f*| over k. Every
     method receives the same destinations, so only the ranking is compared. The best of the 24
     orderings gives the oracle floor.
2. **Exp I generator details the PDF leaves open.**
   * The alternative-trial pool has 20% unswitched (R=0) "imperfect" trials, J ~ U[0,2] and
     A ~ U[−3,0.5].
   * Context imbalance is controlled at P(M=1) = 0.2. A disturbed-run pool is added so that defect
     outcomes exist.
   * The exploration data is uniform over the feasible box, with M ~ Bern(0.5) and x6 ~ N(0,1).
3. ⚠ **x5 is not centred.** The PDF calls x5 a "centred stiffness descriptor" but also generates
   it as M ∈ {0,1} and uses x5 = 1 in x0. I kept M ∈ {0,1} so that x0 matches the PDF.
4. **Historical operation is biased.** Under the PDF's own generator, routine production has
   f* ≈ 5, not the target 0. I kept this because it illustrates the PDF's own point that stable
   operation can be biased relative to the target. The historical Gaussian is fitted per context M.
5. **Local neighbourhood.** The PDF leaves D in "U_q = Dε" open. I use the engineering-intervention
   neighbourhood with D = I:
   * U ~ Uniform[−1,1] on x1..x4;
   * truncation to the feasible box, so the law becomes asymmetric near bounds, as the PDF warns;
   * x5 and x6 are fixed.

   The radius sweep is r ∈ {0.01, …, 4}. Saturation k ∈ {0.5, 1, 2, 4, 8} is swept only for the
   oracle at x0, to avoid training a model per k.
6. ⚠ **Soft matching on the upstream disturbance.** The PDF lists a "fixed upstream disturbance"
   as a *hard* compatibility example. Exact matching on continuous x1 has no support, so I use hard
   matching on M plus a Gaussian kernel on x1 with bandwidth h ∈ {0.25, 0.5, 1, 2}. ESS and
   balance are reported for every h.
7. **Exp III renderer.**
   * Class and nuisance latents follow the PDF's list.
   * Texture and sensor noise come from fixed banks, so latent edits are exact counterfactuals.
   * ⚠ The PDF does not give the strength of the background bias. I used P(bright | crack) = 0.97
     in the biased training set and 0.03 in the shifted test set. A first try with 0.9 produced a
     model that hardly used the background.
   * Crack and pore contrast range over [0.08, 0.5], so faint defects exist.
8. **Exp III references and metrics.**
   * *Historical*: acceptable renders from the latent generator, plus the diagonal pixel Gaussian
     the PDF requests.
   * *Local*: sensor noise, illumination, ±2 px translation and physical defect adjustment.
   * *Contrastive*: three acceptable-image references: unmatched, matched (hard background mode
     plus a soft kernel on position, size, gain, illumination vector and background level), and the
     **exact defect-free counterfactual**. The counterfactual is an unrealistic "perfect matching"
     upper bound that I added.
   * Faithfulness is measured with four controlled latent edits (defect removal, background flip,
     illumination, texture). For each edit, the attribution mass in the edited region is correlated
     with the logit change across images, then averaged over edits. Pooling the edit types would
     be dominated by region size.
9. **CNN design for valid gradients.** All networks use SiLU and average pooling, so they are
   smooth, as the local-limit theory (§3.3) needs. The Exp III CNN uses BatchNorm, which is a fixed
   affine map at evaluation time, plus a fixed input standardisation inside the model. All
   attributions therefore stay in raw pixel units.
10. **MNIST is new.** Its design:
   * *N*: a population Gaussian of the training digits, either full covariance with Ledoit-Wolf
     shrinkage (784-d) or diagonal.
   * *C*: pixel noise, and affine "handwriting" perturbations (±10° rotation, ±1.5 px shift, ±10% scale).
   * *O*: training digits of the runner-up class j, either unmatched or matched on style
     descriptors (ink mass, centroid, slant, width, height).
   * The main analysis explains the logit z_k. A separate analysis explains the margin z_k − z_j,
     as PDF §4.3 suggests.
11. **Not implemented.** The optimization extension (PDF §8), PPO, Experiment III's optimization
   arm, and the convergence study for images (it is done for Exp I) are left out.
12. **Note, not a change.** §5.2's statement that "a centered Gaussian local law yields zero mean"
    is made for linear f and is correct there. For nonlinear f the local signed mean is O(r²)
    curvature (eq. 13) and does not vanish. That is why the |mean Z_C| score ranks features poorly
    in Experiment I (Spearman 0.4–0.6 in the responsive stratum), while the RMS-type S_C works.

## Results

The full write-up, with every figure and a "how to read this figure" box for each, is
**[report/report.pdf](report/report.pdf)**. It is built from `report/report.tex`, and its tables
are generated directly from `results/*_summary.json` by `report/make_tables.py`. Headline numbers
(mean ± 95% CI over seeds):

| Study | Finding |
|---|---|
| I-H historical (10 seeds) | Cosine with the oracle restoration effect: **0.99** for N dist-IG, 0.47 for zero-baseline IG, 0.24 for Expected Gradients, 0.33 for the pooled reference. A diagonal Gaussian has 55% covariance error at ρ=0.9 (full Gaussian: 4%). Sign consistency is 0.94 on relevant and 0.77 on irrelevant features. The distributional *mean* ≈ IG at μ_N, because the history is narrow. |
| I-L local | Spearman with the oracle finite-radius response at r=2 (responsive stratum): **0.92 for S_C**, 0.77 for the gradient, 0.71 for SmoothGrad. S_C sees the saturated fixture that the gradient misses. |
| I-C contrastive | Matching lowers the context share from 0.08 to 0.015 and the disturbance share from 0.10 to 0.016. The transplant AUC of the matched O ranking is within 0.004 of the oracle-best order; historical and gradient rankings are worse than random. |
| III images (5 seeds) | Crack-mask share: **0.48** for O-matched, 0.22–0.31 for the baselines. The background shortcut of the biased model shows up in unmatched references (r≈0.87) but is hidden by matching (0.38), so matching changes the estimand. |
| MNIST (3 seeds) | Class-j contrast flips 92–96% of predictions with 10% of pixels, against 43–51% for gradient and IG-black rankings. The deletion-test winner depends on the fill value. Reference-based maps largely fail the randomisation sanity check (a limitation). |
