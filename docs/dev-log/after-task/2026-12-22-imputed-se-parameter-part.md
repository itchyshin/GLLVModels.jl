# After Task: parameter uncertainty in the imputed-predictor standard error

## Goal

Make `imputed(fit, x; y).std_error` the value gllvmTMB's `imputed()` reports, and refuse data that are not the fitted data (refs #2070, #1649). PR 2070 (head `ea187337b`) returned the conditional standard deviation at the fitted parameters under R's column name. It was 1.5 to 7.3 percent below R on the two data sets compared, and a wrong `y` was accepted silently.

## Implemented

Base: PR 2070 head `ea187337b` merged into main `2567fb2e5` (merge `8bbb3fccc`, no conflict).

- `imputed(fit, x; y, Z).std_error` is now `sqrt(v_s + g_sᵀ V g_s)` at a site with a missing `x`: the plug-in conditional variance plus a delta-method term for the uncertainty in the fitted parameters. It is still 0 where `x` is observed.
- If the observed information is not positive definite, missing entries get `std_error = NaN` and `status = :information_not_pd`. gllvmTMB reports `NA` only when the variance from `sdreport` is not finite (a singular Hessian); with an indefinite Hessian that can be inverted it reports a number.
- `predict_missing(fit, x; y, Z)` is unchanged in value. Its `se`, `variance`, `lower` and `upper` stay the plug-in conditional law, and its docstring now says so.
- Both calls raise `ArgumentError` when `x`, `y` and `Z` do not give back `fit.eblup_x` (tolerance `1e-6 * σ_x + 1e-12 * |eblup_x|`, which does not depend on the units of `x`). `imputed(...; y)` also requires the log-likelihood of the supplied data at the fitted parameters to equal `fit.logLik` (tolerance `1e-6 * max(1, |logLik|)`), because the information matrix uses every site, including those where `x` is observed.
- `imputed(fit, x)` without `y` is unchanged.

No fitter was edited. The fit still stores neither the data nor a Hessian; the information matrix is rebuilt from the supplied data with the fitter's own `_mi_fiml_nll`.

## Mathematical Contract

Site model, as in the fitter: `x_s ~ N(m_s, σ_x²)` with `m_s = μ_x + Z_s γ`, and `y_s = a + b_x x_s 1 + Λ η_s + ε_s`, `η_s ~ N(0, I_K)`, `ε_s ~ N(0, σ_eps² I)`. Parameter vector `θ = (a, b_x, μ_x, γ, log σ_x, log σ_eps, vec Λ)`.

**What gllvmTMB reports.** gllvmTMB treats each missing `x_s` and the latent scores as random effects `u` and `θ` as fixed. For a random effect, `TMB::sdreport` reports the variance

```
Var(u) = H_uu⁻¹ + J V Jᵀ,    J = ∂û(θ)/∂θ at θ̂,    V = (∂² nll / ∂θ ∂θᵀ)⁻¹ at θ̂
```

where `f(u, θ)` is the joint negative log density, `H_uu = ∂²f/∂u∂uᵀ`, `û(θ)` minimises `f` over `u`, and `nll(θ)` is the Laplace marginal negative log-likelihood. `imputed()` takes the square root of the `x_mis` entries of `diag.cov.random`. With `ignore.parm.uncertainty = TRUE` the second term is dropped.

**Reduction for this model.** `f` is quadratic in `u` for every `θ`, because `y` given `u` and `u` itself are Gaussian. Three things follow.

1. The Laplace marginal is exact, so `nll(θ)` is the FIML objective `fit_gaussian_mi_fiml` minimises and `V` is the inverse of its Hessian at `θ̂`.
2. The mode `û(θ)` is the conditional mean of `u` given the data. Sites are independent, so its `x_s` entry is the conditional mean of `x_s` given that site's observed responses `y_o`:

   ```
   μ_s(θ) = m_s + b_x σ_x² 1ᵀ Σ_oo⁻¹ (y_o − a_o − b_x m_s),   Σ_oo = Λ_o Λ_oᵀ + σ_eps² I + b_x² σ_x² 11ᵀ
   ```

   and `μ_s(θ) = m_s` when the site has no observed response.
3. `H_uu⁻¹` is the conditional covariance of `u` given the data. Its `(x_s, x_s)` entry is the conditional variance of `x_s` with the scores integrated out:

   ```
   v_s(θ) = σ_x² − (b_x σ_x²)² 1ᵀ Σ_oo⁻¹ 1
   ```

So the reported variance at a missing site is

```
Var(x_s) = v_s(θ̂) + g_sᵀ V g_s,    g_s = ∂μ_s(θ)/∂θ at θ̂
```

The first term is what PR 2070 returned. The second is the delta-method variance of `μ_s(θ̂)`.

**The gradient.** Write `r = y_o − a_o − b_x m_s 1`, `w = Σ_oo⁻¹ r`, `c = Σ_oo⁻¹ 1`, `κ = b_x σ_x²`, `S = 1ᵀw`, `C = 1ᵀc`. Then

```
∂μ_s/∂a_o        = −κ c                       (0 for unobserved traits)
∂μ_s/∂b_x        = σ_x² S (1 − 2 κ b_x C) − κ m_s C
∂μ_s/∂μ_x        = 1 − κ b_x C
∂μ_s/∂γ          = (1 − κ b_x C) Z_s
∂μ_s/∂log σ_x    = 2 κ S (1 − κ b_x C)
∂μ_s/∂log σ_eps  = −2 κ σ_eps² cᵀw
∂μ_s/∂Λ_o        = −κ (c (Λ_oᵀ w)ᵀ + w (Λ_oᵀ c)ᵀ)   (0 for unobserved traits)
```

and for a site with no observed response `∂μ_s/∂μ_x = 1`, `∂μ_s/∂γ = Z_s`, all others 0. The code takes `g_s` by forward-mode automatic differentiation of `μ_s(θ)`. The closed form above agreed with it to `8.9e-16` over 26 missing sites (fixtures s1 and s3).

**Parameterisation.** gllvmTMB uses another parameter vector. At a stationary point the delta-method term does not depend on that choice: for a smooth one-to-one `φ(θ)` with Jacobian `A`, the Hessian becomes `A⁻ᵀ H A⁻¹` (the term in the gradient of `nll` is zero) and the gradient of `μ_s` becomes `A⁻ᵀ g_s`, so `g_sᵀ H⁻¹ g_s` is unchanged.

**Rotation of Λ for K of 2 or more.** The fitter leaves all `p K` loadings free, and both `nll` and `μ_s` depend on `Λ` only through `Λ Λᵀ`. Along `Λ exp(tG)` with `G` skew-symmetric the objective is constant, so the Hessian `H` has the `K(K−1)/2` directions `vec(ΛG)` in its null space and is not invertible. `g_s` is orthogonal to those directions. Let `T` be an orthonormal basis of their orthogonal complement. The code uses `g_sᵀ T (Tᵀ H T)⁻¹ Tᵀ g_s`. For any identified parameterisation `ψ` with `∂θ/∂ψ = B`, where the columns of `B` complement the null space (gllvmTMB's lower-triangular loadings are one), the delta term is `g_sᵀ B (Bᵀ H B)⁻¹ Bᵀ g_s`, and the two agree when `g_s` lies in the range of `H`: writing `g_s = H d` and splitting `d` into a part in the span of `B` (or of `T`) and a null part gives `dᵀ H d` both times. On fixture s3 (`K = 2`) the smallest eigenvalue of `H` was `4.6e-7` and the next `48.8`.

If `Tᵀ H T` is not positive definite, no standard error is returned (`NaN`).

## Files Changed

- `src/postfit_tables.jl`: the two refusals, `_mi_conditional_mean`, `_gaussian_mi_parameter_variance`, the new `std_error` and status in `imputed`, docstrings of `predict_missing` and `imputed`.
- `docs/src/postfit-tables.md`: what each standard error is, and the refusal.
- `test/auto/test_parity_predict_missing_imputed.jl`: see Tests Added.
- `test/fixtures/parity_imputed_se/`: R generator, three simulated data sets, four files of R values, `PROVENANCE.md`.
- `news/imputed-se-parameter-part-2070.md`, `docs/dev-log/check-log.md`, this report.

`AGENTS.md` was not edited (its phase snapshot is shared by lanes running in parallel).

## Tests Added

In `test/auto/test_parity_predict_missing_imputed.jl`:

- New testset `imputed std_error against gllvmTMB` (687 assertions): four data sets pinned to R (the existing `parity_miss_miss_control` Gaussian fixture and three new seeds, see `PROVENANCE.md`). At each of 43 missing sites it compares the estimate, the standard error and the plug-in standard deviation with R at the fixture comparator `1e-6 + 1e-4*max(|a|,|b|)`, and checks that the standard error exceeds the plug-in value. For `K = 2` it checks that another rotation of `Λ` gives the same standard errors, and that loadings scaled by `1 - 1e-7` do too (added after review: it fails when the rotation step is removed, which no earlier assertion did).
- In the fitted workflow testset: refusals for a changed `y`, `Z`, `x`, missing pattern, site order, `logLik`, and a result without `logLik`; the same refusal, and acceptance of the right data, with `x` in millionths (added after review); site-order invariance; the `:information_not_pd` case.
- Changed, because the contract changed: the two assertions `imputed(...).std_error == predict_missing(...).se` are replaced by `>` at missing sites, `== 0` at observed sites, and the R pins. The block that called `imputed(...; y)` on a hand-built parameter set (25 assertions) is now one refusal assertion, since such a set is not a likelihood maximum; the same assertions run on the fitted model instead. Hand-built results passed to `predict_missing` now carry the conditional means of the test's independent oracle as `eblup_x`.

Counts: 1323 assertions (119 + 517 + 687); the PR head had 484 (142 + 342). Before the independent review the file had 1320 (119 + 515 + 686), and on the merge commit without this change that version gave 1205 passed and 115 failed (1 + 28 + 86).

## Benchmark Numbers

Benchmarks: N/A, no hot-path change. `imputed(...; y)` builds one Hessian by automatic differentiation: about 11 s on the first call (compilation) and 0.05 s on a second call of the same shape (120 sites, 6 traits, `K = 2`, 24 parameters).

## R-Parity Verdict

Parity: within tolerance on five data sets, 167 compared quantities, 0 outside the scorecard tolerance (`1e-6 + 1e-4*max`; logLik `1e-6 + 1e-6*max`). R 4.6.1, gllvmTMB 0.9.0 at the scorecard pin `c6a2bce`.

| data | sites | traits | K | predictor model | missing x | in tolerance | outside | largest std_error difference | plug-in value below R |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `parity_miss_miss_control` fixture | 40 | 3 | 1 | `x ~ z` | 8 | 28 | 0 | 8.8e-8 | 2.6 to 6.6 percent |
| PR 2070 test data | 40 | 3 | 1 | `x ~ z + w` | 6 | 22 | 0 | 1.7e-7 | 1.5 to 7.3 percent |
| new seed 22701 | 60 | 3 | 1 | `x ~ z` | 10 | 34 | 0 | 8.3e-7 | 1.2 to 3.0 percent |
| new seed 22702 | 50 | 4 | 1 | `x ~ 1` | 9 | 31 | 0 | 4.0e-7 | 1.3 to 3.0 percent |
| new seed 22703 | 120 | 6 | 2 | `x ~ z + w` | 16 | 52 | 0 | 4.4e-7 | 0.8 to 5.5 percent |

The tolerance on a standard error here is 2.9e-5 to 5.9e-5; the largest difference is 1.4 percent of it. Seeds 22701 and 22703 have missing responses; in 22701 one site has neither `x` nor any response.

One difference from R is kept from the PR: an observed `x` has `std_error = 0` here and `NA` in R.

## JET / Allocs / Aqua Verdicts

- JET and Aqua: `test/test_quality.jl` passed 11 of 11 on Julia 1.13.1 in the test environment.
- Allocs: not run, post-fit helper.

## Checks Run

Totoro, 4 Julia threads and one BLAS thread per process, at most 3 processes at once. Each file ran in its own process.

| File | Julia 1.13.1 | Julia 1.10.12 |
| --- | --- | --- |
| `test/auto/test_parity_predict_missing_imputed.jl` | 1323 passed | 1323 passed |
| `test/test_postfit_tables.jl` | 626 passed | 626 passed |
| `test/auto/test_parity_miss_miss_control.jl` | 47 passed | 47 passed |
| `test/auto/test_parity_miss_miss_control_response.jl` | 36 passed | not run |
| `test/test_predict_missing_p1.jl` | 15 passed | not run |
| `test/test_data_twins_2_p1.jl` | 32 passed | not run |
| `test/test_missing_predictor_z.jl` | 6 passed | not run |
| `test/test_mi_fitter.jl` | 5 passed | not run |
| `test/auto/test_news_fragments.jl` | 151 passed | not run |
| `test/test_quality.jl` (Aqua, JET) | 11 passed | not run |
| `test/test_docstring_ref_linebreaks.jl` | 2 passed | not run |

The first row is the file after the independent review (1320 passed on both versions before it). After the review these were also run: with `--check-bounds=yes` on 1.13.1, the first file (1323 passed) and `test/test_postfit_tables.jl` (626 passed); without it, `test/test_missing_predictor_fiml.jl` (70), `test/test_missing_predictor_poisson.jl` (6) and `test/test_cross_lineage_extract_internals.jl` (74). The other rows were rerun on 1.13.1 with the same counts, and `test/test_postfit_tables.jl` on 1.10.12.

**One open failure.** On Julia 1.10.12 with `--check-bounds=yes` the first file gives 1321 passed and 2 failed. Both failures compare a fit with the same fit after swapping the columns of `Z` (`fit_swap.eblup_x` and `tab_swap.estimate`, `atol = 1e-8`). The two optimiser runs stop 1.18e-8 apart in the norm over 40 sites, with log-likelihoods equal to 1.4e-14, and a `g_tol` down to 1e-11 leaves the same difference. The file fails the same two assertions there without the review changes. No tolerance was changed.

> Added when this was merged (2026-12-25), as agreed: those two comparisons of two optimiser
> runs are replaced. The test now compares the log-likelihoods of the two runs (1e-10) and,
> at one set of parameters, the imputed values for the swapped columns (1e-12).

No other failure or error in any of them. The Documenter build, run before and again after the review (`docs/make.jl`, Julia 1.13.1, deploy off), exited 0. `tools/check_reader_surface.py` passed the landing contract (25 source files) and the rendered site (39 pages).

The full suite (`Pkg.test()`, `test/runtests.jl`) was not run: it does not fit the one-hour limit of this lane.

## Consistency Audit

`rg "se_not_computed|imputed\(" docs/src README.md` finds only `docs/src/postfit-tables.md`, which is updated. `CHANGELOG.md` line 442 ("Not covered: R's `imputed()` standard errors") is a past entry and is left as written; the news fragment records the change. The PR's own after-task report (18 Dec) describes the plug-in contract and is left as a record of that state.

## GitHub Issue Maintenance

No issue or PR was written to. This work refers to #2070 and #1649 and closes neither.

## What Did Not Go Smoothly

- The first test run failed in two cases with `MethodError: no method matching Union{Missing, Float64}(::Float64)`. `fit_gaussian_mi_fiml` fails on a response matrix whose element type allows `missing` but which holds none (the warm start keeps the element type and Optim cannot use it). That is in the fitter, is older than this work, and is not fixed here; the test loader now narrows the type.
- The first copy of the news fragment to Totoro carried a macOS `._` companion file, which failed the news test. The fragment itself passed; the companion was removed and the test rerun.

## Team Learning

A fit that stores no data cannot check what it is given, so any post-fit function that takes the data again should require the stored summaries (`eblup_x`, `logLik`) back before using them.

## Remaining Risks

- The delta-method term is valid at a maximum of the likelihood. `fit.converged` is not consulted, as gllvmTMB does not consult it either; a non-converged fit gets a number if its Hessian is positive definite.
- Small changes pass. The log-likelihood check has relative tolerance `1e-6`, so with `|logLik| = 1000` a changed response at a site with observed `x` passes when it moves the log-likelihood by less than `0.001`.
- Cost grows with the square of the number of parameters (one dense Hessian by automatic differentiation). Not measured beyond 24 parameters.

## Known Limitations

- `predict_missing(fit, x; y)` intervals are plug-in intervals. No interval with parameter uncertainty is returned; `imputed` returns the standard error only.
- Observed entries report 0, not `NA`.
- Phylogenetic and non-Gaussian missing-predictor fits are refused, as before.
- R was compared at gllvmTMB 0.9.0 (scorecard pin) only.

## Next Command

None for this slice. `julia --project=. -e 'using Pkg; Pkg.test()'` gives the full-suite receipt when one is wanted.

Rose verdict: PASS WITH NOTES. The standard error matches R on five data sets and the new tests fail on the old code. Notes: full suite not run; two column-swap assertions fail on Julia 1.10.12 with `--check-bounds=yes` (see Checks Run); observed entries are 0 where R has `NA`; a pre-existing fitter failure on a `Union{Missing, Float64}` matrix without missing entries is reported, not fixed.
