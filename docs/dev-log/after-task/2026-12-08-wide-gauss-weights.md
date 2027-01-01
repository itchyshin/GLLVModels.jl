# 2026-12-08 — Gaussian observation weights on `gllvm_tmb_wide`

> Note added when this was merged (2026-12-25). `gllvm_tmb_wide` is private, as ruled on
> 25 December; the public way in is `fit_gaussian_pervar_gllvm(Y; weights)`. The fit now keeps
> its weights: `getLV` and `predict` use them, and `loglikelihood`, `aic` and `bic` refuse it.

Stacked follow-up to #1669 (row `miss_gllvmTMB_wide`, issue #1649). Shinichi's 7 Dec 2026 choice, recorded on that PR, is R's weights behaviour.

## What landed

- `fit_gaussian_pervar_gllvm` takes `weights`. `nothing` and exact ones stay on the existing path, so the unweighted fit is unchanged, including the iteration count.
- `gllvm_tmb_wide` accepts the same keyword in wide layout (units × traits) and passes it through. The export was already marked `EXPERIMENTAL`.
- The weight multiplies the Gaussian observation density at the Q7 residual SD. The N(0, I) factor prior and the N(0, ψ²) unique-effect prior are not weighted, and the weights are not rescaled. That is the TMB template (`weights_i` scales the observation term only; `theta_diag_B` is an unweighted prior; non-unit weights turn off `integrate_gaussian_diag_B`). The Laplace objective of that Gaussian model is the closed form used here.
- `fit_gllvm(...; pervar = true, weights)` is still refused. The keyword is on the per-variance fitter and on `gllvm_tmb_wide`.

## Evidence

gllvmTMB 0.9.1 at `79f276a56ed3c2c48fadc38c96e6e0feb514a668`, R 4.3.3, `TMB::openmp(1)`. Generator: `test/fixtures/gen_gllvm_tmb_wide_gauss_weights.R`. Fixture: `test/fixtures/gllvm_tmb_wide_gauss_weights.toml`.

The posted 200×6 row-weight fit reproduces the criterion named on #1669 (−1332.74). nlminb stops at code 1 with a free gradient near 1e-4 and a positive-definite Hessian; Newton polishing on gllvmTMB's objective brings the gradient under 1e-8. Julia's L-BFGS at the default `g_tol` matches the polished coefficients, ΛΛ′, unique SDs, loglik and observed-information standard errors (intercepts, log unique SDs, packed loadings) inside the scorecard tolerance on the posted row and cell series and on the seed-1207 series (row, cell, and scalar weight 2).

`check-log.md` was not edited. It is a shared file and #1669 is still open.

## Rose

Not a release and not a capability-status promotion. The wide entry stays experimental. No Rose sign-off is claimed.
