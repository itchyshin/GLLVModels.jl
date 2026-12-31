# Constant trait with per-trait variances: converged = false (#2324)

Maintainer's decision: "constant trait with has_diag: converged=false when the model can fit the
constant; no refusal". The same rule is applied to `fit_gaussian_pervar_gllvm`.

## What changed

- `_unbounded_constant_traits` (`src/fit.jl`) says which constant traits the model can fit: value 0,
  a value the columns of `X` reproduce on the observed cells, or any value when there is a
  per-trait intercept (pervar with `X = nothing`) or a phylogenetic effect.
- `has_diag = true`: `_gaussian_limit_verdict` turns a good stop into `:boundary`
  (`boundary_params` kind `:constant_trait`). No `select_lv` limit note.
- pervar with `fixed_residual_sd = 0`: `_pervar_finish` sets `converged = false`, wherever the
  search stopped.
- Estimates and log-likelihood are not changed. Nothing new is refused. Bootstrap refits and
  warm starts (`_flag_limits = false`) are not flagged.

## Not covered

- `fixed_residual_sd > 0`, and so every weighted pervar fit, has an upper limit: unchanged.
- The lognormal fitter with `has_diag = true` calls the Gaussian fitter with
  `_flag_limits = false`; it was left alone.
- Two constant traits with proportional values and no intercept also make the log-likelihood
  unbounded in the zero-mean model; no single trait can be fitted, so this rule does not flag it.
