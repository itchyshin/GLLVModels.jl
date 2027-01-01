# After task: `predict` after a formula `pervar` fit, and the all-zero Poisson warning

Date: 2026-12-25. Branch `claude/rr-gl-small-20261225`, on `0425eade5`. Refs #1417, #1422. Also measured, without code here: #1451, #1568 and pull request #1577.

## What changed

- #1417: `predict(fit, Y)`, `getLV(fit, Y)` and `extract_latent_scores(fit, Y)` work on the training data after `gllvm(@formula(...), Y, data; family = Normal(), pervar = true)`. The formula builds the design, so the caller never saw the `X` that these functions asked for. The fit now keeps the fitted fixed-effect mean of the training sites in a new last field, `formula_mean` (`p × n`; the design would be `p × n × q`). It is used when `X` is not passed and `Y` has the training size. The rule is the one for a stored offset. Another number of sites stops with an error that asks for `X`. A fit made with a matrix `X` still asks for it.
- Found on the way: `predict` and `getLV` with an `X` that has fewer traits or sites than `Y` read outside the array. That is now a `DimensionMismatch`.
- #1422: when every observed count of every species is zero, the warning says that the fit is reported as not converged. The text for a fit in which only some species are all zero is unchanged.
- Found on the way: a Poisson fit with adaptive quadrature (`aghq = 5`) still reported `converged = true` for all-zero data. It now follows the rule that the Laplace fit has had since #1446. Its estimates do not change.

## Evidence

Linux x86_64, Julia 1.13.1 and 1.10.12, `--check-bounds=yes`, one thread, one process per file.

- The new checks fail on the old source (Julia 1.13.1): `test_formula_pervar_postfit_1417.jl` 29 of 36 (one check was added later); `test_issue_1422_all_zero_poisson.jl` 13 failed, one of them the quadrature fit that said `converged = true`.
- With the change, 55 test files on each version, all pass: the two above (37 and 38 checks) and every file outside `test/parity` that names the per-trait Gaussian fit, the all-zero warning, a Poisson fit with quadrature, or `extract_latent_scores`, plus the news, file-assignment and quality checks. Among them `test_postfit_1417.jl` 14, `test_formula_pervar.jl` 35, `test_zero_column_warning.jl` 48, `test_aghq_public_poisson.jl` 55, `test_offset.jl` 1001. The source they ran on is the source of this branch; only a sentence in the tutorial and these records came later.
- The documentation build (`docs/make.jl`, Julia 1.10.12, offline) exits 0 and `tools/check_reader_surface.py` passes.

## Measured for the other issues

- Pull request #1577 (refuse a trait with one value): checked on the code of this branch, which does not change `fit_gaussian_gllvm`. 48 fits: 6 traits, 80 sites, `K` 1 and 2, two seeds, row 3 equal to 0, 2, -5 or 1000; without `X`, with trait intercepts, and with trait intercepts and a shared covariate. Also the data of #1568 and a row that is constant only where it is observed. All fits are finite and converged. For the first 49 the log-likelihood equals a direct multivariate normal calculation, and its numerical gradient is at most 1.4e-6. So the fits are valid and a refusal would be wrong.
- With a shared covariate such a trait is not harmless. Its slope is zero by construction, so it pulls the shared slope towards zero (0.54 against 0.66 with the row left out, 0.40 against 0.64, 0.56 against 0.69, 0.38 against 0.69; the true value is 0.7), and its loading is not zero (0.11 to 0.27 in size).
- #1451, on `f9788ce51` (branch `claude/item5-20261225`, which reports a shape above 1e12 as not converged): 261 simulated data sets with true shape 2.5 (5 or 8 traits, 40 to 100 sites, `K` 1 or 2). The rule flags 4, and in all 4 the shape did run away, so there was no false alarm. Another 61 fits have a shape between 1e5 and 1e12 and still say `converged = true`. In 40 fits with true shape 20 or 100 none was flagged; one of them had a shape of 8.9e9.
- Those 61 are of the same kind. For 30 shapes above 1e5 from the same kind of data, a tenfold larger shape gave a slightly higher log-likelihood in 29; the other one, at 1.4e17, is past the point where the likelihood can be computed. With shapes that are truly 1e6 to 3e8, a tenfold larger shape costs at least 4.4 log-likelihood units. Where the search stops, 1e7 or 1e16, is chance.

## Limits

- Not changed: the default Gaussian formula route (one shared residual variance) and the other covariate fits still ask for `X` after a formula fit. #1529 is about some of them.
- `formula_mean` belongs to the training sites. A `Y` of the same size from other sites is not recognised as such; the docstring says to pass `X`.
- Not run: the full suite, R, and `test/parity` (it runs only inside its own driver).
