# After Task: one mean-size formula for the zero-inflated NB2 likelihood

## Goal

Owner decision D-388 (25 December 2026), items 15 and 23: use version A, one mean-size formula at every size, and let it replace PR 1725. The same branch takes the parts of PR 2133 that the decision covers (second half of this note).

## Implemented

`_tp_pieces(::ZINB)`, `_zi_Icc_nb` and `_tp_observed_Wc_z(::ZINB)` in `src/families/twopart.jl` no longer form `r / (r + μ)` and its `r`-th power. They use `log P(0) = -r log1p(μ / r)` and a log mass for positive counts built on it. `fit_zi_gllvm` with `zi_nbinom2()` uses the same pieces.

- The kernel reads a size above 1e100 as 1e100, and the three fitters report at most 1e100. Above that `r^2` and `r μ` overflow.
- The kernel reads a size below 1e-100 as 1e-100. A size that underflowed to 0 gave `log P(0) = NaN`, where the old formula gave 0. Below about 1e-150 the second derivative from automatic differentiation was wrong here and `NaN` on the base. The reported size is not changed at this end.
- `_nb2_sampler` draws the counts of `simulate` and of the parametric bootstrap for `ZINBFit`, `ZINBCovFit` and `ZiFit`. It changes to the Poisson distribution at `r >= 1e8 max(μ, 1)`.
- `_nb2_tails` (residuals) takes the Poisson limit from a size of 1e100, because the incomplete beta function did not return near the largest float.

## Mathematical Contract

`P(Y = 0) = (r / (r + μ))^r = exp(-r log1p(μ / r))`, which tends to `exp(-μ)` as `r → ∞`. The positive masses tend to the Poisson masses. The parameterisation is unchanged.

## Choices

- Batch L had already moved these samplers to `_nb2_draw_dist`, which changes to Poisson at 1e12. The zero-inflated fits now change at 1e8, the reviewed value: at 1e12 the mean of an NB2 draw can be off by 1.5e-4. The other samplers that go through `_nb2_draw_dist` keep 1e12, so their seeded draws do not change. The grouped NB2 bootstrap adapters have no switch, as before.
- Version B (the old formula below size 1e6) was not used, and its test was left out.
- `HurdleNB` has its own zero-truncated kernel, repaired by PR 1762. It is not changed here.

## Checks Run

Totoro, Linux x86_64, Julia 1.10.12 and 1.13.1, one thread, `--check-bounds=yes`. Base: `a53f03564`. Source: `0679bd227` for the first four points, `35d52ec37` for the last two.

- 218 test files: the new ones, files that name a changed function, `test_diagnostics.jl` and `test_postfit_tables.jl`. The list missed eight files that name one of the fitters or a shared function; they are in the later run below. On each version 215 pass. The other three are `test/parity/test_x_covariate_parity.jl`, `test_studentt_parity.jl` and `test_nox_dispersion_parity.jl`. They need the R comparison driver, cannot run alone, and are not in the default suite, so they were not run.
- New ZINB tests, both versions: `test_zinb_nb2_large_r.jl` 414, `test_zinb_huge_size_users_1725.jl` 903, `test_zinb_wald_large_size_1725.jl` 199, no failure.
- 180 simulated fits on the base and on this source (Julia 1.13.1; three fitters, five designs, 12 data sets each; two designs are sparse or very overdispersed on purpose). The 31 fits that had converged on the base with every standard error available agree to 5e-6 in the log-likelihood, and all 31 keep `converged = true`. Of all 180, 45 end more than 0.001 higher (largest 4.5) and 27 more than 0.001 lower (largest 5.5). Of the 39 that moved by more than 0.1, 24 had not converged on the base and 11 had converged with no standard error for any mean or loading. Two fits lost `converged = true` and one gained it.
- Standard errors, five `zi_nbinom2` fits with a large size. `confint` was compared with second differences of the objective at steps of 0.001 and 0.01. On this source the three agree to about 0.1%. On the base they do not agree with each other, and `confint` was mostly too small: 0.100 for `betac[1]` of one fit, where the differences gave 0.378 and 0.436, and this source gives 0.437 with all three.
- After the review: `simulate(::ZINBFit)` had been left on the sampler that switches at 1e12, so the text above was not true for it. Commit `35d52ec37` repairs it and adds a seeded test of all five samplers on both sides of the switch; on the code before the repair that test fails for `simulate(::ZINBFit)` only (Julia 1.13.1). The same commit adds the lower limit of 1e-100. Then 76 test files on each version: those that name a zero-inflated NB2 route or kernel function, those named for `simulate`, and the files missed above. 75 pass; `test/parity/test_delta_lognormal_parity.jl` needs the R comparison driver and stops on an undefined name. `test_zinb_huge_size_users_1725.jl` has 1003 checks now.
- The 180 fits run again on `35d52ec37`: every line is the same as before (log-likelihood to ten decimals, `converged`, size to five digits, number of missing standard errors).

Not run: the full suite on this branch (the coordinator runs it), Aqua and JET, the Documenter build, macOS, Windows, and gllvmTMB.

## Known Residuals

- In sparse or very overdispersed data a fit can end at another point by whole log-likelihood units, up or down, and still say `converged = true`. An earlier study saw up to 36. Item 16 of the decision files the false `converged` flag as an issue.
- In the comparison above `fit_zinb_gllvm_cov` reported `converged = true` with no standard error at all for many of the hard data sets, on the base as well. Not repaired here.

## Parts of PR 2133 on this branch

Taken, commit by commit, each with a line naming its source commit:

- the shared convergence check for eight fitters (refs #505), with the changed grouped Gamma test (item 15);
- `fit_gaussian_mi_fiml` in standard units, without the two extra lines on start values (refs #1970, item 15);
- the restart and the mode search for `has_phy_unique` fits (refs #2067, items 4 and 15), and the guard that keeps a fit when a continuation cannot be factorised (refs #1632), which that search needs.

One conflict in code: batch L (PR 2045) checks `x` and `Z` for values that are not finite in `fit_gaussian_mi_fiml`. The checks are kept and run on the data as given, before the change to standard units.

PR 1822 was already in the base. Left out, because no recorded decision covers them:

- the start values of `fit_gaussian_column_coef` (commits `2ec41ef9e`, `ff1139264`, `ed788d94d`);
- rounding in the last step of `fit_phylo_latent_gllvm` (commits `5620c4422`, `9609ab06f`, `7514c5b93`).

Item 4 also approves always restarting `has_phy_unique` fits from the closed-form start. PR 2133 restarts only when that start is already better, and then runs the mode search. The unconditional restart is not built here: its gain and its cost were measured without the mode search and must be measured again with it.
