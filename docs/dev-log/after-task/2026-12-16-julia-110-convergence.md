# Julia 1.10 convergence regressions

The GitHub job for Julia 1.10 shard 2 failed four Student-t scale assertions and
two masked Gaussian gradient assertions on `9f7b5b6cd`. Totoro reproduced the
same six failures with Julia 1.10.14, Optim 1.13.3, bounds checks enabled, and
`OPENBLAS_CORETYPE=PRESCOTT`. The masked fit stopped at a gradient residual of
`1.1633220267093236e-6` against `g_tol = 1e-6`.
[GitHub failure](https://github.com/itchyshin/GLLVModels.jl/actions/runs/49627791012/job/152840288906)

## Changes

- With the default Student-t scale start and an identity link, a failed solve
  retries after dividing the response, intercepts, and loadings by one pooled
  within-trait response scale. The latent modes and curvature stay the same if
  the Student-t scales also divide by that factor. The fitter maps the
  parameters back and evaluates the full likelihood in the original units.
  That final evaluation preserves failure reporting for extreme bootstrap
  draws whose original likelihood overflows. [Issue #1154](https://github.com/itchyshin/GLLVModels.jl/issues/1154)
- The default masked Gaussian refit adds one BFGS pass if L-BFGS stalls above
  the gradient target. It accepts the result if it meets the original
  gradient target and raises the objective by at most eight units in the last
  place. The optimizer receipt identifies the method that supplied the final
  fit. Explicit optimizer requests retain the selected method. The BFGS
  approach adapts the work in Cursor's earlier draft. [Issue #1051](https://github.com/itchyshin/GLLVModels.jl/issues/1051) · [Draft #1382](https://github.com/itchyshin/GLLVModels.jl/pull/1382)

## Verification

- Julia 1.10.14 on Totoro with the Prescott OpenBLAS kernel passed all 203
  assertions across `test_studentt_scale_invariance_1154.jl`,
  `test_masked_gaussian_converged_735.jl`,
  `test_confint_bootstrap_verdict_misc.jl`, `test_studentt.jl`,
  `test_studentt_disp_group.jl`, and `test_optimizer_selection.jl`. The first
  two test files are runnable examples of both fixes.
- All eight `Pkg.test()` shards passed on engine commit `005ebcd5c` on
  Totoro with Julia 1.10.14 and bounds checks enabled. There were 46,106
  passing, 116 marked broken, zero failed, and zero errored assertions.
  Shard 2 used the Prescott OpenBLAS kernel. The other shards used the
  server default. A separate check passed six assertions that masked
  fits with a zero-iteration budget still report failure.
- Documenter built locally with `GLLVM_DOCS_DEPLOY=false`. The reader checks
  `python3 tools/check_reader_surface.py --landing-contract` and
  `python3 tools/check_reader_surface.py --rendered docs/build/1` passed.
- The audit used `rg -n 'gradient test.*restart|scale-aware.*start|Gaussian polish|response-scaled' README.md docs/src src/families/{studentt,aghq_gaussian_fit}.jl`
  and `git diff --check`. The fitted objectives, formula syntax, and package
  dependencies are unchanged.

The first full replay exposed the extreme-draw acceptance problem and
five receipt errors from running outside a Git checkout. A phylogenetic
NB gradient assertion under Prescott reproduced on the unchanged base.
The final replay used a Git checkout and reserved Prescott for shard 2.

Rose verdict: PASS WITH NOTES. The tests cover likelihood recovery, the
masked fit gradient, and the method recorded for the retained result. The
Student-t scale regression covers multipliers `0.01` and `100`. R parity,
performance, and release checks were outside the scope of this fix.
