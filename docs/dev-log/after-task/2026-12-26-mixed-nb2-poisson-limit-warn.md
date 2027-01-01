# After task: mixed-family NB2 size at the Poisson limit warns

Date: 2026-12-26. Refs #1023.

## What changed

`fit_mixed_gllvm` warns when a `NegativeBinomial()` trait ends with r above 1e6 and names
the trait. The likelihood, estimates and `converged` are unchanged. Docstring and news.

## Evidence

`test/auto/test_mixed_nb_poisson_limit_warn_1023.jl` failed before the change and passes
after it on kohaku with Julia 1.13 and 1.10. On 1.13 both Poisson-count traits reach the
limit; on 1.10 only one does, so the test checks the warning against the fitted sizes.

## Limits

- Warning only. Whether `converged` should change on this route is not decided.
- The cut of 1e6 is the one the grouped NB2 fitters use; a size between 1e3 and 1e6 is silent.
- The full test suite was not run.
