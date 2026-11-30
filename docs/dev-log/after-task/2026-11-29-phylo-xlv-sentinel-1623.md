# After Task: veto phylo xlv convergence on a sentinel cliff (#1623)

## Goal

When a phylogenetic xlv fit sits on a 1e12 failure cliff, do not report
`:converged`. Status is not converged (18 Nov rule, option A).

## Implemented

`_phylo_xlv_verdict_checked` runs only when the existing verdict would be
`:converged`. `_phylo_xlv_sentinel_cliff` evaluates the objective Optim used
at `theta` and at `theta ± 1e-6` on each coordinate, each step a fresh copy
set from the base value (a two-step `+= h` then `-= 2h` misses a one-ulp
cliff). A hit on `_nll_failed` (non-finite or `>= 1e11`) forces reason
`:not_converged` and `converged = false`. `:gradient_at_failure_value` is
unchanged and still wins when Optim's own `g_residual` is the sentinel.
Binomial, NB2, and Gamma xlv point fitters share the helper. Poisson, beta,
and ordinal xlv are not on this verdict.

## Mathematical Contract

No likelihood or packing change. The Laplace marginal (Kristensen et al.
2016 style, existing guarded objectives) still returns the 1e12 sentinel on
a failed inner mode. The change is the post-fit label only.

## Files Changed

- `src/phylo_binomial_xlv.jl` — verdict keyword, cliff probe, checked wrapper; binomial fitter calls it
- `src/phylo_nb_xlv.jl`, `src/phylo_gamma_xlv.jl` — same one-line call
- `test/test_phylo_xlv_verdict.jl` — keyword unit checks and seeds 145, 235
- `docs/dev-log/check-log.md`, this report

## Tests Added

Six assertions on seeds 145 and 235 (`sigma2_init = 1e8`, family `:nb`):
the packed objective has a sentinel cliff, `converged == false`,
`stop_reason === :not_converged`. Five unit assertions: a smooth optimum
stays `:converged` until `sentinel_cliff = true`, which is `:not_converged`,
and the probe sees a synthetic cliff and misses a smooth point.

Tests of the tests: before the independent-copy probe, seed 145 on this
tree reported `converged = true`, `stop_reason = :converged`, while a fresh
copy with coordinate 9 minus `1e-6` returned `1e12` on both the guarded and
packed objectives. That is the failure the new assertions catch.

## Benchmark Numbers

N/A — no hot-path change. The probe runs once, after a fit whose preliminary
verdict is already `:converged`.

## R-Parity Verdict

Parity: N/A — private post-fit label on the Julia xlv point route. The
marginal and the packed theta are unchanged.

## JET / Allocs / Aqua Verdicts

- JET: not run (touched-test scope only; full suite not started)
- Allocs: not run
- Aqua: not run (no export or Project.toml change)

## Checks Run

Julia 1.10.14, `JULIA_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`.

```sh
julia --project=. --startup-file=no -e 'include("test/test_phylo_xlv_verdict.jl")'
```

99 passed, 0 failed, 0 errored, 40s. The file's existing grid (binomial,
NB2, Gamma; seeds 1:6; `sigma2_init` 0.5 and 1e8) still holds:
`converged` matches `stop_reason === :converged`.

## Consistency Audit

No README, CLAUDE.md, or `docs/src` wording claims these private fitters
report Optim's flag unchanged. No public API, default, or estimand change.
Heywood communality (`#1284`, draft PR `#1297`) stays `:boundary`. The ZIP
`g_residual` veto (`#1622`) stays a boolean. A sentinel cliff is
`:not_converged`, not `:boundary`.

## GitHub Issue Maintenance

Draft PR only, `refs #1623`. No issue close.

## What Did Not Go Smoothly

The first probe mutated one vector (`+= h` then `-= 2h`) and called the
objective in between. The NB objective writes into that vector, and the
second step also landed one ulp off the cliff, so the veto never fired
while a fresh `copy` minus `1e-6` returned `1e12`.

## Team Learning

A finite-difference probe of a mutating objective needs a new copy per
direction, and the coordinate must be set from the base value.

## Remaining Risks

- Full `Pkg.test`, JET, and Aqua were not run.
- The probe covers binomial, NB2, and Gamma xlv only.
- `h = 1e-6` matches the reported central step. A narrower cliff is not detected.

## Known Limitations

Does not rename `:gradient_at_failure_value`. Does not add a public
`convergence_status` field on these private fitters (`stop_reason` already
exists). Does not screen Heywood communality.

## Next Command

```sh
julia --project=. --startup-file=no -e 'include("test/test_phylo_xlv_verdict.jl")'
```

## Rose verdict

Rose verdict: PASS WITH NOTES — touched file is 99/99; full suite, JET, and Aqua were not run, and the probe is limited to the three xlv fitters that share `_phylo_xlv_verdict`.
