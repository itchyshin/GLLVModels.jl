# After-task: #1164, `fit_phylo_dep_gllvm` post-fit pilot (rec A)

Document post-fit coverage for one phylogenetic route and lock it with a small
regression test. No new public methods.

**Files:** `docs/src/gllvmtmb-parity.md`, `docs/src/structured-dependence.md`,
`test/test_structured_postfit_phylo_dep_1164.jl`, `test/runtests.jl`,
`docs/dev-log/check-log.md`.

**Tests:** `include("test/test_structured_postfit_phylo_dep_1164.jl")`:
10 passed, 0 failed (2026-12-22, Julia 1.13.1 and 1.10.12).

**Repair, 2026-12-22:** the pages said that `confint(fit, Y)` works. It returns `NaN` for
every standard error and bound until `Σ_phy` is passed again, and so do `vcov` and
`stderror`. Both pages now say so and the test checks it. Behaviour is unchanged. In 24
simulated fits with `Σ_phy` passed, 11 still had a Hessian that is not positive definite
and `NaN` standard errors; the page mentions this. The issue links are left out of the
public pages, because `tools/check_reader_surface.py` rejects them on scanned pages.

**Batch L, 2026-12-22:** the change for #1178, merged in the same batch, makes `confint`
and `vcov` refuse a phylogenetic fit without `Σ_phy`. The pages and the test now say that
an `ArgumentError` is raised, in place of the `NaN` results described above.
