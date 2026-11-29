# After-task: #1164 — `fit_phylo_dep_gllvm` post-fit pilot (rec A)

Document post-fit coverage for one phylogenetic route and lock it with a small
regression test. No new public methods.

**Files:** `docs/src/gllvmtmb-parity.md`, `docs/src/structured-dependence.md`,
`test/test_structured_postfit_phylo_dep_1164.jl`, `test/runtests.jl`,
`docs/dev-log/check-log.md`.

**Tests:** `include("test/test_structured_postfit_phylo_dep_1164.jl")` — 4/4.

Rose: PASS — docs-only claim plus behaviour already on `GllvmFit`; `simulate`
refusal unchanged.