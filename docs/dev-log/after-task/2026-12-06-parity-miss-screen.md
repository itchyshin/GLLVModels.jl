# After Task: parity row miss_screen, binomial pre-fit screen

## 1. Goal

Give GLLVModels.jl the gllvmTMB pre-fit helpers `screen_gllvmTMB`,
`screen_control`, and `screen_table`, and pin their binomial tables to R on
constructed data. Scorecard row `miss_screen` was `MISSING_IN_JULIA`.

## 2. Implemented

`screen_gllvmtmb` screens a trait × unit matrix or a long `(y, trait)` vector.
`screen_gllvmTMB` is the same function. `screen_control` holds the binomial
thresholds. `screen_table` returns one table. The slice covers Bernoulli and
binomial trait, pair, unit, fixed-design rank, and response-affine certificate
tables, plus the unsupported-family `NOT_CHECKED` path and the empty
separation schema.

Not in this slice: a `traits()` / `latent()` formula parser, `column_coef`,
brms formula sugar, `miss_control(response = "include")`, one-level
fixed-factor certificates, `detectseparation` (`separation = "fixed"`), and
`known_groups`. Those three arguments raise `ArgumentError`.

## 3a. Decisions and Rejected Alternatives

Recorded for Shinichi in the draft PR as `DECISIONS (rec)`:

- Canonical export `screen_gllvmtmb`. `screen_gllvmTMB` is a const alias so
  the R spelling still resolves. The package has no `API_STABLE` /
  `API_EXPERIMENTAL` list; the docstring says Experimental.
- The R argument `module` is `screening_module`, because `module` is a Julia
  keyword. The settings column is still `module`.
- A matrix is trait × unit, the same orientation as `fit_gllvm`, which is the
  transpose of a gllvmTMB wide data frame.
- On a matrix, `intercept = true` is the wide expansion of `traits(...) ~ 1`
  (one intercept per trait). On long vectors, `intercept = true` is `y ~ 1`
  (one shared intercept).

## 4. Files Touched

- `src/screen.jl`: the screen.
- `src/GLLVModels.jl`: include and exports.
- `test/test_screen_gllvmtmb.jl`: fixture comparison and API guards.
- `test/runtests.jl`: one `_shard_include`.
- `test/parity/fixtures/miss_screen/`: R generator, cell CSV, column schema,
  `PROVENANCE`.
- `docs/src/diagnostics.md`: pre-fit section and `@docs` entries.
- `docs/dev-log/check-log.md`, `AGENTS.md`, this report.

`Project.toml` stays `0.3.0`. No workflow, guard, or scorecard file was edited.

### Test Scope

The new file rebuilds 19 constructed scenarios and compares every cell of
every screen table to gllvmTMB. It also checks the malformed, missing, and
rejected-argument paths.

## 5. Checks Run

- Julia 1.10.14. `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4`.
- `julia --project=. --startup-file=no -e 'include("test/test_screen_gllvmtmb.jl")'`:
  15171 passed, 0 failed, 0 errored, 6.5s.
- `julia --project=. --startup-file=no -e 'include("test/test_diagnostics.jl")'`:
  117 passed, 0 failed, 0 errored, 2m26.9s.
- R 4.3.3, gllvmTMB 0.9.1, git `79f276a56ed3c2c48fadc38c96e6e0feb514a668`,
  `TMB::openmp(1)`, `LC_ALL=C`. Generator wrote 10110 cells.
- Numeric evidence: 4676 numbers, max abs diff 0, max rel diff 0. 5258
  strings equal. 176 missing cells equal.
- Full `Pkg.test()`, Aqua, JET, and a Documenter build were not run.
- `graft` is not installed on this machine, so the context graph was not
  rebuilt.

## 6. Tests of the Tests

The new test compares each cell to an independent gllvmTMB run (the fixture),
and it checks malformed binomial values, a dropped `NA`, an unsupported
family, and rejected `known_groups` / `separation = "fixed"` calls. The first
local run failed on `long_na` (a dropped response row left an unused unit
level in Julia). That mismatch was fixed; the rerun passed with max abs diff 0.

## 7a. Issue Ledger

No issue was opened or commented on. Row `miss_screen` is not edited on the
scorecard branch. Before: `MISSING_IN_JULIA`. After this slice the Julia
export exists and the pinned tables match; rescoring belongs to the scorecard
lane.

## 8. Stale-Wording Scan

Searched `README.md`, `docs/src`, `CLAUDE.md`, and `AGENTS.md` for a claim
that `screen_gllvmTMB` already existed in Julia. None. The new diagnostics
page states the slice boundary. README has no diagnostics catalogue, so it
was left unchanged rather than given a new parity claim.

## 9. Rose Audit

The pinned tables match gllvmTMB exactly on the constructed scenarios. The
slice does not parse a gllvmTMB formula and does not run separation or
`known_groups`. Full-suite, Aqua, and JET evidence is absent. The scorecard
row is not flipped in this PR.

Rose verdict: PASS WITH NOTES — binomial tables match on the fixture; formula
parser, `known_groups`, and `separation = "fixed"` remain out of slice, and
the full suite was not run.
