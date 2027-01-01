# Optional delta Gamma restart for the rank selector (Julia)

## 1. Goal

Add `delta_restarts` to `select_lv` for masked delta Gamma blocked CV so the
Julia and R selectors give the same answer on both recorded omission patterns.

## 2. Implemented

`select_lv(...; delta_restarts=true)` (default `false`). In each training fold
the `(phy = 1, tip = 0)` candidate keeps its native fit and adds two fits that
start from the `(0, 0)` and `(0, 1)` training fits, with start loadings scaled
by 0.7 and 1. A retry replaces the native fit only if its training log
likelihood is higher by more than `1e-8`. The refit on all data is not
restarted. The result gains `restart_attempts` with one row per fold and start
(`fold, start, budget, iterations, loglik, status, message`), the same shape as
the count restarts. Refused with an `ArgumentError`: non-Bool values (a
`TypeError`), other families, other criteria, missing explicit folds, no
missing cell, a custom optimizer, fewer than 500 iterations, another restart
option, and source layouts other than relatedness first, identity second, ranks
zero or one.

## 3. Files Changed

`src/structured_delta_rank.jl`, `src/structured_rank_selection.jl`,
`test/auto/test_structured_delta_restarts.jl` (new), `docs/src/rank-selection.md`,
`news/delta-gamma-restarts-1222.md`, this report.

## 3a. Decisions and Rejected Alternatives

Argument name: `delta_restarts`, to match the R selector. Alternative: extend
`count_restarts` (pro: no new name; con: that option is described for count
families). The name is the maintainer's decision. Rename procedure: the public
token is in `_select_lv_resolved` and its docs, and the tests.

Commit `c0e79afd` (local branch `codex/delta-release-polish-main-nJXQr3`) stays
out. The opt-in agrees with R without it: the restarted (1,0) scores equal the
archived pilot values. Measured on scratch copies (base, plus the source-order
commit `2156df3bd`, plus `c0e79afd`) at Julia 1.10.14 and 1.13.5, default fits
on gamma and lognormal fixtures, three masks, two criteria: 48 candidate rows
per variant, status, convergence, selected ranks, scores and log likelihoods
all unchanged, grid time 37.4 s base, 38.1 s source-order, 37.8 s with `c0e79afd`
(1.13.5: 60.5 s against 58.6 s). The existing delta rank test passes (210) in
all variants. The source-order test fails 2 of 4 assertions on the base build
(it checks the reversed-order fit) and passes 4 of 4 with either patched
variant. So `c0e79afd` changes nothing measurable for default fits here; it is
only needed if the source-order commit is adopted.

## 4. Checks Run

Totoro, one fixed thread setting `JULIA_NUM_THREADS=4`.

- New file: 62 pass on Julia 1.10.14 and on 1.13.5 (43 before the review fixes). On the base build, 13
  failures and 2 errors (unknown keyword).
- `test_structured_delta_rank.jl` 210 and `test_structured_count_restarts.jl`
  20 pass on both versions, on the new and the base build.
- Paired run with R: restart on, both select `(0, 0)` on both patterns; largest
  fold gap 0.0469 and 0.0002 (tolerance 0.1). Restart off: files byte-identical
  to base on 1.10.14 and, measured in the review fix run, on 1.13.5 (both masks).
  The off test also pins the base-build default scores (commit ae7756b0f, Julia
  1.10.14 selector run: candidates 551.5364976437615, 555.5607191031761,
  552.0563598929186, 551.8003914558989; fold 4 of (1,0) -136.1427381098248).
- Controls (known default disagreement, shifted fold score, swapped
  candidates) are caught. Verdict PASS.
- Evidence: `docs/dev-log/rank-selection/receipts/parity-finish/P6/`.

## 5. Tests of the Tests

The tests were written after a first draft of the code and then run against the
base build, where they fail. The decisive-fold test fails if the retry does not
improve fold 4 of the second pattern by more than 1 log likelihood unit.

Review fix run: a broken copy that again catches only `ArgumentError` fails the
new failure test (56 pass, 4 fail, 2 error); a broken copy whose default fit
stops at a looser tolerance fails the pinned scores (57 pass, 5 fail).

Fit failures: a lower-rank or retry fit that throws anything except a
programming error (`MethodError`, `UndefVarError`, `TypeError`, `BoundsError`,
`AssertionError`, `DimensionMismatch`, `KeyError`) or an interrupt is recorded
as a skipped attempt with its message and the native fit stays, as in R. The
test uses an internal hook, `GLLVModels._DELTA_RESTART_FAULT`, to inject
`PosDefException` and `DomainError`; before the fix the first aborted the fold
score and left the candidate incomplete.

## 6. Consistency Audit

`rg -n "delta_restarts" src test docs news`: consistent. Shipped text has no
em dashes.

## 7. Roadmap Tick

N/A.

## 7a. GitHub Issue Ledger

None touched.

## 8. What Did Not Go Smoothly

My first test pinned the second pattern as (1,0); measurement showed (0,0) with
the restart, so the test was corrected. The first decisive-fold test used the
first pattern, where Julia's default already reaches the better optimum; it now
uses the second.

## 9. Team Learning

Default gap, re-measured: first pattern R selects (1,0), Julia (0,0), driven by
fold 4 of (1,0) (held scores differ by 1.4146); second pattern both select
(1,0). With the restart both select (0,0) on both. On the second pattern Julia's
default fold 4 sits at -400.08 and the restart reaches -398.81, so the restart
also changes Julia's own selection there. Read it as a fit repair, not a better
rank.

## 10. Known Limitations And Next Actions

Delta Gamma only, candidate (1,0) only. Fold 3 of the first pattern differs by
0.047 between languages because the packages keep different starts on a near-flat
fit (training log likelihood -405.61402 for R, -405.61384 for Julia). On the second
pattern the default agreement on (1,0) came from fits that both stopped early in
fold 4, and only the (1,0) candidate is restarted. The argument name awaits the maintainer.

## 11. Addendum, 2026-12-23: The Retry From A Larger Source SD

Hosted Julia 1.13.5, shard 4/8 at `5e9719397`, failed in the new test file. With
the restart off and on, candidate `(1, 1)` was refused in fold 4 of the first
pattern: "increasing a near-zero source variance improved the likelihood". No
rank was chosen. The code is older than this branch.

Cause: `_fit_delta_rank_sources` retries from an SD of 0.05 when that improves
the likelihood. The retry reached log likelihood -396.3187282382 on every
processor tried, but on AVX2 settings it stopped at gradient 1.17e-6 (limit
1e-6) and was dropped. The first fit gets BFGS finishing steps in that case; the
retry did not. The Tweedie route already refines its retry, with Newton steps
when the gradient is within 100 times the limit.

Change: the finishing steps are now a local function, `polish`, used for both.
No tolerance changed. A retry that was accepted before does not enter `polish`,
so a single accepted fit stays the same. With `delta_restarts=true` a restart
that was refused before can now win a fold. This changes a default, approved by the
maintainer on 2026-12-23.

Check: `julia -C` native, haswell, znver3, generic, each with the automatic,
Haswell, Zen and SkylakeX OpenBLAS kernels, on Julia 1.10.14 and 1.13.5, on both
patterns, restart off (64 selections). Before: no winner in 8. After: a winner in
all 64, and no fold score that existed before changed at 8 decimals.

No new test was added: the recorded-score and restart tests in
`test_structured_delta_restarts.jl` fail without the change on the affected
processor type and pass with it. A fresh reviewer read the change and found no
fault in it. They noted two routes with a similar unfinished retry, not changed
here: `src/poisson_rank_sources.jl` (one finishing step only) and
`src/structured_masked_gaussian_rank.jl` (none).
