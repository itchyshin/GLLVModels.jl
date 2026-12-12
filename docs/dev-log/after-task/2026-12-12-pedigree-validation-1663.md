# Pedigree validation follow-up

## 1. Goal

Fix verified pedigree row-table and invalid-input failures on PR #1663 without changing sparse matrix ordering.

## 2. Implemented

Use the Tables.jl columns adapter for table access, reject missing sparse IDs before string conversion, and reject a dense individual's self-parent reference. Dense documentation now says parents precede offspring. A parent may still be both sire and dam of a later individual.

## 3a. Decisions and Rejected Alternatives

Sparse output ordering is held: the R twin returns topologically ordered matrices with ID dimnames; Julia returns an unlabeled sparse matrix. Restoring input order or adding labels changes an observable contract and needs a maintainer decision. Recommend deciding whether input alignment or labeled R ordering is the contract. The dense missing-ID behavior was not expanded: the sparse path already promises non-missing labels. Rejecting self-parent references deliberately differs from the current R dense helper, which accepts them. Assumptions: none beyond these documented scopes.

## 4. Files Touched

`src/pedigree.jl`; `test/auto/test_pedigree_audit_1663.jl`; `test/test_parity_miss_pedigree.jl`; `docs/dev-log/check-log.md`; `AGENTS.md`; this report.

## 5. Checks Run

Julia 1.12.6, `JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_NUM_PRECOMPILE_TASKS=1`, bounds checks enabled, on PR #1663 head `4051302b07a2d89a69516a81c0a09fc70e05c595`:

- Before fix, `julia +1.12 --check-bounds=yes --project=. test/auto/test_pedigree_audit_1663.jl`: 1 pass, 3 failures, 2 errors, exit 1.
- After fix, `julia +1.12 --check-bounds=yes --project=. -e 'include("test/auto/test_pedigree_audit_1663.jl"); include("test/test_parity_miss_pedigree.jl")'`: 9/9 and 153/153, exit 0. The latter adds two comparisons of the row-table route with the frozen R matrices.
- Full suite, Documenter, JET, Aqua and allocation checks not run. Benchmark not run: input validation and table access only.

## 6. Tests of the Tests

The pre-fix run showed both row-table errors, both self-parent failures, and the missing-ID failure. Empty ID rejection already passed. Added valid selfing and literal-string ID controls passed after the fix.

## 7a. Issue Ledger

Follow-up to PR #1663. Sparse output order remains open for maintainer decision; no external issue or comment was created.

## 8. Consistency Audit

The existing frozen R fixture passed for its recorded pedigree and stored matrices; it does not cover arbitrary ordering, malformed inputs or the altered dense invalid-input case. Both dense and sparse paths use the adapter; only the sparse path rejects missing IDs. Rose verdict: PASS WITH NOTES for the focused validation. Sparse order and full project checks remain open.

## 9. What Did Not Go Smoothly

The worktree lacked a manifest; the same-lane manifest from a byte-identical Project.toml was used. Graft returned an unrelated workspace index. The R dense helper accepts self-parent references, so no invalid-input parity claim is made.

## 10. Known Residuals

Unlabeled sparse output remains in internal topological order, which may not match input order. Full suite, documentation build, JET, Aqua and allocation checks remain outstanding; no broad R parity claim is warranted.

## 11. Team Learning

Memory receipt: the canonical contract and repository instructions guided ownership and evidence boundaries; `route.py .` found no LOAD-FIRST manifest. Golden Set statement: NOT CHECKED; no verdict claimed. Row-oriented Tables.jl inputs require the column adapter before column access.

## 12. Cross-Product Coverage

Covers Julia dense and sparse row-table inputs, dense self-parent validation, and sparse missing ID validation. This does NOT cover sparse output-order resolution, dense missing-ID policy, R changes, or general pedigree parity.
