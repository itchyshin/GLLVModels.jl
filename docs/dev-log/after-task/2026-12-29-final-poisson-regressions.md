# Regressions found in the integrated package run

## 1. Goal

Resolve the new post-fit test failures reported by the frozen Julia package
run at `0a2f821b4`.

## 2. Implemented

The retained latent-score tests use `GLLVModels.terms` when both packages
export that name. Laplace Poisson `predict` and `fitted` again report
`UndefKeywordError(:y)` if the caller omits the response matrix. The public help signatures for
prediction, residuals, and simulation now list the supported keywords.
The Laplace Poisson interval test now checks the supported response
matrix spellings and the existing rejection when neither is supplied.

## 3a. Decisions and Rejected Alternatives

Keep the existing error contract for Laplace Poisson. The existing
quadrature option still allows callers to use saved training responses.

## 4. Files Touched

`test/auto/test_retained_latent_scores.jl`,
`test/test_confint_y_keyword_1524.jl`, `src/r_api.jl`,
the public help in the five related `src/r_api_*.jl` files, and the check log.

## 5. Checks Run

On Julia 1.13.5, the shared-session retained test passed 72 assertions.
The grouped-model documentation test passed 19. The public Poisson
quadrature file passed 52 fit and access checks and three Wald
positive-definiteness checks. The existing help check passed 398 keyword
checks and 134 mask, offset, and signature checks. The refreshed
Poisson interval test passed five assertions.

## 6. Tests of the Tests

The original package transcripts show an ambiguous `terms` binding and
two exception mismatches. The shared-session replay verifies that the
name is ambiguous before including the test file. The existing
documentation test exercises both missing-`y` calls and their working
counterparts with a supplied response matrix. The original help audit
identified 19 omitted keyword names from the runtime method table.
The interval test exercises the `y` keyword and positional matrix at
90% confidence, in addition to the default call.

## 7a. Issue Ledger

The four repairs address 25 assertions outside the known main baseline
across the first frozen package run. Seven more assertions matched
the baseline exactly. Full integration remains open pending the corrected
package and core results and the site checks.

## 8. Consistency Audit

Laplace Poisson prediction and intervals require a response matrix.
The interval help now names both supported explicit-matrix forms. Public quadrature fitting still accepts saved responses. No
tutorial uses the unqualified accessor in a session with both exports.

## 9. What Did Not Go Smoothly

The standalone retained test passed before the package suite exposed the
conflicting export. The package-wide help check also caught abbreviated
signatures. The quadrature change had also replaced the historical
Laplace exception even though the required input was the same.

## 10. Known Residuals

The separate main baseline assertions remain in the raw suite results.
The final integration audit will count them separately.

## 11. Team Learning

Run shared-session checks for public accessors that also exist in a
dependency. Check the original call that omits a required input when
making that input optional for a second fit type.

## 12. Cross-Product Coverage

| Verified in this report | `does NOT cover` |
| --- | --- |
| Julia retained Poisson accessors, training predictions, and post-fit help signatures | R fitting, paired tutorials, and rendered sites |
