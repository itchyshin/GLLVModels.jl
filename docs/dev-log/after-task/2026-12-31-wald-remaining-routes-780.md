# After task: the remaining Wald routes refuse a non-converged fit (refs #780)

Date: 2026-12-31. Branch `claude/issue-780-cloud`, from main `e9435a713`.

## 1. Goal

The Wald interval routes that did not check `converged` now refuse such a fit, as `confint` and
`vcov` do. Profile and bootstrap do not change. A converged fit gives the same numbers. A bridge
call keeps its fit when the interval is refused.

## 2. What changed

- The routes named in `news/wald-unconverged-remaining-routes-780.md` call the existing
  `_require_converged_for_wald!`, or ask `_wald_refused` (the bridge).
- `bridge_fit` returns an empty CI table and `ci_note`, with and without `X_lv`.
- `GllvmSpeciesCovFit`, `FourthCornerFit` and `ConstrainedOrdinationFit` gained `size_flagged`,
  so a fit whose only fault is an unestimable NB2 size keeps its intervals (#2020).
- The refusal is not in `_tw_sigma_from_hessian`, which profile intervals use for their step size.

## 3. Behaviour change to check

- `bridge_fit` with `ci_method = "wald"` and no `X_lv` used to raise. It now returns the fit.
- A `fit_latent_unique_unit_gaussian` fit with a unique SD at zero is flagged, so `confint` and
  `vcov` now refuse it. `stderror` still returns the stored values.

## 4. Tests

- `test/auto/test_wald_remaining_routes_780.jl`: 66 pass. On the unchanged source: 27 pass,
  33 fail, 3 errors.
- Every test file that names a changed route, a changed type or a `ci_method` was run alone, not
  the full suite (Julia 1.11, Linux). Existing tests that asked for a Wald interval from a stopped
  fit now set the flag by hand or assert the refusal.
- A before and after record of each route on converged fits was identical in every row except the
  latent-unique fit of section 3, which is flagged.
- `test_news_fragments.jl` has one failure, in `aireml-contrast-closed-form-2172.md`, which this
  branch does not touch.

## 5. Limits

- The docs were not built. The R side of the bridge was read, not run.
- `stderror` on the unit-tier and latent-unique fits returns a stored field and is not refused.
