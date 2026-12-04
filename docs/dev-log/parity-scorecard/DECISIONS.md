# Parity scorecard decisions (gllvmTMB vs GLLVModels.jl, PR #1649)

Newest first. Each entry says who decided, when, and what it covers. Scorecard scope only: none of these change a package tolerance or a package default.

## 4 Dec 2026: tolerance rules are approved for the #1649 scorecard only

- Approval: Shinichi, 3 Dec 2026, relayed by Brian.
  - Absolute floor of 1e-4 when |value| < 0.05 (a near-zero quantity is not failed on relative noise).
  - Skip `d.df.*` quantities above about 1e3 on either side (flat likelihood at the Gaussian limit; df is not identified). The skip is written in the row notes. It is a scorecard skip, not a package skip.
- Where it lives: `compare.py` (`ABS_FLOOR`, `ABS_FLOOR_BELOW`, `DF_SKIP`), added in commit b0145dc9a.
- Scope: this scorecard (GLLVModels.jl #1649) ONLY. It does NOT apply to DRModels.jl #1689. The #1689 decision is pending Shinichi's 3 PM card.
- No new skip and no other tolerance edit was made on 4 Dec 2026.

## 4 Dec 2026: row labels changed in this PR (labels, not tolerances)

- `ext_update` is now `MISSING_IN_JULIA`. Julia `update()` is defined only for `TemporalGaussianFit` (`src/temporal_methods.jl`); there is no method for `GllvmFit` or the family fits. It was `HARNESS_ERROR` because the driver called it with a Gaussian fit. Source: `make_rows.py` (kind `static_missing_jl`).
- `ext_extract_Sigma`: the row note now says Julia uses `sigma_y_site` as the substitute for `extract_Sigma` (the Julia fit has no `extract_Sigma` method). The comparison itself is unchanged.
- `fam_delta_beta` stays `ERROR_R`: R refuses `delta_beta` in the pinned build (`Unsupported delta family`). No change.
- `str_twolevel_gaussian` stays `FAIL`, not `KNOWN_GAP`. Reason: R estimates a boundary `sigma_eps` (key `d.sigma_eps`), while Julia fixes it at 0, so the key sets differ. logLik agrees (relative difference 6e-6). No change to tolerance or driver.
- `fam_ordinal_logit`: its `rel.tol` is NOT changed here (`compare.py` has no ordinal-specific tolerance). Any change is pending Shinichi's 3 PM call.
- ICC rows: untouched.

## Earlier (3 Dec 2026, already in the branch)

- `fam_zi_nbinom2` is `KNOWN_GAP` (Shinichi, 3 Dec 4:58 PM); see `known_gaps.tsv`.
