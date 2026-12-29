# Full Gaussian response covariance with phylo_dep

## 1. Goal

Fit the same Gaussian phylogenetic intercept model in R and Julia
when the cluster covariance or precision is supplied and the
covariance among responses is unrestricted.

## 2. Implemented

The public Julia fitter accepts `phylo_dep(1 | cluster, ...)` in
wide data and `phylo_dep(0 + response | cluster, ...)` in long data.
It accepts `vcv`, `A` or `Ainv` with a fixed `rho`. The long route
reads `trait` as a legacy selector and uses the established `species`
fallback when that column is present and `response` is absent.

## 3a. Decisions and Rejected Alternatives

Reuse the existing dependent Gaussian source fitter and the
supplied phylogenetic matrix resolution from `phylo_indep`. The
latter retains its existing positional arguments. Both fitters
read inverse matrices on the full provider before gathering
observed groups.

## 4. Files Touched

The Julia quoted kernel fit, public help, README and parity guide,
plus native and paired tests and the API ledger. The R naming
candidate adds a dependent example to its structured-source
article. The R runtime used in the comparison is the one verified
during the independent-formula checkpoint.

## 5. Checks Run

All 250 paired assertions passed. Pinned R and each R naming
spelling passed ten fits and four refusals. The naming-candidate
tables were byte identical. All 17 dependent and 19 independent
Julia regressions passed. The clean paired tutorial passed ten checks.
The Julia site rendered 39 pages and verified 25 navigation targets.
The R site audited 369 pages and showed equal fitted likelihoods
from the covariance and precision examples.

The pinned R revision is
`217a2e6b3408e050da44018af4387ef4a8a3dc96`. The local Julia
candidate is based on `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

The supplied matrix has unequal diagonal entries, and its
labels are reversed in the precision case. A rank-deficient source
exercises the diagonal ridge. A subset with an omitted group compares
covariance and precision refits. Separate checks exercise a genuinely
nonzero covariance between responses, provider conflicts, a negative
precision and the common-variance option on the dependent formula.

## 7a. Issue Ledger

Two entries cover the supplied dependent fit and its named
phylogenetic tier covariance. The ledger now has 1,073 scoped
cases on 202 of 284 keys. Both deletion controls passed.

## 8. Consistency Audit

The matched estimands include likelihood, observed cell count,
fixed effects, residual SD, the fitted provider covariance and
the named response covariance. The guides show both layouts
from the same data and distinguish the fitted response covariance
from the supplied covariance across clusters.

## 9. What Did Not Go Smoothly

The first Julia regression found that the quoted single-kernel
fit forwarded `trait` before using it to choose the response column.
The fitter now resolves that alias before interpreting the long
formula. It checks disagreement with a supplied `response` and
consumes the selector before passing ordinary fit options on.

## 10. Known Residuals

Trees, estimated `rho`, random slopes, incomplete responses and
other response families have separate acceptance work. The full
package suite and wider inventory remain open.

## 11. Team Learning

Inspect the raw precision and the effective covariance separately.
In a separate animal-formula probe, pinned R retained an unmodified
sparse precision field when fixed `rho` changed the likelihood.
The dense input uses a diagonal ridge that the sparse route avoids.

Memory receipt: D-392.
Golden Set: both layouts, default or fixed rho, three provider
spellings, reversed labels, a conditioned singular matrix and
a provider containing an unobserved group.

## 12. Cross-Product Coverage

Complete Gaussian independent and dependent intercept variants,
one labelled cluster provider and a checked response covariance.
<!-- check-after-task.R scope marker: does NOT cover -->
