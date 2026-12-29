# Wide ordinal probit variational fitting

## 1. Goal

Fit wide ordinal probit through ordinary `gllvm` and compare
response-specific cutpoints and conditional scores with pinned R.

## 2. Implemented

Use `ordinal_probit()` with `integration = :va` and integer
category codes starting at one. The first cutpoint is fixed at
zero in each response. The fit estimates and packs the remaining
log spacings in response order. A binary ordinal response
contributes no free cutpoints. The include policy retains
missing positions.

## 3a. Decisions and Rejected Alternatives

The variational objective uses an unfloored log probability for
each ordered category. The existing structured ordinal rank
path floors extremely small probabilities. The pinned VA endpoint
keeps their log values, so the new route uses log-CDF differences
for finite intervals and a log-CDF for a one-sided interval.
The profiler keeps a packed block with response-specific offsets.

## 4. Files Touched

The wide ordinal likelihood is in `src/va_ordinal.jl`. The shared
profiler and ordinary API carry the new route. The score tests,
paired scripts, parity guide, reference and README record the
supported model and category encoding.

## 5. Checks Run

Four paired fits passed 122 checks. Another 27 numerical checks
passed against a 256-bit reference. Two further checks verify
the silent binary and empty-category admission seen in pinned R. The 1,071 distinct adjacent
checks include native ordinal fits and the neighboring
variational routes. The largest paired objective and free
log-spacing differences were 6.59e-9 and 6.21e-6. Both exact
tutorials ran and rendered with maximum difference 2.82e-6.
The strict Julia site checked 22 source hashes, 39 pages and 25
navigation targets, including the public guide link. The existing
R ordinal, cutpoint, variational fit and score references passed.

The clean R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Live main was `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The independent CDF test uses high precision to evaluate both
tails. It checks the posterior mean and variance derivatives
and jointly perturbs the free spacings. The same-point paired
test compares the R objective and the packed model and
posterior gradients.

## 7a. Issue Ledger

Sixteen cases bring the total to 609 across 110 of 284 tracked
keys. The two deletion controls passed. Another 174 keys have
no scoped case. DS23 records the checked ordinal probit route.

## 8. Consistency Audit

Both tutorials use integer codes, `responses(...)` and `unit`.
Fitted summary rows match pinned R on the free log-spacing
coordinate. The existing likelihood cutpoint accessor keeps
its current contract. Both fitted variational classes refuse it.

## 9. What Did Not Go Smoothly

Pinned R's wide pivot refused ordered factor columns that had
different level sets. Using integer codes on the same response
data yielded the expected fit and cutpoint counts. A separate
fixture checks common-level ordered factors against their
integer-coded Julia counterpart.

## 10. Known Residuals

The checks cover the wide integer-code variational workflow.
Julia ordered-factor inputs, additional variational links or
tiers, VA-Wald, the full package suite and the final two-site
acceptance remain open.

## 11. Team Learning

Compare the category order, the free coordinates and the
reported thresholds independently. The right objective does
not establish that two adjacent responses were assigned the
right cutpoint rows.

Memory receipt: D-392 and the GLLVM ordinal probit variational agent log.
Golden Set: equal and unequal categories, binary responses,
missing positions and stable tails.

## 12. Cross-Product Coverage

Wide ordinal probit at ranks one and two, with complete and
masked responses and response-specific category counts.

`does NOT cover`

Other links or estimator tiers, arbitrary Julia factor inputs,
VA-Wald, calibration or final two-site acceptance.
