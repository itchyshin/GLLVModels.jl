# Training accessors on actual R Julia-engine fits

## 1. Goal

Check the public training accessors on real R fits that use
the Julia engine. Compare residual degrees of freedom on the
same complete and masked inputs.

## 2. Implemented

The optional JuliaCall oracle audit checks `model.frame`,
`model.matrix`, `terms` and `df.residual` on the actual public
fit object. The Julia check uses ordinary `dof_residual` on
the fitted native models and supplies measurements and the
mask where required.

## 3a. Decisions and Rejected Alternatives

Keep the three training-data accessors open. The R registrations
exist, but the fitted bridge object lacks both the formula and
training-data slots that their methods require. A test based
on a manually assembled object would hide this difference.

## 4. Files Touched

The checks are in `tools/r_oracle/bridge_juliacall.R`
and `tools/r_oracle/bridge_postfit.jl`. The parity inventory
and acceptance ledger record the observed scope.

## 5. Checks Run

Both pinned and naming-candidate R ran three genuine JuliaCall
fits. The residual degrees of freedom were 391 for complete
Gaussian, 392 for complete Poisson and 386 for masked Poisson.
The three references were byte-identical. All 12 paired Julia
checks passed, also checking fitted likelihood, observed count
and estimated parameter count.

R remains at `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base is `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main is `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The masked Poisson fixture removes six response values,
including every response in one unit. Observed counts are
400, 400 and 394. Each R training accessor must raise the
specific training-frame-unavailable condition on each fit.

## 7a. Issue Ledger

The live residual count adds scoped evidence to one inventory
key. The three unavailable training accessors remain open.
The inventory has 866 cases across 160 of 284 keys. Both
deletion controls passed.

## 8. Consistency Audit

The original R predictions, fitted values and residual
comparisons also passed during both JuliaCall runs. This
slice adds evidence and leaves fitting behavior unchanged.

## 9. What Did Not Go Smoothly

The method registrations suggested a working fitted-frame
path. The first live Gaussian fit failed immediately. The
follow-up called each method independently on all three fits
and reproduced the same refusal in both R builds.

## 10. Known Residuals

The R wrapper needs retained training data and terms before
its frame, matrix and terms can be compared by row. Scope
stays open for these methods and for other bridge families.

## 11. Team Learning

Check the object the public bridge constructs. In this case
R registered three methods whose required input fields did
not cross the bridge. Residual degrees of freedom uses a
separate stored count and works on the same fits.

Memory receipt: D-392, exact R pin and the actual JuliaCall checks.
Golden Set: complete Gaussian, complete Poisson and masked Poisson.

## 12. Cross-Product Coverage

This checks residual degrees of freedom on the three real
bridge paths and records the three R refusals.

`does NOT cover`

Recovered bridge training frames, covariate designs, contrast
reconstruction, additional fit classes or publication.
