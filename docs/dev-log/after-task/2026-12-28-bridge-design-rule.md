# Training-design accessors for the pinned Julia bridge

## 1. Goal

Make the pinned R Julia-engine training-accessor contract explicit on
ordinary Julia calls. Preserve the native Gaussian frame, matrix and terms.

## 2. Implemented

The explicit `rule=:gllvmtmb_julia` matches the bridge refusal for
`modelframe`, `modelmatrix`, and `terms`. The R wrapper's fitted
object has neither the formula nor the data required by those methods.
Ordinary wide Gaussian calls continue to read the native fitted design.
Ordinary Poisson calls still raise a method error for these accessors.

## 3a. Decisions and Rejected Alternatives

Use the same explicit rule as the neighboring bridge diagnostics.
Julia reports the refusal with an `ArgumentError` and explains which
fields are unavailable. The tests compare the leading error message
against the specific condition raised on each real R fit.

## 4. Files Touched

The ordinary accessors and their confirmatory formula dispatch carry
the rule. The JuliaCall and Julia post-fit oracles check the condition,
observed count, fitted likelihood and residual degrees of freedom. The
guide, API help and README explain the distinction between the engines.

## 5. Checks Run

All 70 paired, 12 confirmatory and 31 saved-contrast checks passed. Both guide examples ran. The local Julia site passed 39 pages and 25 navigation targets. The guide, three help entries and native R reference were checked.

R oracle 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia branch codex/api-ledger-1226 at
f2655ddc089f1619e3d5a03acbbef1c1f2571f16 plus local edits.

## 6. Tests of the Tests

Use an actual JuliaCall fit for each R check. Six unmeasured cells in
the masked Poisson fixture include one whole unit. Verify the
refusal separately from each fit's likelihood and count. The native
Gaussian controls recover the observed frame and response-indicator
design, and the confirmatory fixture keeps its zero-column design.

## 7a. Issue Ledger

The inventory has 1,181 scoped cases on 255 of 284 pinned entries.
The name-inventory deletion controls passed.

## 8. Consistency Audit

The pinned and response-naming R builds wrote byte-identical error
and count receipts. The paired tutorial returns a 300-row, three-column
native design in each language. The R example uses a long TMB fit for
the available design, and Julia checks that its wide and long
formulas give the same measured design and likelihood.

## 9. What Did Not Go Smoothly

The R bridge registers all three training accessors. The required
fields are missing from its fitted object. The public bridge therefore
returns a distinct error even though prediction and residual degrees
of freedom work on the same fit. The cached contrast fixture lacked
the standard-error and training-frame files needed by the current
check. The pinned R oracle regenerated them before the rerun.

## 10. Known Residuals

The response-naming R candidate also produced a real long Gaussian
JuliaCall fit with the same likelihood as its wide fit. All three R
training accessors refused there. The explicit Julia rule covers the
checked wide Gaussian and Poisson fits today. Its long Gaussian dispatch,
other bridge families and the full package suite remain open.

## 11. Team Learning

Check design retention on the object returned by the real bridge.
A working prediction path only proves that the prediction payload
survives the transfer.

Memory receipt: D-392 and the local GLLVM AGENT_LOG checkpoint.
Golden Set: complete Gaussian, complete Poisson, masked Poisson,
matched native wide and long formulas, and confirmatory design.

## 12. Cross-Product Coverage

The gate label `does NOT cover` applies to other bridge families,
recovered R bridge frames, and the DRM fitting workflow.
