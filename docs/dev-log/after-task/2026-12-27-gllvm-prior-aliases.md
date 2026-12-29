# R factor names in Julia prior fits

## 1. Goal

Reuse an R fixed-effect prior table in an ordinary Julia Binomial fit with
a shared factor and factor-by-numeric slopes.

## 2. Implemented

Set `rule = :gllvmtmb` in `gllvmTMBcontrol` to resolve treatment-coded
factor and interaction targets against Julia's fitted design. The default
still takes exact Julia coefficient names. The formula, contrasts, and
reported coefficient names stay the same under either rule.

## 3a. Decisions and Rejected Alternatives

Keep target resolution in the fitting control. The earlier rule on the
prior constructor validates its inputs before a design exists. The
fitting rule uses schema terms and treatment contrasts to form candidate
R labels. A candidate must identify a unique fitted column. Exact native
names take precedence. The opt-in rule refuses ambiguous aliases,
duplicate native labels, and overlapping prior rows. The explicit rule
refuses unmatched targets that the native parser might treat as a wildcard
or trim into a different name.

## 4. Files Touched

`src/formula.jl` supplies the design terms and candidate aliases.
`src/fixed_effect_priors.jl` resolves target names before the existing
prior table reaches the fitter. The paired oracle is
`tools/r_oracle/fixed_prior_aliases.R` and `.jl`. The parity guide, API page,
and README show the ordinary workflow.

## 5. Checks Run

Both pinned R builds produced five byte-identical files after normalizing
the older formula prefix. The 29 focused
and 193 adjacent checks passed. The tested route resolves the named factor
and both interactions, and matches all 720 keyed probabilities.

The exact guide blocks ran in fresh processes and rendered locally. All
three prior rows matched within 4.9e-15, and all eight fitted coefficients
matched within 2.9e-9. Julia ran without R or Rscript on its search path.

The local Julia site verified 41 source hashes, 39 HTML pages, and 25
navigation targets. The new guide and API link and the existing R prior
reference passed.

The R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main was `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The Julia fit with R aliases reproduced the native-name fit exactly.
The paired fixture checks the targets, the data likelihood, the penalty
on the R coefficient vector, and the keyed fitted probabilities. A
numeric column with the same spelling as an R factor alias verifies
native-name precedence. A second fixture makes two printed native names
equal and requires the opt-in fit to refuse the target.

## 7a. Issue Ledger

Three scoped cases cover the control, fit, and prediction. The ledger
records 759 cases across 129 of 284 keys. Another 155 keys have no scoped
case. Both inventory deletion controls passed.

## 8. Consistency Audit

Both examples use `response` and `unit` in long data and set the reference
habitat level explicitly. The older R spelling remains covered at the
clean pin. The separate model-matrix rank change under #1236 was left in
its own lineage.

## 9. What Did Not Go Smoothly

The first R optimizer stopped at a point whose largest coefficient gap
was 2.79e-5. A tighter tolerance returned singular convergence at the
same point. The BFGS check converged and brought the gap under 2.9e-9.
The test tolerances were unchanged.

## 10. Known Residuals

Alternative contrast codings and unchecked prior forms require separate
evidence. A pinned R pilot found that a coefficient ridge with SD 0.65
and a centered normal prior with that SD give identical fitted coefficients
on the checked Gaussian and Binomial examples. The normal objective adds
0.488155617112 in both. Pinned R also refuses an unmatched target whose
SD is infinite. These are separate fitting contracts.

## 11. Team Learning

A compatible prior selector has to identify an actual fitted column.
The source formula and the printed name each carry too little information
to ensure that on their own.

Memory receipt: D-392 and the treatment-coded prior target evidence.
Golden Set: a level with a space, two named interactions, a native match,
an alias collision, and duplicate and overlapping targets.

## 12. Cross-Product Coverage

Complete rank-zero Binomial logit with a treatment-coded shared factor
and factor-by-numeric slopes, one prior on the factor and two on slopes.

`does NOT cover`

Other contrast codings, arbitrary formula transformations, coefficient
ridge under the Julia rule, or calibrated intervals for penalized fits.
