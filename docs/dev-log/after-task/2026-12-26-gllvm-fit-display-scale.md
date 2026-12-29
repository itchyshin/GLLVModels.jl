# Fit display and residual scales by class

## 1. Goal

Match the pinned R reporting contract on tested native Gaussian,
Julia-bridge Gaussian and variational Bernoulli fits.

## 2. Implemented

Gaussian response coefficient fits now display fitted dimensions,
fixed effect count, likelihood and the retained convergence verdict.
An explicit Gaussian bridge print rule reports the bridge quantities.
Ordinary wide `gllvm` also accepts `integration = :va` for the
checked rank-one complete Bernoulli configuration. `sigma` refuses
a single scale for these multivariate fits.

## 3a. Decisions and Rejected Alternatives

The variational route retains its quadrature order and the lower
bound in a dedicated result. It uses the seven-node rule that R
reports for the checked fit. The ordinary likelihood fitting
default and the low-level Julia variational API keep their
established behavior. On the new result, likelihood, AIC and BIC
are refused through the ordinary interfaces.

## 4. Files Touched

The fit display and objective rules live in
`src/r_api_fit_display.jl`. The paired checks are
`tools/r_oracle/fit_display_scale.R` and
`tools/r_oracle/fit_display_scale.jl`. The paired guide and public
reference show the native display and explicit research route.

## 5. Checks Run

The clean R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
All 42 focused and 1,631 neighboring checks passed. Both paired
tutorials ran in fresh sessions and rendered. The largest paired
objective difference was 4.53e-10. The final strict Julia build
verified seven source hashes, 39 rendered pages and 25 navigation
targets, including the exact bridge print signature and the new
parity guide section. The existing R site references for display
and scale were checked.

## 6. Tests of the Tests

The bridge display check uses fitted fields transported from Julia
and dispatches the actual pinned R method. This exercises the
display and refusal without embedding JuliaCall. The variational
check verifies observed cell count, objective, quadrature order,
and explicit refusals. Both engines refuse the 60-unit example.

## 7a. Issue Ledger

Nine cases bring the ledger to 360 cases across 93 of 284 entries.
Another 191 entries have no scoped case. Removing a pinned export
or S3 method fails the inventory check.

## 8. Consistency Audit

The Gaussian display records the fitted Julia verdict independently
of R's integer optimizer code. For the variational fit, the ELBO
remains available separately from likelihood and information criteria.
The display compares exact checked objectives before rounding.

## 9. What Did Not Go Smoothly

The first bridge display called one-argument BIC on the Gaussian
core fit. Its established BIC method takes the observation count.
The explicit display now passes the response-cell count to that
method. The clean Julia tutorial also needed an explicit import for
`Binomial`. The first strict site build also caught a missing API
entry for the bridge print method. The final build includes the
exact signature.

## 10. Known Residuals

The explicit VA route covers complete Bernoulli data with one
latent variable, at least 100 units, and no separate diagonal
latent variance. Additional families and ranks need their own
checks. A separate pinned R probe captured seven post-fit
refusals. Five Julia point-ordination probe checks matched the
R loadings and scores after aligning the latent sign.

Separate prototypes tested rank two and grouped binomial responses.
The rank-two prototype used a full variational covariance and
matched the pinned bound within 5.09e-10. The diagonal solver's bound
was 0.102 lower. Rank-one grouped fits matched within 5.44e-9 with
complete data and 9.61e-10 with four missing cells. R reported 480
response positions in both cases, with 476 observed in the second.
These are scratch comparisons for later implementation.

## 11. Team Learning

Retain the objective identity at fitting time so display and
criteria can report it correctly. Do not infer the optimizer
code from the convergence predicate. The two lanes shared that
distinction and the class-specific scale behavior.

Memory receipt: D-392. Golden Set: native dimensions, bridge
cell-count BIC, an ELBO field and class-specific refusals.

## 12. Cross-Product Coverage

Verified the tested Gaussian native and bridge display routes and
the explicit Bernoulli variational display and count.

`does NOT cover`

Broader variational methods, mixed-family display, interval
coverage or final package acceptance.
