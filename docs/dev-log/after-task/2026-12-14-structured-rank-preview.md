# Structured rank selection draft

## Scope

The draft starts from `a88b78d8f` and carries the structured selector and
family-specific fitter from `0956e360a`. The new `select_lv(Y, sources; ranks,
criterion)` method compares named covariance-source ranks. It keeps each fit
attempt and its diagnostics. Gaussian, Poisson, grouped binomial, and supported
NB2 fits use information criteria. Gaussian blocked cross-validation uses joint
conditional prediction. The tutorial uses synthetic Gaussian and grouped binomial
examples.

## Checks before committing

Julia 1.13.4 loaded `GLLVModels` from the draft worktree with one Julia thread and
one BLAS thread. The four structured suites passed 260 assertions. The existing
eligible-selection regression passed seven assertions. The test runner discovers
the four new suites in `test/auto/`. The documentation source and landing checks
passed with 24 reader pages.

The full test matrix, strict rendered-documentation check, and independent
review are tracked as separate gates for the paired draft. Mixed responses and
predictive scoring for count responses remain follow-up work.

## Review follow-up

Fold and site labels use the same validation for `missing` and `NaN`. The
structured grid suite passed 62 assertions, including a new `NaN` fold-label
regression. The tutorial clarifies point-fit uncertainty, source identification,
and the bounded Poisson result. The reader source and landing checks passed.
