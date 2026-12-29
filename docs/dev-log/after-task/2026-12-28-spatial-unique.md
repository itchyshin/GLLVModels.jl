# Gaussian spatial fits with response-specific fields

## 1. Goal

Fit the pinned R Gaussian spatial latent model with unique fields through
ordinary Julia gllvm. Check the wide and long formulas, likelihood, implied
covariance, training and fresh means, and fixed-effect uncertainty.

## 2. Implemented

Inside the quoted formula, the latent mode accepts `unique = true`. The
response covariance of the spatial field is the shared loading covariance
plus a diagonal of response-specific field variances. Both components use
the same supplied mesh and estimated range. A common independent observation
variance is estimated separately.

## 3a. Decisions and Rejected Alternatives

Rotate the Gaussian responses by the eigenvectors of the spatial response
covariance. The exact marginal likelihood then needs one scalar sparse
precision solve per response axis. The fitter profiles the response
intercepts and uses three range starts. Fitted and fresh means project the
combined conditional field. The observed information calculation checks
the rank of the covariance parameter map before solving the fixed block.

## 4. Files Touched

The ordinary spatial formula adapter routes the Gaussian augmented model
to the new spatial likelihood and prediction code. The fixed-effect
inference adapter uses the same exact objective. The R and Julia oracle
scripts check the paired fit. The Julia guide, reference and README and
the R naming candidate article describe the extra spatial field.

## 5. Checks Run

The new paired suite passed 124 assertions, including fixed-coordinate
likelihood moves, default profile and explicit Wald intervals. The previous
608 spatial pairing assertions and 62 native assertions passed. The exact
clean guides compare 27 likelihood and prediction quantities.

The Julia site passed 39 rendered pages and 25 navigation targets, with the
augmented model in the API reference. The R build verified 369 pages and
rendered the updated article. The two rendered guides show the wide and long
formulas and agree within 2.6e-7 on all 27 compared values.

R pin 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia base f2655ddc089f1619e3d5a03acbbef1c1f2571f16.

## 6. Tests of the Tests

The informative fixture uses distinct labelled units that share mesh
coordinates. Differences within a location inform the observation variance.
The tests compare row keys before fitted values, separate fixed and conditional
means, and compare the combined covariance before field coordinates. The
fixed-coordinate assertions move the range, one diagonal variance, a loading
and an intercept. A capped fit retains finite fitted means and returns
unavailable covariance with a warning.

## 7a. Issue Ledger

Three scoped cases extend existing spatial formula and confidence interval
keys. The inventory contains 1,120 verified cases on 221 of 284 pinned keys.
The deletion controls passed.

## 8. Consistency Audit

The independently fitted original panel has two small response-specific
field variances. The informative repeated-location panel has four positive
field variances and a positive observation variance. R and Julia agree on
the implied covariance, the likelihood and the fitted keys. Both pinned R
runtimes provide an observed fixed-effect covariance on the informative panel.

A follow-up seeded simulation probe uses the same fitted model. Conditional
draws add observation noise to the fitted mean. Marginal draws consume the
response-specific fields first in response order, then shared fields, then
observation noise. At shared coordinates, conditional and marginal draws
agree with the Julia replay within 1.9e-14. Uniform residuals use the
observation SD and conditional means. Pinned R filters the response rows
before drawing the rank jitter. For the tested fresh grid, both simulation
flags use the predicted conditional mean. These are separate reference
checks for the next interface checkpoint.

## 9. What Did Not Go Smoothly

The original panel reached a lower R local optimum with the shorter start
schedule. The paired fixture uses the tighter explicit multi-start controls
for that panel. Small single-measurement panels often drove a field variance
or the observation variance toward zero. The informative repeated-location
fixture checks the distinct variance terms away from that boundary.

## 10. Known Residuals

Spatial simulation and residuals still need ordinary Julia entry points
and paired tests. The model-specific fit evidence is for complete Gaussian
rank-one panels at fixed spatial strength. Full package suites remain a
goal-level check.

## 11. Team Learning

Known covariance coordinates let us check likelihood and prediction
independently of the optimizer. Repeated locations with distinct unit labels
can expose the observation variance that an isolated field might otherwise
absorb.

Memory receipt: D-392.
Golden Set: common mesh and range, fixed spatial strength, shared loadings,
response-specific fields, repeated locations, and keyed prediction and
fixed-effect uncertainty.

## 12. Cross-Product Coverage

The checks cover rank-one complete Gaussian fits and fixed-effect inference
plus fitted and fresh point means. This case does NOT cover attenuation,
joint spatial and other structured sources, missing outcomes, non-Gaussian
likelihoods or higher augmented ranks.
