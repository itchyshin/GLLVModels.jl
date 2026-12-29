# Seeded Gaussian spatial simulation and residuals

## 1. Goal

Exercise ordinary Julia simulation and residuals on the Gaussian spatial
fits already reachable through the public wide and long formulas.

## 2. Implemented

Training simulation draws one column per replicate. It redraws the fields
for marginal simulation and holds the fitted modes fixed for conditional
simulation. Fresh data use conditional means at the requested coordinates
with either simulation flag. The exact residual report uses the observation
standard deviation and the conditional fitted means. The rank report
selects rows before it draws the rank jitter.

## 3a. Decisions and Rejected Alternatives

Factor the mesh precision in its original node order for simulation.
A fill-reducing permutation would give an equivalent covariance while
assigning the seeded innovations to different nodes. The seed path uses
the existing R normal stream. A Julia RNG remains available explicitly.

## 4. Files Touched

The spatial formula includes the simulation and residual methods. The
new R and Julia oracle scripts exercise five spatial modes. The paired
guide shows the same simulation workflow in both languages. The R spatial
article explains conditioning and the diagnostic selector.

## 5. Checks Run

The Julia oracle passed 97 assertions against gllvmTMB
`217a2e6b3408e050da44018af4387ef4a8a3dc96`. Julia base
`f2655ddc089f1619e3d5a03acbbef1c1f2571f16`. The pinned and naming-candidate
R libraries separately reproduced their own 26 fixture tables. We
checked both against an independent Cholesky reconstruction.

The native spatial post-fit file passed 59 assertions. The exact paired guides ran in clean processes and matched 27 fitted values within 2.6e-7. The guides show conditional and marginal training simulation, fresh draws and response-selected ranks. The local Julia site passed 39 pages and 25 navigation targets. The 369-page R site includes the updated spatial article.

## 6. Tests of the Tests

The repeated-location panel separates the observation variance from field
variation. The tests compare training keys and measured values before
matching simulation rows. Changing the order of the long input checks
that row IDs refer to the caller's table. The fresh grid repeats one
coordinate and response to check that observation errors stay independent.
Filtering a full rank result gives different numbers than selecting the
response before the seeded jitter.

## 7a. Issue Ledger

Four scoped entries cover training and fresh simulation, conditional CDF
residuals, and ranks. The inventory has 1,124 verified cases on 221 of
284 pinned keys. The deletion controls passed.

## 8. Consistency Audit

The independent R replay redraws response-specific fields first, then
shared fields, then observation noise. Julia matches the pinned output
at shared fitted coordinates. The naming candidate flipped one loading
column in an independently optimized dependent fit. The implied response
covariance agreed within 5e-6 and conditional simulations within 3.1e-8.
The marginal draws from the two R fits differed by up to 1.824 for the
same seed. The seed sequence and fitted covariance have separate checks.

## 9. What Did Not Go Smoothly

The installed R naming candidate accepts `response` in the fitting call
and still takes `trait` in the residual method. Passing `response` there
leaves all response rows in the report. The paired guide uses the actual
selector in each language. Use the dedicated conda R library for the
pinned fits. Adding the unrelated Homebrew R library loads a second
OpenMP runtime.

## 10. Known Residuals

The residual row reports are verified. The ordinary fit-based spatial
predictive plots still need their own rendered-layer checks. Full package
suites remain part of the parity goal.

## 11. Team Learning

Seeded output is a test of a fitted representation as well as of the
likelihood and its covariance. Check modes and simulation at shared
coordinates when a loading sign or rotation can vary across fits.

Memory receipt: D-392.
Golden Set: scalar, independent, dependent, shared latent and augmented
latent mesh fields, plus repeated locations, fresh keys and filtered ranks.

## 12. Cross-Product Coverage

The paired checks cover fixed-strength spatial Gaussian fits on complete
panels. This result does NOT cover incomplete responses, non-Gaussian
spatial likelihoods, attenuation, or composed structured sources.
