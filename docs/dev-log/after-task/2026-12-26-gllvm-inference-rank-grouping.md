# GLLVM fixed effects, latent ranks and crossed groups

## 1. Goal

Extend the ordinary Julia workflow to fixed effects, Gaussian rank selection,
latent scores and count-family names. Compare Gaussian unit, cluster and
crossed cluster2 effects with the pinned R model.

## 2. Implemented

A wide shared-residual Gaussian fit now supports `coef`, `vcov`,
`nobs`, `dof`, `aic`, `bic` and `deviance` directly. Selecting
`parm = :fixed` returns the covariance block that R reports by default.
The quoted wide rank sweep retains the chosen model's data. Latent scores
can include unit and axis names. The three new count-family names reuse
the existing Julia fit markers. The grouped Gaussian prediction path uses
`re_form = :all` to reconstruct conditional training means. The default
still uses fixed effects.

## 3a. Decisions and Rejected Alternatives

Julia's default covariance still covers all fitted parameters.
Its rank sweep counts units by default and uses cell counts with
`criterion = :bic`. I kept the existing method defaults and chose one
Gaussian fixture where those two rules select different ranks.
The Julia negative binomial aliases reject an identity link at
construction. R can construct that descriptor and rejects it at fitting.

## 4. Files Touched

`src/r_api.jl` and `src/r_api_extractors.jl` supply the ordinary Julia
methods. The paired tutorials and Julia API reference explain their
arguments. The R and Julia scripts in `tools/r_oracle` cover fixed
effects, rank selection, latent scores, family names and grouping.
`src/grouped_gaussian.jl` shares the existing sparse factor solve with
conditional prediction.
`verified-cases.csv` and the acceptance leaves record the exact scope.

## 5. Checks Run

The pinned R source is `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia 1.13.5 passed 22 Gaussian inference checks, 30 discrete Wald
inference checks, 34 Gaussian latent-score checks, 41 rank checks, and
18 constructor checks. The NB2 regression passed 35 checks. The
joint Gaussian group comparison passed 25 checks with two tiers and
27 with three, including conditional predictions. The native regression
run passed 130 checks. Both paired tutorials executed and rendered.
The 39-page local Julia site rendered and passed its visible text audit
before the latest conditional help change. The inventory deletion
controls passed with 85 scoped cases.

## 6. Tests of the Tests

The separating fixture picks rank one by cells and rank two by
units in both engines. Score labels remain correct when the unit order
is reversed. The grouped test has unit 1 in cluster 2 and cluster2 level
4. R's conditional predictions on that fixture differ from its
fixed-effect predictions. Julia's explicit conditional prediction matches
R's default in both tested grouped models.

## 7a. Issue Ledger

The full inventory remains open. The seven protected PRs are open at
their checked heads. Main remains `2d2e9565707ace08b65787d1c348efd6c5fba701`.
The plot hold under D-394 still applies.

## 8. Consistency Audit

Both packages fit the same observations and agree on model likelihood,
fixed effects and covariance in the checked cells. The three-tier
Gaussian model estimates 13 parameters from 192 response cells.
The largest absolute difference in the second cluster covariance
was 4.78e-6. The latent-score comparison aligns the arbitrary sign
of each fitted rank-one axis. An independent covariance solve reproduced
the grouped conditional mean differences, at most 6.14e-6.

## 9. What Did Not Go Smoothly

The first Gaussian coefficient test applied the tolerance to a vector
norm. The intended per-coefficient bound was retained and checked
element by element. The R Gaussian score check required a literal
`unique` flag in the generated formula. The legacy Julia grouping call
takes its unit identifiers as an explicit vector.

## 10. Known Residuals

Additional structured rank designs, new-data prediction, and other
inference configurations need separate checks. The independent review
found that R excludes ranks with a confirmed non-positive-definite Hessian,
while Julia can still select them. The two checked rank fixtures had no
such candidate. The final site snapshot still needs rebuilding.

## 11. Team Learning

A rank comparison should include data on which the candidate criteria
make different choices. Keep row identifiers in score checks and compare
the tested fixed-effect block directly.

Memory receipt: D-294 specifies exact pins and D-392 specifies the
public naming and default policy. Golden Set: different rank choices,
reordered unit labels and the two inventory deletion controls were checked.

## 12. Cross-Product Coverage

This checkpoint covers the tested complete Gaussian and discrete data
and the specified fitting routes. It does NOT cover grouped new-data
prediction, structured rank candidates, adverse Hessian eligibility,
weighted fitting or all R interval methods.
