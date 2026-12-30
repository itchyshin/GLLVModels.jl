# Diagonal Gaussian slope formula and report

The approved local reuse starts from the #2065 implementation in the #2310
candidate at `f77733a8cb6f4c62ea3c701065be3a0b6e3f6b6e`. The original
matrix interface continues to return both intercept and slope Wald rows.

The quoted Julia formula uses `indep(1 + x | unit)` for one intercept and
one slope per response. The checked R formula uses `unique(1 + x | unit)`.
R's compatibility term maps to the same diagonal covariance as the Julia
owner fitter, which maximizes the marginal Gaussian likelihood.

The fitted formula's report follows the diagonal path in
`R/slope-sd-ci.R` of gllvmTMB at
`217a2e6b3408e050da44018af4387ef4a8a3dc96`. It selects each response's
slope, reports SD or variance, and keeps `total_sd` on the SD scale.
The display keeps the uncalibrated notice. The numeric Hessian and
recovery checks carry through from #2310.
