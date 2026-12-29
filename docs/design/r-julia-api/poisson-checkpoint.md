# Matched Poisson checkpoint

The fixture has four count responses and 100 units on a complete grid.
Both packages fit a Poisson log-link model with an intercept per response,
one latent axis per unit, and no response-specific random effect at a
unit. Both use Laplace integration. The comparison uses the implied
loading covariance, so a change of loading sign leaves the check intact.

The pinned R reference is `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia branch starts from `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`
and uses its local public workflow and naming changes. The tests ran in
R 4.5.3 and Julia 1.13.5.

| Quantity | R | Julia |
| --- | --- | --- |
| Fit | `gllvmTMB(value ~ 0 + trait + latent(0 + trait \| unit, d = 1, unique = FALSE), data, trait = "trait", unit = "unit", family = poisson())` | `gllvm(@formula(value ~ 1), data; family = Poisson(), K = 1, response = :response, unit = :unit)` |
| Conditional response | `predict(fit, type = "response", re_form = ~.)` | `predict(fit, Y; type = :response, modes = :training)` |
| Conditional link | `predict(fit, type = "link", re_form = ~.)` | `predict(fit, Y; type = :link, modes = :training)` |
| Fixed predictor | `predict(fit, type = "link", re_form = ~0)` | Repeat the fitted intercept vector for all units in this intercept-only model. Exponentiate for the fixed response means. |
| Conditional randomized-quantile residuals | `residuals(fit, type = "randomized_quantile", seed = 92)` | `residuals(fit, Y; type = :dunnsmyth, rng = MersenneTwister(92))` |
| Conditional Pearson residuals | Calculate `(y - μ) / sqrt(μ)` from training counts and response predictions | `residuals(fit, Y; type = :pearson)` |

R returns a fitted-row table and defaults to the link scale. Julia returns
a response-by-unit matrix and defaults to the response scale. The oracle
aligns each R fitted row with the Julia matrix by response and unit. In
the fixed-predictor check, the latent contribution is set to zero before
applying the inverse link.

The diagnostic comparison matches the lower and upper cumulative
probabilities for every observed count. Each package's randomized
residual must fall within its own interval after transforming to
probability scale. The packages use independent random number streams.
Native R refuses the Pearson residual option, so the numerical comparison
uses the formula above. The Poisson check records the overlap in optimizer
convergence and keeps the gradient and Hessian diagnostic rows visible as
unavailable in Julia's generic fit-health table. R reports both on this
fixture.

On the candidate Julia workflow, the quoted wide selection
`responses(a, b, c, d) ~ 1 + latent(1 | unit, d = 1, unique = false)`
uses the same native Poisson engine as the long formula. Pass
`family = Poisson()` and the named unit column. On R, use
`--candidate-names` with the same driver and the R naming candidate
to compare its preferred wide and long names against the legacy call.

The existing Julia matrix fitter `fit_poisson_gllvm(Y; K = 1)` and the
long formula fit give the same likelihood here. The matrix fitter remains
available. Its other inputs, integration controls, and designs need their
own coverage before any deprecation.

## Measured agreement

Both engines used 400 observed counts and 8 fitted parameters. AIC and
BIC matched at 1844.55937 and 1876.49109, respectively.

The maximum absolute difference was `6.45e-6` on the conditional link
scale and `1.19e-4` counts for the conditional response mean. The
fixed-predictor mean differed by at most `1.92e-5` counts. Both Poisson
cumulative probability endpoints agreed within `9.08e-6`. Use the
row's recorded scope when applying these checks to other fits.

## Reproduce

Use a Julia project with this checkout and Distributions installed.
Set R's library path to the installed clean pin. The R reference and
candidate libraries have the same package version, so set
`GLLVM_POISSON_R_LIBRARY` to the absolute path of the clean pin's installed
library to verify which build R loads.

```sh
julia --startup-file=no --project=. tools/r_oracle/poisson_checkpoint.jl generate /path/to/output
Rscript --vanilla tools/r_oracle/poisson_checkpoint.R /path/to/output
julia --startup-file=no --project=. tools/r_oracle/poisson_checkpoint.jl compare /path/to/output
```

The fixture covers unweighted complete data and training predictions, with
the fixed predictor also checked on those rows. New units, weights,
offsets, additional covariates, higher ranks, and simulations are separate
cases.
