# Match one Bernoulli model in R and Julia

The fixture has 160 units, three 0/1 responses, one shared latent axis,
and a separate intercept for each response. Both packages fit an unweighted
Laplace model with a logit link and no response-specific latent diagonal.
The data are the seeded one-trial case from `tools/core070_binomial_paired.jl`.

On the R naming candidate, fit a table with columns `unit`, `a`, `b` and `c`.

```r
fit <- gllvmTMB(
  responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
  data = wide, unit = "unit", family = binomial(link = "logit")
)
probability <- predict(fit, type = "response")
```

On the Julia candidate, fit the same wide table. The Julia prediction call
takes the original response-by-unit matrix `Y` and returns a matrix of
probabilities in that order.

```julia
fit = GLLVModels.gllvm(
    :(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = false)),
    wide; unit = :unit, family = Binomial(),
)
probability = GLLVModels.predict(fit, Y; type = :response, modes = :training)
```

The R oracle uses gllvmTMB 0.9.3 at
`217a2e6b3408e050da44018af4387ef4a8a3dc96`. It fits the legacy long call
with `trait = "trait"`. The R naming candidate also fits the preferred
long `response` selector. The Julia checker compares the quoted wide call
with the preferred long formula and the existing `fit_binomial_gllvm(Y; K = 1)`.
The long comparison requests `hessian = :observed` for the inner Laplace calculation.

The largest absolute differences were 7.33e-10 for the log-likelihood,
1.20e-5 for the implied latent covariance, 1.26e-5 for the conditional
logit, and 3.04e-6 for the conditional probability. Both packages counted
480 observations and 6 fitted parameters. AIC and BIC agreed.

Pair training predictions and diagnostic intervals by unit and response.
Julia's default prediction returns probabilities and R's returns the
linear predictor. R can also return fixed-only predictions using
`re_form = ~0`. The checker computes their counterpart from Julia's
fitted intercepts. R's native residual method rejects Pearson residuals.
The checker derives their reference values from the R conditional
probabilities. Each engine's quantile residual falls within its own
conditional probability bounds. Seeded draws use each engine's RNG.

Both fits report convergence. R's maximum gradient and positive-definite
Hessian checks pass with the usual R fit controls. Julia's generic fit
diagnostic table leaves those two rows unavailable for this fit class.
The quoted formula accepts one trial per response and unit. Grouped
trial counts, weights, new-data predictions and broader diagnostics
remain open cases in the inventory.

Run `tools/r_oracle/binomial_checkpoint.R OUTDIR` against the pinned R
installation with `GLLVM_BINOMIAL_R_LIBRARY` set to that library. Run
`tools/r_oracle/binomial_checkpoint.jl OUTDIR` against the Julia candidate.
Repeat the R script with `--candidate-names` and the separately built R
naming candidate library to check the preferred R names.

## Grouped binomial trial sizes

The matched size fixture has three responses in 100 units and 3 to 10
trials per cell. R fits the same model from long success/failure pairs,
long success counts with `weights = trials`, or named wide pairs such as
`responses(a = cbind(successes.a, failures.a), ...)`. On the ordinary
Julia long route, the measurement column contains successes and `N`
contains the trial sizes in a response-by-unit matrix. Use that matrix
in conditional prediction and quantile residual calls. Both engines
report fitted probabilities and count 300 measured cells.

The long Julia and pinned R fits agreed within 1.47e-9 in log likelihood
and 1.14e-6 in fitted probability. Both R libraries and all 20 Julia
assertions passed.

The wide Julia formula now accepts the same named success/failure pairs.
Use `cbind(successes, trials - successes)` to build the failure count
from an existing trial column. A single-trial column can appear alongside
the pairs. In the mixed fixture both engines fit 296 of 300 cells after
accounting for missing counts and zero trials. The complete and mixed
wide cases passed another 22 Julia assertions. Select measured Julia
residuals with the supplied mask. The native masked-output case remains
open in the acceptance ledger pending PR #2194.
