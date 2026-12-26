# Gaussian intervals and variance shares in R

The two example files have one row per unit. In the first file, fit three
trait means, one latent axis and a shared Gaussian residual SD. The
`b_fix[1]` label selects the first trait mean.

```r
library(gllvmTMB)

data <- read.csv("matched-gaussian.csv")
fit <- gllvmTMB(
  traits(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = FALSE),
  data = data, unit = "id"
)
stopifnot(identical(fit$fit_health$convergence_status, "converged"))

profile <- confint(fit, parm = "b_fix[1]")
wald <- confint(fit, parm = "b_fix[1]", method = "wald")
print(profile)
print(wald)
```

In the second file, each trait gets its own diagonal variance. In a
one-row-per-unit model, gllvmTMB fixes a small observation residual SD
and estimates the rest of the diagonal variance per trait. `VP` reports
both shares, along with the share due to the latent axis.

```r
data <- read.csv("matched-vp.csv")
fit <- gllvmTMB(
  traits(a, b, c, d) ~ 1 + latent(1 | id, d = 1),
  data = data, unit = "id"
)
stopifnot(identical(fit$fit_health$convergence_status, "converged"))

shares <- VP(fit)
stopifnot(identical(colnames(shares), c("rr_B", "diag_B", "residual")))
print(shares)
```
