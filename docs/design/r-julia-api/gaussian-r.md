# Gaussian intervals and variance shares in R

How much of the variation in several continuous responses is shared
across sampling units? Fit two Gaussian models to simulated data
with one row per unit. Use `responses(...)` to list the measured
columns. Existing formulas can keep using `traits(...)`.

In the first file, fit three response means, one latent axis and a
shared Gaussian residual SD. The `b_fix[1]` label selects the first
response mean.

```r
library(gllvmTMB)

data <- read.csv("matched-gaussian.csv")
fit <- gllvmTMB(
  responses(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = FALSE),
  data = data, unit = "id"
)
stopifnot(identical(fit$fit_health$convergence_status, "converged"))

profile <- confint(fit, parm = "b_fix[1]")
wald <- confint(fit, parm = "b_fix[1]", method = "wald")
print(profile)
print(wald)
```

## Inspect fixed-effect estimates and covariance

`coef(fit)` returns the named fixed-effect estimates. By default
`vcov(fit)` returns the covariance of just those estimates. Set
`corr = TRUE` to report their correlations.

```r
estimates <- coef(fit)
fixed_covariance <- vcov(fit)
fixed_correlation <- vcov(fit, corr = TRUE)
stopifnot(identical(names(estimates), rownames(fixed_covariance)))
print(fixed_correlation)
```

## Report standard errors

`standard_errors(fit)` returns a fitted object with its standard-error
report. The fixed-effect standard errors are the square roots of the
diagonal of its coefficient covariance.

```r
reported_fit <- standard_errors(fit)
fixed_se <- sqrt(diag(vcov(reported_fit)))
stopifnot(all(is.finite(fixed_se)))
cat("Gaussian fixed-effect SEs:", paste(sprintf("%.8f", fixed_se), collapse = " "), "\n")
```

## Inspect the fitted design

`model.matrix(fit)` has one row per measured cell and one column per
fixed-effect coefficient. `df.residual(fit)` subtracts the fitted
parameter count from the number of measured cells.

```r
design <- model.matrix(fit)
stopifnot(nrow(design) == nobs(fit), ncol(design) == length(estimates),
          df.residual(fit) == nobs(fit) - attr(logLik(fit), "df"))
print(c(rows = nrow(design), columns = ncol(design), residual_df = df.residual(fit)))
```

## Fit the same model from a long table

Keep one row per response and unit. Use `response` and `unit` to name
the label and ID columns. The left-hand side of the formula names the
measurement column, `value`. The fixed term `0 + response` fits one mean
per response, and the latent term fits one axis shared among the
responses measured on each unit.

```r
stacked <- stack(data[c("a", "b", "c")])
long_data <- data.frame(
  unit = rep(data$id, times = 3L),
  response = stacked$ind,
  value = stacked$values
)
fit_long <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE),
  data = long_data, response = "response", unit = "unit"
)
stopifnot(
  identical(fit_long$fit_health$convergence_status, "converged"),
  abs(as.numeric(logLik(fit_long)) - as.numeric(logLik(fit))) < 1e-5
)
print(c(wide = as.numeric(logLik(fit)), long = as.numeric(logLik(fit_long))))
```

Existing calls can keep using the `trait` selector.

The fitted model retains its measured training rows and terms.

```r
frame <- model.frame(fit_long)
stopifnot(nrow(frame) == nrow(model.matrix(fit_long)), nrow(frame) == nobs(fit_long))
print(attr(terms(fit_long), "term.labels"))
```

## Replay a Gaussian prior-table fit

Fit one intercept per response and give the intercept for response
`a` a normal prior. Then refit with revised measurements and the
same prior. This model has no latent axis.

```r
priors <- data.frame(
  prior = "normal(0,0.6)", class = "fixef",
  dpar = "mu", coef = "responsea", scale = "link"
)
prior_fit <- gllvmTMB(
  value ~ 0 + response, data = long_data,
  response = "response", unit = "unit",
  control = gllvmTMBcontrol(priors = priors, se = FALSE)
)
revised_long <- transform(long_data, value = value + 0.05)
revised_fit <- update(prior_fit, data = revised_long)
call <- update(prior_fit, data = revised_long, evaluate = FALSE)
objective <- revised_fit$objective_components$optimization_nll
stopifnot(is.call(call), identical(revised_fit$prior_table, priors),
          isTRUE(all.equal(objective, eval(call)$objective_components$optimization_nll)))
cat(sprintf("Gaussian prior replay objective: %.8f\n", objective))
```

## Predict the training responses

Use `re_form = ~.` to include the fitted latent effects or
`re_form = ~0` for the fixed-effect mean. The prediction table has one
row per unit and response. The default Gaussian quantile residual is on
the standard normal scale.

```r
conditional <- predict(fit, type = "response", re_form = ~.)
fixed_only <- predict(fit, type = "response", re_form = ~0)
stopifnot(nrow(conditional) == 3L * nrow(data))
stopifnot(isTRUE(all.equal(conditional$est, fitted(fit, type = "response", re_form = ~.))))
head(data.frame(conditional = conditional$est, fixed_only = fixed_only$est))
head(diagnostic_table(residuals(fit), table = "data")$residual)
scores <- extract_latent_scores(fit)
stopifnot(identical(colnames(scores), "LV1"))
```

## Inspect variance shares and covariance

In the second file, each response gets its own diagonal variance. In a
one-row-per-unit model, gllvmTMB fixes a small observation residual SD
and estimates the rest of the diagonal variance per response. `VP` reports
both shares, along with the share due to the latent axis.

```r
data <- read.csv("matched-vp.csv")
fit <- gllvmTMB(
  responses(a, b, c, d) ~ 1 + latent(1 | id, d = 1, unique = TRUE),
  data = data, unit = "id"
)
stopifnot(identical(fit$fit_health$convergence_status, "converged"))

shares <- VP(fit)
stopifnot(identical(colnames(shares), c("rr_B", "diag_B", "residual")))
print(shares)
covariance <- extract_Sigma(fit)
print(covariance$Sigma)
```

Read `rr_B` as the share linked to the common latent axis and `diag_B`
as the response-specific share at the unit level. The covariance matrix
describes association among responses. It cannot distinguish a shared
environmental effect from other sources of association.

### Fit the diagonal-variance model from long data

Keep `unique = TRUE` when stacking these four responses. It selects the
same response-specific diagonal variances as the wide formula.

```r
stacked <- stack(data[c("a", "b", "c", "d")])
long_diagonal <- data.frame(
  unit = rep(data$id, times = 4L),
  response = stacked$ind,
  value = stacked$values
)
fit_diagonal_long <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 1, unique = TRUE),
  data = long_diagonal, response = "response", unit = "unit"
)
stopifnot(
  identical(fit_diagonal_long$fit_health$convergence_status, "converged"),
  abs(as.numeric(logLik(fit_diagonal_long) - logLik(fit))) < 1e-7,
  max(abs(extract_Sigma(fit_diagonal_long)$Sigma - covariance$Sigma)) < 1e-7
)
```

## Compare one and two latent axes

Keep the shared-residual Gaussian model and compare latent ranks. R's
default BIC counts observed response cells. Use `criterion = "bic_sites"`
to count units, as Julia does by default.

```r
ranks <- select_lv(
  responses(a, b, c, d) ~ 1 + latent(1 | id, unique = FALSE),
  data, unit = "id", d_max = 2
)
stopifnot(ranks$selected_d == 1L)
print(ranks$selected_d)
```
