# Match the NB2 dispersion model

The stored NB2 smoke fixture has 80 units, five count responses, and two
latent axes. The fit uses the log link, one intercept and one NB2
dispersion per response, and Laplace integration. The unit-level latent
diagonal is disabled.

The R oracle, gllvmTMB 0.9.3 at
`217a2e6b3408e050da44018af4387ef4a8a3dc96`, uses the following long call.

```r
fit <- gllvmTMB(
  value ~ 0 + trait + latent(0 + trait | unit, d = 2, unique = FALSE),
  data = long, trait = "trait", unit = "unit", family = nbinom2()
)
```

Julia's long formula uses one dispersion per response, like the R call.
The `response` keyword identifies the response label column.

```julia
fit = GLLVModels.gllvm(
    @formula(value ~ 1), long; family = GLLVModels.NegativeBinomial(),
    K = 2, response = :response, unit = :unit,
)
means = GLLVModels.predict(fit, Y; type = :response, modes = :training)
```

The comparison uses the frozen data and SHA-256 from
`test/parity/fixtures/nb2_smoke_data.toml`. The historical fit that used
a different fixture hit the Poisson boundary. The current fixture tests
finite dispersion with separately estimated size parameters.

The fitted log-likelihood differs by 1.44e-9. Both engines use 19 fitted
parameters and 400 response observations. AIC and BIC agree. The largest
conditional mean difference is 0.000102 counts. The largest difference
across the probability bounds for randomized quantile residuals is
3.08e-6. The test also aligns fixed-only link predictions, NB2 size and
conditional predictions by unit and response. Both fits report
convergence. R reports a rotation-convention warning, so the fit
comparison uses the implied latent covariance. Its largest absolute
difference is 3.86e-6.

For a shared-dispersion model, the established Julia matrix
`fit_gllvm(Y; family = NegativeBinomial(), K = 2)` call uses one shared
size. The ordinary long and matrix formula routes accept
`disp_group = nothing` to request that model explicitly. R's unqualified
`nbinom2()` call above fits per-response dispersion on this table.

The candidate R and Julia wide formulas both fit the per-response
dispersion model above with `responses(a, b, c, d, e)` and
`latent(1 | unit, d = 2, unique = false)` in Julia's quoted expression.
The paired checks retain the default per-response fit. Julia's separate
explicit shared-dispersion run reproduces the legacy shared-dispersion
fit on the same data.
