# Gaussian intervals and variance shares in Julia

How much of the variation in several continuous responses is shared
across sampling units? Use `gllvm` to fit two Gaussian models to simulated
data with one row per unit. Use `responses(...)` to list the measured
columns. Existing formulas can keep using `traits(...)`.

In the first file, fit three response means, one latent axis and a shared
Gaussian residual SD. The `b_fix[1]` label selects the first response mean.

```julia
using GLLVModels, DelimitedFiles

function read_wide(path)
    values, header = readdlm(path, ',', Float64; header = true)
    return NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(eachcol(values)))
end

data = read_wide("matched-gaussian.csv")
fit = gllvm(
    :(responses(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = false)),
    data; unit = :id,
)
@assert fit.fit.converged

profile = confint(fit; parm = "b_fix[1]", method = :profile, format = :matrix)
wald = confint(fit; parm = "b_fix[1]", format = :matrix)
println(profile.colnames, " ", profile.rownames, " ", Matrix(profile))
println(wald.colnames, " ", wald.rownames, " ", Matrix(wald))
```

Julia defaults to Wald intervals. The explicit profile method matches R's
default for this fixed-effect label. `format = :matrix` gives named bounds.

## Inspect fixed-effect estimates and covariance

The coefficient vector follows the order of `responses(a, b, c)`.
Julia's default covariance includes all fitted parameters on their
working scales. Use `parm = :fixed` for the block that R returns by
default. Set `corr = true` to report correlations among those estimates.

```julia
estimates = coef(fit)
fixed_covariance = vcov(fit; parm = :fixed)
fixed_correlation = vcov(fit; parm = :fixed, corr = true)
@assert size(fixed_covariance) == (length(estimates), length(estimates))
display(fixed_correlation)
```

## Report standard errors

`standard_errors(fit)` uses the retained Gaussian data and returns a
table. Its fixed-effect rows follow the response order of the fit.

```julia
reported = standard_errors(fit)
fixed_se = reported.se[1:length(estimates)]
@assert reported.pd_hessian && all(isfinite, fixed_se)
println("Gaussian fixed-effect SEs: ", join(round.(fixed_se; digits = 8), " "))
```

## Inspect the fitted design

`modelmatrix(fit)` has one row per measured cell and one column per
fixed-effect coefficient. The rows run through responses within each
unit. `dof_residual(fit)` subtracts the fitted parameter count from the
number of measured cells.

```julia
design = modelmatrix(fit)
@assert size(design) == (nobs(fit), length(estimates))
@assert dof_residual(fit) == nobs(fit) - dof(fit)
println((size = size(design), residual_df = dof_residual(fit)))
```

## Fit the same model from a long table

Keep one row per response and unit. The `response` and `unit` arguments
name the label and ID columns. The left-hand side of the formula names
the measurement column, `value`. The intercept term fits one mean per
response, and `K = 1` requests one latent axis.

```julia
long_data = (
    unit = repeat(data.id, 3),
    response = repeat(["a", "b", "c"]; inner = length(data.id)),
    value = vcat(data.a, data.b, data.c),
)
fit_long = gllvm(@formula(value ~ 1), long_data;
                 K = 1, response = :response, unit = :unit, keep_data = true)
@assert fit_long.converged
@assert isapprox(loglikelihood(fit_long), loglikelihood(fit); atol = 1e-5, rtol = 0)
println("Wide and long log likelihoods: ", (loglikelihood(fit), loglikelihood(fit_long)))
```

The `keep_data` option retains the measured training rows and terms.

```julia
frame = modelframe(fit_long)
@assert length(frame.value) == size(modelmatrix(fit_long), 1) == nobs(fit_long)
println(terms(fit_long))
```

Julia's `species` and `site` selectors remain available for existing calls.
The long route in this example needs a complete grid, with a single
measurement per response and unit.

## Replay a Gaussian prior-table fit

Fit one intercept per response with `K = 0` and give the intercept for
response `a` a normal prior. Set `keep_data = true` to replay the model
with revised measurements. The prior stays the same.

```julia
priors = (
    prior = ["normal(0,0.6)"],
    class = ["fixef"], dpar = ["mu"],
    coef = ["a::(Intercept)"],
    scale = ["link"],
)
prior_fit = gllvm(
    @formula(value ~ 1), long_data;
    K = 0, response = :response,
    unit = :unit, priors, keep_data = true,
)
revised_long = merge(long_data, (; value = long_data.value .+ 0.05))
revised_fit = update(prior_fit; data = revised_long)
call = update(prior_fit; data = revised_long, evaluate = false)
objective = -revised_fit.prior_metadata.objective
@assert call isa Expr
@assert isapprox(objective, -eval(call).prior_metadata.objective)
println("Gaussian prior replay objective: ", round(objective; digits = 8))
```

## Predict the training responses

Use `re_form = :all` to include the fitted latent effects or
`re_form = :zero` for the fixed-effect mean. The prediction matrix has
responses in rows and units in columns. The default Gaussian quantile
residual is on the standard normal scale.

```julia
conditional = predict(fit; type = :response, re_form = :all)
fixed_only = predict(fit; type = :response, re_form = :zero)
@assert size(conditional) == (3, length(data.id))
@assert conditional == fitted(fit)
display(hcat(conditional[:, 1], fixed_only[:, 1]))
display(residuals(fit)[:, 1])
scores = extract_latent_scores(fit; format = :matrix)
@assert scores.colnames == ("LV1",)
```

## Inspect variance shares and covariance

In the second file, each response gets its own diagonal variance.
`gllvm` uses gllvmTMB's fixed observation residual
convention for this design. `GLLVModels.VP` gives the component names
through `colnames` and the response names through `rownames`.
`extract_Sigma` shows the covariance at the unit level.

```julia
data = read_wide("matched-vp.csv")
fit = gllvm(
    :(responses(a, b, c, d) ~ 1 + latent(1 | id, d = 1, unique = true)),
    data; unit = :id,
)
@assert fit.fit.converged

shares = GLLVModels.VP(fit)
@assert shares.colnames == ("rr_B", "diag_B", "residual")
println(shares.colnames, " ", shares.rownames)
display(Matrix(shares))
covariance = extract_Sigma(fit)
display(Matrix(covariance.Sigma))
```

Read `rr_B` as the share linked to the common latent axis and `diag_B`
as the response-specific share at the unit level. The covariance matrix
describes association among responses. It cannot distinguish a shared
environmental effect from other sources of association.

### Fit the diagonal-variance model from long data

Use `pervar = true` for response-specific diagonal variances. Pass the
fixed observation residual explicitly to match the convention used
automatically by the wide formula.

```julia
using Statistics

long_diagonal = (
    unit = repeat(data.id, 4),
    response = repeat(["a", "b", "c", "d"]; inner = length(data.id)),
    value = vcat(data.a, data.b, data.c, data.d),
)
fixed_residual_sd = max(1e-3 * std(long_diagonal.value), 1e-6)
fit_diagonal_long = gllvm(
    @formula(value ~ 1), long_diagonal;
    K = 1, response = :response, unit = :unit,
    pervar = true, fixed_residual_sd,
)
@assert fit_diagonal_long.converged
@assert isapprox(loglikelihood(fit_diagonal_long), loglikelihood(fit); atol = 1e-7, rtol = 0)
```

## Compare one and two latent axes

Keep the shared-residual Gaussian model and compare latent ranks. Choose
`criterion = :bic` to count observed response cells, as in the R
tutorial. Julia's default `criterion = :bic_sites` counts units.

```julia
ranks = select_lv(
    :(responses(a, b, c, d) ~ 1 + latent(1 | id, unique = false)),
    data; unit = :id, d_max = 2, criterion = :bic,
)
@assert ranks.best_k == 1
println(ranks.best_k)
```
