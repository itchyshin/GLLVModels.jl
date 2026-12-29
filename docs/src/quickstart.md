# Quick start

```@raw html
<div class="gllvm-route gllvm-route--start">
  <div>
    <span class="gllvm-route__eyebrow">Start here</span>
    <p>Fit the same Gaussian model from a wide or long table and see which responses vary together.</p>
  </div>
</div>
```

This page fits one small continuous-data example. It shows how to estimate the
variation shared among traits or species, then how to check the result before
giving it a biological interpretation.

A wide table has one row per unit and a column for each response.
A long table has one row per measurement. The
[paired examples](gllvmtmb-parity.md#Fit-the-same-wide-Gaussian-model-in-R-and-Julia)
use both layouts in R and Julia.

## 1. Simulate a small teaching data set

```julia
using GLLVModels, Random

Random.seed!(20260528)

n_sites   = 80
n_traits  = 5
K         = 2                  # two shared patterns in these teaching data
sigma_true = 0.5

# True loading matrix (traits × shared patterns)
Lambda_true = randn(n_traits, K)

# Latent scores per observation
eta = randn(n_sites, K)

# Response matrix y (traits × observations)
y = Lambda_true * eta' .+ sigma_true .* randn(n_traits, n_sites)
```

## 2. Fit the same model from wide or long data

Both formulas estimate one mean per response, two shared latent axes,
and a common observation residual SD.

```julia
wide = (unit = 1:n_sites, a = y[1, :], b = y[2, :], c = y[3, :], d = y[4, :], e = y[5, :])
fit_wide = gllvm(
    :(responses(a, b, c, d, e) ~ 1 + latent(1 | unit, d = 2, unique = false)),
    wide; unit = :unit,
)
```

If your table stores one measurement per row, pass the response label
and unit ID columns explicitly. The formula names the measured value.

```julia
long = (
    unit = repeat(1:n_sites; inner = n_traits),
    response = repeat(["a", "b", "c", "d", "e"], n_sites),
    value = vec(y),
)
fit = gllvm(@formula(value ~ 1), long; K, response = :response, unit = :unit)
```

Calculate the quantities you can interpret directly:

```julia
Sigma_hat = sigma_y_site(fit)
shared = communality(fit; denominator = :site)
R_hat = correlation(fit)
```

`Sigma_hat` describes how the responses vary together in the fitted model.
`shared` is the proportion of a response's modelled variation associated with
the shared patterns. `R_hat` is the corresponding correlation matrix. Shared
patterns describe association, not causation.

## 3. Check the fit and read the results

```julia
fit.converged
Sigma_hat
shared
R_hat
```

Check `fit.converged` before interpreting results. A positive entry of `R_hat`
means two responses tend to vary together under this model. A high value of
`shared` means that most of a response's modelled variation is shared with the
other responses. Do not attach a biological name to one individual latent axis
before considering rotation and the study design.

## Where next?

- Have a site-by-species count matrix? Try the [community abundance vignette](vignettes/community-abundance.md).
- Have one continuous trait and an evolutionary tree? Try the [phylogenetic vignette](vignettes/phylogenetic-gllvm.md).
- Moving from R, or unsure which package fits your study? Read [Choose R, Julia, or the bridge](choose-r-julia-bridge.md).
- Need a different response type or uncertainty method? Start with [What can I fit today?](what-can-i-fit-today.md).
