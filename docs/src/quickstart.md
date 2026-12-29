# Quick start

```@raw html
<div class="gllvm-route gllvm-route--start">
  <div>
    <span class="gllvm-route__eyebrow">Start here</span>
    <p>Arrange a response matrix, fit a first Gaussian model, and find out which responses vary together.</p>
  </div>
</div>
```

This page fits one small continuous-data example. It shows how to estimate the
variation shared among traits or species, then how to check the result before
giving it a biological interpretation.

The [gllvmTMB get-started vignette](https://itchyshin.github.io/gllvmTMB/articles/gllvmTMB.html)
is the R twin for the same teaching route. GLLVModels.jl does not yet ship the
bundled `morphometrics` wide table that vignette loads from gllvmTMB's
extdata; this page uses a fixed-seed simulation with the same matrix shape
(five traits by 150 individuals, two latent axes) so the workflow matches without
adding a data dependency.

## Install

```julia
using Pkg
Pkg.add(url = "https://github.com/itchyshin/GLLVModels.jl")
```

Use Julia 1.10 or later. This package is installed directly from its source
repository rather than the General registry.

!!! note "Arrange the response matrix"
    GLLVModels.jl expects traits or species in **rows** and observations in
    **columns** (`p × n`). gllvmTMB's first example uses a **wide** table with
    one row per individual and trait columns — the usual R layout. That is the
    transpose of what Julia expects: pass `Y'` when you move a wide matrix into
    Julia, or simulate and fit in trait-rows form as below.

## 1. Simulate a small teaching data set

The block below uses the same individual and trait counts as gllvmTMB's
morphometrics example (150 × 5), but draws synthetic data so the page stays
self-contained.

```@example quickstart
using GLLVModels, Random, Statistics

rng = MersenneTwister(20260528)

n_sites    = 150
n_traits   = 5
K          = 2
sigma_true = 0.5

Lambda_true = randn(rng, n_traits, K)
eta = randn(rng, n_sites, K)
y = Lambda_true * eta' .+ sigma_true .* randn(rng, n_traits, n_sites)
y .-= mean(y; dims = 2)
size(y)
```

## 2. Fit the model

```@example quickstart
fit = fit_gaussian_gllvm(y; K = K)
fit.converged
```

This first model is for continuous responses and assumes that every response
has the same amount of residual variation. That keeps the example simple and
makes the output easy to inspect.

Calculate the quantities you can interpret directly:

```@example quickstart
Sigma_hat = sigma_y_site(fit)
shared = communality(fit; denominator = :site)
R_hat = correlation(fit)
```

`Sigma_hat` describes how the responses vary together in the fitted model.
`shared` is the proportion of a response's modelled variation associated with
the shared patterns. `R_hat` is the corresponding correlation matrix. Shared
patterns describe association, not causation.

## 3. Check the fit and read the results

```@example quickstart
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
- Moving from R, or unsure which package fits your study? Read [Choose R, Julia, or the bridge](choose-r-julia-bridge.md) and the [gllvmTMB get-started guide](https://itchyshin.github.io/gllvmTMB/articles/gllvmTMB.html).
- Need a different response type or uncertainty method? Start with [What can I fit today?](what-can-i-fit-today.md).