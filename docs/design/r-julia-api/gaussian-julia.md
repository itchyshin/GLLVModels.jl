# Gaussian intervals and variance shares in Julia

The fits run in Julia. The `R` namespace provides familiar
gllvmTMB formula terms, argument names and result labels.

The two example files have one row per unit. In the first file, fit three
trait means, one latent axis and a shared Gaussian residual SD. The
`b_fix[1]` label selects the first trait mean.

```julia
using GLLVModels, DelimitedFiles

function read_wide(path)
    values, header = readdlm(path, ',', Float64; header = true)
    return NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(eachcol(values)))
end

data = read_wide("matched-gaussian.csv")
fit = GLLVModels.R.gllvm(
    :(traits(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = false)),
    data; unit = "id",
)
@assert fit.fit.converged

profile = GLLVModels.R.confint(fit; parm = "b_fix[1]")
wald = GLLVModels.R.confint(fit; parm = "b_fix[1]", method = "wald")
println(profile.colnames, " ", profile.rownames, " ", Matrix(profile))
println(wald.colnames, " ", wald.rownames, " ", Matrix(wald))
```

In the second file, each trait gets its own diagonal variance.
`GLLVModels.R.gllvm` uses gllvmTMB's fixed observation residual
convention for this design. `GLLVModels.R.VP` gives the component names
through `colnames` and the trait names through `rownames`.

```julia
data = read_wide("matched-vp.csv")
fit = GLLVModels.R.gllvm(
    :(traits(a, b, c, d) ~ 1 + latent(1 | id, d = 1)),
    data; unit = "id",
)
@assert fit.fit.converged

shares = GLLVModels.R.VP(fit)
@assert shares.colnames == ("rr_B", "diag_B", "residual")
println(shares.colnames, " ", shares.rownames)
display(Matrix(shares))
```
