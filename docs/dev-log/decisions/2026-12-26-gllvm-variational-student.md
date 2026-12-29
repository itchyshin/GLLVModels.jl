# Response scales and degrees of freedom in wide Student-t variational fitting

The wide variational model uses an identity conditional location
`η` and a positive Student-t scale `σ` per response. The default
fits a separate `ν = 1 + exp(a)` for each response. An explicit
`student(df = ν)` fixes `ν > 1` and omits the fitted df coordinates.
The existing native Student-t likelihood continues to use its own
family marker and defaults.

For a measured response `y`, set `e = y - η` and
`s = e²/(ν σ²)`. The conditional log density is

```text
log Γ((ν+1)/2) - log Γ(ν/2) - log(νπ)/2 - log(σ)
    - ((ν+1)/2) log1p(s).
```

The quadrature projects the unit's Gaussian posterior to the
location coordinate. Both latent ranks use seven nodes and the
pinned projected-variance floor. Rank two retains the full posterior
covariance. The shared fit profiles the posterior at each unit and
packs the real outer parameters in response-ordered scale and df
blocks. The fixed-df route leaves out the second block.

For large `ν`, the log-Gamma ratio gives the standard Gaussian
normalizer plus `-1/(4ν) + 1/(24ν³) - 1/(20ν⁵) + 17/(112ν⁷)`.
The log-df score combines the derivative of that correction with
the scaled difference `s/(1+s) - log1p(s)`. The small-ratio
series evaluates the difference directly before scaling. The
conditional mean and log-scale scores use `s/(1+s)` without
forming a squared residual that might overflow.

The reference is the `fam == 9` branch in
`inst/tmb/gllvmTMB_va_r3.cpp` and the fixed-df optimizer map in
`R/va-r3-proto.R` at gllvmTMB
`217a2e6b3408e050da44018af4387ef4a8a3dc96`.
