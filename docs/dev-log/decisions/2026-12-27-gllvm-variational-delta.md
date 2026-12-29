# A shared occurrence and amount predictor in wide Delta VA

The standard wide Delta fit is selected with `integration = :va`.
Both `delta_lognormal()` and `delta_gamma()` use a common predictor
for the two parts of the model. The occurrence log likelihood is
`I(y > 0) * η - softplus(η)`. A measured zero contributes only
that term. An unmeasured cell contributes neither term.

The positive lognormal component has mean `η` on the log scale
and response-specific log SD `a = log(σ)`. For a Gaussian projected
posterior with mean `m` and variance `v`, its expected log density is

```text
-log(y) - log(2π)/2 - a - exp(-2a) * ((log(y) - m)^2 + v)/2.
```

The positive Gamma component has mean `exp(η)` and shape
`exp(-2a)` with `a = log(φ)`. The wide Gamma kernel evaluates
its expected density and derivatives. The chain rule multiplies
the derivative in log shape by `-2` to give the log dispersion
score. The occurrence term uses the pinned softplus rule. The
profiled objective adds the positive-part score only when the
observed amount is strictly positive.

The existing `DeltaLogNormal()` and `DeltaGamma()` markers select
the standard model. The ordinary constructor can also record
other link descriptors. The pinned wide engine accepts only the
logit occurrence, log positive link and standard type. Its
fitted summary stores `log_sigma_lognormal_delta` and
`log_phi_gamma_delta` on their respective coordinates. The
existing matrix likelihood APIs keep their established defaults.

Reference: `fam == 12` and `fam == 13` in
`inst/tmb/gllvmTMB_va_r3.cpp`, plus standard Delta admission in
`R/fit-multi.R`, at gllvmTMB
`217a2e6b3408e050da44018af4387ef4a8a3dc96`.
