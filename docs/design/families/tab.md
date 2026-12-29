# Tail-adjusted beta cover

A latent proportion has a beta distribution with shape parameters
`a = m φ` and `b = (1 − m) φ`. The fixed-effect predictor satisfies
`m = logistic(η)`. The recording protocol maps values below the fixed
cutoff `δ` to zero and values above `1 − δ` to one. It leaves the
interior values unchanged. This represents observed cover whose
recording resolution is known.

Write `F` for the beta CDF and `f` for its density. The TAB likelihood
contributes `F(δ)` at zero, `1 − F(1 − δ)` at one and `f(y)` on the
interior. ZITAB adds an independent zero probability `π` for each
response. The zero probability becomes `π + (1 − π) F(δ)`. The one
probability and the interior density are multiplied by `1 − π`.
The log likelihood combines the two zero paths by log-sum-exp.
Likelihood weights multiply the individual log contributions.

The recorded mean for TAB is the upper-tail mass plus the integral of
`y f(y)` from `δ` to `1 − δ`. For the second moment, replace `y`
by `y²` in the same integral. These integrals can be evaluated with beta
shapes `a+1` and `a+2`, respectively, by multiplying the resulting
interior probabilities by the corresponding unrounded beta moments.
For ZITAB both moments are multiplied by `1 − π`. Variance is the
second moment minus the square of the recorded mean.

Response prediction uses the recorded mean. Link prediction uses
`η`. Positive-shape parameters use the logistic precision map
`φ = 10,000 logistic(log_phi − log(10,000))`. Extra-zero probabilities
near zero can be hard to identify when the beta tail already generates
many recorded zeros. Reported Wald intervals use the observed information
on the fitted coordinates. Singular information leaves these intervals
unavailable.

This checkpoint uses only fixed effects. There are no latent modes to
integrate, so the marginal log likelihood is the direct observation
likelihood. Initialization uses measured response means on the logit
scale, precision four, and an extra-zero probability of one fifth.
A later latent route needs the shared Laplace integration machinery and
a separate recovery check.

The continued fraction, iteration counts and precision map follow
`src/gllvmTMB_tab.h` and the family branch in `src/gllvmTMB.cpp` at
gllvmTMB commit 217a2e6b3408e050da44018af4387ef4a8a3dc96. Tail masses
are evaluated directly on the log scale. Independent fixtures compare
them with a library beta CDF, and the shape derivatives are available
to ForwardDiff through the recurrence.
