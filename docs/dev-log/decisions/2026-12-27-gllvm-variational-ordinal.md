# Wide ordinal probit variational thresholds

The wide `ordinal_probit()` model uses a Gaussian latent response.
For category `y` and conditional location `η`, its probability is
`Φ(τ[y] - η) - Φ(τ[y-1] - η)`, with open endpoints at infinity
and the first interior cut fixed at zero. A response with `K`
categories has `K-2` free log spacings. The fitted block packs
only those parameters in response order.

Seven Gauss–Hermite nodes evaluate the expected log mass under
the projected Gaussian posterior. The lower probability tail
uses log-CDF differences. The upper tail uses normal symmetry.
The mean score factors the difference of endpoint density
ratios when the endpoints are close. A spacing that shifts both
endpoints has the negative location score times its spacing.
A spacing that only shifts the upper endpoint has its normalized
endpoint density times its spacing.

Retained missing positions are excluded from the likelihood.
A fully unmeasured unit has its prior posterior. Integer codes
let the two wide inputs use different counts by response.
The pinned R wide pivot refuses ordered factors with different
level sets. Matching ordered factors with a common level set
were checked against the corresponding Julia integer codes.

Reference: `fam == 14`, `va_r3_log_pnorm` and
`va_r3_log_pnorm_diff` in `inst/tmb/gllvmTMB_va_r3.cpp`
at gllvmTMB `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
