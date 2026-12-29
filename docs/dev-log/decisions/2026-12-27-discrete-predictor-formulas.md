# Discrete predictor models in Gaussian formulas

The ordinary Julia formula route uses the existing
`fit_mi_discrete_gllvm` finite-state likelihood. The formulas checked
here have response-specific intercepts and a category effect shared
across responses. The discrete predictor model takes complete
unit-level covariates and may have an intercept for the categorical
family. Ordered cutpoints supply the predictor location for the
cumulative-logit family.

The R reference is gllvmTMB
`217a2e6b3408e050da44018af4387ef4a8a3dc96`, especially
`R/missing-predictor.R` and its ordered and categorical predictor tests.
The paired oracle reuses the two fixture designs from
`test/fixtures/parity_mi_discrete/generate.R` and adds the equivalent
long and wide formulas and the overlapping response mask.

For each unit whose predictor is missing, the likelihood sums the
category probabilities weighted by the product of available response
densities. The public categorical summary chooses the first
conditional mode in the fitted level order. The ordered summary
uses the posterior expected one-based score. Both carry
`discrete_no_se` for the uncertainty status.

Under the drop policy a unit with no measured outcomes is removed
from the response columns, the predictor and its design together.
Under include, that unit can still inform the predictor model.
Both policies count only measured response cells. In the public
imputation table `level_id` is the stable unit label and the two row
indices follow the fitted unit order. The original continuous Gaussian
formula path retains its behavior.

Complete numeric response covariates use the native response-side
design with a fitted slope per response. A bare `z` in the wide
formula matches the explicit long term `(0 + response):z`. Pinned R's
bare long `z` has one shared slope. Julia now uses one fitted coordinate per shared slope. Bare long
covariates share a slope and the explicit response interaction fits
separate slopes. Existing matrix calls retain separate slopes by
default. The fitted matrix repeats a shared estimate across responses.
The paired shared and mixed tests cover ordered and unordered predictor
models with complete outcomes and both response-mask policies.
