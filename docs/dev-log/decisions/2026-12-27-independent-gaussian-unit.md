# Independent Gaussian unit diagonal

This formula has one observation per response and unit, response-specific
intercepts and independent Gaussian unit effects. With no latent loading
matrix, the marginal response variance is the unit variance plus the
fixed observation variance. The latter is the square of the small fixed
SD used by the existing wide Gaussian unique-variance model.

For each response, the intercept estimate is its mean. With separate
variances, the unconstrained marginal variance estimate is the mean
squared residual for that response. A common variance uses the mean
across all response cells. Subtract the fixed observation variance and
constrain the unique variance to be nonnegative. This gives the exact
likelihood solution on the checked complete grid. Each separate
variance is a fitted coordinate. A shared variance uses one coordinate
in the likelihood and in the reported unit-effect delta variance.

Pinned gllvmTMB `217a2e6b3408e050da44018af4387ef4a8a3dc96` admits the
same formulas and fixes the observation SD to separate out the otherwise
confounded unit diagonal. The public pinned tests compare the two named
variance shares, unit covariance, zero correlations and cell-level SDs.
The rank-zero formula is admitted through `indep()`.

At the exact zero boundary, a log unique SD has no finite fitted
coordinate. The Julia unit-effect SD calculation warns and returns
unavailable values. The pinned optimizer leaves a tiny positive
unique variance on the checked boundary and reports boundary health.
The likelihood comparison is recorded separately from uncertainty
and correlation. Pinned R reports zero correlations. Julia treats
correlations involving the zero-variance response as undefined.
