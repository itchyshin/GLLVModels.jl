# Keyword likelihood profiles on ordinary Gaussian fits

The checked R interface is `tmbprofile_wrapper` in
`R/profile-ci.R` at gllvmTMB commit
`217a2e6b3408e050da44018af4387ef4a8a3dc96`. This Julia implementation
uses the existing Gaussian likelihood and Optim. It follows the
observed adaptive profile controls and the R interpolation convention.

For contrast `c'θ = v`, choose the largest absolute coefficient in the
contrast as the pivot. At each requested value, substitute that
coordinate and optimize over the others. The profile interpolates
signed square-root deviance at the likelihood cutoff. A search range
or step budget can leave a missing endpoint. A separate transform
acts after interpolation and converts the fitted residual log-SD
to SD when requested.

The checked targets are the fixed means, residual scale and their
linear contrasts on complete single-tier Gaussian models. The fit
supplies the wide grid or retains the long design through
`keep_data = true`. The existing positional trace remains available.

The two rank-two engines chose opposite signs for one loading axis.
The implied covariance agreed within 6.16e-7 on that probe. The
keyword method reports a targeted refusal for signed loading
coordinates until the target orientation has a shared convention.
The paired fixtures cover ranks zero through two on the checked
orientation-invariant targets.
