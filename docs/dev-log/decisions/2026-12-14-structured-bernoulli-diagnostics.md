# Bernoulli eligibility in structured rank selection

Single-trial binomial candidates use an unpenalized logit likelihood.
The grouped binomial route still requires at least two trials per
cell. Structured comparisons use one of these designs throughout
the response matrix.

The prevalence, dominance, runaway and saturation cutoffs follow
the gllvmTMB diagnostic in
[`.gllvmTMB_binomial_prevalence_loading_row()`](https://github.com/itchyshin/gllvmTMB/blob/f66325b458353a4970ae8eda1211865c1f58fc60/R/diagnose.R#L844).
The Julia structured fitter computes total latent standard deviation
in link units from the projected source covariance, including
trait-specific variances. The R screen uses an absolute loading
threshold for its unit tiers. These absolute diagnostics can differ
between fitters for nonunit kernels or large unshared variances.

Extreme marginal prevalence alone leaves a candidate eligible. The
structured check also considers the fitted loading ratio and the
fraction of saturated conditional probabilities. The ordinary
single-rank selector retains its existing binary-ridge behavior.

For whole-group prediction, outcome support and the prevalence, loading
and saturation checks use the training cells in each fold. Holding the
training parameters fixed, score the joint held block with the full
Laplace likelihood minus the training Laplace likelihood. Both use the
one-trial likelihood and their corresponding latent modes. A failed
training check leaves a missing fold score and withholds the winner.
The full-data refit applies the Bernoulli diagnostic to all fitted cells.
