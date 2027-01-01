- **The private phylogenetic Poisson fitter with latent-score predictors survives a bad trial step (refs #947).** `_fit_phylo_poisson_xlv` now gives Optim an objective that returns a large finite value when a trial step fails or is not finite, as the NB2, binomial and Gamma fitters do.
  Ctrl-C stops it, except when it lands inside one of the inner matrix factorisations, where it is
  still taken for a failed step. Results on valid data are unchanged.
