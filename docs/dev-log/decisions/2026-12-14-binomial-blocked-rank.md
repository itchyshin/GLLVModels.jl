# Joint held-block scoring for grouped binomial counts

For a cell with y successes in n trials, the log likelihood at logit η
includes `log(binomial(n, y))`. Its first and negative second derivatives
with respect to η are `y - n*p` and `n*p*(1-p)`, where p is the inverse
logit of η. The Laplace likelihood uses that observed curvature at the
latent mode. No dispersion parameter is fitted.

The selector fits each training model on counts and trial totals from
the same training cells. To score a held block, it subtracts the training
Laplace log likelihood from the joint training and held Laplace log
likelihood at the training estimates. The two evaluations find their own
latent modes. The joint score includes the held combinatorial terms.

The fixed-parameter comparison uses an independent reference in R's
predictor coordinates, with Gauss–Hermite quadrature to check the joint
scoring target. The same score definition is used in gllvmTMB. The named
selector admits grouped trials and uses the supplied measurement-group
labels to keep repeated measurements together.
