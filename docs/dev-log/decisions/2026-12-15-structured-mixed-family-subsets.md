# Gaussian-containing structured response mixtures

The likelihood is the sum of the normalized conditional log densities
of the measured trait cells. The supported markers are Normal with an
identity link, Poisson and Exponential with log links, and Bernoulli
with a logit link. The Gaussian traits share one fitted residual SD.
The Poisson mean is the rate implied by the predictor. Exponential
shape is one and Bernoulli uses one trial.

The structured selector conditions exactly on the measured Gaussian
observations. The remaining likelihood can contain any nonempty subset
of the other three laws. The mode calculation uses each cell's
observed curvature, and the outer gradient differentiates its weight
in the linear predictor. The shape-one Exponential and Bernoulli
curvatures are `y exp(-η)` and `p(1-p)` respectively. At
roundoff-scale improvement the solver may accept a Newton refinement
after recomputing the score at the existing stationarity tolerance.

Each full fit and each blocked training fit needs measured responses for
every trait. Poisson traits need a positive observed count, Exponential
traits need positive measurements, and Bernoulli traits need both
outcomes. Every observation count and held score uses measured cells.
The held score is the joint minus training Laplace log likelihood at
the training parameters.

This change extends the package source at
`2a818e43df76caf2ac58171748ad6b75dda35545`. The four additional layouts
were checked independently at common coordinates in coevolution G27a.
