- **Beta response with a missing predictor: a site whose first mode search meets a negative weight is searched from several starts, and the higher mode is kept (refs #2103).**
  The search still begins at the prior mean. When it meets a negative observed weight, the site
  can have two modes; it is then also searched from ±2 prior standard deviations along each
  coordinate of `(z, x_missing)` and from the two opposite corners. A restart is kept only when
  it is a proper mode with a higher log-posterior. Sixteen ordinary fits kept their logLik and took
  about as long as before; a fit where many sites meet a negative weight, as with many responses
  near 0 or 1, takes longer. The site `Beta(10, 1)`, `y = [0.013, 0.98]`
  now returns `z ≈ -2.8306`, `x ≈ -1.4153` (Laplace value `-43.769`) rather than the lower mode
  at `z ≈ 2.5116` (`-46.425`). A site whose weights stay positive costs one search as before and
  keeps its value to the last bit, so a second mode there is not looked for. Other families are
  unchanged.
