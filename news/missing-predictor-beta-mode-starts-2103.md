- **Beta response with a missing predictor: the per-site mode search tries several starts and keeps the higher mode (refs #2103).**
  The search still begins at the prior mean. On a Beta site whose response sits near 0 or 1,
  whose default mode has a negative observed weight, or whose Hessian is not positive
  definite, it also starts at ±2 prior standard deviations along each coordinate of
  `(z, x_missing)` and at the two opposite corners. A restart is kept only when it is a
  positive-definite mode with a higher log-posterior. The site `Beta(10, 1)`,
  `y = [0.013, 0.98]` now returns `z ≈ -2.8306`, `x ≈ -1.4153` (Laplace value `-43.769`)
  rather than the lower mode at `z ≈ 2.5116`. An ordinary Beta site with one mode keeps
  its previous value to the last bit. Other families are unchanged.
