- **`select_lv`: `:aic`, `:bic` and `:bic_sites` on complete Poisson counts now work when the combined covariance of the counts is singular.**
  This happens, for example, with crossed groups such as site by year, or when
  several measurements share the same groups in every source. Rounding can then
  make a zero eigenvalue slightly negative, and the fit used to stop with "initial
  Laplace likelihood is unavailable". Blocked cross-validation already accepted
  this case. Such candidates can now be fitted, so a winner can appear or change.
  A comparison can take minutes, and some candidates may not converge; check the
  comparison table before relying on the chosen ranks. A covariance with a clearly
  negative eigenvalue is still refused.
