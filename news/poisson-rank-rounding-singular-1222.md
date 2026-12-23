- **`select_lv`: `:aic`, `:bic` and `:bic_sites` on complete Poisson counts accept a source covariance that is singular only through rounding.**
  Blocked cross-validation already accepted it. This can happen when several
  measurements share the same groups in every source. Candidates that stopped
  with "initial Laplace likelihood is unavailable" can now be fitted, so a winner
  can appear or change. A covariance with a clearly negative eigenvalue is still
  refused.
