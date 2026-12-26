- **`select_lv`: a masked Gaussian candidate that hits the iteration limit is now retried with BFGS (refs #2084).**
  This changes a default. It applies when you compare ranks with `aic`, `bic` or
  `bic_sites` on Gaussian data that has missing cells and one measurement per group.
  The default fit allows up to 500 L-BFGS iterations. A candidate that stops at that
  limit is now fitted once more with BFGS, with the same limit and the same gradient
  tolerance. The new fit replaces the first one only if it converged and its log
  likelihood is no more than `1e-8` below the first. A rank that used to be rejected
  because it stopped at the limit can therefore become eligible, and the selected
  rank can change on such data. On the shared two-kernel example, rank (2,2) was
  rejected at a gradient norm of 2.36e-6 before and now qualifies; the selected
  rank (1,1) is unchanged. Passing `iterations` or `optimizer` turns the retry
  off. Blocked cross-validation is not changed: it already retried a training fold
  that had not converged with BFGS.
