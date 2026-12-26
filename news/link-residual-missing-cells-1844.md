- **`link_residual` on a Poisson fit: `missing` cells are left out of the trait mean (refs #1844).**
  With `missing` cells in `Y` and no `mask`, the fitted mean of a trait was averaged over the
  missing cells too, so the link residual, `sigma_y_site`, `communality` and `correlation` differed
  from the same call with the matching `mask`. Both calls now give the masked result. A `mask`
  that marks a `missing` cell as observed is an error. Data without missing cells are unchanged.
