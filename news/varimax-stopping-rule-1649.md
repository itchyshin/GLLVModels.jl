- **`rotate_loadings`: varimax and promax now match `stats::varimax` / `stats::promax` (refs #1649).**
  The internal `_varimax_rotation` default stopping tolerance is now `1e-5`, the same as
  the `eps` default of R's `stats::varimax`, which gllvmTMB's `rotate_loadings()` calls
  (it was `1e-6`). `_promax_rotation` now scales the columns of `U` by
  `sqrt(diag(inv(U'U)))`, as `stats::promax` does (it used `1 ./ diag(U'U)`). On an
  8 x 3 test matrix both now reproduce R to 3e-15; before, varimax differed by 0.039
  and promax by 0.28.
  The promax scaling is computed from the squared row norms of `inv(U)` rather than by
  inverting the Gram matrix `U'U`, which gave negative scales (a `DomainError`) or a
  `SingularException` when `U` was ill-conditioned; results are unchanged otherwise.
