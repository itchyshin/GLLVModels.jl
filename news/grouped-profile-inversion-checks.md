- **`grouped_gaussian_variance_profile`: stricter checks in the profile-likelihood inversion.**
  The distance to the cutoff is now compared with the tolerance as a difference, both bracket ends
  are checked before any midpoint, and a bracket that already holds a root is verified by a refit even
  with `maxiter = 0` (such a call can now return `root_verified` instead of `root_not_verified`).
  Midpoints no longer underflow, and outward re-entry is found by comparing variances directly.
  A positive variance that underflows to zero, and a refit receipt with a non-real objective or
  variance, are now refused with an `ArgumentError`. Endpoints can differ at rounding level.
