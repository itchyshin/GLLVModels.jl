- **`profile_ci_derived`: the interval no longer depends on the units of the quantity or on how small its standard error is.**
  The constrained refits used a penalty of fixed weight `1e6`, the search a first step of at least `0.01` and the bisection an
  absolute width of `1e-4`. For a quantity that carries the units of the data (`profile_ci_total_variance`,
  `loading_profile_exploratory`, `loading_ci(method = :profile)`) the same data multiplied by `1e-3` gave a loading interval of
  about `[-35, 31]` (in units of the scale) where `[0.76, 0.98]` is right, and multiplied by `1e3` a total-variance interval of
  `[1.354, 1.401]` where `[1.139, 1.684]` is right; a communality fitted to many sites was too wide. The schedule is now divided
  by the squared distance of a target more than 1 from the estimate, a refit that misses its target by more than 1% of that
  distance is tightened by multiplier updates (in coordinates whitened by the observed information when it is positive definite),
  the first step is at most four Wald standard errors, and the bisection width is relative to the distance of the bound from the
  estimate. Refits that already met the 1% tolerance, and bounds between 0.05 and 10 from the estimate, are computed as before.
  When the search of a quantity with a natural edge (a phylogenetic signal close to 1) runs past the edge without a bound inside
  it, the range between the estimate and the edge is now searched too, so a bound just below 1 is reported instead of 1 or `NaN`.
