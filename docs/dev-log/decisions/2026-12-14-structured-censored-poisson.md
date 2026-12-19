# Right-censored Poisson comparisons of covariance ranks

`select_lv` reuses Julia's `CensoredPoisson()` conditional likelihood.
It takes counts or integer limits in `Y` and the same limits in `N`,
where zero in `N` marks an exact count. The R reference uses native
family ID 21 and a long `cbind(count_or_limit, censored)` response.
An exact zero contributes ordinary Poisson mass. A right-censored
cell at limit C contributes the probability of a count at least C.

The rank objective uses the derivative of the observed curvature
from the native censored-Poisson kernel. If the native nonnegative
curvature clamp binds because of rounding, the derivative follows
that clamp. Neither selector estimates a censoring limit or a
dispersion parameter.

The validation fixture uses 400 complete cells, 40 replicated
groups, and integer censoring limits from 7 to 10. Very far
left-tail probabilities, masked Julia cells and predictive scores
need distinct verification. The existing ordinary Julia fitter
and R native family are unchanged in this branch.
