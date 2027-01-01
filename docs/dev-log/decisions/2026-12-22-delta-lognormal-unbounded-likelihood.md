# Delta-lognormal: data for which the likelihood has no finite maximum

22 Dec 2026. Refs #1243, #1319, #1583, #1143. Related work: PR 1319 (wider limit on the
positive-part predictor), PRs 1597 and 1758 (ordered beta), draft PRs 2014 and 2015 (a scale that
ran to zero is reported after the fit), PR 1267 (Gamma and Beta refuse a constant species).

This note gives the conditions. Section 8 says which of them the fitter tests.

## 1. Model and what is maximised

`Y` is p species by n sites, `y[t, s] >= 0`. Write

- `S_t` for the sites where species t is positive and `n_t` for their number,
- `P_s` for the species that are positive at site s,
- `u[t, s] = log y[t, s] - offset[t, s]` on the positive cells.

Each site has `z_s ~ N(0, I_K)`. The positive part is `u[t, s] | z_s ~ N(b_t + l_t' z_s, sd_t^2)`,
with `l_t` row t of the loadings `L`. The occurrence logit is `bz_t` under `predictor = :separate`
and `b_t + offset[t, s] + l_t' z_s` under `predictor = :shared`. There is one `sd_t` per species
(`disp_group = :species`) or one common `sd` (`disp_group = :shared`). The loadings are stored with a
zero upper triangle. That does not restrict the model, because `L` and `L Q` give the same objective
for any rotation `Q`.

Under `:separate` the latent variable enters the positive part only, the integral is Gaussian, and

    loglik = occ(bz) + lc(b, L, sd) - sum of log y over the positive cells,
    lc(b, L, sd) = sum over sites of log N(u[P_s, s]; b[P_s], L[P_s, :] L[P_s, :]' + diag(sd[P_s]^2)).

`occ <= 0` is the Bernoulli part. Under `:shared` the fitter maximises the Laplace value. For the
same `b`, `L`, `sd` that value is at most `lc - sum of log y` (Lemma 0: the Bernoulli terms are at
most 0 and they only add to the curvature matrix). So `lc` decides the matter for both predictors:
an upper bound on `lc` bounds both, and Result 1 shows that the way `lc` goes to infinity carries
over to `:shared`.

## 2. Result 1: a sufficient condition (one sdlog per species)

Let `Q` be a set of m species, `1 <= m <= K + 1`, with at least one joint site (a site where all of
`Q` are positive). Suppose there are numbers `a_t`, all non-zero, and `c` with

    sum over t in Q of a_t u[t, s] = c    at every joint site s of Q.

Then the supremum of the objective is infinite, for both predictors.

Proof. Choose `b[Q]` with `a' b[Q] = c` and loadings for `Q` whose column space is the m - 1
dimensional space orthogonal to `a` (this needs `m - 1 <= K`). Keep any finite values for the other
species and set `sd_t = e` for t in `Q`. At a site that holds only part of `Q`, the limit covariance
at `e = 0` is positive definite, because a null vector would be a multiple of `a` with a zero entry,
and `a` has none. That site's term stays finite. At a joint site the limit covariance has the single
null direction `a`, the residual is orthogonal to it by the condition, the quadratic form stays
bounded and the determinant is of order `e^2`. Each joint site therefore adds `-log e`, so
`lc = -(number of joint sites) log e + O(1)`. Under `:shared`, take the same point. The site
log-posterior at its mode is at least its value at a score that reproduces the cells of `Q`, which is
`-(|Q in P_s|) log e + O(1)`, and the curvature matrix grows like `e^-2` in exactly
`rank(L[Q in P_s, :])` directions. The Laplace value of a joint site is again `-log e + O(1)`.

Result 2. The condition of Result 1 holds for some `Q` if and only if a block of species can be
reproduced exactly with a lost dimension: there are a set `T`, values `b[T]`, `L[T, :]` and scores
`z_s` with `u[t, s] = b_t + l_t' z_s` on every positive cell of `T`, and a site where the rows
`l_t`, t in `T` and positive there, are linearly dependent. (Take a smallest dependent set of rows at
that site. It has at most K + 1 rows, and its dependency is `a`.) An exact fit of one species by the
latent variables alone is therefore not enough: its marginal variance `|l_t|^2 + sd_t^2` stays
positive. What is needed is more exactly fitted species at one site than their loadings have rank.

## 3. What Result 1 means in counts

"Any values" below means the statement holds whatever the positive values are.

| K | Data | Supremum |
| --- | --- | --- |
| any | a species with one positive value (`n_t = 1`) | infinite, any values |
| any | a species whose positive values are all equal (`u` constant over `S_t`) | infinite |
| >= 1 | two species that are both positive at exactly one site | infinite, any values |
| >= 1 | two species that are both positive at exactly two sites | infinite, unless the two joint points differ in exactly one coordinate |
| >= 1 | two species with three or more joint sites | infinite only if the joint points lie exactly on one line that is parallel to neither axis |
| >= m - 1 | m species with exactly one joint site | infinite, any values |
| >= m - 1 | m species with 2 to m joint sites | infinite for values in general position |
| any | at least p' + 1 sites where all p' species with positive values are positive, not all in one hyperplane | finite (Section 6) |

The first two rows are `m = 1`. With `m = 1` and one joint site the condition reads `a u = c`, which
always holds. With one joint site and any m, take any `a` without zeros and `c = a' u`. With 2 to m
joint sites a hyperplane through the joint points always exists, and its normal has no zero entry
unless a coordinate axis lies in the span of the differences of the joint points.

Consequence for sparse data. With one sdlog per species and `K >= 1`, the supremum is infinite as
soon as two species share exactly one site. That is the usual state of a sparse table. In such data
the search often does run away (the report gives counts), but the condition itself says nothing
about whether a proper local maximum also exists.

## 4. One common sdlog

Now every sdlog goes to zero together, so every species with a positive value must be reproduced
exactly. The supremum is infinite when

- every species with positive values has all of them equal (take `L = 0`), any K; or
- at most K + 1 sites hold positive values and one of them holds more than K (choose K + 1 site
  scores that are affinely independent; each species is then interpolated exactly at its sites), any
  values; or, more generally,
- the whole table of positive cells can be reproduced with a lost dimension. A count that makes this
  possible for values in general position: remove, as long as possible, a site with at most K
  remaining positive cells or a species with at most K + 1; if every cell goes and some site held
  more than K positive cells, an exact fit exists. With `K = 2` and 15% occupancy this was the usual
  case in the simulations. A species with equal positive values needs no latent variable (zero
  loadings), so such species can be set aside before the count, and each of their sites is then a
  site with a lost dimension.

## 5. Result 3: a path that always rises (`:separate`)

Let species t have equal positive values, `u[t, s] = c` on `S_t`, and one sdlog per species. For any
parameter point move `(b_t - c, l_t, sd_t)` to `alpha (b_t - c, l_t, sd_t)` and leave the rest. Every
covariance that contains t becomes `D Sigma D` with `D = diag(1, .., alpha, .., 1)`, and the residual
becomes `D r`. The quadratic forms do not change and each determinant gains `alpha^2`, so

    loglik(alpha) = loglik(1) - n_t log(alpha)    exactly, for every starting point.

Hence the objective has no stationary point at all: the slope along this path is `-n_t`, never 0. In
the fitter's coordinates the gradient is at least `n_t / sqrt(1 + (b_t - c)^2 + |l_t|^2)` in size.
Any point returned for such data is a stopping point, not a maximum. The same identity holds for one
common sdlog when every species has equal positive values (move all species together; the gain is
the total number of positive cells).

Under `:shared` the identity fails, because `b_t` also sets the occurrence probability. The supremum
is still infinite (Result 1), but a stationary point can exist next to the rising path. Example with
`K = 0`: 80 sites, 5 positive values all equal to `exp(3)`. The profile in `b_t` (sdlog set to
`|3 - b_t|`) has a local maximum at `b_t = -2.53` with sdlog 5.53, then a local minimum, then rises
without limit as `b_t` goes to 3. The rising path is above the local maximum only for an sdlog below
5e-18: holding the predictor at 3 costs 210 log-likelihood units in the occurrence part, and each
e-fold of the sdlog gains 5. In general the stationary point solves `sd_t = c - b_t` and
`n pi(b_t) = n_t (1 + 1 / sd_t)`. It exists when the log values are far from the occurrence logit
of the species. When they are close there is none, and the search runs along the path.

## 6. What is exact and what is only sufficient

- `K = 0`: exact. One sdlog per species: infinite if and only if some species has equal positive
  values. One common sdlog: if and only if every species with positive values has.
- `K >= 1`: Result 1 is sufficient. It is not proved necessary. With zeros in the table an exact fit
  may exist only in a limit where loadings grow, and whether the gain wins there depends on counts.
  Under `:shared` such limits are penalised by the Bernoulli part, so the two predictors could differ
  there. They do not differ in Result 1.
- A finite supremum for both predictors, both dispersion modes and every K is guaranteed when at
  least p' + 1 sites hold all p' species that have positive values and these points do not lie in one
  hyperplane: the complete sites then force every covariance away from singular at an exponential
  rate, and the other sites gain only a power.
- A different case, not treated here: one species' sdlog goes to zero with a non-zero loading and no
  lost dimension (a Heywood case). The supremum is finite, it is not attained, and the gain per
  e-fold of the sdlog tends to 0. On a rising path of Result 1 the gain per e-fold is a whole number,
  at least 1.
- An infinite supremum does not make every returned point useless. Except for the one-species
  case under `:separate` (Section 5), a proper local maximum can exist beside the rising path, as
  in normal mixtures with free variances. Whether a given fit is at such a maximum or on the path
  can only be read from the fit.

## 7. Checked numerically

`delta_lognormal_marginal_loglik_laplace` (the function the fitter maximises) along the paths above,
sdlog from 1e-1 to 1e-8. Gain in log-likelihood per e-fold of 1/sdlog:

| Case | Expected | `:separate` | `:shared` |
| --- | --- | --- | --- |
| one species, 23, 19 and 16 equal values (K = 0, 1, 2) | 23, 19, 16 | 23.0000, 19.0000, 16.0000 | the same |
| one species, one positive value (K = 0, 1, 2) | 1 | 1.0000 | 1.0000 |
| two species, K = 1, one joint site | 1 | 1.0000 | 1.0000 |
| two species, K = 1, two joint sites | 2 | 2.0000 | 2.0000 |
| two species, K = 1, three or six joint sites | no path | falls to -2e14 and -5e15 | the same |
| three species, K = 2, one, two, three joint sites | 1, 2, 3 | 1.00, 2.00, 3.00 | 1.00, 2.00, 3.00 |
| three species, K = 2, four joint sites | no path | falls to -5e13 | the same |
| one sdlog, all species equal-valued, 84 cells | 84 | 84.0000 | 84.0000 |
| one sdlog, positives at K + 1 sites (K = 1 and 2) | 7 | 7.0000 | 7.0000 |

Under `:separate` the package value equals an independent closed form in 256-bit arithmetic to
7e-14. The identity of Section 5 holds to 4e-12 for `alpha` from 0.001 to 3; under `:shared` the
same quantity is off by 0.09 to 54.

## 8. What the fitter tests

Only the one-species case: `u` constant over `S_t`, `n_t >= 1` (with one common sdlog: every species
with positive values). Reasons:

- it is exact for `K = 0`, holds for every K, and needs no threshold beyond rounding. Values count
  as equal when `log y - offset` spreads by at most 1e-13. Exact equality is not enough: one rate
  times unequal effort, with the log effort as the offset, gives values that differ in their last
  digits (by up to 1.4e-14 in simulations). The maximum of such data is finite only because of
  that rounding, at an sdlog of 1e-14 or less;
- under `:separate` Result 3 shows that no returned point can be a maximum, so the flag is always
  right there;
- it names the species whose sdlog cannot be estimated.

Under `:shared` a stationary point can exist (Section 5), so the fit is reported only if the
objective still rises along the path of Section 5 at the estimate: the gain in log-likelihood per
unit of `-log(alpha)` along `(b_t - c, l_t, sd_t) -> alpha (b_t - c, l_t, sd_t)` is at least half of
`n_t`. Far along the path this gain tends to `n_t`; at a stationary point it is 0. The slope in
`log sd_t` alone (the quantity read by PR 1864 and draft PR 2014) is `n_t (1 - (c - b_t)^2 / sd_t^2)`
for `K = 0`, which is 0 wherever `sd_t` is at its best value for the current `b_t`, on the rising
path as well; the slope along the path does not depend on that.

The slope cannot be read at the end of the number range. Below `sqrt(floatmin)` = 1.5e-154 the
square of the sdlog is not a normal floating-point number, at 7.5e-155 its reciprocal overflows,
and near 1e-321 a step of 0.001 in the logarithm no longer changes the sdlog, so the two objective
values are equal and their difference is 0. A search gets there only by rising along the path for
more than 350 e-folds; a flat direction does not carry it that far (the smallest sdlog of a
stationary `:shared` fit in the simulations was 8.5e-11). Under `:shared` a species whose sdlog is
below 1.5e-154 is therefore reported without the slope. One simulated fit (`K = 0`) had ended
there, with an sdlog of 1.5e-323, a log-likelihood of 9838.8 and `converged = true`.

The check reads the objective at two points beside the estimate. In the fitter this has to happen
before the estimates are unpacked: the objective closure assigns to local names that the fitter
also uses for the estimates (`sd`, `b`, the loadings), so a call made afterwards changes what is
returned.

The pair and group conditions of Section 3 are not tested. They hold for most sparse tables, and a
data-only flag would then mark most sparse fits. Catching those run-aways needs evidence from the
fit itself; Section 6 gives the quantity to read (the summed slope in the log sdlogs that went small
is a whole number of at least 1 on a rising path and tends to 0 in a Heywood case).

## 9. Other families

The argument uses only that the density at its centre grows without limit as the scale shrinks.

- Lognormal and per-species Gaussian (complete tables): every site is a joint site, so Result 1
  needs an exact linear relation among at most K + 1 species over all n sites, for example a constant
  species, two species on one line (the same trait in two units), or `n <= K + 1`. With one common
  variance the supremum is infinite exactly when the centred table has rank at most K and below p
  (Tipping and Bishop 1999).
- Delta-Gamma: the same conditions with the shape going to infinity; the gain is half a unit per
  lost dimension per e-fold of the shape. The delta-Gamma data of #1143 have two species that share
  exactly one site.
- Ordered beta (one precision for all species): the same as Section 4 with `u = logit y` on the
  interior cells and the precision going to infinity. Interior values that are equal within each
  species are enough; they need not be equal across species, which is the case PR 1597 tests.
