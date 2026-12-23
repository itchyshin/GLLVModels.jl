# `fit_gaussian_mi_fiml`: changes of units, and the standard units used inside the fitter

Date: 2026-12-22. Refs #1649, #1970, #2070.

## Model

Site `s` has responses `y_s` (length `p`), one predictor `x_s` and a row `z_s` of `q`
auxiliary covariates. The packed parameter vector is
`θ = (a, b, μ, γ, log σ_x, log σ_ε, vec Λ)`.

```text
x_s | z_s  ~  N(μ + z_s'γ, σ_x²)
y_s | x_s  ~  N(a + b x_s 1, ΛΛ' + σ_ε² I)
```

`ℓ(θ; y, x, Z)` is the observed-data log-likelihood. A site with `x_s` observed
contributes the density of its observed responses given `x_s`, plus the density of `x_s`.
A site with `x_s` missing contributes the marginal density of its observed responses,
with mean `a + b (μ + z_s'γ) 1` and covariance `ΛΛ' + σ_ε² I + b² σ_x² 11'`.
`n_x` is the number of sites with `x` observed and `N_y` the number of observed response
cells, both counted over the sites the fit keeps.

## Changes of units

A change of units is

```text
x* = α + c x        (c ≠ 0)
y*_t = d_t + e y_t  (e ≠ 0, one scale for all traits, one shift per trait)
z* = h + G'z        (G invertible, q × q)
```

One scale `e` serves all traits because `b` and `σ_ε` are shared by the traits. Define
`θ* = T(θ)` by

```text
b*   = (e / c) b
a*   = d + e a − α b* 1
Λ*   = e Λ                σ_ε* = |e| σ_ε
γ*   = c G⁻¹ γ
μ*   = α + c μ − h'γ*     σ_x* = |c| σ_x
```

**Identity.** For every `θ` and every data set,

```text
ℓ(T(θ); y*, x*, Z*) = ℓ(θ; y, x, Z) − n_x log|c| − N_y log|e|.
```

Proof. Under `T` the mean of `x*_s` is `α + c (μ + z_s'γ)` and its variance is `c² σ_x²`.
The mean of `y*_s` given `x*_s` is `d + e (a + b x_s 1)`, because
`a* + b* x*_s 1 = d + e a − α b* 1 + b* (α + c x_s) 1`. With `x_s` missing, the marginal
mean is `d + e (a + b (μ + z_s'γ) 1)` by the same step. Both covariances are multiplied
by `e²`. So each term is the density of an affine image of a Gaussian variable: each
observed `x` gives a factor `1/|c|` and each observed response cell a factor `1/|e|`.
A subset of the traits of a site is treated the same way, so missing responses change
only `N_y`.

## What follows

1. The maximum moves with the data: `θ̂* = T(θ̂)` and
   `ℓ̂* = ℓ̂ − n_x log|c| − N_y log|e|`.
2. `T` is affine in the packed vector, `θ* = J θ + k` with `J` constant (the two log SDs
   are shifted by `log|c|` and `log|e|`). So the Hessian of `−ℓ` obeys `H* = J⁻ᵀ H J⁻¹` at
   every `θ`, and the inverse observed information obeys `V* = J V J'`. Examples:
   `se(b*) = |e/c| se(b)`, `se(log σ_x*) = se(log σ_x)`.
3. The conditional mean of a missing `x_s` moves as `x` does:
   `E*[x*_s | y*] = α + c E[x_s | y]`. Its conditional SD is multiplied by `|c|`. The
   standard error that adds parameter uncertainty, `sqrt(v + g'Vg)` with `g` the gradient
   of the conditional mean, is also multiplied by `|c|`, because `g* = c J⁻ᵀ g`.
4. Rotating `Λ` (two or more latent axes), or changing the sign of a column, changes
   neither `ℓ` nor any quantity above. `Λ` itself is fixed only up to that rotation.

## Standard units inside the fitter

The likelihood is the same function in any units, but L-BFGS is not: its first step, its
stopping rule (`g_tol` on the largest gradient entry) and the floors in the start values
are absolute numbers. The fitter therefore maximises in standard units and maps back.

```text
m_x, s_x   mean and SD of the observed x
ȳ_t        mean of the observed cells of trait t
s_y        root mean square of y about per-trait least-squares lines on x with one common
           slope, over the cells whose x is observed
z̄_j, s_j   mean and SD of column j of Z
x~ = (x − m_x) / s_x,   y~_t = (y_t − ȳ_t) / s_y,   z~_j = (z_j − z̄_j) / s_j
```

`s_y` is a residual spread, not the total spread of `y`. With a strong slope the two differ
by a large factor. In the units of the total spread the residual SD and the loadings are
then small numbers, of the size of the floors in the start values (`1e-2` on a variance),
which is the likely reason for what was measured: on 149 simulated data sets with slope
`b = 10` (5 to 67 residual SDs of `y` per SD of `x`), scaling by the total spread needed
1.50 times the objective calls of the old code, and up to 5.19 times for one data set.
Scaling by the residual spread needed 0.74 times on the same data sets, and at most 1.44
times. Both scales ended on the same maximum in each of those data sets. On 160 data sets
with slopes 30, -100 and 1000 they did not: in ordinary units the total spread converged
at the maximum in 114, the residual spread in 151 and the old code in 147, and the total
spread reported convergence below the maximum in 14, the other two in none.

A scale is set to 1 when it cannot be used: the SD is not finite, or it is no larger than
the rounding error of the mean (`64 eps` times the largest absolute value). The second
case covers a constant column, whose computed SD is 0 or about `1e-17`. That variable is
then only centred. `s_y` first falls back on the total spread of the centred cells, for
data that lie on their lines to rounding error or have no cell with both `y` and `x`
observed. With `θ~` the maximum in standard units, the reported values are `T⁻¹(θ~)`:

```text
b   = (s_y / s_x) b~
a_t = ȳ_t + s_y a~_t − b m_x
Λ   = s_y Λ~                    σ_ε = s_y σ_ε~
γ_j = (s_x / s_j) γ~_j
μ   = m_x + s_x μ~ − Σ_j z̄_j γ_j        σ_x = s_x σ_x~
x̂_s = m_x + s_x x̂~_s   (missing x; an observed x is returned as given)
ℓ̂   = ℓ̂~ − n_x log s_x − N_y log s_y
V   = A V~ A',  where θ = A θ~ + k is the map above written for the packed vector
```

The standardising constants are themselves moved by a change of units in the same way as
the data. For a shift and a positive scale of each variable (`c > 0`, `e > 0`, `G`
diagonal with positive entries) the standard-unit data are therefore the same in any
units up to rounding. So are the path of the optimiser and the reported fit, unless the
rounding is amplified (last section). A
negative scale changes the sign of that standard-unit variable and mirrors the path. A
`G` that mixes the columns of `Z` gives other standard-unit columns: the likelihood
surface is still the same one, the path over it is not. The map back is exact; the
rounding it adds is a few units in the last place of each reported number, except that
`a` and `μ` are differences and carry an absolute error of that size relative to
`|ȳ_t| + |b m_x|` and `|m_x| + Σ_j |z̄_j γ_j|`.

`g_tol` now applies to the gradient in standard units.

## What standard units do not give

**Several local maxima.** The likelihood can have more than one local maximum. In 5 of
1,400 simulated data sets two were found by comparing codes and units, 0.005 to 0.6
log-likelihood units apart; all five had missing responses and 30 or 50 sites. Random
starts found 3 more such data sets. The fitter is a local optimiser with one start, so it
ends on one of them. A change of units now reaches the optimiser only as rounding, and in
those five data sets it ended on the same one in every set of units tried. The old code
ended on one or the other depending on the units. This is not a rule: in one data set of
a second simulation (10 traits, 120 sites, `K = 3` fitted to data made with one latent
axis) the two maxima are 1.44 apart, and over 201 sets of units the new code ended 108
times on the higher one and 93 times on the lower, always with `converged = true`. On such
data the new fit in ordinary units can differ from the old one by more than optimiser
tolerance: in the first five data sets it was the same lower maximum three times, the
higher one once where the old code gave the lower, and the lower one once where the old
code gave the higher.

**Runs that do not finish.** Standard units also do not make the optimiser finish. With a
slope of 1000 (500 to 6,667 residual SDs of `y` per SD of `x`) L-BFGS stalled in some data
sets, in the old code and in the new: of 42 such data sets the old code converged at the
maximum in 29 and the new code in 33, in ordinary units. A run that stalls is sensitive to
rounding, so its result is not the same in all units: the new fit differed between units
in 6 of the 42 data sets, and 1 of 636 refits reported convergence 822 log-likelihood
units below the maximum. At the stuck points one latent axis has taken a huge variance to
stand in for the missing `x` (leading eigenvalue of `ΛΛ'` of 4e4 to 2e7). They are not
maxima: one restart of L-BFGS from each of 7 such points gained 109 to 822 units. With
slopes of 30 and -100 (up to 667 residual SDs) none of this was seen: 1,822 of 1,822
refits in other units converged at the maximum.

Traits on very different scales have the same effect, because one scale serves all traits.
In 100 simulated data sets with traits multiplied by factors between 0.03 and 32, fitted
in the units given, the new code ended lower than the old one in 5 (by 1,337, 1,145, 21.8,
2.9 and 0.007), higher in 3 (by at most 0.03) and on the same value in 92. In those 5
neither code reported convergence, and the old code had stopped 5.4 and 0.2 below the best
maximum in two and at it in three. The new fit changed between units in 7 of the 100, and
in one of these a refit 14.5 too low reported convergence. The loadings start from the
total spread of `y`, which holds the slope on `x` as well as the latent axes. When they
were started from the spread about the lines on `x`, none of the 5 ended lower than the
old code by more than 5e-06. That start is not part of this change. More `iterations` also
help: with 10,000 the new code came within 3e-04 of the best maximum in all 5.

**No maximum.** Let `m` be the number of sites with `x` and all `p` responses observed.
With `K = p − 1` the likelihood has no upper bound when `1 ≤ m ≤ p + 1`. The `m` equations
`v'y_s + c + d x_s = 0` in the `p + 2` unknowns `(v, c, d)` then have a solution other
than zero. Take `b = −d / (v'1)`, `a` with `v'a = −c`, and `Λ` with columns that span the
space orthogonal to `v`. As `σ_ε → 0` each of the `m` sites adds `log(1/σ_ε)` to `ℓ`, and
the other sites stay bounded: a site with a missing response has at most `K` observed
ones, and at a site with `x` missing the variance along `v` is at least `b² σ_x² (v'1)²`.
This held in 19 of 1,344 simulated data sets with `K < p`. In 13 of them both codes
reported `converged = true` with `σ_ε` near 0, at a point that moved by 4 to 25
log-likelihood units under changes of scale of 0.1 percent. With one latent axis fewer,
possible in 11 of the 13, both codes gave one stable result.

The likelihood also has no maximum when the observed `x` are constant or an exact linear
function of `Z`, whatever `K` is: each of the `n_x` sites adds `log(1/σ_x)` as `σ_x → 0`.
Old and new code then stop at an arbitrary point, sometimes with `converged = true`, and
that point changes with the units.

**`K = p`, so also one trait.** A covariance matrix whose smallest eigenvalue is above
`σ_ε²` can be written as `ΛΛ' + σ_ε² I` for every smaller `σ_ε` too. The data then fix the
sum but not its two parts, and `ℓ` is flat in `σ_ε`. The reported `σ_ε` and `Λ` depend on
the start values, so they differ from the old code's, and rounding can change them between
units. `ΛΛ' + σ_ε² I`, `a`, `b`, `μ`, `γ`, `σ_x`, the imputed `x` and `ℓ̂` do not depend on
that choice. The optimiser can also fail along the flat direction, in both codes. In 600
simulated data sets with `K = p` of 1, 2 or 4 and complete `y` it stopped with a
line-search error in 97 with the old code and in 101 with the new. In 360 with one trait
and missing `y` an absurd log-likelihood (up to 1e195) was reported with
`converged = true` in 17 with the old code and in 10 with the new.

**Columns of `Z` that repeat each other or the intercept,** for example one dummy for
every level of a factor. Only the values `μ + z_s'γ` are then fixed, not `μ` and `γ`. The
start decides which of the equivalent pairs is reported, and the start is now taken in
standard units, so `μ` and `γ` can differ from the old code's. All other quantities agree.
