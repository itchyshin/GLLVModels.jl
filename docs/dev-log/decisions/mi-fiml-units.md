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
run stalls and the rounding is amplified (last section). A
negative scale changes the sign of that standard-unit variable and mirrors the path. A
`G` that mixes the columns of `Z` gives other standard-unit columns: the likelihood
surface is still the same one, the path over it is not. The map back is exact; the
rounding it adds is a few units in the last place of each reported number, except that
`a` and `μ` are differences and carry an absolute error of that size relative to
`|ȳ_t| + |b m_x|` and `|m_x| + Σ_j |z̄_j γ_j|`.

`g_tol` now applies to the gradient in standard units.

## What standard units do not give

The likelihood can have more than one local maximum. In 5 of 1,400 simulated data sets
two were found, 0.005 to 0.6 log-likelihood units apart; all five had missing responses
and 30 or 50 sites. The fitter is a local optimiser with one start, so it ends on one of
them. In standard units it ends on the same one whatever the units of the data. The old
code ended on one or the other depending on the units. On such data the new fit in
ordinary units can therefore differ from the old one by more than optimiser tolerance:
in those five data sets it was the same lower maximum three times, the higher one once
where the old code gave the lower, and the lower one once where the old code gave the
higher.

Standard units also do not make the optimiser finish. With a slope of 1000 (500 to 6,667
residual SDs of `y` per SD of `x`) L-BFGS stalled in some data sets, in the old code and
in the new: of 42 such data sets the old code converged at the maximum in 29 and the new
code in 33, in ordinary units. A run that stalls is sensitive to rounding, so its result
is not the same in all units: the new fit differed between units in 6 of the 42 data
sets, and 1 of 636 refits reported convergence 822 log-likelihood units below the
maximum. At the stuck points one latent axis has taken a huge variance to stand in for
the missing `x` (leading eigenvalue of `ΛΛ'` of 4e4 to 2e7). They are not maxima: one
restart of L-BFGS from each of 7 such points gained 109 to 822 units. With slopes of 30
and -100 (up to 667 residual SDs) none of this was seen: 1,822 of 1,822 refits in other
units converged at the maximum.
