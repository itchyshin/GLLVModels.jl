# Why the phylogenetic Gaussian fit has local optima, and a cheap search for the better mode

22 Dec 2026. Refs #2067, #1649, #1179. Applies to `fit_gaussian_gllvm(...; has_phy_unique = true)`.

This note gives the mathematics behind the mode search in
`src/phy_unique_modes.jl`, which `_fit_gaussian_gllvm_exact` calls after its
other restarts. Sections 1 to 3 were written before the code and the tests.
Section 3 was corrected twice and sections 4 to 6 were added after
measurements; what changed is said where it changed.

## 1. The model and its likelihood

Rows are traits `t = 1..p`, columns are sites `s = 1..n`.

```
y_s = X_s β + Λ z_s + u + ε_s,   z_s ~ N(0, I_K),   ε_s ~ N(0, σ² I_p),
u = σ_phy .* φ,                  φ ~ N(0, S),       S = Σ_phy.
```

`u` is drawn once and shared by all sites. Write `Ψ = Λ Λ' + σ² I` for the
covariance of one site given `u` (with `has_diag` the extra variances sit on
its diagonal, with `K_W > 0` the second loading block is added),
`D = diag(σ_phy)` and `B = D S D = (σ_phy σ_phy') .* S`.

Let `r_s = y_s - X_s β`, `m = mean_s r_s` and `W = Σ_s (r_s - m)(r_s - m)'`.
An orthogonal rotation of the sites (first axis `1/√n`) splits the data into
`√n m ~ N(0, Ψ + n B)` and `n - 1` independent `N(0, Ψ)` columns with scatter
`W`. So

```
-2 ℓ = np log 2π + (n - 1) logdet Ψ + tr(Ψ⁻¹ W)                 (within sites)
                 + logdet(Ψ + n B) + n m' (Ψ + n B)⁻¹ m.         (trait means)   (1)
```

This is the form `gaussian_profile_nll` already computes. In the fitter's
units (`Ψ = σ² Ã`, `σ_phy = σ ρ`, `σ²` profiled out) and with
`C(ρ) = Ã + n (ρ ρ') .* S`:

```
-2 ℓ_profile = np (log 2π + 1 - log np) + (n - 1) logdet Ã + g(ρ, β),
g(ρ, β) = np log( Q_W(β) + n m(β)' C(ρ)⁻¹ m(β) ) + logdet C(ρ),                (2)
m(β) = ȳ - X̄ β,     Q_W(β) = tr(Ã⁻¹ W(β)) = a0 - 2 β'a1 + β'A2 β.
```

`ȳ` and `X̄` are the site means of `y` and `X`; `a0`, `a1` and `A2` are the
`Ã⁻¹` inner products of the site-centred `y` and `X`. With `K_phy > 0` the
term `n (L_phy L_phy') .* S` is added to `Ã` inside `C` and nothing else
changes. **At a fixed site covariance `Ã` the scales `ρ` and the fixed effects
`β` enter the likelihood only through `g`, a function of `p × p` matrices.**
The test file checks (2) against `gaussian_profile_nll` for five model shapes.

## 2. Why there are local optima

**One observation.** The `p` signed scales `σ_phy` enter (1) only through the
last two terms, the density of the single vector `√n m`. The `n - 1` within-site
columns carry no information on them. So `p` parameters are fitted to one
`p`-vector, through the product form `D S D`.

**One optimum per sign pattern when the signal is strong.** If `n B`
dominates `Ψ`, the trait-mean part becomes, with `a = m ./ σ_phy` (the value
of `φ` that the scales imply),

```
f(a) = a' S⁻¹ a - 2 Σ_t log|a_t| + const.                                      (3)
```

In each orthant of `a` this is strictly convex and tends to `+∞` on the
orthant's boundary (`a_t → 0`, that is `σ_phy,t → ±∞`) and at `a_t → ±∞`
(`σ_phy,t → 0`). Each of the `2^p` orthants therefore holds exactly one
local optimum, where

```
a .* (S⁻¹ a) = 1,       f = p - 2 Σ_t log|a_t| + const.                        (4)
```

When `S` links all traits that is `2^(p-1)` different fits up to the global
flip, in general with different likelihoods, separated by barriers at
`σ_phy,t = 0`. When `S` has zero blocks (two independent trees, and every tree
covariance from `sigma_phy_dense`, which drops the root edge) the traits of one
block can flip together without a change in `B`, so `b` blocks leave `2^(p-b)`
different likelihoods. For the pattern `s` the solution is `a = s .* v_s`, where
`v_s > 0` solves (4) for `s s' .* S` (`_phy_unique_mean_scale`).

**Finite barriers otherwise.** With `Ψ` present the barrier at `σ_phy,t = 0`
is finite, but along one coordinate the likelihood is still a double well.
Fix all scales but `ρ_t` and let `C₀` be `C` at `ρ_t = 0`, `b = S[:, t] .* ρ`
with `b_t = 0`. Then `C = C₀ + n ρ_t (e_t b' + b e_t') + n ρ_t² S_tt e_t e_t'`
is a rank-two change, and with

```
α = (C₀⁻¹)_tt,  β = (C₀⁻¹ b)_t,  γ = b' C₀⁻¹ b,  w₁ = (C₀⁻¹ m)_t,  w₂ = b' C₀⁻¹ m,  c₀ = m' C₀⁻¹ m,
q(ρ_t) = 1 + 2nβ ρ_t + n (S_tt α - n (αγ - β²)) ρ_t²                      (= det C / det C₀),
T(ρ_t) = (Q_W + n c₀) q(ρ_t) - n² (2 w₁ w₂ ρ_t + κ ρ_t²),
κ = (S_tt - nγ) w₁² + 2nβ w₁ w₂ - nα w₂²,
```

the function (2) along that coordinate is

```
g = np log T(ρ_t) - (np - 1) log q(ρ_t) + logdet C₀.                         (5)
```

`T` and `q` are positive quadratics. Setting the derivative to zero gives
`np T' q - (np - 1) q' T = 0`, a cubic in `ρ_t`: at most two local minima, with
a maximum between them. They are almost always on either side of zero; with site
factors both can be on one side (131 of 211,602 coordinates with two minima in
random draws). Which well is deeper is decided by the terms linear in `ρ_t`, that
is by the other traits through `b`. A gradient method started in the shallower
well stays there.

So the surface is that of `p` coupled double wells. The code before this
change moves between wells only by negating one `ρ_t` at its current size and
comparing likelihoods. That misses a better well whose optimum has a different
size (the trial point then looks worse than the current one), and every move
that needs more than one sign to change.

## 3. Which sign pattern is best

**Strong signal, no negative entry in `S`.** Write (3) in `w = 1 ./ |a|`: the
optimum of pattern `s` is `2p - h(s)` with
`h(s) = min over w > 0 of  w' (s s' .* S) w - 2 Σ log w_t`. For `w > 0` and
`S_ij ≥ 0`, `w' (s s' .* S) w ≤ w' S w`, so

```
h(s) ≤ h(1):   the pattern sign(σ_phy) = sign(m) is best, up to a flip of all
               traits of one block of S.                                        (6)
```

**Any noise level, diagonal site covariance, `S⁻¹` without positive
off-diagonal entries.** The Brownian covariance of a rooted tree whose tips
all have a positive terminal branch is of this kind. It is a strictly
ultrametric matrix (no negative entry, `S_ij ≥ min(S_ik, S_kj)` and
`S_ii > S_ik`), and the inverse of a strictly ultrametric matrix is a Stieltjes
matrix (Martínez, Michon and San Martín 1994; Nabben and Varga 1994). The
property is kept when a constant is added to every entry (a shared root edge),
when independent trees are put side by side, and it holds for compound
symmetry. The test file checks it for two trees, and section 6 for the
matrices of the measurement sets. When two tips are at zero distance `S` is
singular; the statement below then holds as the limit of `S + εI`, which is
strictly ultrametric for every `ε > 0`.

Let `Ã` be diagonal. For sizes `a = |ρ|` and signs `s`, `C_s = D_s C_1 D_s`,
so `logdet C_s` does not depend on `s`, and by the Woodbury identity

```
m' C_s⁻¹ m = m' Ã⁻¹ m - (s .* m .* w)' M⁻¹ (s .* m .* w),
w = a ./ diag(Ã),   M = S⁻¹ / n + diag(a² ./ diag(Ã)).                          (7)
```

`M` is symmetric positive definite with non-positive off-diagonal entries, so
`M⁻¹` has no negative entry, and the quadratic form is largest when all
`s_t m_t` share one sign. **For every `ρ`, giving each scale the sign of its
trait mean does not raise `g`.** The best fit has `sign(σ_phy) = sign(m)`.

**With latent factors.** Now `Ã = I + L L'`. Condition on the mean factor
score `z̄ ~ N(0, I_K / n)`: given `z̄` the noise in `m - σ L z̄` is diagonal and
(7) gives the best signs `sign(m - σ L z̄)`. The natural candidates are

```
P = { sign(m - σ L z) : z in R^K },
```

the cells of `p` hyperplanes in `R^K`. A trait mean that the site factors can
explain is no evidence about the sign of that trait's phylogenetic scale. A
mean score is `N(0, 1/n)`, so only cells near `z = 0` are plausible.

**With fixed effects.** `m(β) = ȳ - X̄ β` moves with `β`. With an intercept
(`X̄ = 1`) the patterns `sign(ȳ - β)` for different `β` are the modes: a fit
that stopped at one intercept with a mixed pattern can be beaten by another
intercept with a pattern that fits `S` better. In the first measurements the
better mode of the tree data sets with an intercept was of this kind (data set
82: intercept 3.253 at the fit, 2.241 at the better mode).

**`S` with negative entries.** In (3) the data do not appear: the best orthant
of `a` is a property of `S` alone, the `s` with the largest `h(s)`. It is
`s = 1` when `S` has no negative entry, by (6), and `s` itself when `S` is a
tree covariance with the signs of some traits turned. In general it is a
combinatorial problem; the sign patterns of the leading eigenvectors of `S`
are cheap candidates, and single flips that raise `h` improve one of them.

**Correction after the first measurements: a descent can stop early.** Data
set 49 of the confirmation set (tree, 12 traits, 120 sites) has an `S` with only
two distinct tips (two groups of identical tips, rank 2), so (4), which needs
`S⁻¹`, does not describe its optimum. In the pattern `sign(m)` its `g` has one
minimum, 0.284 log-likelihood units better than the fit, with scales 2.3 to 2.6
times the sizes of (4) and `m ./ σ_phy` almost the same number for every trait
(one common draw of the tree's shared component). It lies in a long narrow
valley. The coordinate moves of section 4 started at the sizes of (4) are still
0.32 units worse than the fit after their 30 cycles, with a gradient of norm
0.6, and 0.265 better after 10,000 cycles. Newton steps with exact derivatives
reach the minimum from every size between 1/8 and 4. So the size of a start
matters to the descent and is searched too. It is the only fit in the
measurements that the sizes changed; with 0.001 added to the diagonal of its
`S` the fit needs no search. (This note first read the early stop as a second
minimum in the same pattern.)

**More than one minimum within one pattern.** Sections 2 and 3 count one optimum
per sign pattern. That holds in the limit (3) only. The minima of `g` at the
fitted site covariance were counted on 357 simulated data sets with 4 to 7
traits, by Newton steps from every sign pattern at seven sizes. 121 of them have
a pattern with two or more minima: 119 of the 289 with fixed effects, where the
minima of one pattern mostly differ in `β`, and 2 of the 68 without.

**Second correction: modes that differ in the site covariance.** Everything
above holds the site covariance fixed. A fit can also explain some trait means
with the site factors, as one large mean score, where another fit explains
them with the phylogenetic draw. Its loadings are then bent towards those
means, and at these loadings the other assignment looks worse than it is.
Data set 2414 of the fresh set (6 traits, 12 sites, two factors, an intercept)
is of this kind. At its fitted site covariance all 32 sign patterns, each at 13
sizes, descend to two points only: the fit, and one that is worse than the fit
by 0.125 log-likelihood units. The optimiser started from that worse point,
with the site covariance free again, ends 0.882 log-likelihood units better
than the fit, at the value gllvmTMB reports.

The within-site scatter `W` is free of this: its distribution does not depend
on `u`, and it does not change when a constant is added to a trait. A PPCA of
`W` gives loadings that are the same whichever mode the fit is in, as long as no
covariate varies between the sites. With such a covariate `W` is computed from
`y - Xβ̂` and moves with the fitted slope. At that site covariance the search of
section 4 finds, for data set 2414, a point that is better than the fit by 0.869
log-likelihood units. So the search is run at two site covariances.

## 4. The search

The scales can be searched at a fixed site covariance at almost no cost,
because (2) needs only `p × p` algebra and no pass over the data.

1. **Reduce.** At the fitted parameters form `Ã`, `ȳ`, `X̄`, `a0`, `a1`, `A2`
   once (`_phy_between`).
2. **Sign patterns of `S`.** One pattern, `s = 1`, when `S` has no negative
   entry. Otherwise also the sign patterns of the four leading eigenvectors of
   `S` and the pattern reached from the first of them by single flips that
   raise `h` (at most 20 flips), each with its own sizes `v_s`.
3. **Starts.** Every start is a closed form `ρ = s .* x ./ (σ v_s)`: the sizes
   of (4) for a vector `x` of trait means, in the sign pattern of `x` turned by
   `s`. For each pattern `s`:
   - `x = m(β̂)`: the pattern `sign(m)` of (6) and (7).
   - For each fixed-effect column `j` with site means `d = X̄[:, j]`:
     `x = m - c d` at `β̂_j + c`, one start for each sign pattern met as `c`
     runs over the line (at most `p` new ones).
   - For each site-factor column `d = Λ[:, k]`: `x = m - c d`, one start for
     each pattern with `|c| < 4 / √n` (four standard deviations of a mean
     score).
4. **Size.** `g` is evaluated at 13 multiples of each start, from 1/8 to 8, and
   a descent starts from every local minimum of that list.
5. **Descent.** For each trait in turn solve the cubic of (5), evaluate (5) at
   its real roots and move `ρ_t` to the best one. Each move is the global
   minimum along its coordinate, so it crosses the barrier at zero when the
   other well is deeper, at the right size. After each pass `β` is set to its
   generalised least squares value at the new `ρ`. `g` never increases. The
   inverse of `C` is carried through the pass by rank-two updates, `O(p²)` per
   coordinate.

   The passes converge linearly, and slowly when `S` is strongly correlated:
   100 passes were often not enough in the measurements. So one cycle is two
   passes, then one extrapolated point along their common direction (the
   squared extrapolation of Varadhan and Roland 2008, as in
   `src/em_squarem.jl`) with one more pass from it. The extrapolated point is
   kept only when it lowers `g`. A descent stops when a cycle lowers `g` by
   less than `1e-9 (1 + |g|)`, or after 30 cycles.
6. **Turns, for `S` with negative entries only.** From the best point so far
   (the fit, when no start reached a lower `g`) turn the sign of one trait, or
   of the traits of one of the extra sign patterns, and descend. The best such
   move is taken and the round repeated while `g` falls, at most three times.
7. **Test, then restart.** The lowest point found is written into a copy of
   the fitted parameters. Because the two differ only in `ρ` and `β`, a lower
   `g` is a lower negative log-likelihood, and the fitter checks that on the
   full likelihood. Only then does the optimiser restart from it, and the
   result is kept only if it ends lower. After an accepted restart the sign
   flips and the search run again, at most 5 times.
8. **Second site covariance.** When steps 1 to 7 find nothing at the fitted
   site covariance, they are run once more with the loadings of the site
   factors replaced by the PPCA loadings of the within-site scatter of
   `y - Xβ̂` (`_phy_unique_within_params`). The point found is tested against
   the fitted optimum on the full likelihood, as in step 7.

No descent is dropped before step 5 stops it. An earlier version ranked the
descents after two cycles and finished only the three lowest; on the fresh set
that rule dropped a start whose descent ends at a lower `g` than the fit in at
least two data sets (1816 and 1333), so it was taken out.

A fit already in the best mode found pays the two searches and is returned
unchanged, bit for bit. When a covariance cannot be factorised during the search
or its restart (data with almost no noise, or a `Σ_phy` that is not positive
definite), the fit in hand is returned.

## 5. What this does not do

- It does not prove global optimality. The site covariance is held at one of
  two values during the search, and the patterns tried are those of section 3
  plus what the coordinate moves reach. A better mode whose `g` is not lower
  than the fit's at either site covariance is not found.
- For `S` with negative entries the candidates are a heuristic for a
  combinatorial problem. The measurements show the largest remaining shortfall
  there.
- The shifts of step 3 move one fixed effect at a time from `β̂`. A better mode
  that needs two of them to move together can be missed.
- For `S` without a negative entry only `s = 1` is tried. Statement (7) covers
  the `S` whose inverse has no positive off-diagonal entry. A kernel or a
  pedigree can break that condition, and then a mixed pattern can be better.
- With `has_diag` a fit can also stop at a local optimum of the site covariance,
  which this search holds fixed.
- It finds a higher likelihood, not estimates that are nearer to the truth. With
  one draw for all sites the data say little about the scales. On the 470 of 1385
  simulated fits that the search raised in the review, the covariance
  `(σ_phy σ_phy') .* S` came nearer to the simulated one in 256 and moved away
  from it in 214 (median relative error 0.96 before and 0.95 after), and the
  scales came nearer in 210 and moved away in 260 (0.72 and 0.74).
- Fits with `X_lv` take another path and are not searched.

## 6. Checks of the statements above

- (2), (5), (6), (7), the rank-two bookkeeping of the descent and its
  stationary end point: `test/auto/test_phy_unique_modes.jl`.
- Inverse of a tree covariance. In the fresh measurement set (377 trees, 248
  trees with unequal tips, 248 trees with a root edge, 124 pairs of independent
  trees, 124 compound-symmetry matrices) no inverse has a positive
  off-diagonal entry: 1121 of 1121. In the confirmation set the same holds for
  its 40 compound-symmetry matrices and its 80 trees without a root edge. Its
  other 80 tree matrices have coinciding tips: with rows compared to 10
  decimals none has all tips distinct (1 to 9 distinct tips among 10 to 20
  traits, a single distinct tip in 32 of them), and a Cholesky factorisation
  fails for 79 of the 80. The statement of section 3 holds for them as the
  limit described there.
- The measurements of the fits are in
  `docs/dev-log/after-task/2026-12-22-phy-unique-mode-search.md`.

## References

- Martínez, S., Michon, G. and San Martín, J. (1994). Inverse of strictly
  ultrametric matrices are of Stieltjes type. SIAM Journal on Matrix Analysis
  and Applications 15, 98-106.
- Nabben, R. and Varga, R. S. (1994). A linear algebra proof that the inverse
  of a strictly ultrametric matrix is a strictly diagonally dominant Stieltjes
  matrix. SIAM Journal on Matrix Analysis and Applications 15, 107-113.
- Varadhan, R. and Roland, C. (2008). Simple and globally convergent methods
  for accelerating the convergence of any EM algorithm. Scandinavian Journal
  of Statistics 35, 335-353.
