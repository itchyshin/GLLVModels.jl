# One shared rule for `converged`: is the stopping point a real optimum?

**Status:** maths note, written before the code (22 Dec 2026). refs #505, #485, #1632, #1623.
The rule is in `src/fit_verdict.jl` (`_fit_stationarity`, `_fit_verdict(res, objective)`).
Revised the same day after the main measurement: `eta` went from `1e-4` to `1e-3` (section 3),
and the list of fitters that use the rule is at the end.

## The defect

`Optim.converged(res)` is `x_converged || f_converged || g_converged`. Most fitters set only
`g_tol`, so the x and f tolerances are zero. A line search that cannot move (`x` unchanged) or
that moves without lowering the objective twice in a row (`f` unchanged) then counts as
convergence, whatever the gradient is. `_fit_verdict(res)` passes that flag on.

A plain gradient bound does not repair it. `|g| <= g_tol` fails healthy fits, and
`|g| <= c * |nll|` depends on the units of the data and on additive constants in `nll`.
#502 tried a gradient rule in `_fit_verdict` and withdrew it for that reason.

## Notation

`f(x)` is the objective that the fitter minimises (a negative log-likelihood, possibly
penalised), `x` the stopping point, `g` its gradient and `H` its Hessian there. The computer
returns `f(x) + e` with `|e| <= eps_f`. `u = 2.2e-16`.

## 1. What a small gradient means: the attainable decrease

Near `x`, `f(x + s) = f(x) + g's + s'Hs / 2`. With `H` positive definite the best step is
`s* = -H^-1 g` and the decrease it buys is

    D(x) = g' H^-1 g / 2.                                                    (1)

Along one direction `d` the best decrease is `(g'd)^2 / (2 d'Hd) <= D(x)`. For one
coordinate this is `D_i = g_i^2 / (2 H_ii)`.

`D` has a direct statistical reading. `H` is the observed information, so with `x*` the
optimum,

    logLik(x*) - logLik(x) = D,        (x - x*)' H (x - x*) = 2 D.

By the Cauchy-Schwarz inequality every linear combination `c'x` is then within
`sqrt(2 D)` of its own standard error of the optimum: `|c'(x - x*)| <= sqrt(2D) * se(c'x)`.
`D = 1e-6` means that every estimate is within 0.0014 standard errors of the optimum.

`D` does not change when a parameter is rescaled, when a covariate or the response changes
units, or when a constant is added to `nll`. A gradient norm changes with all three.

## 2. What the computer can resolve: the rounding floor

A decrease below `eps_f` cannot be seen by comparing two objective values. A line search
along `d` therefore reports "no change" when `(g'd)^2 / (2 d'Hd) <= eps_f`, however large
`g` is. For one coordinate the gradient that cannot be reduced further is

    |g_i| <= sqrt(2 * eps_f * H_ii).                                         (2)

Example: `|f| = 3000`, so `eps_f` is about `1e-12`; a parameter with `H_ii = 1e10` (with 100
sites, an intercept of a response with an SD of `1e-4`, or a slope on a covariate in units of
`1e4`) cannot reach a gradient below `0.14`. A fixed `g_tol = 1e-5` is out of reach there, and
the fit is still at the optimum to the last bit of `f`. This is why healthy fits stop on
"no change" with gradients of `1e-5` to `0.3`.

`eps_f` is measured, not assumed: it is the largest of `16 u max(1, |f|)`, the change in
`f` when `x` moves by a few units in the last place in every coordinate, and the change
when `f(x)` is evaluated a second time. The second and third terms catch objectives whose
inner iterations make them rougher than the arithmetic alone. The second term also has a
plain reading for a smooth objective: `D <= kappa * eps_f` holds when `x` is within about
`16 kappa` units in the last place of the minimiser along the coordinate.

A fitter that differences the objective to get its gradient has a higher floor. With
difference step `h_fd` the gradient carries an error of about `eps_f / h_fd`, so the
search cannot get below

    D = (eps_f / h_fd)^2 / (2 H_ii),                                         (2b)

which is far above `eps_f` in a flat direction (small `H_ii`). With `eps_f = 1e-8`
(an objective with inner iterations), `h_fd = 6e-6` and `H_ii = 0.1` this is `1.4e-5`.
Stops of this kind are real optima for every statistical purpose, and they are the reason
the tolerance in (3) is not set near `eps_f`.

## 3. The test

A stopping point is a real optimum, as far as the data and the arithmetic can tell, when

    D(x) <= T,        T = max(eta, min(kappa * eps_f, 1e-2)).                (3)

`eta` is the statistical tolerance of section 1 and `kappa * eps_f` the floor of section 2.
Defaults: `eta = 1e-3` log-likelihood units (every estimate within 0.045 standard errors
of the optimum) and `kappa = 100`. The floor is capped at `1e-2`: a change of more than
`1e-4` under a move of a few units in the last place is a jump in the objective, not
rounding, and without a cap a jump next to `x` raises the threshold until every shortfall
passes (a jump of 22 gave a threshold of 2200 in one simulated fit that was 15.8 short).

`eta` was first set to `1e-4`, on a pilot run before the main measurement (493 fits, one
seed, 69 flag sites). Among the 53 fits reported converged without a gradient test, the
reference search could still gain between `1e-6` and `3.3e-5` in 16 fits, `4.4e-4` in one,
and `4.2e-3` to `244` in 18; the other 18 were within `1e-6`. Of the 16, 11 were on
objectives whose measured rounding error was `1e-9` or more (the floor (2b)). On that run
`1e-4` sat in a gap.

The main run (2016 fits analysed, seeds 2 to 5) and the package's own tests showed that the
gap was an accident of one seed, and `eta` was moved to `1e-3`:

- Of the 218 fits reported converged without a gradient test, the reference search could
  still gain at most `1e-6` in 90, up to `1e-5` in 25, up to `1e-4` in 16, up to `1e-3` in
  11, up to `1e-2` in 5, up to 1 in 32, and more than 1 in 39. There is no empty stretch.
  The thinnest decade is `1e-3` to `1e-2`.
- `test/test_studentt_disp_group.jl` asserts `converged` for a fit whose reference optimum
  is `7.7e-4` higher. The package's own suite thus treats that distance as converged, and
  `eta = 1e-4` took the flag from that fit.
- The price of the wider tolerance: the rule takes the flag from 83 of the 218 at `1e-4` and
  from 71 at `1e-3`. Of the 12 fits in between, 9 are `1.3e-4` to `1.0e-3` short. The other
  3 are `4.5e-3`, `0.55` and `2.9` short, and the probe found only `1.7e-4` to `9.6e-4` of
  that: `1e-4` catches them and `1e-3` does not.

No value of `eta` can take the flag from a fit that is less than `eta` short (section 4), so
the choice only moves the line between "close enough" and "not converged".

This is the test that the PORT optimiser behind R's `nlminb` calls relative function
convergence (the predicted decrease `g' H^-1 g / 2` is at most `rel.tol * |f|`), with two
changes: the tolerance is absolute, because a log-likelihood difference has a meaning that
does not depend on `|f|`, and the decrease is found, not predicted.

## 4. Evaluating it without derivatives

The rule must work for fitters with exact gradients, finite-difference gradients and
objectives that have small jumps. It therefore uses objective values only.

For coordinate `i` and step `h`, with `fp = f(x + h e_i)`, `fm = f(x - h e_i)`,
`f0 = f(x)`:

    c1 = fp - fm = 2 h g_i,        c2 = fp - 2 f0 + fm = h^2 H_ii,
    D_i = c1^2 / (8 c2).                                                     (4)

`D_i` is the depth below `f0` of the parabola through the three points. The step cancels,
so it needs no knowledge of `H_ii`; `h` only has to be large enough for `c2` to stand clear
of `eps_f` and small enough to stay in the quadratic region. The code starts at the
finite-difference step `u^(1/3) max(1, |x_i|)` and rescales `h` so that `c2` is about `1e-4`
(a move of about 0.01 standard errors).

Next to a failure region `h` has to become short and the parabola shows little or nothing.
When one side fails and the other side is lower, the code therefore also walks along that
coordinate, away from the failure region, while the objective falls.

Coordinates alone miss a valley that runs across the axes, so joint steps are also tried.
First every coordinate moves to its own parabola minimum, and this step is repeated at four
times the length while the objective keeps falling. Then, when the slopes that are left add
up to more than `T / 1000`, up to six conjugate directions are followed, with each coordinate
measured in its own standard errors `H_ii^(-1/2)`. They are needed for a covariate that is
not centred: with calendar years as covariate (mean 2010, SD 6) the slope and the intercepts
are correlated at 0.999996, the decrease along any single axis is about `1e-5` of `D`, and
fits 2 to 121 below the optimum passed the test without them.

What the search finds does depend on the units in extreme cases. The first step along a
coordinate is `u^(1/3) max(1, |x_i|)` and `h` never exceeds `max(1, |x_i|)`. The slope of a
covariate that was divided by `1e8` shows no curvature within that range, and its decrease is
missed.

The verdict uses what was actually found, not what was predicted:

    D_found = f(x) - min f over every point evaluated,
    stationary  <=>  D_found <= T.                                           (5)

A verdict "not stationary" therefore always comes with a point that is better than `x` by
more than `T`, seen twice. The last evaluation is at `x`.

The prediction (4) is not used for the verdict because it fails at kinks and at boundaries:
in the pilot run it exceeded 0.1 at 44 of 493 stopping points where the reference search
could gain no more than `1e-8`. It only chooses where to look.

A jump of size `J` in the objective changes `D_found` by at most `J`, so jumps below `T`
cannot fail a fit. A larger jump next to the stop can. A difference gradient at the same point
would be `J / h`, which is why a gradient bound fails such fits (#502).

`D_found` is a lower bound on `D`: the probe can miss a decrease that needs a long curved
path. It cannot invent one. So a fit whose reference optimum is less than `T` away can
never lose `converged = true`. The converse does not hold: a fit that keeps its flag has no
better point among those that were tried, and the bound of 0.045 standard errors belongs to
`D`, not to `D_found`.

## 5. The shared rule

    converged = Optim.converged(res)            (as now)
                and the objective is not the failure sentinel   (as now)
                and ( the optimiser met its own gradient test
                      or the stopping point passes (5) ).

A fit that stops on its gradient test is not touched and pays nothing. Only a stop on
"no change" or "small change" is checked. On the 218 stops of that kind in the main run it
takes a median of 4.9 and at most 16.5 objective evaluations per parameter (1.8 when the
flag is taken away, because the check stops at the first decrease that is large enough) and
2 percent of the time of those fits. The rule itself never changes estimates,
log-likelihood or iteration counts.

## What the rule does not do

- It does not test a fit that met its gradient test. Such a fit can still be far from the
  optimum, because `g_tol` depends on the units. On a plateau (small-unit Gaussian data,
  refs #1933, #1419) no test at one point can see this: `g' H^-1 g / 2` is small there as
  well. The search of this rule cannot see it either for a covariate that was divided by
  `1e8`: 12 of 12 simulated reduced-rank and fourth-corner fits were 0.38 to 170 short. #1882,
  which landed first, centres and scales that covariate, and with it all 12 reach the optimum.
  The simulated reduced-rank and fourth-corner fits of this note were made without it. In other cases the
  test would see it: 16 of 20 simulated `fit_nb_gllvm` fits with `X_lv` in units of `1e-6` met
  their gradient test 0.03 to 2.2 short, and (1) predicts that shortfall at the stop. To test
  those stops too would take 15 to 71 percent of the time of an NB fit (20 to 100 responses,
  two latent variables).
- A stopping point on the edge of a jump has a large `eps_f`, and the threshold is then at
  its cap of `1e-2` instead of `1e-3`. The returned `noise` shows it.
- It does not look for a better optimum elsewhere. A saddle point is caught only when the
  objective falls along a coordinate or along one of the joint steps.
- It does not continue the search. `_fit_stationarity` returns the better point, so a
  fitter can restart from it; that changes estimates and is a separate decision. In the
  main run, with the first version of this rule, a continued search from the better point
  reached a stop that the rule accepts in 18 of 71 refused fits, at up to 32 times the time
  of the fit.

## Where the rule is used

Note (28 December 2026): `fit_studentt_gllvm` does not pass its objective. Its scale-collapse
check decides, and with this rule on top that check no longer ran on collapsed fits and ordinary
fits beside a jump of the `:observed` objective were refused. What is written below about the
Student-t fitter describes the version that is not in the code.

Eight fitters pass their objective: `fit_studentt_gllvm`, `fit_quadratic_gllvm`,
`fit_nb_gllvm` (through `_nb_shared_r_verdict`), `fit_fourthcorner_gllvm`,
`fit_gamma_gllvm_grouped`, `fit_gamma_gllvm_grouped_cov`, `fit_zip_gllvm_cov` and
`fit_rrr_gllvm`. Every other fitter keeps `_fit_verdict(res)` or its own verdict.

The main Gaussian route (`fit_gaussian_gllvm`) does not use this rule. It has its own since
PR 2125 (refs #1632): a stop is converged when the log-likelihood still to gain there,
predicted from the exact gradient and curvature, is at most `1e-6`, and a stop that does not
pass is continued. That rule also judges a stop that met `g_tol`, which this one does not.

The phylogenetic xlv fitters are not changed here (the ordinal one has a gradient test since
#1290). When this note was written, `test/test_phylo_beta_xlv.jl` asserted `converged` for a
fit that the rule refuses, 8.0 short of the reference optimum.

A changed flag has indirect effects, because other functions read it:

- `fit_studentt_gllvm` sends a fit that did not converge to its rescaled retry and keeps
  the retry when it is better. A stalled fit that used to be returned as converged can
  now come back with the retry's estimates.
- `select_lv` chooses `best_k` among converged fits only. It can choose another rank, or stop
  with an error when no rank is left. #1273 (ordinal, merged 17 Nov 2026) named this effect
  for the same kind of change. `sanity_multi` reports the fit as not converged, and the R
  bridge passes the flag on.
- `fit_nb_gllvm` and `fit_gamma_gllvm_grouped` with `n_init > 1` prefer a converged start over
  one that is not. A start that lost the flag only to this rule is an exception: its
  log-likelihood is real, so it still ranks by log-likelihood with the converged starts, and a
  converged start wins when it is within `eta` of it. Without the exception a converged start at
  a lower optimum replaced it.
- The parametric bootstrap leaves out a replicate whose refit did not converge
  (`_bootstrap_refit_ok`, and the same rule in `confint_lv_effects`). Intervals for the
  negative binomial, Student-t, grouped Gamma and zero-inflated Poisson covariate fits no
  longer include replicates that stalled.
