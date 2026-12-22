# One shared rule for `converged`: is the stopping point a real optimum?

**Status:** maths note, written before the code (22 Dec 2026). refs #505, #485, #1632, #1623.
The rule is in `src/fit_verdict.jl` (`_fit_stationarity`, `_fit_verdict(res, objective)`).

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

Example: `|f| = 3000`, so `eps_f` is about `1e-12`; a parameter with `H_ii = 1e10` (a
log-SD of data in units of `1e-5`, or a slope on a covariate in units of `1e4`) cannot
reach a gradient below `0.14`. A fixed `g_tol = 1e-5` is out of reach there, and the fit is
still at the optimum to the last bit of `f`. This is why healthy fits stop on "no change"
with gradients of `1e-5` to `0.3`.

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

    D(x) <= T,        T = max(eta, kappa * eps_f).                           (3)

`eta` is the statistical tolerance of section 1 and `kappa * eps_f` the floor of section 2.
Defaults: `eta = 1e-4` log-likelihood units (every estimate within 0.014 standard errors
of the optimum) and `kappa = 100`.

`eta = 1e-4` was chosen on a pilot run before the main measurement (493 fits, one seed, 69
flag sites). Among the 53 fits reported converged without a gradient test, the reference
search could still gain between `1e-6` and `3.3e-5` in 16 fits, `4.4e-4` in one, and
`4.2e-3` to `244` in 18; the other 18 were within `1e-6`. Of the 16, 11 were on
objectives whose measured rounding error was `1e-9` or more (the floor (2b)). `1e-4` sits
in the gap. The report gives the counts for `1e-6`, `1e-5`, `1e-4` and `1e-3` on the main
run.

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

Coordinates alone miss a valley that runs across the axes, so two joint steps are also
tried: every coordinate moved to its own parabola minimum, and the steepest-descent step of
the diagonal model.

The verdict uses what was actually found, not what was predicted:

    D_found = f(x) - min f over every point evaluated,
    stationary  <=>  D_found <= T.                                           (5)

A verdict "not stationary" therefore always comes with a point that is better than `x` by
more than `T`, seen twice. The last evaluation is at `x`.

The prediction (4) is not used for the verdict because it fails at kinks and at boundaries:
in the pilot run it exceeded 0.1 at 44 of 493 stopping points where the reference search
could gain no more than `1e-8`. It only chooses where to look.

A jump of size `J` in the objective changes `D_found` by at most `J`, so jumps below `T`
cannot fail a fit. A difference gradient at the same point would be `J / h`, which is why a
gradient bound fails such fits (#502).

`D_found` is a lower bound on `D`: the probe can miss a decrease that needs a long curved
path. It cannot invent one. So a fit whose reference optimum is less than `T` away can
never lose `converged = true`.

## 5. The shared rule

    converged = Optim.converged(res)            (as now)
                and the objective is not the failure sentinel   (as now)
                and ( the optimiser met its own gradient test
                      or the stopping point passes (5) ).

A fit that stops on its gradient test is not touched and pays nothing. Only a stop on
"no change" or "small change" is checked, at a cost of about four to nine objective
evaluations per parameter. Estimates, log-likelihood and iteration counts never change.

## What the rule does not do

- It does not test a fit that met its gradient test. Such a fit can still be far from the
  optimum when the objective is nearly flat in the units used (small-unit Gaussian data,
  refs #1933, #1419). No test at one point can see this: on a plateau `g' H^-1 g / 2` is
  small as well.
- A stopping point on the edge of a jump has a large `eps_f` and passes (3) by its second
  term. The returned `noise` shows it.
- It does not look for a better optimum elsewhere, and it does not test for a saddle point.
- It does not continue the search. `_fit_stationarity` returns the better point, so a
  fitter can restart from it; that changes estimates and is a separate decision.
