# After task: general Gaussian REML value, gradient and checks (#2172)

Date: 2026-12-30. Branch `claude/gaussian-reml-general`, on top of the PR 1 branch at `3b7b3297be` (draft PR 2341). PR 2 of
the plan in `docs/dev-log/plans/2026-12-30-aireml-general.md`.

## 1. Goal

Give the later AI-REML engine one dense-checked value, gradient and reference fit, and a test that says which variances REML
cannot estimate. All of it is internal. Nothing is exported and no public behaviour changes, so there is no news entry.

## 2. What changed

- `src/gaussian_reml_general.jl` (new): `_REMLTerm`, `_REMLModel`, `_reml_npar`, `_reml_value`, `_reml_value_grad!`,
  `_reml_lbfgs`, `_reml_lost` and `_reml_check`. `_reml_value_grad!` can also return the full derivative for each term's
  covariance, which PR 3 needs. A residual group of 0 means a fixed residual: the known variance alone.
- `src/GLLVModels.jl`: one include line.
- `test/auto/test_gaussian_reml_general.jl` (new). Its dense side does not load the package.
- `bench/gaussian_reml_general/time_value.jl` (new).

One agent wrote the source and another wrote the first test without reading the source. Later changes to both were made by
agents who read both, so the newer testsets are not independent of the source.

## 3. Reviews and what was fixed

Three reviews of the first version found 1 blocker, 10 important and 10 minor points. A second round of three checks on
commit `864d22d229` found more, and an independent recheck of those fixes found three more points. A last
review of the fixes for those three found nothing important. The table at the top of `docs/dev-log/plans/2026-12-30-gaussian-reml-general-findings.md`
says how each was settled. The main faults, fixed except where section 4 names a limit:

- The lost check refused valid models: full-rank loadings from about 28 traits, few groups with many rows, and covariates
  far from zero (grouped slopes, and slopes of a column with trait intercepts, also when the covariate does not vary for
  one trait).
- The lost check missed true losses when weights were exactly dependent through a large constant (a date and a day of year), and
  for a time when X absorbed a variance through a covariate near 1.7e9 with a spread of a few units.
- The lost check could name too few parameters, or an entry that was not lost.
- Ill-conditioned X gave a finite but wrong value. GLS is now a QR solve, and X with a condition number past 1e10 is refused.
- Crossed groupings were slow in the gradient, then used too much memory. H is now factored dense when that is cheaper, and
  the large sparse block is solved a few columns at a time.
- A fixed residual SD could not be written.
- An indefinite C with one large variance was accepted and truncated (now refused up to a ratio of 1e11).
- The L-BFGS reference could stop at a start with zero or near-zero loadings and report that it had converged. Every such
  loading is now moved off zero first.

How the lost check handles a covariate far from zero: where a level's indicator lies in the span of X, a weight can be
centred within that level without changing the restricted likelihood. ML does see the constant, so the label "not identified
even by maximum likelihood" is decided from the weights as given.

## 4. Deferred, and limits

Three things later models need cannot be written in this form:

| Missing | Taken by |
|:--|:--|
| a correlated known sampling covariance (`meta_V` with a matrix, `block_V`) | PR 6 |
| pinned loadings (`lambda_constraint`) | PR 4 |
| a precision or sparse-factor input, as large trees and meshes need | PR 7 |

Other limits:

- The lost check is local. Passing it does not prove that the estimate is unique: two separate points can have the same
  likelihood (factor analysis with (p - K)^2 = p + K).
- With a covariate far from zero that cannot be centred, the positions and entries named can be short or can include one
  that is not lost, and can change with the random point. Some valid models with nearly collinear weights are refused:
  5 of 720 at an offset of 1e4, and 132 of 703 at 1.7e9.
- An indefinite C is still accepted when one variance is 1e12 or more times the others.
- A loss that ML shares can be labelled "confounded" (1 in 1,000 designs; the refusal and the names were right).
- A parameter whose REML effect is below 1e-8 of its ML effect is reported as absorbed (a `:common` term with weights 1 and
  a covariate near 1e-6).
- A fixed residual variance below 1e-10 of a row's random-effect variance gives `Inf`. PR 6 meets this with a fixed
  `sigma_eps`.
- A dense C is not summed by level first, so its cost grows with N. Sum it before PR 6 uses it with replicates.
- With a sparse M of more than 10 000 columns H is always factored sparse, which is slow for crossed groupings. Not timed.
- The L-BFGS reference is a local search from one start, so it can end at a local optimum, given in the units of y. A fit with a variance near zero can end
  `converged = false`.
- Lost-check messages that involve several residual groups read awkwardly ("with residual group 1 with residual group 2").
- `src/grouped_nongaussian_fit.jl` also uses the selected inverse. Whether it can lose entries was not checked.

## 5. Checks

On one Mac, Julia 1.13.5, one thread, with other work running, unless a line says otherwise.

- New test: 691 of 691, bounds checks on. The same on Totoro with Julia 1.10.12 and 1.13.1.
- The first run on Totoro with Julia 1.13.1 failed one check: the derivative by term covariance, in 12 of 200 designs. The
  fault was in the test. Its ForwardDiff reference dropped the derivative of entries of S that are exactly zero (off by up
  to 8.7). The source agreed with central differences to 1.7e-10 on those 12. The reference is now a dense closed form, and
  central differences check four designs. Julia 1.10.12 and the Mac did not show the fault, and the cause of that
  difference was not looked for. Other tests in the package that use ForwardDiff at exact zeros were not checked.
- `test_aireml_2172.jl` 258 of 258, `test_reml.jl` 23 and 17, `test_reml_default_search.jl` 12 of 12.
- 200 random designs against the dense calculation: largest relative error 4.7e-15 (value), 1.0e-13 (gradient) and
  3.4e-13 (derivative by term covariance). 5 of the 200 have a sparse M, 1 with a sparse factor of H.

The lost check was also compared with a separate dense calculation by scripts that are not in the repository.

- 7,999 small designs (3,419 with a loss). On 7,906, the same verdict, parameters, entries, absorbed set and ML set, and
  the same verdict and parameters with one probe to start. The other 93 are numerically ambiguous for the dense script, and
  only the verdict was compared. It differed in one, where 256-bit arithmetic gives a smallest pivot of 5.2e-8, not zero.
- 160 designs with 12 to 32 traits (100 with a loss): the same verdict. In two, the check named one parameter more than the
  dense script at its first random point. At other points the dense script gives the same count as the check.

17 deliberate faults, mostly a fix put back to its old form, were applied one at a time. Each made at least one testset fail.
The tests for the last three fixes failed on the source before them (85 failures).

The final source was compared with exact rank arithmetic and a dense value and gradient, on designs from a separate
generator (scripts not in the repository):

- 1,000 designs (409 with a loss): no loss missed, 2 valid models refused (N of 6 and 7, offset 2000). Largest relative
  error 4.4e-10 for the value and 4.0e-6 for the gradient; the gradient figure is one design whose C has very different
  variances.
- 3,000 designs with covariates at offsets of 100 to 1.7e9 (1,243 with a loss): no loss missed, 86 valid models refused.
  Most have nearly collinear weights that cannot be centred. The names were short or too long in 64.
- Full suite on Totoro, Julia 1.10.12 and 1.13.1, 8 parts each. It ran before two late changes: a tie-break in the column
  order of the lost-variance check, and the new test reference. The changed files were rerun on both versions (above).
  Julia 1.10: all 8 parts pass. Julia 1.13: 5 of 8 pass, 6 checks fail. Five also fail on `main` at `a5dfb3a09a`
  (`test/auto/test_spdekappa_1215.jl` lines 45, 47, 50 and 51, and `test/test_bridge_gaussian_offset.jl:73`). The sixth is
  the faulty test reference described above, now replaced.
- With `main` at `25984e641c`, which includes the parity work of #2299: eight test files (both sides' REML tests and the
  grouped Gamma test) pass on the Mac, 1,214 checks. The full suite was not run on that combination.

## 6. Time and memory

Least of 7 calls, K = 2 unless said, from `time_value.jl`, load average about 40.

| Design | N | Value | Value and gradient |
|:--|--:|--:|--:|
| site loadings, 5 x 60 | 300 | 0.09 ms | 0.14 ms |
| site loadings, 10 x 120 | 1200 | 0.40 ms | 0.73 ms |
| dense relatedness, 60 levels | 300 | 0.52 ms | 1.9 ms |
| dense relatedness, 120 levels | 1200 | 3.9 ms | 25 ms |
| crossed, 30 and 20 levels | 1200 | 0.40 ms | 1.1 ms |
| p = 20, n = 200, per-trait residual | 4000 | 1.5 ms | 2.7 ms |
| p = 10, n = 10,000 | 100,000 | 25 ms | 47 ms |

The lost check took 0.40 s at N = 100,000 with 20 parameters, 3.0 s at N = 4000 with 298 and 17 s at N = 4800 with 821.
Its extra ML step, for a design with a loss and centred weights, was not timed separately.

Value and gradient for two crossed intercept groupings of 3000 levels peaked at 1.4 GB.

## 7. Not done

- Aqua and JET were not run on their own.
- No Rose audit.
