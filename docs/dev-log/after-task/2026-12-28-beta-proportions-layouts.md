# Beta proportions in long and wide data

## 1. Goal

Show ordinary R and Julia fitting calls for both layouts on the Beta
family pages. Use `response`, `unit` and `responses(...)` in the examples.

## 2. Implemented

The Julia family page now includes a downloadable 60-unit data set and
paired R and Julia scripts. Each fits the same five-response model with
one latent axis, a logit mean and separate response precisions. The R
family article uses its existing simulated cover proportions and now
shows both layouts with the same rank and explicit `unique = FALSE`.

## 3a. Decisions and Rejected Alternatives

Use the frozen parity measurements in the cross-language example. Their
unit and response order is recorded, so the Julia reshape can be checked
without generating data again. The R article retains its own simulation
and the precision interpretation. Its model uses a common latent axis
because that is how the cover data were generated.

## 4. Files Touched

The Julia example and CSV live in `docs/src/response-families.md` and
`docs/src/assets/beta-proportions.csv`. The R candidate updates the Beta
section of `vignettes/articles/response-families.Rmd`. The Julia site build includes the downloadable fixture. The
COM-Poisson rank guide specifies that the projected kernels must be
linearly independent.

## 5. Checks Run

The exact Julia and R example blocks ran in clean processes. Julia ran
with R and Rscript absent from PATH. Both current R naming calls match
the retained pinned R likelihood and all 300 keyed fitted means exactly.
The Julia long and wide likelihoods differ from pinned R by at most
1.72e-9. The largest fitted-mean difference is 3.85e-6.

Both R article fits converge and give identical likelihoods, 300 keyed
fitted means and precisions. The two printed precisions are 10.94 and
22.24. The local R site check passed with 369 pages and 382 matched
source inputs. The Beta article is the changed HTML page.

The local Julia site passed 39 rendered pages and 25 navigation routes.
The download was missing after the initial render. The fix adds the
CSV to the existing asset list in `docs/make.jl`. Running the exact
export block published the fixture to the local preview. The rendered
link then resolved to the byte-identical checked CSV.

## 6. Tests of the Tests

Compare keys before numeric values in each output. Assert that each fit
has 300 measured cells even when the wide table has only 60 rows.
The Julia download independently preserves every original measurement
and its response label order. The generated article scripts match the
page's code blocks byte for byte.

## 7a. Issue Ledger

This documents the existing scoped Beta contract. The native R
oracle is `217a2e6b3408e050da44018af4387ef4a8a3dc96`. The
Julia parity worktree is based on
`f2655ddc089f1619e3d5a03acbbef1c1f2571f16` and the local repairs.
Receipts are in `../gllvm-runtime/paired-beta-proportions-1228/`.
The package sweep uses its separate source manifest.

## 8. Consistency Audit

Independent review checked the HTML asset source, all 300 proportions,
the exact code blocks and the Beta variance formula. Both docs distinguish
the one-latent-axis table example from the low-level matrix fitter.

## 9. What Did Not Go Smoothly

Testing the old R article with the omitted unique term returned a
boundary verdict. The example generates a single latent axis. Both
explicit loading-only formulas converge on those data, and the displayed
precisions remain 10.94 and 22.24.

## 10. Known Residuals

The scope is complete logit Beta with one latent axis on the checked
data. Interval calibration and models with a separate latent diagonal
component are open. The broader API and Julia package gates remain open.

## 11. Team Learning

When translating a tutorial between layouts, check the fitted term flags
and convergence before comparing likelihoods. A same-number comparison
can survive a boundary fit and hide a model choice that the example
never intended to teach.

Golden Set: the 60-unit frozen data, both fits in each language, the
R cover article fit and both site receipts.

## 12. Cross-Product Coverage

The label `does NOT cover` applies to mixed Beta support, non-logit
links, interval calibration and DRM.
