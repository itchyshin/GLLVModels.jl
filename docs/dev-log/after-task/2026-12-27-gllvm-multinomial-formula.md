# Fixed-effect multinomial formula fitting and training reports

## 1. Goal

Fit the checked single-response multinomial model through ordinary Julia
`gllvm` and report the same training categories and values as pinned R.

## 2. Implemented

The Julia constructor `multinomial()` accepts `link = "logit"` and an
optional baseline label. The fixed-effect formula accepts a long table
and one response label. The fit retains the category order and exposes
ordinary `predict`, `fitted`, `loglikelihood`, `nobs` and `dof`.
The implicit baseline follows observed factor levels. The selected
baseline moves to the first reported probability row.

## 3a. Decisions and Rejected Alternatives

The new formula route follows the checked R reporting convention.
`predict(fit)` returns category contrasts. Use `type = :response` for
probabilities, including the baseline. `fitted(fit)` defaults to the
probability vector. The matrix route retains its existing probability,
link and class outputs and defaults. The formula count reports measured
contrast rows. A missing response retained by the include policy has
predictions and contributes zero contrast rows to that count.

## 4. Files Touched

The formula entries and the report methods are in `src/formula.jl`,
`src/r_api.jl` and `src/r_api_multinomial.jl`. The paired oracles are in
`tools/r_oracle/multinomial_formula.R` and `multinomial_formula.jl`.
The parity guide, family page, API reference and README describe the
formula and the categorical baseline.

## 5. Checks Run

The two R builds produced 18 identical comparison tables after
aligning the output selector name. The input table records the pin's legacy label or the candidate's
preferred label.
Julia passed 251 paired checks and 65 native matrix checks.
The guide examples ran from clean processes on the same data,
with neither R nor Rscript on the Julia search path.

The rebuilt Julia site rendered 39 HTML pages and passed 25 navigation
targets. The rendered parity guide shows both package calls and the
missing-response option. The family page links to that guide, and the
API page shows the constructor signature. The existing R site audit
remains valid for its pinned source snapshot.

R pin `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

The fixture uses three observed categories in a nonalphabetical
factor order and one unused level. It fits two baselines on complete
rows, shuffled rows with one missing measurement dropped, and the
same rows with that measurement retained. The checks match category
keys and values in order and test the fresh-data and SE refusals.

## 7a. Issue Ledger

Six scoped cases were added. The inventory records 897 cases across
175 of 284 pinned keys. Both deletion controls passed.

## 8. Consistency Audit

With three categories and 120 measured units, both packages report
240 contrast rows in `nobs` and 360 probability rows. Retaining one
unmeasured response gives 238 measured contrast rows and keeps all
360 probabilities. Dropping the same row gives 357 probabilities.
The baseline category is absent from link output.

## 9. What Did Not Go Smoothly

Julia binds `:` more weakly than addition in a quoted expression.
The category-interaction spelling needs parentheses around the
whole interaction. A separate R check established the include policy,
so the first Julia site build was stopped and restarted on the
implementation that retains prediction rows.

## 10. Known Residuals

This checkpoint covers unweighted fixed effects. Weighted fitting
and coefficient covariance remain open in the new formula route.
The R weight control accepts weights on the expanded rows. Varying
only non-anchor weights left fitted probabilities and the objective
identical. The direct anchor-weighted likelihood also agreed exactly.
The independent inverse softmax information at the R solution
matched its covariance within 5.18e-9. These are follow-up fixtures,
with no public Julia fit or covariance claims for those cases.

## 11. Team Learning

Compare multinomial predictions by observation and category before
comparing row order. The baseline changes the contrast labels and
the reported order without changing the fitted distribution.
Count observed categories and expanded contrast rows independently.

Memory receipt: D-392 and the ordinary Julia workflow decision.
Golden Set: six baseline, row-order and missing-response combinations.

## 12. Cross-Product Coverage

The checked formula fits and training reports cover a single
unordered categorical response with a fixed predictor.

`does NOT cover`

Latent multinomial fits, fresh-data predictions, weighted Julia
fits or formula-model standard errors.
