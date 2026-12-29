# R and Julia API ledger

The starting inventory compares gllvmTMB 0.9.3 at
`217a2e6b3408e050da44018af4387ef4a8a3dc96` with GLLVModels.jl at
`0425eade529ba63ace3b0c84670b230961e5eddf`. The inventory has 192 R exports and
92 distinct S3 methods. The older R reference `9539352f6` is retained for the
historical name check.

`ledger.csv` records R signatures, candidate Julia names and observed output
fields from the original Gaussian fixture. Its Julia keyword column comes from
source signatures across methods. Review each fit class separately before using
that column to decide whether a call is supported. The disposition and target
files summarize this inventory. `verified-cases.csv` links tested cases
and approved differences to their checks. Each case describes its fit and
arguments. It leaves the wider inventory row open for other cases.

The export check flags 39 missing names against the older R reference and 45
against the current R reference. Repeating the current-reference check with
Julia main `850a8cc8d27c0185cde4ee9813ba2988919f8ced` also flags 45. The three
new Julia exports belong to the multinomial latent fitter. These are name
counts. A matched name still needs a fitted test for its defaults and output.

The qualified spellings `GLLVModels.gr`, `GLLVModels.spde` and
`GLLVModels.VP` have an accepted export-visibility difference (#1673,
`c77ff9057f`). The decision covers where users find the names. The behavior of
`VP(::GllvmFit)` remains in review under #2127.

See the [public Julia workflow inventory](public-julia-workflow.md) for
entry points, fit distinctions, and migrations.

The training-design comparisons exercise the ordinary Julia StatsAPI
generics `modelmatrix` and `dof_residual`. The paired cases compare
numeric design entries and observation counts on complete, masked and
diagonal wide Gaussian fits and on a retained long Gaussian fit with
sum contrasts. The residual-count comparison includes native Poisson
and grouped binomial likelihood fits, weighted Poisson refusal, and a
paired variational Poisson refusal.

## Reproduction

Run from the Julia checkout with the R source repository at the specified path.

```sh
python3 -B tools/parity_ledger.py --gllvmtmb /path/to/gllvmTMB --ref 217a2e6b3408e050da44018af4387ef4a8a3dc96
python3 -B tools/r_oracle/test_ledger.py /path/to/gllvmTMB
```

The inventory test rebuilds the pinned rows and verifies that deleting a
single export or a single S3 method makes the checker fail. Use `tools/r_oracle/check_runtime_pin.py`
to compare the archived R build sources and loaded library directory with
the pin. Its arguments are the Git repository containing the pin, the
source archive used for the build, and the R library directory. Fitted probes in
`tools/r_oracle` use a separate local R library and Julia project environment.

The screen controls and table report use `tools/r_oracle/screen_design_report.R`
and `tools/r_oracle/screen_design_report.jl`. Pass the same output directory
to both scripts. Both screens include an intercept. They report fixed-effect rank 4 of 6
with duplicated predictors.


## First Gaussian checks

The interval fixture has 60 units, three traits, one latent axis and three
trait intercepts. R retained all 180 stacked response rows. The ordinary
Julia matrix fit needed its original response and design for post-fit
intervals. Julia's zero-offset Gaussian route retained both.

| Quantity | gllvmTMB 0.9.3 | Native GLLVModels.jl |
| --- | --- | --- |
| Log likelihood | -214.9776265364866 | -214.9776265343574 |
| First intercept, 95% profile interval | [0.5885878156, 1.1693941339] | [0.5886114946, 1.1693704726] |
| First intercept, 95% Wald interval | [0.5932035081, 1.1647932620] | [0.5931961254, 1.1647858419] |
| Omitted method on this target | Profile | Wald |

The corresponding R method is `confint.gllvmTMB_multi`. Both engines
refused an unknown method. R labels the selected row `b_fix[1]`; native Julia
labels it `beta[1]`. R returns a two-column matrix. On the quoted wide Julia fit, `confint`
accepts `b_fix[i]` labels and ordered vector selections. Pass
`method = :profile, format = :matrix` to match the R example. The full S3 method
row remains open.

The separate VP fixture has 64 units, four traits and one latent axis.
On the pinned R fit, `VP` returned `rr_B`, `diag_B` and `residual`.
R fixed the residual SD at 0.0014183116 and reported residual shares from
1.81e-6 to 3.22e-6. The Julia fit identified the combined diagonal variance.
The maximum difference between the identified Julia diagonal shares and
R's `diag_B + residual` shares was 1.60e-6. The R and Julia log likelihoods
differed by 8.1e-10. Shinichi approved the three named R columns for the wide Gaussian `GLLVModels.VP` method and the
combined diagonal share for the plain Julia method. The wide fit uses
the existing fixed-residual Gaussian fitter. The review also compared every
entry of the implied covariance matrix, so the result does not depend on
choosing the same loading signs in the two engines.

The matched probes can be run from clean processes using an installed build
of the R pin and a Julia project with this checkout loaded.

```sh
python3 -B tools/r_oracle/matched_gaussian.py > /tmp/matched-gaussian.csv
python3 -B tools/r_oracle/matched_vp.py > /tmp/matched-vp.csv
Rscript --vanilla tools/r_oracle/gaussian_confint.R /tmp/matched-gaussian.csv
Rscript --vanilla tools/r_oracle/gaussian_vp.R /tmp/matched-vp.csv
julia --startup-file=no --project=. tools/r_oracle/gaussian_confint.jl /tmp/matched-gaussian.csv
julia --startup-file=no --project=. tools/r_oracle/gaussian_vp.jl /tmp/matched-vp.csv
```

## Preferred response names

The candidate R and Julia callers use `responses(...)` for measured
columns in wide data and `response` and `unit` to select the label and
unit columns in long data. The historical R pin stays installed separately
for regression checks. Run the response-name scripts against the candidate
packages.

```sh
Rscript --vanilla tools/r_oracle/gaussian_response_names.R /path/to/matched-gaussian.csv
julia --startup-file=no --project=. tools/r_oracle/gaussian_response_names.jl /path/to/matched-gaussian.csv
```

The scripts compare the old and new spellings and the wide and long fits.
The current receipts cover complete one-row-per-unit Gaussian wide data
and its long equivalent. The separate grouped tests verify selector
compatibility within each language.

## Poisson fitting and diagnostics

See the [matched Poisson checkpoint](poisson-checkpoint.md) for fitting,
training prediction, residuals, and fit-health checks on the same counts.

## Bernoulli fitting and Gaussian training predictions

See the [one-trial logit checkpoint](binomial-checkpoint.md) for the
matched Bernoulli fits, conditional probabilities and residual checks.
For the wide Gaussian fit with `unique = false`, `predict(fit)`,
`fitted(fit)` and `residuals(fit)` use the retained training data.
`predict(fit; re_form = :zero)` returns the fixed-effect mean. The
Gaussian post-fit probes compare these calls with the pinned R fit by unit
and response.

## NB2 dispersion and simulation

See the [matched NB2 checkpoint](nb2-checkpoint.md) for the rank-two
per-response fit and the explicit Julia option for shared dispersion.
The wide Gaussian fit with `unique = false` also supports
`simulate(fit; nsim = 3)` on its retained training units. Use
`condition_on_RE = true` to keep the fitted latent scores and
`format = :matrix` for one column per draw.

## Gaussian selection and grouping

For a quoted wide Gaussian formula with `unique = false`, compare ranks
by R's cell-count BIC using `select_lv(formula, wide; unit = :unit,
d_max = 2, criterion = :bic)`. The Julia default counts units. Both
criteria were checked on data where they select different ranks. This
comparison does not settle differences in Hessian eligibility.

The joint Gaussian grouping probes compare a latent `unit` tier with
independent `cluster` effects and a separate crossed `cluster2` tier.
The models retain the observations and group incidences. The fixed means
match R's explicit `re_form = ~0`. Use Julia `re_form = :all` on a training
fit to match R's default conditional prediction on these files.

## Continuous and temporal workflows

The [Beta, Gamma, exposure and temporal checkpoint](continuous-temporal-and-exposure.md)
records both dispersion defaults, the Poisson exposure option, and the
ordinary Gaussian AR1 fit and replay.

## Paired tutorials

The [R tutorial](gaussian-r.md) uses `gllvmTMB()`. The
[Julia tutorial](gaussian-julia.md) uses `gllvm`. Both use the same two
input files, generated by the commands above.
Load the candidate R library before rendering these tutorials. The renderer executes the code blocks from clean R and Julia sessions and
writes the inputs, output logs and HTML copies to the requested directory.

```sh
python3 -B tools/r_oracle/run_gaussian_tutorials.py \
  --out /path/to/output --julia-project /path/to/julia-project
```
