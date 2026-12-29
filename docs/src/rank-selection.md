# Choose phylogenetic and nonphylogenetic latent ranks

The [R rank-selection tutorial](https://itchyshin.github.io/gllvmTMB/articles/model-selection-latent-rank.html) shows the companion gllvmTMB workflow.

Use `select_lv(Y, sources; ranks, criterion)` when more than one
covariance source can carry shared trait axes. Rows of `Y` are traits
and columns are measurement units. The examples use fixed phylogenetic
and nonphylogenetic kernels.

For one ordinary Gaussian latent source with a separate intercept per
response, run the [wide or long formula comparison](@ref diagnostic-rank-display).

## Compare a Gaussian rank grid

The synthetic example has five traits measured on 24 units. Rank zero
for the phylogenetic source keeps a separate phylogenetic variance
for each trait. It sets cross-trait phylogenetic covariances to zero.
The observation SD is fixed at 0.1 across all candidates. When an
identity kernel with free trait variances can absorb the same variance as
a free observation SD, use a justified finite positive `sigma_eps_fixed`.
Distinct source names label the model components. Check whether the
projected kernels and variance terms allow those components to be estimated
separately.

The names `phy` and `tip` in this grid come from the two
`SourceCovariance` calls below. You can also pass an unnamed
candidate tuple in source order and inspect `grid.source_terms` for
the mapping. With a formula, put `d = "auto"` on each term whose
rank you want to search. A numeric `d` fixes that term.

```@example structured_rank
using DelimitedFiles, GLLVModels, LinearAlgebra

assets = joinpath(pkgdir(GLLVModels), "docs", "src", "assets")
read_traits(name) = readdlm(joinpath(assets, name), ','; header=true)[1]
Y = permutedims(Float64.(read_traits("structured-rank-gaussian.csv")))
n = size(Y, 2)
K = [0.82^abs(i-j) for i in 1:n, j in 1:n]
sources = [
    SourceCovariance(K; groups=1:n, name=:phy, rank=1, unique=true),
    SourceCovariance(Matrix{Float64}(I, n, n);
                     groups=1:n, name=:tip, rank=1, unique=true),
]
grid = select_lv(Y, sources; ranks=(phy=0:1, tip=1:2),
                 criterion=:bic, sigma_eps_fixed=0.1)
[(ranks=a.ranks, status=a.status, bic=a.bic) for a in grid.attempts]
```

```@example structured_rank
println("Selected ranks ", grid.best.ranks)
differences = [(ranks=a.ranks, delta_bic=a.bic - grid.best.bic)
               for a in grid.attempts if a.status === :ok]
using Markdown # hide
limit = max(1.0, maximum(row -> row.delta_bic, differences)) # hide
rows = map(differences) do row # hide
    label = "($(row.ranks.phy), $(row.ranks.tip))" # hide
    value = round(row.delta_bic; digits=1) # hide
    "<tr><th scope='row'>$label</th><td>$value</td><td aria-hidden='true'><meter min='0' max='$limit' value='$(row.delta_bic)'>$value</meter></td></tr>" # hide
end # hide
Markdown.HTML("<table><caption>BIC difference from the best Gaussian candidate</caption><thead><tr><th scope='col'>Ranks (phylogenetic, nonphylogenetic)</th><th scope='col'>ΔBIC</th><th scope='col' aria-hidden='true'>Relative size</th></tr></thead><tbody>$(join(rows))</tbody></table>") # hide
```

Lower ΔBIC is preferred in this comparison. BIC uses 120 observed cells
in this example. Omit a source from
`ranks` to keep its specified rank. To compare scores within a small
tolerance, examine `grid.ties` and the differences from the best
eligible score. This grid supplies point fits. Any later uncertainty
analysis conditional on the chosen ranks omits rank-selection uncertainty.

## Inspect a grid with failed fits

The short run below stops before optimisation and keeps each attempt
in the result. An information-criterion winner from an incomplete
grid has `provisional = true`. If every candidate fails, `best` is
`nothing`.

```@example structured_rank
short = select_lv(Y, sources; ranks=(phy=0:1, tip=1:2), criterion=:bic,
                  sigma_eps_fixed=0.1, iterations=0)
[(ranks=a.ranks, status=a.status, message=a.message) for a in short.attempts]
```

## Return the selected fit directly

Pass the same rank grid and criterion to `fit_gllvm` to receive the
selected fit. The info log includes the comparison under `selection`.

```@example structured_rank
fit = fit_gllvm(Y, sources; ranks=(phy=0:1, tip=1:2),
                criterion=:bic, sigma_eps_fixed=0.1)
isnothing(fit) ? nothing : loglikelihood(fit)
```

The shortcut returns `nothing` if no fit qualifies or the full-data
refit fails. Use `select_lv` when you need the full comparison as a
return value. For blocked selection, pass the same `folds` and
`criterion=:blocked_cv` to `fit_gllvm`. The logged result includes each
candidate's fold scores and diagnostics. For one ordinary latent term,
omitting `K` from `fit_gllvm(Y; ...)` searches positive ranks with the
single-term selector.

## Compare Gaussian ranks with missing responses

Hold out blocks of six units from the same Gaussian example. This
version has one missing response. Each fit uses the observed training
cells, and each score uses the joint conditional density of the observed
held cells. A required fold without a score leaves the comparison
without a winner.

```@example structured_rank
gaussian_mask = trues(size(Y))
gaussian_mask[4, 8] = false
gaussian_folds = repeat(1:4; inner=6)
gaussian_cv = select_lv(Y, sources; ranks=(phy=0:1, tip=1:2),
                        criterion=:blocked_cv, folds=gaussian_folds,
                        mask=gaussian_mask, sigma_eps_fixed=0.1)
[(ranks=a.ranks, status=a.status, blocked_cv=a.blocked_cv) for a in gaussian_cv.attempts]
```

```@example structured_rank
last(gaussian_cv.attempts).folds
```

Each candidate uses the same 119 observed cells. The second fold
holds out 29 observations and the other three hold out 30 each.
Lower `blocked_cv` means higher total held log density.


## Compare Gaussian ranks for two fixed kernels

Use two named `SourceCovariance` terms when each kernel describes a
different relationship among the same groups. Here each group has
one measurement column, the Gaussian observation SD is fixed at 0.25,
and each source has its own trait-specific diagonal variances.

```julia
using GLLVModels, DelimitedFiles, LinearAlgebra

kernel_assets = joinpath(pkgdir(GLLVModels), "docs", "src", "assets")
kernel_file(suffix) = joinpath(kernel_assets, "structured-rank-two-kernel-$suffix.csv")
kernel_data, _ = readdlm(kernel_file("responses"), ','; header=true)
kernel_y = permutedims(Matrix{Union{Missing,Float64}}(
    map(x -> x == "NA" ? missing : Float64(x), kernel_data[:, 3:end])))
kernel_groups = collect(axes(kernel_y, 2))
kernel_folds = Int.(kernel_data[:, 2])
effective_kernel(suffix) = readdlm(kernel_file(suffix), ',', Float64) + 1e-8I
kernel_sources = [
    SourceCovariance(effective_kernel("left"); groups=kernel_groups, name=:left, rank=1, unique=true),
    SourceCovariance(effective_kernel("right"); groups=kernel_groups, name=:right, rank=1, unique=true),
]
kernel_cv = select_lv(kernel_y, kernel_sources; ranks=(left=1:2, right=1:2),
                      criterion=:blocked_cv, site_groups=kernel_groups, folds=kernel_folds,
                      sigma_eps_fixed=0.25)
[(attempt.ranks, attempt.blocked_cv, attempt.status) for attempt in kernel_cv.attempts]
[(attempt.ranks, fold.fold, fold.message) for attempt in kernel_cv.attempts
    for fold in attempt.folds if ismissing(fold.log_score)]
kernel_cv.best === nothing ? nothing : kernel_cv.best.ranks
```

The synthetic fixture has 98 measured cells across 20 groups. Each
fold fits 15 groups and scores the other five. The small diagonal
adjustment matches the effective kernels used by the R example.
Both kernels contribute covariance between training and held groups.
All 16 fold scores are available and the example selects (1,1).
A failed required fold leaves the grid undecided.

For this design, `gaussian_restarts=true` tries up to three
starts per fit. Each start may use up to 500 iterations, the same cap as
an ordinary fit. R's restart keeps smaller caps of 210, 145 and 145
iterations for its three starts. The training fit
for each fold is chosen by its training likelihood among starts
that pass the fit checks. Inspect the attempt records alongside
the fold scores.

```julia
kernel_restart_cv = select_lv(
    kernel_y, kernel_sources; ranks=(left=1:2, right=1:2),
    criterion=:blocked_cv, site_groups=kernel_groups, folds=kernel_folds,
    sigma_eps_fixed=0.25, gaussian_restarts=true,
)
[(attempt.ranks, attempt.blocked_cv, attempt.status) for attempt in kernel_restart_cv.attempts]
first(kernel_restart_cv.restart_attempts)
kernel_restart_cv.best === nothing ? nothing : kernel_restart_cv.best.ranks
```

This option uses fixed positive observation SD, trait intercepts,
one measurement per shared group and positive ranks for both kernels.
Leave the optimizer and its iteration cap at their defaults. A value of
`iterations` other than 500 is refused with `gaussian_restarts=true`.

The restart is off by default (`gaussian_restarts=false`). With the
default, each fold is fitted from one starting point. In Julia, a fold fit
that does not converge is retried once with BFGS, a second optimizer, from the
same starting point. A fold that still fails leaves the comparison without a
winner. On this example both settings score all 16 folds in Julia and in R and select (1,1). The restart is
what brings the held scores together. The largest paired held-score
gap between R and Julia is 0.00041 with the restart and 4.0 without
it. On the same data with the two omitted cells restored (100 cells),
the gap is 0.030 with the restart and 4.1 without it. These
comparisons come from one fixture.

The default does fail on other data. To see how often, we simulated 30
datasets with this design: 20 groups, five traits, the same two kernels and
observation SD, the same two omitted cells, and one or two latent axes drawn
at random for each kernel. We ran the default and `gaussian_restarts` in both
packages, on Julia 1.10.14. With the default, R returned no winner on 11 of the 30
datasets, each time because a training fit stopped with singular convergence in
at least one fold, and Julia returned no winner on 1. On the 19 datasets where both returned a winner, they chose
different ranks on 8. (Julia 1.13.5 gave the same no-winner counts. With the
default it chose a different rank on 2 datasets, so the two packages differed
on 7 of the 19 instead of 8.) With the restart, R returned a winner on all 30 and
changed its choice on 1 of the 19 datasets where its default had returned one.
Julia's restart returned a winner on 29 of the 30, on both Julia versions. The
one without a winner is dataset 14: at ranks (2,2) all three attempts in one
fold stopped at the 500-iteration cap. The two packages chose the same ranks on
26 of the 29 datasets where both restarts returned a winner. An earlier version
of the Julia restart gave its three attempts only 210, 145 and 145 iterations,
the caps R's restart still uses. It
returned no winner on 19 of the 30 because at least one fold ended with "No
eligible Gaussian kernel fit after three starts". Read these counts as one
simulation design, not as a rate for your data.

The quoted Julia formula uses the same named kernels as the R formula.
`kernel_labels` lists the group labels in matrix row order. Each name in
`ranks` comes from that term's `name` argument. A numeric `d` fixes the
rank for the term. This example searches both terms, giving
`habitat` a single candidate. To hold `habitat` fixed in the formula,
set its `d = 1` and use `ranks=(ancestry=1:2,)`. The returned ranks
then list only the searched term. Restarts still require both terms
to have positive ranks.

```julia
kernel_formula = :(y ~ 1 +
    kernel_latent(unit, K=K_left, name="ancestry", d="auto", unique=true) +
    kernel_latent(unit, K=K_right, name="habitat", d="auto", unique=true))
kernel_label_order = String.(kernel_data[:, 1])
kernel_auto = gllvm(
    kernel_formula, kernel_y, (unit=kernel_label_order,);
    kernel_env=(K_left=effective_kernel("left"), K_right=effective_kernel("right")),
    kernel_labels=kernel_label_order, ranks=(ancestry=1:2, habitat=[1]),
    criterion=:blocked_cv, folds=kernel_folds, sigma_eps_fixed=0.25,
    gaussian_restarts=true, g_tol=1e-5, return_selection=true,
)
kernel_auto.selection.attempts
```

This quoted route covers two named Gaussian kernels on the same grouping
with fixed positive observation SD. The restart option requires one
measurement per group. Read each attempt's fold scores before using
`kernel_auto.fit`; a required failed fold withholds the winner.

To include diagonal-only trait covariances for either source, use
`ranks=(left=0:1, right=0:1)`. This four-candidate grid selects (0,0) on the same
measured fixture. Each source retains one trait variance per trait
and has no shared latent loadings at rank zero.

## Compare Gaussian ranks for crossed groups

Four terms recur in the crossed examples below.

- *Measured-cell BIC* is BIC in which the sample size is the number of
  measured response values, one per trait in each column. Missing values
  are not counted.
- *Blocked cross-validation (CV)* leaves out whole groups. Each fold refits
  the model without one group and scores the held-out responses with the
  refitted estimates. The rank pair with the highest total held score wins.
- *Singular convergence* is the message that R's default optimizer, `nlminb`,
  gives when it cannot find a direction that improves the fit. The fit may
  sit on a flat region or a boundary instead of at the best point.
- The *Poisson limit* is a fit whose extra spread has shrunk to zero, so the
  counts vary no more than a Poisson count does. The likelihood then has no
  finite best dispersion, and the selector marks that candidate ineligible.

Download the [responses](assets/rank-crossed-gaussian.csv), the
[left kernel](assets/rank-crossed-left.csv) and the
[right kernel](assets/rank-crossed-right.csv) into your working directory.
The example has one measurement column for each pairing of a left and
right group. The observation SD is fixed at 0.25. To predict a new left
group with known right groups, hold out its columns together.

```julia
using GLLVModels, DelimitedFiles, LinearAlgebra

data, _ = readdlm("rank-crossed-gaussian.csv", ','; header = true)
left, right = Int.(data[:, 2]), Int.(data[:, 3])
Y = permutedims(map(x -> x == "NA" ? missing : Float64(x), data[:, 4:end]))
K_left = readdlm("rank-crossed-left.csv", ',', Float64) + 1e-8I
K_right = readdlm("rank-crossed-right.csv", ',', Float64) + 1e-8I

sources = [
    SourceCovariance(K_left; groups = left, name = :left, mode = :latent, rank = 1, unique = true),
    SourceCovariance(K_right; groups = right, name = :right, mode = :latent, rank = 1, unique = true),
]
ranks = (left = 0:1, right = 0:1)
ic = select_lv(Y, sources; ranks, criterion = :bic, sigma_eps_fixed = 0.25)
cv = select_lv(Y, sources; ranks, criterion = :blocked_cv,
               folds = left, sigma_eps_fixed = 0.25)

[(attempt.ranks, attempt.aic, attempt.bic, attempt.status) for attempt in ic.attempts]
[(attempt.ranks, attempt.blocked_cv, attempt.status) for attempt in cv.attempts]
[(attempt.ranks, fold.fold, fold.n_train, fold.n_held, fold.log_score, fold.message)
 for attempt in cv.attempts for fold in attempt.folds]
```

This fixture has 98 measured cells. Cell BIC and blocked CV both
choose `left = 0, right = 0`, retaining separate trait variances for
each source. AIC chooses `left = 1, right = 1`. Group BIC is unavailable
because the sources define different groups.

The fold table shows all 20 comparisons. A held left group contributes
19 or 20 measured cells. Every right group has measured responses in the
corresponding training data. A missing required fold score leaves the
blocked comparison without a winner. Intervals from a selected fit are
conditional on its chosen ranks.

The left groups define the held folds in both calls. R supplies
`folds = data$left` and keeps `unit = "measurement"` for the measurement IDs.
Julia counts measurement columns in its group fields
when `site_groups` is omitted. Here `site_groups = left` is unavailable
because the other source projection varies within each left group.
Use the measured-cell counts and fold labels to compare the same
holdouts. Separate fitting can produce different means or covariances
and therefore different held scores.

## Compare Poisson ranks for two named kernels

Download the [counts](assets/structured-rank-named-poisson.csv),
[left kernel](assets/structured-rank-named-poisson-left.csv), and
[right kernel](assets/structured-rank-named-poisson-right.csv) into
your working directory. Keep the file order because each row
corresponds to the same row and column of both kernels. Both
kernels act on the same 20 groups.
There is one row per group, with five count responses and two
unmeasured cells. Rank zero keeps a separate variance for each
trait in that source. Each training fold needs a positive measured
count for every trait.

```julia
using GLLVModels, DelimitedFiles, LinearAlgebra

data, _ = readdlm("structured-rank-named-poisson.csv", ','; header = true)
groups = axes(data, 1)
folds = Int.(data[:, 2])
Y = permutedims(map(x -> x == "NA" ? missing : Int(x), data[:, 3:end]))
K_left = readdlm("structured-rank-named-poisson-left.csv", ',', Float64) + 1e-8I
K_right = readdlm("structured-rank-named-poisson-right.csv", ',', Float64) + 1e-8I
sources = [
    SourceCovariance(K_left; groups, name = :left, mode = :indep),
    SourceCovariance(K_right; groups, name = :right, mode = :indep),
]
ranks = (left = 0:1, right = 0:1)
family = GLLVModels.Poisson()

ic = select_lv(Y, sources; ranks, criterion = :bic, family, site_groups = groups)
cv = select_lv(Y, sources; ranks, criterion = :blocked_cv, family, folds, site_groups = groups)

display([(a.ranks, a.aic, a.bic, a.bic_sites, a.status) for a in ic.attempts])
display([(a.ranks, a.blocked_cv, a.status) for a in cv.attempts])
display([(a.ranks, f.fold, f.n_train, f.n_held, f.log_score, f.message)
 for a in cv.attempts for f in a.folds])
```

Cell BIC uses the 98 measured counts and selects (0,0). Group BIC
uses the 20 groups and selects (1,1), as do AIC and blocked CV.
Each fold holds out five groups and scores 24 or 25 measured counts.
The fitted scores can differ across packages. In this example, the first
fold for ranks (0,1) differs by about 4.5 log units and reverses the
order of (0,0) and (0,1) under blocked CV.
Read the fold messages when scores are missing. A missing required
fold withholds the selection. Intervals from the selected model
are conditional on its ranks.

## Compare site BIC for three crossed Poisson groups

Download the [counts](assets/rank-crossed-poisson.csv),
[left kernel](assets/rank-crossed-left.csv) and
[right kernel](assets/rank-crossed-right.csv) into one directory.
The third grouping is derived from the two group columns.
Keep the left and right ranks at zero and vary the third rank.

With site-based BIC, supply the right-group labels for the penalty.
The left-group labels still define the blocked-CV folds. On
this fixture, site BIC selects `(0, 0, 0)` from the two candidates.

```julia
using GLLVModels, DelimitedFiles

data, _ = readdlm("rank-crossed-poisson.csv", ','; header = true)
left, right = Int.(data[:, 2]), Int.(data[:, 3])
third = (left .+ right .- 2) .% 5 .+ 1
Y = permutedims(Int.(data[:, 4:end]))
K_left = readdlm("rank-crossed-left.csv", ',', Float64)
K_right = readdlm("rank-crossed-right.csv", ',', Float64)
K_third = [0.4^abs(i - j) for i in 1:5, j in 1:5]
sources = [
    SourceCovariance(K_left; groups = left, name = :left, rank = 1, unique = true),
    SourceCovariance(K_right; groups = right, name = :right, rank = 1, unique = true),
    SourceCovariance(K_third; groups = third, name = :third, rank = 1, unique = true),
]
candidates = ([0], [0], 0:1)
family = GLLVModels.Poisson()

site_options = (; ranks = candidates, criterion = :bic_sites,
                family, site_groups = right)
site_bic = select_lv(Y, sources; site_options...)
site_fit = fit_gllvm(Y, auto_rank.(sources); site_options..., return_selection = true)
site_rows(selection) = [(; row.ranks, row.status, row.bic_sites) for row in selection.attempts]
@assert site_bic.complete && isequal(site_rows(site_bic), site_rows(site_fit.selection))
site_rows(site_bic)
@show site_rows(site_bic) site_bic.best.ranks
```

## Compare COM-Poisson ranks across held clades

For a smaller formula example with the same call in both languages,
see [Compare named COM-Poisson ranks](gllvmtmb-parity.md#compare-compoisson-ranks).

Download the [counts](assets/structured-rank-compoisson-responses.csv)
and [clade kernel](assets/structured-rank-compoisson-kernel.csv) to
your working directory. This optional example compares two fixed
sources on the same groups. Rank zero retains separate trait
variances within its source. The conditional predictor is the log
rate, and each training fit estimates one shared dispersion exponent.

Run this example to compare four rank pairs in four held-clade
folds. The reference run took about 19 minutes with one Julia and
one BLAS thread.

```julia
using DelimitedFiles, GLLVModels, LinearAlgebra

counts, _ = readdlm("structured-rank-compoisson-responses.csv", ',', Any; header=true)
group = Int.(counts[:, 1])
folds = Int.(counts[:, 2])
site_groups = ["clade-$id" for id in group]
Y = Union{Missing,Float64}[x == "NA" ? missing : Float64(x)
                           for x in permutedims(counts[:, 4:6])]

K_phy = readdlm("structured-rank-compoisson-kernel.csv", ',', Float64)
K_tip = Matrix{Float64}(I, size(K_phy)...)
sources = [
    SourceCovariance(K_phy; groups=group, name=:phy, mode=:indep),
    SourceCovariance(K_tip; groups=group, name=:tip, mode=:indep),
]

cv = select_lv(Y, sources; ranks=(phy=0:1, tip=0:1), family=COMPoisson(),
               criterion=:blocked_cv, folds, site_groups)

display([(a.ranks, a.blocked_cv, a.status) for a in cv.attempts])
display([(a.ranks, f.fold, f.message) for a in cv.attempts
         for f in a.folds if f.message !== nothing])
if cv.best !== nothing && cv.best.fit !== nothing
    display((ranks=cv.best.ranks, measured=nobs(cv.best.fit)))
end
```

| Ranks (phy, tip) | Blocked CV loss |
|---|---:|
| (0, 0) | 1709.580 |
| (0, 1) | 1710.132 |
| (1, 0) | 1711.337 |
| (1, 1) | 1711.496 |

Each fold fits 858 measured training counts in 48 groups and
predicts 286 held counts in 16 groups. The loss is the negative
sum of approximate joint log scores for the held clades. Smaller
loss is preferred. The selected pair is (0, 0), with a refit on
all 1,144 measured counts. If any required fold lacks a score,
the comparison keeps its diagnostic and withholds selection.
Use blocked CV for this COM-Poisson workflow.

## Compare NB2 ranks for two crossed groups

The five count responses follow a negative binomial model with a
quadratic mean-variance relationship (NB2). The two kernels describe
different groupings of the same twenty measurements. Keep the left
rank at zero and compare zero and one for the right source. At rank
zero a source adds no shared trait axis, but it still gives each trait
its own variance, because both sources are built with `unique = true`.
The counts have no missing cells, as in the NB1 example below.

Download the [counts](assets/rank-crossed-nb2.csv), [left kernel](assets/rank-crossed-left.csv) and [right kernel](assets/rank-crossed-right.csv) into one directory.
The code adds `1e-8I` to each kernel, as in the Gaussian crossed example,
to match the small diagonal term that R adds.

```julia
using GLLVModels, DelimitedFiles, LinearAlgebra

data, _ = readdlm("rank-crossed-nb2.csv", ','; header = true)
left, right = Int.(data[:, 2]), Int.(data[:, 3])
Y = permutedims(Int.(data[:, 4:end]))
K_left = readdlm("rank-crossed-left.csv", ',', Float64) + 1e-8I
K_right = readdlm("rank-crossed-right.csv", ',', Float64) + 1e-8I
sources = [
    SourceCovariance(K_left; groups = left, name = :left, rank = 1, unique = true),
    SourceCovariance(K_right; groups = right, name = :right, rank = 1, unique = true),
]
candidates = (left = [0], right = 0:1)
family = GLLVModels.NegativeBinomial(1.4, 0.5)

bic = select_lv(Y, sources; ranks = candidates, criterion = :bic, family)
cv_options = (; ranks = candidates, criterion = :blocked_cv, family,
              folds = left, site_groups = left)
cv = select_lv(Y, sources; cv_options...)
fit = fit_gllvm(Y, auto_rank.(sources); cv_options..., return_selection = true)
@show bic.best.ranks cv.best.ranks
foreach(row -> println(row.ranks, " ", row.status), bic.attempts)
@assert cv.complete
@assert bic.best.ranks == cv.best.ranks == fit.selection.best.ranks == (left = 0, right = 0)
candidate_rows(selection) = [
    (; row.ranks, row.status, score = row.blocked_cv, row.folds) for row in selection.attempts
]
@assert isequal(candidate_rows(cv), candidate_rows(fit.selection))
```

Both measured-cell BIC and blocked CV select `(0, 0)`, as R does. Each CV
fold holds out one complete left group, and there are five folds per
candidate. All ten folds are scored on this fixture. The BIC run differs from
R in one respect: Julia marks the `(0, 1)` candidate as not converged (the
optimizer stopped with a gradient norm of 2.1e-5), so `bic.complete` is
`false` even though `(0, 0)` has the lower BIC of the two. Passing
`optimizer = Optim.BFGS()` (after `using Optim`) did not change this on the
same data. Julia 1.10.14 and 1.13.5 gave the same result. If a CV fold fails,
read its `message` in `cv.attempts`, because the selector withholds a CV winner
while any required fold has no score.

Use measured-cell BIC (`criterion = :bic`) for crossed sources, as in the NB1
example below.

## Compare NB1 ranks for two crossed groups

The five count responses follow a negative binomial model with a
variance proportional to the mean (NB1). The two kernels describe
different groupings of the same twenty measurements. Keep the left
rank at zero and compare zero and one for the right source. At rank
zero a source adds no shared trait axis, but it still gives each trait
its own variance, because both sources are built with `unique = true`.

The crossed NB1 and beta-binomial examples use complete count tables, with
no missing cells. R stops with an error on an incomplete crossed NB1, NB2
or beta-binomial response. Julia NB1 with missing cells uses its earlier
route instead of the crossed route used here, so R and Julia cannot be
compared on such data.

Download the [counts](assets/rank-crossed-nb1.csv), [left kernel](assets/rank-crossed-left.csv) and [right kernel](assets/rank-crossed-right.csv) into one directory.
The code adds `1e-8I` to each kernel, as in the Gaussian crossed example,
to match the small diagonal term that R adds.

```julia
using GLLVModels, DelimitedFiles, LinearAlgebra

data, _ = readdlm("rank-crossed-nb1.csv", ','; header = true)
left, right = Int.(data[:, 2]), Int.(data[:, 3])
Y = permutedims(Int.(data[:, 4:end]))
K_left = readdlm("rank-crossed-left.csv", ',', Float64) + 1e-8I
K_right = readdlm("rank-crossed-right.csv", ',', Float64) + 1e-8I
sources = [
    SourceCovariance(K_left; groups = left, name = :left, rank = 1, unique = true),
    SourceCovariance(K_right; groups = right, name = :right, rank = 1, unique = true),
]
candidates = (left = [0], right = 0:1)
family = GLLVModels.NB1()

bic = select_lv(Y, sources; ranks = candidates, criterion = :bic, family)
cv_options = (; ranks = candidates, criterion = :blocked_cv, family,
              folds = left, site_groups = left)
cv = select_lv(Y, sources; cv_options...)
fit = fit_gllvm(Y, auto_rank.(sources); cv_options..., return_selection = true)
@show bic.best.ranks cv.best.ranks
foreach(row -> println(row.folds), cv.attempts)
@assert bic.complete && cv.complete
@assert bic.best.ranks == (left = 0, right = 0)
@assert cv.best.ranks == fit.selection.best.ranks == (left = 0, right = 1)
candidate_rows(selection) = [
    (; row.ranks, row.status, score = row.blocked_cv, row.folds) for row in selection.attempts
]
@assert isequal(candidate_rows(cv), candidate_rows(fit.selection))
```

The two candidate grids are complete on this fixture. Measured-cell BIC selects `(0, 0)`, and blocked CV selects `(0, 1)`. Each CV fold holds out one complete
left group, and there are five folds per candidate. If a fold fails,
read the `message` of each fold in `cv.attempts`. The selector withholds a CV winner while
any required fold has no score. For example, a fit with lower dispersion
can reach the Poisson limit. Rerun with `optimizer = Optim.BFGS()` (after
`using Optim`, as in the beta-binomial example below) or with different
folds, and report which folds failed.

Use measured-cell BIC (`criterion = :bic`) for crossed sources. The two
sources define different groups, so there is no single group count for
`:bic_sites`.

## Compare beta-binomial ranks for two crossed groups

Each of the five traits records successes out of 24 trials at each
measurement. The beta-binomial model allows extra variation in the
success probability. Keep the left rank at zero and compare ranks zero
and one for the right source. Rank zero retains the trait-specific
variances specified by each source.

Download the [counts](assets/rank-crossed-betabinomial.csv), [left kernel](assets/rank-crossed-left.csv) and [right kernel](assets/rank-crossed-right.csv) into one directory.
The code adds `1e-8I` to each kernel, as in the Gaussian crossed example,
to match the small diagonal term that R adds.

```julia
using GLLVModels, DelimitedFiles, LinearAlgebra

data, _ = readdlm("rank-crossed-betabinomial.csv", ','; header = true)
left, right = Int.(data[:, 2]), Int.(data[:, 3])
Y = permutedims(Int.(data[:, 4:end]))
K_left = readdlm("rank-crossed-left.csv", ',', Float64) + 1e-8I
K_right = readdlm("rank-crossed-right.csv", ',', Float64) + 1e-8I
sources = [
    SourceCovariance(K_left; groups = left, name = :left, rank = 1, unique = true),
    SourceCovariance(K_right; groups = right, name = :right, rank = 1, unique = true),
]
candidates = (left = [0], right = 0:1)
family = GLLVModels.BetaBinom(5.0)
N = fill(24, size(Y))

bic = select_lv(Y, sources; ranks = candidates, criterion = :bic, family, N)
cv_options = (; ranks = candidates, criterion = :blocked_cv, family, N,
              folds = left, site_groups = left)
cv = select_lv(Y, sources; cv_options...)
fit = fit_gllvm(Y, auto_rank.(sources); cv_options..., return_selection = true)
@show bic.best.ranks cv.best.ranks
foreach(row -> println(row.folds), cv.attempts)
@assert bic.complete && cv.complete
held = [fold.log_score for row in cv.attempts for fold in row.folds]
@assert length(held) == 10 && all(isfinite, held)
@assert bic.best.ranks == cv.best.ranks == fit.selection.best.ranks == (left = 0, right = 0)
candidate_rows(selection) = [
    (; row.ranks, row.status, score = row.blocked_cv, row.folds) for row in selection.attempts
]
@assert isequal(candidate_rows(cv), candidate_rows(fit.selection))
```

The two candidate grids are complete on this fixture. Both measured-cell
BIC and blocked CV select `(0, 0)`. Each CV fold holds out one complete
left group, and there are five folds per candidate. If a fold fails,
read the `message` of each fold in `cv.attempts`. The selector withholds a CV winner while
any required fold has no score. Rerun with `optimizer = Optim.BFGS()` (after
`using Optim`, shown further down) or with different folds, and report which
folds failed. With other trial counts or
other data, a fit can fail a different check, so read the message instead of
expecting this fixture's result.

A cell with only one trial is not a failed fold. Both packages stop with an
error before any fold is scored: R asks for at least two trials per observed
cell, and Julia raises an `ArgumentError` with the same requirement. A
missing response is different, as the limits after the table explain.

Use measured-cell BIC (`criterion = :bic`) for crossed sources. The two
sources define different groups, so there is no single group count for
`:bic_sites`.

Holding out right groups tests a different prediction task. Both
packages score all eight right-group folds on this fixture and select
`(0, 0)`. R recovers a singular default training fit by retrying with
BFGS on the same training data. Explicit R optimizer settings take
precedence. Inspect every fold when changing the grouping.

```julia
right_options = (; ranks=candidates, criterion=:blocked_cv, family, N,
                 folds=right, site_groups=right)
right_cv = select_lv(Y, sources; right_options...)
right_fit = fit_gllvm(Y, auto_rank.(sources); right_options..., return_selection=true)
@assert right_cv.complete && right_cv.best.ranks == (left=0, right=0)
@assert sum(length(c.folds) for c in right_cv.attempts) == 8
@assert isequal(candidate_rows(right_cv), candidate_rows(right_fit.selection))
[(c.ranks, f.fold, f.log_score, f.message) for c in right_cv.attempts for f in c.folds]
```

R and Julia agree on seven of the eight held scores and on the selected
ranks. They differ on the second fold for ranks `(0, 1)`: R scores
-81.675 and the Julia default scores -82.352. On that training fold the
Julia default stops at a log-likelihood of -224.9544, below the -224.9379
that R reaches, and still reports convergence. Both reach a result that
the optimizer calls successful, so the difference does not show up as a
failed fold. The selected ranks `(0, 0)` do not change.

To get the R score, pass an Optim BFGS optimizer. `select_lv` and
`fit_gllvm` forward the `optimizer` argument to every candidate fit, so
it applies to the training folds and to the final refit. GLLVModels loads
Optim but does not re-export it, so add Optim to your environment with
`import Pkg; Pkg.add("Optim")` and load it first. With BFGS all eight
right-group folds match the R scores.

```julia
using Optim

bfgs_options = (; right_options..., optimizer = Optim.BFGS())
bfgs_cv = select_lv(Y, sources; bfgs_options...)
@assert bfgs_cv.complete && bfgs_cv.best.ranks == (left=0, right=0)
[(c.ranks, f.fold, f.log_score) for c in bfgs_cv.attempts for f in c.folds]
```

An explicit optimizer replaces the default one, so Julia does not retry.
When a rank choice is close, refit with another optimizer and compare the
results.

## Compare NB2 ranks with repeated counts

Download the [counts](assets/structured-rank-named-nb2.csv),
[left kernel](assets/structured-rank-named-nb2-left.csv), and
[right kernel](assets/structured-rank-named-nb2-right.csv) into
your working directory. The matrices use the group order in
the count file, with one row and column per group.

Both kernels act on the same 40 groups. Each group has two rows
with five negative-binomial responses per row. Four counts are missing.
Give both rows in a group the same fold label. The two observations
share the same group-level latent effects, and the model estimates
one NB2 size per trait.

```julia
using GLLVModels, DelimitedFiles, LinearAlgebra

data, _ = readdlm("structured-rank-named-nb2.csv", ','; header = true)
group_labels = data[:, 1]
groups = Int.(indexin(group_labels, unique(group_labels)))
folds = Int.(data[:, 2])
Y = permutedims(map(x -> x == "NA" ? missing : Int(x), data[:, 3:end]))
K_left = readdlm("structured-rank-named-nb2-left.csv", ',', Float64) + 1e-8I
K_right = readdlm("structured-rank-named-nb2-right.csv", ',', Float64) + 1e-8I
sources = [
    SourceCovariance(K_left; groups, name = :left, mode = :indep),
    SourceCovariance(K_right; groups, name = :right, mode = :indep),
]
ranks = (left = 0:1, right = 0:1)
family = GLLVModels.NegativeBinomial(1.0, 0.5)

ic = select_lv(Y, sources; ranks, criterion = :bic, family, site_groups = groups)
cv = select_lv(Y, sources; ranks, criterion = :blocked_cv, family, folds, site_groups = groups)

display([(a.ranks, a.aic, a.bic, a.bic_sites, a.status) for a in ic.attempts])
display([(a.ranks, a.blocked_cv, a.status) for a in cv.attempts])
display([(a.ranks, f.fold, f.groups_held, f.n_held, f.log_score, f.message)
 for a in cv.attempts for f in a.folds])
```

Cell BIC uses 396 measured counts and group BIC uses 40 groups.
Both favor ranks (0,0) here. The AIC scores favor (0,1). In blocked
CV each fold holds out ten groups, with 98 or 100 measured counts.
It chooses (0,0). A failed required fold withholds the selection. To try
another optimizer, pass `optimizer = Optim.BFGS()` after `using Optim`, as in the
beta-binomial example above.
The training and joint likelihoods use the same training estimates,
including each trait's fitted size. Any intervals from the final fit
are conditional on the selected ranks.

### Use the same repeated-group design for Poisson counts

Download the [Poisson counts](assets/structured-rank-repeated-poisson.csv).
They use the same group order, kernels and row layout as the NB2 example.
Reuse the two sources, candidate ranks and fold assignments.

```julia
poisson_data, _ = readdlm("structured-rank-repeated-poisson.csv", ','; header = true)
@assert poisson_data[:, 1] == group_labels
Y_poisson = permutedims(map(x -> x == "NA" ? missing : Int(x), poisson_data[:, 3:end]))
poisson_folds = Int.(poisson_data[:, 2])
poisson_family = GLLVModels.Poisson()

poisson_ic = select_lv(Y_poisson, sources; ranks, criterion = :bic,
                       family = poisson_family, site_groups = groups)
poisson_cv = select_lv(Y_poisson, sources; ranks, criterion = :blocked_cv,
                       family = poisson_family, folds = poisson_folds, site_groups = groups)

display([(a.ranks, a.aic, a.bic, a.bic_sites, a.status) for a in poisson_ic.attempts])
display([(a.ranks, a.blocked_cv, a.status) for a in poisson_cv.attempts])
```

This Poisson example also has 396 measured counts from 40 groups.
On these counts AIC, cell BIC, group BIC and blocked CV all favor
ranks (0,1). The selected ranks depend on both the responses and the
criterion. Check held cell counts, finite scores and any fold messages
before interpreting the selected fit.

### Compare ranks for repeated NB1 counts

Download the [NB1 counts](assets/structured-rank-repeated-nb1.csv) and reuse
the group kernels from the NB2 example. NB1 models conditional variance
proportional to the mean. Each trait has a dispersion parameter, estimated
using only the training groups in each fold.

```julia
nb1_data, _ = readdlm("structured-rank-repeated-nb1.csv", ','; header = true)
@assert nb1_data[:, 1] == group_labels && Int.(nb1_data[:, 2]) == folds
Y_nb1 = permutedims(map(x -> x == "NA" ? missing : Int(x), nb1_data[:, 3:end]))
nb1_family = GLLVModels.NB1()

nb1_ic = select_lv(Y_nb1, sources; ranks, criterion = :bic,
                    family = nb1_family, site_groups = groups)
nb1_cv = select_lv(Y_nb1, sources; ranks, criterion = :blocked_cv,
                    family = nb1_family, folds, site_groups = groups)

display([(a.ranks, a.aic, a.bic, a.bic_sites, a.status) for a in nb1_ic.attempts])
display([(a.ranks, a.blocked_cv, a.status) for a in nb1_cv.attempts])
display(only(a.folds for a in nb1_cv.attempts if Tuple(a.ranks) == (1, 1)))
```

On this example, AIC and both BIC conventions choose (0,0) in R and
Julia. Blocked CV chooses (1,1) in R and (0,0) in Julia. The same
training estimates produce the same held scores in both packages.
The optimizers found different estimates for (1,1), especially in fold
three. Inspect the fold scores and messages alongside the selected ranks.

#### Try training-only restarts

For these measured NB1 responses, you can try additional starts when
both kernels have rank one. Each fit uses only training responses to
form its starts and select an eligible training solution. Held counts
enter only when the chosen training fit is scored. The other candidate
ranks use the ordinary fit. Inspect the recorded attempts alongside the
fold scores, especially when the leading losses are close. The
source-based call fits one intercept per trait.

`count_restarts` shares `iterations` among its starts, so this call passes
`iterations = 1500`. With all four NB1 starts that is 375 each. The same value is
the iteration cap for the other candidates' ordinary fits.

```julia
options = (; ranks, criterion = :blocked_cv, family = nb1_family,
           folds, site_groups = groups, iterations = 1500, count_restarts = true)
nb1_retry = select_lv(Y_nb1, sources; options...)
display([(a.ranks, a.blocked_cv, a.status) for a in nb1_retry.attempts])
display(nb1_retry.restart_attempts)

nb1_fit = fit_gllvm(Y_nb1, auto_rank.(sources); options..., return_selection = true)
@assert nb1_retry.complete && nb1_retry.best !== nothing &&
        nb1_retry.best.fit !== nothing && nb1_fit.fit !== nothing
@assert isequal([(a.ranks, a.blocked_cv, a.folds) for a in nb1_retry.attempts],
                [(a.ranks, a.blocked_cv, a.folds) for a in nb1_fit.selection.attempts])
```

The restart is off by default (`count_restarts=false`). With the
default, Julia and R choose different ranks from the same data: Julia
chooses `(0, 0)` and R `(1, 1)`. A required fold that fails would
leave either package without a winner. With the restart on, both
choose `(1, 1)`. The largest paired held-score gap is 0.00018 on
Julia 1.10.14 and 1.07 on Julia 1.13.5. On 1.13.5 the whole difference
is one fold of the `(1, 1)` candidate, which scores 1.07 higher than in R
and on 1.10.14. The default gap is 3.0.

These figures come from runs with Julia's default settings. When Julia
runs with bounds checking on (`--check-bounds=yes`, as in its test suite),
the gaps are 0.00019 on 1.10.14 and 0.00018 on 1.13.5, and the one-fold
jump on 1.13.5 does not appear.

To check sensitivity to the observation mask, omit the third measured
trait-two count in each fold. On that 392-count fixture, the default
fits again choose `(0, 0)` in Julia and `(1, 1)` in R, with a largest
paired held-score gap of 1.96. With the restart on, Julia (with its
extra BFGS start) and R both select `(1, 1)` and return all 16 held
scores. The largest paired held-score difference is 0.0594. This
agreement is for these two masks of one fixture. It does not show that
the restart should be the default, and it does not carry over to
other data. Inspect the fold scores and the restart diagnostics when
comparing the selected ranks across packages.

## Compare Gaussian ranks with repeated measurements

Download the [Gaussian measurements](assets/structured-rank-repeated-gaussian.csv)
and reuse the two named kernels and group labels from the NB2 example.
The repeated rows share their latent group effects. Two measurements
of the same trait within a group differ because of observation error.
The model can estimate a common observation SD when the measured
cells separate both group covariance patterns and the observation variance.

```julia
gaussian_data, _ = readdlm("structured-rank-repeated-gaussian.csv", ','; header = true)
@assert gaussian_data[:, 2] == group_labels && Int.(gaussian_data[:, 3]) == folds
Y_gaussian = permutedims(map(x -> x == "NA" ? missing : Float64(x), gaussian_data[:, 4:end]))

gaussian_ic = select_lv(Y_gaussian, sources; ranks, criterion = :bic, site_groups = groups)
gaussian_cv = select_lv(Y_gaussian, sources; ranks, criterion = :blocked_cv, folds,
                        site_groups = groups)

display([(a.ranks, a.aic, a.bic, a.bic_sites, a.status) for a in gaussian_ic.attempts])
display(sort([(a.ranks, a.blocked_cv, a.status) for a in gaussian_cv.attempts]; by = row -> row[2]))
```

Each fold holds out all rows of ten groups. The conditional Gaussian
score uses that fold's training estimates, including its observation
SD. AIC chooses (0,1), and cell BIC, group BIC and blocked CV choose
(0,0) in both packages on this example. The two lowest blocked-CV
losses differ by about 0.26. Inspect individual fold scores before
interpreting a close comparison.

## Compare ranks for grouped binomial responses

Supply integer successes in `Y` and trial sizes in `N`. Each
observed group of trials contributes one cell to the BIC sample size.
The example uses 12 to 15 trials per trait and unit.

```@example structured_rank
Y = permutedims(Int.(read_traits("structured-rank-binomial.csv")))
p, n = size(Y)
N = [12 + mod(i+j, 4) for j in 1:p, i in 1:n]
K = [0.65^abs(i-j) for i in 1:n, j in 1:n]
sources = [
    SourceCovariance(K; groups=1:n, name=:phy, rank=1, unique=true),
    SourceCovariance(Matrix{Float64}(I, n, n);
                     groups=1:n, name=:tip, rank=1, unique=true),
]
grid = select_lv(Y, sources; ranks=(phy=0:2, tip=1:2), criterion=:bic,
                 family=GLLVModels.Binomial(), N)
[(ranks=a.ranks, status=a.status, bic=a.bic) for a in grid.attempts]
```

To compare predictive scores, assign the same folds for every candidate.
Here we hold out ten units at a time. Give repeated measurements from
each unit the same fold. The training fit excludes the held successes
and their denominators. Lower `blocked_cv` values indicate higher total
held log density. Inspect the fold scores and messages before interpreting
the comparison.

```@example structured_rank
folds = repeat(1:4; inner=n ÷ 4)
blocked = select_lv(Y, sources; ranks=(phy=0:1, tip=1:2), criterion=:blocked_cv,
                    folds, site_groups=1:n, family=GLLVModels.Binomial(), N)
[(ranks=a.ranks, score=a.blocked_cv, folds=a.folds) for a in blocked.attempts]
```

### Keep trial totals with observed binomial counts

For the logit link, a Boolean `mask` marks observed success and
trial pairs. The selector can also derive a mask from `missing` in
`Y`. An observed zero in `Y` still contributes its trial total.
Use the same unit folds across ranks. The example omits five
cells and leaves their denominators out of the fit and score.

```@example structured_rank
binomial_mask = trues(size(Y))
for (trait, unit) in enumerate((3, 13, 24, 35, 38))
    binomial_mask[trait, unit] = false
end
masked_binomial_sources = [
    SourceCovariance(K + 1e-8I; groups=1:n, name=:phy, mode=:indep),
    SourceCovariance(Matrix{Float64}(I, n, n); groups=1:n, name=:tip, mode=:indep),
]
masked_binomial = select_lv(Y, masked_binomial_sources; ranks=(phy=0:1, tip=0:1),
                             criterion=:blocked_cv, folds, site_groups=1:n,
                             family=GLLVModels.Binomial(), N, mask=binomial_mask)
[(a.ranks, a.status, a.blocked_cv) for a in masked_binomial.attempts]
```

```@example structured_rank
masked_binomial.attempts[1].folds
```

The fold rows report observed cells, trials, successes and score
diagnostics. Each grouped training trait needs observed successes
and failures. Use `criterion=:bic` and omit `folds` for
observed-cell BIC.

## Compare binomial ranks with a complementary log-log link

Keep the link fixed across the rank grid. This example has
24 groups with six measurements each. The rows of `Y_link`
and `N_link` correspond to traits, and the columns correspond
to measurements.

```julia
using DelimitedFiles, GLLVModels, LinearAlgebra

link_dir = joinpath(pkgdir(GLLVModels), "docs", "src", "assets")
link_counts = first(readdlm(joinpath(link_dir, "structured-rank-cloglog.csv"), ',', Int; header=true))
link_trials = first(readdlm(joinpath(link_dir, "structured-rank-cloglog-trials.csv"), ',', Int; header=true))
@assert link_counts[:, 1] == link_trials[:, 1]
groups_link = link_counts[:, 1]
Y_link = permutedims(link_counts[:, 2:end])
N_link = permutedims(link_trials[:, 2:end])
link_units = sort(unique(groups_link))
K_link = 0.58 .^ abs.(link_units .- link_units')
binomial_sources = [SourceCovariance(K_link; groups=groups_link, name=:phy, mode=:indep),
                    SourceCovariance(Matrix{Float64}(I, size(K_link)...);
                                     groups=groups_link, name=:tip, mode=:indep)]
binomial_grid = select_lv(Y_link, binomial_sources; ranks=(phy=0:1, tip=0:1),
                          criterion=:bic, family=GLLVModels.Binomial(),
                          N=N_link, link=CLogLogLink(), site_groups=groups_link)
[(a.ranks, a.nobs, a.status, a.message, a.bic) for a in binomial_grid.attempts]
binomial_grid.best === nothing ? nothing : binomial_grid.best.ranks
```

Use `ProbitLink()` for probit. For single trials, supply a
matrix of zeros and ones and omit `N`. Cell BIC counts each
measured pair once. Give every column from a group the same
fold label in `binomial_fold`.

```julia
binomial_fold = cld.(groups_link, 6)
binomial_cv = select_lv(Y_link, binomial_sources; ranks=(phy=0:1, tip=0:1),
                        criterion=:blocked_cv, family=GLLVModels.Binomial(),
                        N=N_link, link=CLogLogLink(), folds=binomial_fold,
                        site_groups=groups_link)
[(a.ranks, a.folds) for a in binomial_cv.attempts]
binomial_cv.best === nothing ? nothing : binomial_cv.best.ranks
```

The selector fits on the training groups in each fold. It
uses the held trial totals in the approximate joint log
probability of the held groups. If a fold cannot be fitted
or scored, its row carries a message and selection returns
without a winner.

### Omit unmeasured success–trial pairs

With either link, a Boolean `mask` omits both members of a pair.
A measured zero still contributes its denominator. Omit the first
measurement of trait 1 and the second measurement of trait 3 in
each fold. The comparison counts 424 measured cells.

```julia
link_mask = trues(size(Y_link))
for fold in unique(binomial_fold)
    columns = findall(==(fold), binomial_fold)
    link_mask[1, columns[1]] = false
    link_mask[3, columns[2]] = false
end
masked_link_grid = select_lv(Y_link, binomial_sources; ranks=(phy=0:1, tip=0:1),
    criterion=:bic, family=GLLVModels.Binomial(), N=N_link, link=CLogLogLink(),
    site_groups=groups_link, mask=link_mask)
[(a.ranks, a.nobs, a.status, a.message, a.bic) for a in masked_link_grid.attempts]
```

The selector can also infer the same omissions from a missing
success or trial count. Each training trait needs measured successes
and failures, and each fold here has 318 measured training cells
and 106 measured held cells.

```julia
Y_link_missing = Matrix{Union{Missing,Int}}(Y_link)
N_link_missing = Matrix{Union{Missing,Int}}(N_link)
Y_link_missing[1, .!link_mask[1, :]] .= missing
N_link_missing[3, .!link_mask[3, :]] .= missing
masked_link_cv = select_lv(Y_link_missing, binomial_sources; ranks=(phy=0:1, tip=0:1),
    criterion=:blocked_cv, family=GLLVModels.Binomial(), N=N_link_missing,
    link=CLogLogLink(), site_groups=groups_link, folds=binomial_fold)
[(; a.ranks, f.fold, f.n_train, f.n_held, f.trials_train, f.trials_held, f.log_score, f.message)
 for a in masked_link_cv.attempts for f in a.folds]
```

Inspect the message for each missing score. Pass the same options
to `fit_gllvm(Y_link_missing, binomial_sources; ...)` to return the
selected fit.

## Compare Gaussian measurements and Gamma amounts

Use `Normal()` for responses measured on the real line and `Gamma()`
for strictly positive amounts. Download the
[responses](assets/structured-rank-mixed-gaussian-gamma.csv) and
[group kernel](assets/structured-rank-mixed-poisson-gamma-kernel.csv)
into your working directory. The Gaussian traits share one residual SD.
Each Gamma trait estimates its own shape. Repeated Gaussian measurements
within groups identify the residual SD separately from the group effects.

```julia
using GLLVModels, DelimitedFiles, LinearAlgebra

data, _ = readdlm("structured-rank-mixed-gaussian-gamma.csv", ','; header = true)
groups, folds = Int.(data[:, 1]), Int.(data[:, 2])
Y = permutedims(map(x -> x == "NA" ? missing : Float64(x), data[:, 3:end]))
K = readdlm("structured-rank-mixed-poisson-gamma-kernel.csv", ',', Float64) + 1e-8I
sources = [
    SourceCovariance(K; groups, name = :phy, mode = :indep),
    SourceCovariance(Matrix{Float64}(I, size(K)...); groups, name = :tip, mode = :indep),
]
family = [GLLVModels.Normal(), GLLVModels.Gamma(), GLLVModels.Normal(),
          GLLVModels.Gamma(), GLLVModels.Gamma()]
ranks = (phy = 0:1, tip = 0:1)
ic = select_lv(Y, sources; family, ranks, site_groups = groups, criterion = :bic)
cv = select_lv(Y, sources; family, ranks, site_groups = groups, criterion = :blocked_cv, folds)

[(a.ranks, a.aic, a.bic, a.bic_sites, a.status) for a in ic.attempts]
[(a.ranks, a.blocked_cv, a.status) for a in cv.attempts]
[(a.ranks, f.fold, f.n_train, f.n_held, f.log_score, f.message)
 for a in cv.attempts for f in a.folds]
```

The example compares four rank pairs on 392 measured cells from
40 groups. Cell BIC uses the 392 cells and site BIC uses 40 groups.
Each blocked fit uses 294 observed training cells and scores 98 held
cells. Both parts of a held log score use the training fit's
`gaussian_sd` and `shapes`. Here AIC, both BICs and blocked CV select
(1,1). A missing required score leaves the blocked comparison without
a winner. Intervals from the selected fit are conditional on its chosen
ranks.

## Compare Gaussian measurements, Poisson counts and Gamma amounts

Compare both source ranks for a response matrix with real-valued
measurements, counts and positive amounts. Download the
[response table](assets/structured-rank-mixed-gaussian-poisson-gamma.csv)
and the [group kernel](assets/structured-rank-mixed-poisson-gamma-kernel.csv)
into your working directory. Each column of the response table has its
own family. Julia stores the traits as rows of `Y`, so the family vector
follows the same trait order after transposing. Here `t1` and `t3` are
Gaussian, `t2` and `t5` are Gamma, and `t4` is Poisson.

```julia
using GLLVModels, DelimitedFiles, LinearAlgebra

table, _ = readdlm("structured-rank-mixed-gaussian-poisson-gamma.csv", ','; header=true)
groups, folds = Int.(table[:, 1]), Int.(table[:, 2])
Y = permutedims(map(x -> x == "NA" ? missing : Float64(x), table[:, 3:end]))
K = readdlm("structured-rank-mixed-poisson-gamma-kernel.csv", ',', Float64)
sources = [
    SourceCovariance(K + 1e-8I; groups, name=:phy, mode=:indep),
    SourceCovariance(Matrix{Float64}(I, size(K)...); groups, name=:tip, mode=:indep),
]
family = [GLLVModels.Normal(), GLLVModels.Gamma(), GLLVModels.Normal(),
          GLLVModels.Poisson(), GLLVModels.Gamma()]
options = (; family, ranks=(phy=0:1, tip=0:1), site_groups=groups)
ic = select_lv(Y, sources; options..., criterion=:bic)
cv = select_lv(Y, sources; options..., criterion=:blocked_cv, folds)

[(; a.ranks, a.aic, a.bic, a.bic_sites, a.status) for a in ic.attempts]
[(; a.ranks, a.blocked_cv, a.status) for a in cv.attempts]
[(; a.ranks, f.fold, f.n_train, f.n_held, f.log_score, f.message)
 for a in cv.attempts for f in a.folds]

selected = fit_gllvm(Y, sources; options..., criterion=:blocked_cv, folds)
```

![Blocked cross-validation loss by phylogenetic and nonphylogenetic rank. The pair (1,1) has the lowest loss.](assets/structured-rank-mixed-gaussian-poisson-gamma-cv.png)

Cell BIC counts 392 measured responses and group BIC counts 40 groups.
Each held fold contains ten whole groups and 98 measured responses. The
other 30 groups supply 294 responses to the training fit. The Gaussian
traits share one residual SD. Each Gamma trait estimates its own shape,
and each Poisson trait uses its log mean without an extra dispersion
parameter. Each held score uses only the parameters estimated in its
training fit. A score can be positive when a measured held response uses
a continuous density. A fold with only measured counts uses probability
mass and its log score must be nonpositive.

Both BIC conventions and blocked CV choose ranks `(phy=1, tip=1)` on
this fixture. Some trait-specific source variances approach zero. AIC and
BIC count all nominal free parameters for each rank pair, including these
near-zero variance terms. The shortcut returns the full-data fit at the
selected ranks and reports the same comparison in its log. If a required fold
fails, inspect its `message`. The blocked comparison then has no winner
and the shortcut returns `nothing`. Intervals from the selected fit are
conditional on its chosen ranks.

## Compare ranks for Poisson counts and Gamma amounts

Supply a family vector in trait order to compare ranks for counts and
positive amounts in the same model. The Gamma traits have separate
fitted shapes. Both families use log means. Save the
[response table](assets/structured-rank-mixed-poisson-gamma.csv)
and the [group kernel](assets/structured-rank-mixed-poisson-gamma-kernel.csv)
in your working directory before running the example.

```julia
using GLLVModels, DelimitedFiles, LinearAlgebra

pg_data, _ = readdlm("structured-rank-mixed-poisson-gamma.csv", ','; header=true)
pg_kernel = readdlm("structured-rank-mixed-poisson-gamma-kernel.csv", ',', Float64)
pg_groups = Int.(pg_data[:, 1])
pg_folds = Int.(pg_data[:, 2])
pg_y = permutedims(Matrix{Union{Missing,Float64}}(
    map(x -> x == "NA" ? missing : Float64(x), pg_data[:, 3:end])))
pg_sources = [
    SourceCovariance(pg_kernel + 1e-8I; groups=pg_groups, name=:phy, rank=1, unique=true),
    SourceCovariance(Matrix{Float64}(I, size(pg_kernel)...);
                     groups=pg_groups, name=:tip, rank=1, unique=true),
]
pg_families = [GLLVModels.Gamma(), GLLVModels.Gamma(),
               GLLVModels.Poisson(), GLLVModels.Poisson(), GLLVModels.Poisson()]
pg_options = (; family=pg_families, ranks=(phy=0:1, tip=1:2), site_groups=pg_groups)
pg_bic = select_lv(pg_y, pg_sources; pg_options..., criterion=:bic)
pg_cv = select_lv(pg_y, pg_sources; pg_options..., criterion=:blocked_cv, folds=pg_folds)
[(; a.ranks, a.aic, a.bic, a.bic_sites, a.status) for a in pg_bic.attempts]
[(; a.ranks, a.blocked_cv, a.status) for a in pg_cv.attempts]
[(; a.ranks, f.fold, f.log_score, f.message) for a in pg_cv.attempts for f in a.folds]
pg_bic.best === nothing ? nothing : pg_bic.best.ranks
pg_cv.best === nothing ? nothing : pg_cv.best.ranks
```

The fixture has 392 measured outcomes across 40 groups. There are
two Gamma traits and three Poisson traits. Each fold estimates the
model on 30 groups (294 measured outcomes) and scores the other ten
groups (98 outcomes). Cell BIC uses the 392 measured outcomes and
group BIC uses the 40 groups. Blocked CV loss is the negative sum
of the held log scores. Use smaller values for each comparison.
Set `criterion=:bic_sites` to select by group BIC.

| Phylogenetic rank | Nonphylogenetic rank | AIC | Cell BIC | Group BIC | Blocked CV loss |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 1686.60 | 1773.97 | 1723.76 | 844.57 |
| 0 | 2 | 1657.11 | 1760.37 | 1701.02 | 820.38 |
| 1 | 1 | 1651.29 | 1758.51 | 1696.89 | 814.00 |
| 1 | 2 | 1658.37 | 1781.48 | 1710.73 | 817.33 |

All four criteria choose (1,1) on this fixture. For a missing held
score, read the message in the fold table. One missing required
score withholds the CV winner. Intervals from the selected fit
are conditional on its chosen ranks.

## Compare ranks for hurdle Poisson counts

The [paired hurdle formula guide](gllvmtmb-parity.md#compare-hurdle-ranks)
uses `responses(...)` with explicit unit and cluster columns, then compares
held scores. The matrix workflow below also accepts named covariance sources.


Use `GLLVModels.HurdlePoisson()` with a named source grid when you want occurrence
and positive counts to have separate predictors. The occurrence
component estimates one logit intercept per trait. The zero-truncated
Poisson component uses both covariance sources on its log mean.
Measured zeros inform occurrence and count toward cell BIC. Positive
counts inform both components. The code converts `NA` to `missing` to
exclude unmeasured cells from both likelihood components.

```julia
using GLLVModels, DelimitedFiles, LinearAlgebra

hurdle_assets = joinpath(pkgdir(GLLVModels), "docs", "src", "assets")
hurdle_data, _ = readdlm(joinpath(hurdle_assets, "structured-rank-hurdle-poisson.csv"),
                        ','; header=true)
hurdle_kernel, _ = readdlm(joinpath(hurdle_assets, "structured-rank-mixed-exponential-kernel.csv"),
                          ',', Float64; header=true)
hurdle_groups = Int.(hurdle_data[:, 1])
hurdle_folds = Int.(hurdle_data[:, 2])
hurdle_y = permutedims(Matrix{Union{Missing,Float64}}(
    map(x -> x == "NA" ? missing : Float64(x), hurdle_data[:, 3:end])))
hurdle_sources = [
    SourceCovariance(hurdle_kernel + 1e-8I; groups=hurdle_groups, name=:phy, rank=1, unique=true),
    SourceCovariance(Matrix{Float64}(I, size(hurdle_kernel)...);
                     groups=hurdle_groups, name=:tip, rank=1, unique=true),
]
hurdle_ranks = (phy=0:1, tip=1:2)
hurdle_bic = select_lv(hurdle_y, hurdle_sources; ranks=hurdle_ranks,
                       family=GLLVModels.HurdlePoisson(), criterion=:bic, site_groups=hurdle_groups)
hurdle_cv = select_lv(hurdle_y, hurdle_sources; ranks=hurdle_ranks,
                      family=GLLVModels.HurdlePoisson(), criterion=:blocked_cv,
                      site_groups=hurdle_groups, folds=hurdle_folds)
[(attempt.ranks, attempt.bic, attempt.status) for attempt in hurdle_bic.attempts]
[(attempt.ranks, fold.fold, fold.message) for attempt in hurdle_cv.attempts
    for fold in attempt.folds if ismissing(fold.log_score)]
hurdle_cv.best === nothing ? nothing : hurdle_cv.best.ranks
```

The [response table](assets/structured-rank-hurdle-poisson.csv) contains
392 measured outcomes and 219 positive counts. Each fold trains on 30
groups (294 measured outcomes) and scores the other 10 groups (98 measured
outcomes). Cell BIC and blocked CV
select (0,1) on this Julia fixture. The selected fit stores occurrence
logits and the native positive-count fit in `count_fit`. Inspect each
attempt's folds if a required score is missing.

Keep every measurement of a group in the same fold. Each training trait
needs measured zeros, positives in at least two groups, and a count above
one. A held fold with only measured zeros contributes its occurrence log
probabilities. A failed required fold withholds the CV winner.

Pass the same options to `fit_gllvm(hurdle_y, hurdle_sources; ...)`
to return the selected fit directly. Its likelihood, observation count,
and parameter count include both components.

## Compare ranks for hurdle negative binomial counts

Use `GLLVModels.HurdleNB()` with named ranks when the positive counts
need an estimated negative binomial size. Each trait has its own size
and occurrence intercept. The two covariance ranks act on the
positive-count mean. Each measured zero contributes to occurrence
and the cell BIC sample size. An unmeasured cell contributes to
neither likelihood component.

```julia
using GLLVModels, DelimitedFiles, LinearAlgebra

nb2_assets = joinpath(pkgdir(GLLVModels), "docs", "src", "assets")
nb2_data, _ = readdlm(joinpath(nb2_assets, "structured-rank-hurdle-nbinom2.csv"),
                     ','; header=true)
nb2_kernel, _ = readdlm(joinpath(nb2_assets, "structured-rank-mixed-exponential-kernel.csv"),
                       ',', Float64; header=true)
nb2_groups = Int.(nb2_data[:, 1])
nb2_folds = Int.(nb2_data[:, 2])
nb2_y = permutedims(Matrix{Union{Missing,Float64}}(
    map(x -> x == "NA" ? missing : Float64(x), nb2_data[:, 3:end])))
nb2_sources = [
    SourceCovariance(nb2_kernel + 1e-8I; groups=nb2_groups, name=:phy, rank=1, unique=true),
    SourceCovariance(Matrix{Float64}(I, size(nb2_kernel)...);
                     groups=nb2_groups, name=:tip, rank=1, unique=true),
]
nb2_ranks = (phy=0:1, tip=1:2)
nb2_bic = select_lv(nb2_y, nb2_sources; ranks=nb2_ranks,
                    family=GLLVModels.HurdleNB(), criterion=:bic, site_groups=nb2_groups)
nb2_cv = select_lv(nb2_y, nb2_sources; ranks=nb2_ranks,
                   family=GLLVModels.HurdleNB(), criterion=:blocked_cv,
                   site_groups=nb2_groups, folds=nb2_folds)
[(attempt.ranks, attempt.bic, attempt.status, attempt.message) for attempt in nb2_bic.attempts]
[(attempt.ranks, fold.fold, fold.message) for attempt in nb2_cv.attempts
    for fold in attempt.folds if ismissing(fold.log_score)]
nb2_cv.best === nothing ? nothing : nb2_cv.best.ranks
```

The [response table](assets/structured-rank-hurdle-nbinom2.csv) pairs
each measured positive count with a zero in the same group. The 784
measured outcomes include 392 positives. Keep each group together. Each
fold trains on 30 groups (588 measured outcomes) and scores the other
10 groups (196 measured outcomes). Cell BIC selects (0,1). All 16
held scores are finite, and blocked CV selects (0,2). The selected fit
stores the positive-count model in `count_fit`.

A size near the Poisson limit can make a candidate ineligible. Inspect
the candidate and fold messages before using the selected fit. Inference
from the selected fit is conditional on its ranks.

## Compare ranks for hurdle Beta responses

Use `BetaHurdle()` to fit a trait-specific logit intercept for occurrence
and a Beta model for the positive proportions. Each trait has its own
Beta precision. The two covariance ranks act on the logit mean of the
positive part. Use zeros and proportions between `1e-12` and `1 - 1e-12`,
inclusive. The code reads unmeasured cells as `missing`.

```julia
using GLLVModels, DelimitedFiles, LinearAlgebra

beta_assets = joinpath(pkgdir(GLLVModels), "docs", "src", "assets")
beta_data, _ = readdlm(joinpath(beta_assets, "structured-rank-hurdle-beta.csv"),
                      ','; header=true)
beta_kernel, _ = readdlm(joinpath(beta_assets, "structured-rank-hurdle-beta-kernel.csv"),
                        ',', Float64; header=true)
beta_groups = Int.(beta_data[:, 1])
beta_folds = Int.(beta_data[:, 2])
beta_y = permutedims(Matrix{Union{Missing,Float64}}(
    map(x -> x == "NA" ? missing : Float64(x), beta_data[:, 3:end])))
beta_sources = [
    SourceCovariance(beta_kernel + 9.99999988371414e-09I;
                     groups=beta_groups, name=:phy, rank=1, unique=true),
    SourceCovariance(Matrix{Float64}(I, size(beta_kernel)...);
                     groups=beta_groups, name=:tip, rank=1, unique=true),
]
beta_options = (; family=BetaHurdle(), ranks=(phy=0:1, tip=1:2), site_groups=beta_groups)
beta_bic = select_lv(beta_y, beta_sources; beta_options..., criterion=:bic)
beta_cv = select_lv(beta_y, beta_sources; beta_options..., criterion=:blocked_cv,
                    folds=beta_folds)
[(attempt.ranks, attempt.bic, attempt.status) for attempt in beta_bic.attempts]
[(attempt.ranks, fold.fold, fold.message) for attempt in beta_cv.attempts
    for fold in attempt.folds if ismissing(fold.log_score)]
beta_cv.best === nothing ? nothing : beta_cv.best.ranks
```

The [response table](assets/structured-rank-hurdle-beta.csv) pairs 392
measured interior proportions with 392 measured zeros. Cell BIC counts
all 784 measured outcomes. Keep each group in a single fold. Each fit
trains on 30 groups (588 measured outcomes) and scores 10 held groups
(196 outcomes). Each training trait needs measured zeros and positive
proportions. A held block with zeros alone contributes occurrence mass.
The Beta contribution is a density, so a held log score can be positive.

Cell BIC and blocked CV both select (0,2) on this fixture. A missing
required fold score leaves the CV winner undecided. The selected fit
stores the Beta model in `positive_fit`, with trait precisions in
`positive_fit.precisions`. Inference is conditional on the selected ranks.

## Compare ranks for zero-inflated counts

Use `zi_poisson()` when the model has structural zeros in addition
to zeros that occur in the Poisson count process. Each trait has
its own probability of a structural zero. The two covariance
ranks act on the count predictor. Supply a measured zero and a
positive count for every trait.

```julia
using DelimitedFiles, LinearAlgebra

zip_file = joinpath(pkgdir(GLLVModels), "docs", "src", "assets", "structured-rank-zip.csv")
zip_data = first(readdlm(zip_file, ',', Int; header=true))
zip_groups = zip_data[:, 1]
Y_zip = permutedims(zip_data[:, 2:end])
units = sort(unique(zip_groups))
K_zip = round.(0.48 .^ abs.(units .- units'); sigdigits=15)
zip_sources = [SourceCovariance(K_zip + 1e-8I; groups=zip_groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, size(K_zip)...);
                                groups=zip_groups, name=:tip, mode=:indep)]
zip_grid = select_lv(Y_zip, zip_sources; ranks=(phy=0:1, tip=0:1),
                    criterion=:bic, family=GLLVModels.zi_poisson(), site_groups=zip_groups)
[(row.ranks, row.status, row.message, row.aic, row.bic) for row in zip_grid.attempts]
zip_grid.best === nothing ? nothing : zip_grid.best.ranks
```

The simulated example has six measurements per group. To compare
held-group prediction, assign all six columns of each group to the
same fold. Here each fold holds out six groups.

```julia
zip_folds = cld.(zip_groups, 6)
zip_cv = select_lv(Y_zip, zip_sources; ranks=(phy=0:1, tip=0:1),
                  criterion=:blocked_cv, family=GLLVModels.zi_poisson(),
                  folds=zip_folds, site_groups=zip_groups)
[(row.ranks, row.folds) for row in zip_cv.attempts]
zip_cv.best === nothing ? nothing : zip_cv.best.ranks
```

Each training fit estimates the count predictor and the structural-zero
probabilities. The selector uses those estimates for the approximate
joint log probability of the held groups. Inspect the fold messages
and compare close scores before interpreting the selected model. Any
required fold failure leaves the grid without a winner.

### Missing zero-inflated Poisson counts

Omit two measured counts in each fold of the same simulated dataset.
Pass a Boolean `mask` with the shape of `Y_zip` or use `missing` for
unmeasured counts. Keep each group's measurements in the same fold.

```julia
zip_mask = trues(size(Y_zip))
zip_mask[1, 36 .* (0:3) .+ 1] .= false
zip_mask[3, 36 .* (0:3) .+ 2] .= false
zip_options = (; ranks=(phy=0:1, tip=0:1), family=GLLVModels.zi_poisson(),
               site_groups=zip_groups, mask=zip_mask)
masked_zip_grid = select_lv(Y_zip, zip_sources; zip_options..., criterion=:bic)
[(; row.ranks, row.nobs, row.bic, row.status, row.message)
 for row in masked_zip_grid.attempts]

masked_zip_cv = select_lv(Y_zip, zip_sources; zip_options...,
                         criterion=:blocked_cv, folds=zip_folds)
[(ranks=row.ranks, fold=fold.fold, n_train=fold.n_train, n_held=fold.n_held,
  log_score=fold.log_score, message=fold.message)
 for row in masked_zip_cv.attempts for fold in row.folds]
masked_zip_cv.best === nothing ? nothing : masked_zip_cv.best.ranks
```

In the checked Linux run, BIC compared all four rank pairs on 424
measured cells. The blocked grid scored all 16 folds. Both criteria
selected `(phy = 0, tip = 0)`. Every fold used 318 measured training
cells and 106 measured held cells. Check the fold table if training
support is insufficient or a fit fails. A failed required fold
withholds the winner.

## Compare ranks for zero-inflated NB2 counts

Use `zi_nbinom2()` for a mixture with structural zeros and an
NB2 count component. The count variance depends on the fitted
mean and a trait-specific NB2 size. Each trait also has its own
structural-zero probability. Supply zeros and positive counts for
every trait.

```julia
using DelimitedFiles, LinearAlgebra

zinb2_file = joinpath(pkgdir(GLLVModels), "docs", "src", "assets", "structured-rank-zinb2.csv")
zinb2_data = first(readdlm(zinb2_file, ',', Int; header=true))
zinb2_groups = zinb2_data[:, 1]
Y_zinb2 = permutedims(zinb2_data[:, 2:end])
units = sort(unique(zinb2_groups))
K_zinb2 = round.(0.48 .^ abs.(units .- units'); sigdigits=15)
zinb2_sources = [SourceCovariance(K_zinb2 + 1e-8I; groups=zinb2_groups, name=:phy, mode=:indep),
                 SourceCovariance(Matrix{Float64}(I, size(K_zinb2)...);
                                  groups=zinb2_groups, name=:tip, mode=:indep)]
zinb2_grid = select_lv(Y_zinb2, zinb2_sources; ranks=(phy=0:1, tip=0:1),
                     criterion=:bic, family=GLLVModels.zi_nbinom2(), site_groups=zinb2_groups)
[(row.ranks, row.status, row.message, row.bic) for row in zinb2_grid.attempts]
zinb2_grid.best === nothing ? nothing : zinb2_grid.best.ranks
```

Read the candidate messages alongside the scores. Each rank pair
re-estimates the structural-zero probabilities and NB2 sizes.

To compare held-group prediction on the same data, assign all
measurements from a group to one fold.

```julia
zinb2_folds = cld.(zinb2_groups, 6)
zinb2_cv = select_lv(Y_zinb2, zinb2_sources; ranks=(phy=0:1, tip=0:1),
                    criterion=:blocked_cv, family=GLLVModels.zi_nbinom2(),
                    site_groups=zinb2_groups, folds=zinb2_folds)
[(a.ranks, a.status, a.blocked_cv) for a in zinb2_cv.attempts]
[(a.ranks, f.fold, f.message) for a in zinb2_cv.attempts for f in a.folds if ismissing(f.log_score)]
zinb2_cv.best === nothing ? nothing : zinb2_cv.best.ranks
```

Each training trait needs zeros and positive counts. The held score
uses that fold's training estimates of the count mean, NB2 size,
structural-zero probability and covariance. It is the difference
between the joint and training Laplace log likelihoods at those
estimates. A required fold failure leaves the comparison without a
winner. Intervals from the full-data refit are conditional on the
selected ranks.

Set unmeasured cells of a Boolean `mask` to `false`, or mark those
cells as `missing` in the response matrix. In each of the four folds,
omit the first measurement of trait 1 and the second measurement of
trait 3. This leaves 424 measured counts, including measured zeros.
Cell BIC uses the number of measured counts, and site BIC uses the
number of groups with measurements.

```julia
zinb2_mask = trues(size(Y_zinb2))
zinb2_mask[1, 1:36:end] .= false
zinb2_mask[3, 2:36:end] .= false
masked_zinb2_grid = select_lv(Y_zinb2, zinb2_sources; ranks=(phy=0:1, tip=0:1),
    criterion=:bic, family=GLLVModels.zi_nbinom2(), site_groups=zinb2_groups,
    mask=zinb2_mask)
[(row.ranks, row.status, row.nobs, row.bic, row.bic_sites, row.message)
 for row in masked_zinb2_grid.attempts]
```

Use the same mask for blocked CV. Each fold fits the NB2 sizes on its
measured training counts and uses those sizes in both terms of the held
score. Every training split needs at least two groups with measurements
and a measured zero and positive count for each trait. Each held split
needs at least one measured count.

```julia
masked_zinb2_cv = select_lv(Y_zinb2, zinb2_sources; ranks=(phy=0:1, tip=0:1),
    criterion=:blocked_cv, family=GLLVModels.zi_nbinom2(), site_groups=zinb2_groups,
    folds=zinb2_folds, mask=zinb2_mask)
zinb2_fold_table = [(; a.ranks, f.fold, f.n_train, f.n_held, f.log_score, f.message)
                    for a in masked_zinb2_cv.attempts for f in a.folds]
zinb2_fold_table
```

Each fold row reports 318 measured training counts and 106 measured held
counts. When a score is `missing`, inspect that row's `message` for the
reason. A failed required fold leaves `masked_zinb2_cv.best` as `nothing`.
Pass the same options to `fit_gllvm(Y_zinb2, zinb2_sources; ...)` to return
the selected fit directly.

In the checked local run, cell BIC chose `(phy = 0, tip = 0)`
and group BIC chose `(phy = 0, tip = 1)` in both packages. The
Julia blocked grid chose `(phy = 1, tip = 1)`. R chose
`(phy = 1, tip = 0)`. Both scorers agreed when given the same
fitted training parameters. One training fold reached a different
optimizer solution and accounted for most of the held-score difference.

#### Try training-only restarts for the masked comparison

On this layout, `count_restarts` tries alternative starts when the
relationship kernel has rank one and the independent group effect
has rank zero. The fit chooses an eligible start by training
likelihood, then scores its held counts. The other rank candidates
use their ordinary fits. Inspect the attempt diagnostics alongside
the fold scores.

`count_restarts` shares `iterations` among its starts, so these calls pass
`iterations=1500`. With all three zero-inflated NB2 starts that is 500 each. The
same value is the iteration cap for the other candidates' ordinary fits.

```julia
zinb2_retry = select_lv(Y_zinb2, zinb2_sources; ranks=(phy=0:1, tip=0:1),
    criterion=:blocked_cv, family=GLLVModels.zi_nbinom2(), site_groups=zinb2_groups,
    folds=zinb2_folds, mask=zinb2_mask, iterations=1500, count_restarts=true)
[(a.ranks, a.status, a.blocked_cv) for a in zinb2_retry.attempts]
zinb2_retry.restart_attempts

zinb2_fit = fit_gllvm(Y_zinb2, auto_rank.(zinb2_sources);
    ranks=(phy=0:1, tip=0:1), criterion=:blocked_cv,
    family=GLLVModels.zi_nbinom2(), site_groups=zinb2_groups,
    folds=zinb2_folds, mask=zinb2_mask, iterations=1500,
    count_restarts=true, return_selection=true)
@assert zinb2_retry.complete && zinb2_retry.best !== nothing &&
        zinb2_retry.best.fit !== nothing && zinb2_fit.fit !== nothing
@assert isequal([a.folds for a in zinb2_retry.attempts],
                [a.folds for a in zinb2_fit.selection.attempts])
```

The restart is off by default (`count_restarts=false`). With the default, R chooses
`(phy = 1, tip = 0)` and Julia chooses `(phy = 1, tip = 1)` on this
fixture. With the restart on, both choose `(phy = 1, tip = 0)`.
A second mask omits the third row of trait 1 and the fourth row of
trait 3 in each fold, which leaves 424 measured counts. The default
fits again choose `(1, 0)` in R and `(1, 1)` in Julia. The restart fits
both choose `(1, 0)`, and the largest paired held-score gap falls from
2.515 to 1.603.

These statements cover this one simulated fixture. Two separate checks
use a second simulated data set with 24 groups.

- Inner folds. Three inner folds use groups 1 to 18 (212 training and 106
  held cells per fit). R and Julia both score all 12 fold scores and both
  select `(phy = 0, tip = 1)`, with and without the restart. The largest
  paired fold-score gap is 0.577 without the restart and 0.000023 with it.
- Outer predictive score. The six reserved groups (106 cells) are scored once
  from a single fit of `(phy = 0, tip = 1)` to the 318 training cells. The
  score is -238.153 in R and -238.142 in Julia. Both policies select the same
  ranks, so this score cannot tell the two policies apart. R reported an
  unscaled curvature warning on that fit while the prior-scaled check passed.

Agreement on the inner folds does not establish agreement on the outer
score, and neither check changes the default.


## Compare ranks for zero-inflated binomial counts

Use `zi_binomial()` when each cell counts successes from a known
number of trials and a structural-zero component is part of the
model. Supply measured zeros and positive counts for each trait.
Each trait needs at least one measured cell with two or more trials. The rank acts on the binomial success predictor.
Each trait also has a structural-zero intercept.

```julia
using DelimitedFiles, LinearAlgebra

zib_file = joinpath(pkgdir(GLLVModels), "docs", "src", "assets", "structured-rank-zib.csv")
zib_data = first(readdlm(zib_file, ',', Int; header=true))
zib_groups = zib_data[:, 1]
Y_zib = permutedims(zib_data[:, 2:4])
N_zib = permutedims(zib_data[:, 5:7])
units = sort(unique(zib_groups))
K_zib = round.(0.48 .^ abs.(units .- units'); sigdigits=15)
zib_sources = [SourceCovariance(K_zib + 1e-8I; groups=zib_groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, size(K_zib)...);
                                groups=zib_groups, name=:tip, mode=:indep)]
zib_grid = select_lv(Y_zib, zib_sources; ranks=(phy=0:1, tip=0:1),
                    criterion=:bic, family=GLLVModels.zi_binomial(),
                    N=N_zib, site_groups=zib_groups)
[(a.ranks, a.status, a.message, a.aic, a.bic, a.bic_sites) for a in zib_grid.attempts]
zib_grid.best === nothing ? nothing : zib_grid.best.ranks
```

`N_zib` holds the trial counts in the same order as the successes
in `Y_zib`. BIC counts the observed trait cells, and `bic_sites`
counts groups. Read the diagnostics alongside the scores before using
the selected fit. Intervals from that fit are conditional on the
selected ranks.

For whole-group prediction, assign all columns of a group to the
same fold. Every training trait needs zeros, positive counts and at
least one cell with two or more trials.

```julia
zib_folds = cld.(zib_groups, 6)
zib_cv = select_lv(Y_zib, zib_sources; ranks=(phy=0:1, tip=0:1),
                   criterion=:blocked_cv, family=GLLVModels.zi_binomial(),
                   N=N_zib, site_groups=zib_groups, folds=zib_folds)
[(a.ranks, a.status, a.blocked_cv) for a in zib_cv.attempts]
[(a.ranks, f.fold, f.message) for a in zib_cv.attempts for f in a.folds
 if ismissing(f.log_score)]
zib_cv.best === nothing ? nothing : zib_cv.best.ranks
```

The held score subtracts the training Laplace log likelihood from
the joint Laplace log likelihood at that fold's training estimates.
Both calculations use the successes and trial counts for their own
cells. A failed required fold leaves the comparison without a winner.

This measured example omits the first measurement of trait 1 and the
second measurement of trait 3 in each fold. A `false` entry in the mask
omits both the success count and its denominator. The 424 measured
pairs contribute one observation each to cell BIC.

```julia
zib_mask = trues(size(Y_zib))
zib_mask[1, 1:36:end] .= false
zib_mask[3, 2:36:end] .= false
masked_zib_grid = select_lv(Y_zib, zib_sources; ranks=(phy=0:1, tip=0:1),
    criterion=:bic, family=GLLVModels.zi_binomial(), N=N_zib,
    site_groups=zib_groups, mask=zib_mask)
[(a.ranks, a.status, a.nobs, a.bic, a.bic_sites, a.message) for a in masked_zib_grid.attempts]
masked_zib_grid.best === nothing ? nothing : masked_zib_grid.best.ranks
```

You can also mark the successes or trial counts as `missing` and
leave out the mask. Omitting either value drops the whole pair.

```julia
Y_zib_missing = Matrix{Union{Missing,Int}}(Y_zib)
N_zib_missing = Matrix{Union{Missing,Int}}(N_zib)
Y_zib_missing[1, 1:36:end] .= missing
N_zib_missing[3, 2:36:end] .= missing
```

In blocked CV, the measured success and trial counts must provide
both a zero and a positive success count and at least one cell with
two or more trials in every training trait. The held score uses
each measured held cell's own denominator. The fold table reports
318 training and 106 held cells per fold, along with total trials.

```julia
masked_zib_cv = select_lv(Y_zib_missing, zib_sources; ranks=(phy=0:1, tip=0:1),
    criterion=:blocked_cv, family=GLLVModels.zi_binomial(), N=N_zib_missing,
    site_groups=zib_groups, folds=zib_folds)
[(; a.ranks, f.fold, f.n_train, f.n_held, f.trials_train, f.trials_held, f.log_score, f.message)
 for a in masked_zib_cv.attempts for f in a.folds]
masked_zib_cv.best === nothing ? nothing : masked_zib_cv.best.ranks
```

When a score is `missing`, inspect the fold's message. A failed
required fold leaves `masked_zib_cv.best` as `nothing`. Pass the same
options to `fit_gllvm(Y_zib_missing, zib_sources; ...)` to return the selected
fit directly.

In the checked local runs, both packages compared all four BIC
candidates and scored all 16 held folds. Cell BIC and blocked CV
selected `(phy = 0, tip = 0)`. Each fold had 4,293 training trials
and 1,431 held trials.

## Compare ranks for delta responses

Use a delta model for nonnegative measurements with genuine zeros
and continuous positive amounts. With `predictor=:shared`, the
linear predictor gives the log odds of occurrence and the location
of the positive amounts. For delta lognormal it is the mean of
`log(y)` among positive amounts. For delta Gamma its exponential
is the mean of the positive amounts.

```julia
using DelimitedFiles, LinearAlgebra

delta_dir = joinpath(pkgdir(GLLVModels), "docs", "src", "assets")
delta_data = first(readdlm(joinpath(delta_dir, "structured-rank-delta.csv"), ','; header=true))
delta_groups = String.(delta_data[:, 1])
delta_kernel = readdlm(joinpath(delta_dir, "structured-rank-delta-kernel.csv"), ',')
delta_units = String.(delta_kernel[2:end, 1])
delta_index = [findfirst(==(g), delta_units)::Int for g in delta_groups]
K_delta = Float64.(delta_kernel[2:end, 2:end])
delta_sources = [SourceCovariance(K_delta + 1e-8I; groups=delta_index, name=:phy, mode=:indep),
                 SourceCovariance(Matrix{Float64}(I, size(K_delta)...);
                                  groups=delta_index, name=:tip, mode=:indep)]
Y_delta = permutedims(Float64.(delta_data[:, 3:5]))
delta_grid = select_lv(Y_delta, delta_sources; ranks=(phy=0:1, tip=0:1),
                      criterion=:bic, family=DeltaLogNormal(), predictor=:shared,
                      site_groups=delta_groups)
[(a.ranks, a.status, a.message, a.aic, a.bic, a.bic_sites) for a in delta_grid.attempts]
delta_grid.best === nothing ? nothing : delta_grid.best.ranks
```

Use `DeltaGamma()` for positive amounts with a Gamma distribution.
The information-criterion comparison requires replicated groups,
measured zeros and at least two distinct positive amounts per trait.
Both sources retain a diagonal variance term per trait at rank zero.
BIC counts zeros as observed cells, and `bic_sites` counts groups.
Inspect each candidate's status and score before using the selected
fit. Intervals from the selected model condition on its ranks.

For prediction on held groups, assign all measurements in each
group to one fold. Each training trait needs zeros and at least
two distinct positive amounts.

```julia
delta_folds = Int.(delta_data[:, 2])
delta_cv = select_lv(Y_delta, delta_sources; ranks=(phy=0:1, tip=0:1),
                    criterion=:blocked_cv, family=DeltaLogNormal(), predictor=:shared,
                    site_groups=delta_groups, folds=delta_folds)
[(a.ranks, a.status, a.blocked_cv) for a in delta_cv.attempts]
[(a.ranks, f.fold, f.message) for a in delta_cv.attempts for f in a.folds
 if ismissing(f.log_score)]
delta_cv.best === nothing ? nothing : delta_cv.best.ranks
```

The held score subtracts the training Laplace log likelihood
from the joint Laplace log likelihood at the training estimates.
A positive amount contributes a density, so its log density can
be positive. A missing required fold score withholds the winner.

For either delta family, pass a Boolean `mask` or use `missing` in the
response matrix. An omitted cell contributes to neither occurrence nor
the amount likelihood. A measured zero still contributes to occurrence.
In this example, omit the first measurement of trait 1 and the second
measurement of trait 3 within each of the four recorded folds.

```julia
delta_mask = trues(size(Y_delta))
for fold in unique(delta_folds)
    columns = findall(==(fold), delta_folds)
    delta_mask[1, columns[1]] = false
    delta_mask[3, columns[2]] = false
end
masked_delta_grid = select_lv(Y_delta, delta_sources; ranks=(phy=0:1, tip=0:1),
    criterion=:bic_sites, family=DeltaLogNormal(), predictor=:shared,
    site_groups=delta_groups, mask=delta_mask)
[(a.ranks, a.status, a.nobs, a.bic_sites, a.message) for a in masked_delta_grid.attempts]
masked_delta_grid.best === nothing ? nothing : masked_delta_grid.best.ranks
```

Cell BIC counts the 424 measured cells. Site BIC counts groups with
measurements. Each training split in blocked CV needs replicated
measured groups and, for each trait, a measured zero and two distinct
positive amounts.

```julia
masked_delta_cv = select_lv(Y_delta, delta_sources; ranks=(phy=0:1, tip=0:1),
    criterion=:blocked_cv, family=DeltaLogNormal(), predictor=:shared,
    site_groups=delta_groups, folds=delta_folds, mask=delta_mask)
[(; a.ranks, f.fold, f.n_train, f.n_held, f.zeros_train, f.zeros_held, f.log_score, f.message)
 for a in masked_delta_cv.attempts for f in a.folds]
masked_delta_cv.best === nothing ? nothing : masked_delta_cv.best.ranks
```

Each fold has 318 measured training cells and 106 measured held cells.
In the checked run all required folds scored, and blocked CV selected
`(phy = 1, tip = 1)`. When a score is `missing`, inspect the fold's message. Pass the same
options to `fit_gllvm(Y_delta, delta_sources; ...)` to return the
selected fit, or `nothing` if a required fold fails.

### Missing amounts with a Gamma positive component

Use the Gamma fixture with the same groups, kernel and omission
positions. Its positive amounts follow a Gamma distribution.

```julia
delta_gamma_data = first(readdlm(joinpath(delta_dir, "structured-rank-delta-gamma.csv"), ','; header=true))
@assert String.(delta_gamma_data[:, 1]) == delta_groups
@assert Int.(delta_gamma_data[:, 2]) == delta_folds
Y_delta_gamma = permutedims(Float64.(delta_gamma_data[:, 3:5]))
masked_delta_gamma_cv = select_lv(Y_delta_gamma, delta_sources; ranks=(phy=0:1, tip=0:1),
    criterion=:blocked_cv, family=DeltaGamma(), predictor=:shared,
    site_groups=delta_groups, folds=delta_folds, mask=delta_mask)
[(; a.ranks, f.fold, f.n_train, f.n_held, f.log_score, f.message)
 for a in masked_delta_gamma_cv.attempts for f in a.folds]
masked_delta_gamma_cv.best === nothing ? nothing : masked_delta_gamma_cv.best.ranks
```

With the default optimizers, both packages scored all 16 folds (four
candidate ranks in four folds each). Write a rank as (phy, tip): the
number of phylogenetic factors first, then the number of ordinary
factors. The code above leaves out the first and second observations in
each fold; call this the first pattern of omitted cells. For it, Julia
selected `(phy = 0, tip = 0)` and R selected (1,0). The second pattern
leaves out the third and fourth observations in each fold; for it, both
selected (1,0). When two candidates are nearly tied, inspect the scores
and messages for the individual folds before comparing the packages.

The Julia and R choices differ because of one fold. In fold 4 of the
first pattern, the default R fit of (1,0) stopped at a training log
likelihood of -403.91, while the Julia fit reached -402.81. A higher
training log likelihood means a better fit to the training data, so the
R optimizer did not reach the best fit found. The lower fit gives a
better score on the held-out cells, so the default R choice of (1,0)
depends on it.

To compare the packages when both fits reach nearly the same training
log likelihood, switch on the optional restart. It is off by default.

```julia
masked_delta_gamma_restart = select_lv(Y_delta_gamma, delta_sources; ranks=(phy=0:1, tip=0:1),
    criterion=:blocked_cv, family=DeltaGamma(), predictor=:shared,
    site_groups=delta_groups, folds=delta_folds, mask=delta_mask, delta_restarts=true)
[(a.ranks, a.status, a.blocked_cv) for a in masked_delta_gamma_restart.attempts]
masked_delta_gamma_restart.best === nothing ? nothing : masked_delta_gamma_restart.best.ranks
masked_delta_gamma_restart.restart_attempts
filter(r -> r.fold == 3, masked_delta_gamma_restart.restart_attempts)
```

The restart applies to the `(phy = 1, tip = 0)` candidate in each training
fold. In each fold the default fit competes with two fits that start from
the `(0, 0)` and `(0, 1)` training fits, and the fit with the highest
training log likelihood that passes the usual checks is kept. A restart
must improve the likelihood by more than `1e-8` to replace the default
fit. The other candidates and the full-data refit are fitted as before.
`restart_attempts` has one row per fold and start (`:native`,
`Symbol("transferred_0.7")` and `:transferred_1`) with the iteration
budget, iterations used, log likelihood and status. The same option,
`delta_restarts = TRUE`, is available in the R selector, with the same
replacement rule. The two packages record different fields for each
attempt and use different iteration budgets, so compare the log
likelihoods and the kept start, not the layout. Both packages refuse a
custom optimizer (R restarts always use `nlminb`), and Julia also refuses
fewer than 500 iterations. It needs masked `DeltaGamma()` data, the relatedness
source first and the identity source second, explicit folds and ranks
zero or one. It cannot be combined with the other restart options.

Now repeat the selection on the second pattern, which leaves out the
third and fourth observations in each fold.

```julia
delta_mask_second = trues(size(Y_delta_gamma))
for fold in unique(delta_folds)
    columns = findall(==(fold), delta_folds)
    delta_mask_second[1, columns[3]] = false
    delta_mask_second[3, columns[4]] = false
end
masked_delta_gamma_second = select_lv(Y_delta_gamma, delta_sources; ranks=(phy=0:1, tip=0:1),
    criterion=:blocked_cv, family=DeltaGamma(), predictor=:shared,
    site_groups=delta_groups, folds=delta_folds, mask=delta_mask_second, delta_restarts=true)
[(a.ranks, a.status, a.blocked_cv) for a in masked_delta_gamma_second.attempts]
masked_delta_gamma_second.best === nothing ? nothing : masked_delta_gamma_second.best.ranks
filter(r -> r.fold == 4, masked_delta_gamma_second.restart_attempts)
```

With the restart on, Julia and R both selected `(0, 0)` for both
patterns. The comparisons of fold scores in the rest of this section
come from running the same selection in both packages and comparing the
two fold tables; the code above shows only the Julia side. The largest
difference between the two packages' fold scores was 0.047 for the first
pattern and 0.0002 for the second. The first-pattern gap is the (1,0)
candidate in fold 3. There the training log likelihood of the fit Julia
kept is -405.6138 and that of the fit R kept is -405.6140, a difference
of 0.0002, but the held-out scores differ by 0.047. In that fold the
training log likelihood changes very little between neighbouring fits,
so two nearly equal fits can score the held-out cells differently.

The restart changed the choice from (1,0) to (0,0) for R in the first
pattern and for both packages in the second. In each case the restart
reached a higher training log likelihood, and the held-out score at
that better fit is worse than at the default fit. So the default choice
of (1,0) came from a training fit that was not the best one found.
Because only (1,0) is restarted, this does not show which rank predicts
better. The restart is meant to bring both packages to nearly the
same training fit so that their rank choices can be compared. It is not a way to
favour any rank.

On the second pattern, the default agreement on (1,0) came from fits
that were both below the best one found: in fold 4 both default fits
stopped at a training log likelihood of -400.08, and the restart reached
-398.81. Only the (1,0) candidate is restarted, so the other candidates
may also stop below their best fit.

This agreement is for these two patterns of one fixture. It does not
show that the restart should be the default, and it does not carry over
to other data. Inspect the fold scores and the restart attempts when
comparing the selected ranks across packages.

## Compare ranks for Tweedie measurements

Use a Tweedie log-link model for nonnegative measurements with a
point mass at zero and a continuous distribution above zero. Use a
common fixed power, or estimate one power per trait in every rank
candidate. Both comparisons estimate one dispersion per trait.

```julia
using DelimitedFiles, LinearAlgebra

tweedie_dir = joinpath(pkgdir(GLLVModels), "docs", "src", "assets")
tweedie_data = first(readdlm(joinpath(tweedie_dir, "structured-rank-tweedie.csv"), ','; header=true))
tweedie_groups = String.(tweedie_data[:, 1])
tweedie_kernel = readdlm(joinpath(tweedie_dir, "structured-rank-tweedie-kernel.csv"), ',')
tweedie_units = String.(tweedie_kernel[2:end, 1])
tweedie_index = [findfirst(==(g), tweedie_units)::Int for g in tweedie_groups]
K_tweedie = Float64.(tweedie_kernel[2:end, 2:end])
tweedie_sources = [SourceCovariance(K_tweedie + 1e-8I; groups=tweedie_index, name=:phy, mode=:indep),
                   SourceCovariance(Matrix{Float64}(I, size(K_tweedie)...);
                                    groups=tweedie_index, name=:tip, mode=:indep)]
Y_tweedie = permutedims(Float64.(tweedie_data[:, 3:5]))
tweedie_options = (; ranks=(phy=0:1, tip=0:1), criterion=:bic,
                   family=GLLVModels.TweedieED(1.0, 1.5), site_groups=tweedie_groups)
tweedie_fixed = select_lv(Y_tweedie, tweedie_sources; tweedie_options...)
tweedie_estimated = select_lv(Y_tweedie, tweedie_sources; tweedie_options..., power_group=:species)
[(a.ranks, a.status, a.message, a.npar, a.aic, a.bic, a.bic_sites) for a in tweedie_fixed.attempts]
[(a.ranks, a.status, a.message, a.npar, a.aic, a.bic, a.bic_sites) for a in tweedie_estimated.attempts]
```

The marker's power is 1.5 here. It is fixed in the first comparison
and supplies the starting value in the second. Estimating the power
adds one free parameter per trait. Measured zeros count toward BIC,
and `bic_sites` counts groups. Read the candidate statuses alongside
the scores. Intervals from a selected fit condition on its ranks.

Assign all measurements of a group to one fold to compare predictive
scores. Each training trait needs at least two distinct positive amounts.

```julia
tweedie_cv_options = merge(tweedie_options, (; criterion=:blocked_cv, folds=Int.(tweedie_data[:, 2])))
tweedie_cv = select_lv(Y_tweedie, tweedie_sources; tweedie_cv_options...)
tweedie_cv_free = select_lv(Y_tweedie, tweedie_sources; tweedie_cv_options..., power_group=:species)
[(a.ranks, a.status, a.blocked_cv) for a in tweedie_cv.attempts]
[(a.ranks, a.status, a.blocked_cv) for a in tweedie_cv_free.attempts]
[(a.ranks, f.fold, f.message) for a in tweedie_cv_free.attempts for f in a.folds
 if ismissing(f.log_score)]
```

Each score subtracts the training Laplace log likelihood from the
joint Laplace log likelihood at the training estimates. If the power
is estimated, each fold learns it from the training groups. A positive
amount contributes a density, so its log density can be positive.
A missing required fold score withholds the winner.

Either power specification accepts a Boolean `mask` or `missing`
responses. A measured zero contributes its Tweedie probability mass.
This example omits the first measurement of trait 1 and the second
measurement of trait 3 within each recorded fold.

```julia
tweedie_mask = trues(size(Y_tweedie))
for fold in unique(tweedie_cv_options.folds)
    columns = findall(==(fold), tweedie_cv_options.folds)
    tweedie_mask[1, columns[1]] = false
    tweedie_mask[3, columns[2]] = false
end
masked_tweedie_fixed = select_lv(Y_tweedie, tweedie_sources; tweedie_options..., mask=tweedie_mask)
masked_tweedie_free = select_lv(Y_tweedie, tweedie_sources; tweedie_options...,
    mask=tweedie_mask, power_group=:species)
[(a.ranks, a.status, a.nobs, a.bic, a.message) for a in masked_tweedie_fixed.attempts]
[(a.ranks, a.status, a.nobs, a.bic, a.message) for a in masked_tweedie_free.attempts]
[result.best === nothing ? nothing : result.best.ranks
 for result in (masked_tweedie_fixed, masked_tweedie_free)]
```

Cell BIC counts the 424 measured observations. Site BIC counts groups
with measurements. Use the same mask for whole-group prediction. Each
training split needs replicated measured groups and two distinct
positive amounts per trait.

```julia
masked_tweedie_cv = select_lv(Y_tweedie, tweedie_sources; tweedie_cv_options..., mask=tweedie_mask)
masked_tweedie_cv_free = select_lv(Y_tweedie, tweedie_sources; tweedie_cv_options...,
    mask=tweedie_mask, power_group=:species)
[(; a.ranks, f.fold, f.n_train, f.n_held, f.zeros_train, f.zeros_held, f.log_score, f.message)
 for a in masked_tweedie_cv_free.attempts for f in a.folds]
[result.best === nothing ? nothing : result.best.ranks
 for result in (masked_tweedie_cv, masked_tweedie_cv_free)]
```

Each fold has 318 measured training and 106 measured held cells.
The checked comparison selects `(phy = 0, tip = 1)` by blocked CV
in both power modes. Inspect the message for any missing score. Use the same options with
`fit_gllvm(Y_tweedie, tweedie_sources; ...)` to return the selected fit.

## Compare ranks for Student-t measurements

Compare phylogenetic and group-specific covariance ranks for three
simulated continuous traits. Save the
[response table](assets/structured-rank-student-responses.csv) and
[phylogenetic kernel](assets/structured-rank-student-kernel.csv) in
your working directory. Each response row is a replicate measurement
within a group. The first and third traits each omit one measurement
per fold.

```julia
using DelimitedFiles, GLLVModels, LinearAlgebra

student_table, _ = readdlm("structured-rank-student-responses.csv", ',', Float64; header=true)
student_kernel, _ = readdlm("structured-rank-student-kernel.csv", ',', Float64; header=true)
student_groups = Int.(student_table[:, 1])
Y_student = permutedims(student_table[:, 2:end])
student_folds = cld.(student_groups, 6)
student_mask = trues(size(Y_student))
for fold in unique(student_folds)
    columns = findall(==(fold), student_folds)
    student_mask[1, columns[1]] = student_mask[3, columns[2]] = false
end
student_sources = [
    SourceCovariance(student_kernel + 1e-8I; groups=student_groups, name=:phy, mode=:indep),
    SourceCovariance(Matrix{Float64}(I, size(student_kernel)...);
                     groups=student_groups, name=:tip, mode=:indep),
]

student_options = (; ranks=(phy=0:1, tip=0:1), family=StudentTFamily(),
                    mask=student_mask, site_groups=student_groups)
student_bic = select_lv(Y_student, student_sources; student_options..., criterion=:bic)
student_cv = select_lv(Y_student, student_sources; student_options...,
                       criterion=:blocked_cv, folds=student_folds)
[(; a.ranks, a.status, a.nobs, a.npar, a.bic) for a in student_bic.attempts]
[(; a.ranks, a.status, a.blocked_cv) for a in student_cv.attempts]
[(; a.ranks, f.fold, f.n_train, f.n_held, f.log_score, f.message)
 for a in student_cv.attempts for f in a.folds]
[result.best === nothing ? nothing : result.best.ranks for result in (student_bic, student_cv)]
```

Each BIC fit uses 568 measured responses. Each fold has 426 training
and 142 held responses from 18 and six whole groups, respectively.
Here `StudentTFamily()` estimates degrees of freedom for each trait.
Use `StudentTFamily(7.0)` in the same calls to fix them at seven.
Both modes estimate separate trait scales. You can also
store unmeasured entries as `missing` and omit the `mask` argument.

The held score approximates a log density by subtracting the training
Laplace log likelihood from the joint Laplace log likelihood at the
same training-only estimates. A probe that finds a higher conditional
log joint invalidates the fold. Other modes can go undetected. The
selector withholds the CV winner when a required fold score is
unavailable. Read the fold's `message` for the failure. Compare
`blocked_cv` across complete candidates to see how close their
scores are. Smaller values favor better held predictions. Here
`(phy=0, tip=0)` has the smallest BIC and blocked CV score. Its
BIC is about 15 lower than the next candidate's, and its blocked CV
score is about 0.72 lower than the next candidate's.

For the selected full-data fit, pass the same options to
`fit_gllvm(Y_student, student_sources; ...)`. Intervals from that fit
are conditional on the selected ranks.

## Compare ranks for Exponential measurements

Compare phylogenetic and group-specific covariance ranks for five positive
traits. Download the [responses](assets/structured-rank-exponential-responses.csv)
and [omitted cells](assets/structured-rank-exponential-omissions.csv) into your
working directory. The two replicates in each of 40 groups stay together.
Each fold includes two unmeasured cells, with a measured replicate of the
same trait in the same group.

```julia
using DelimitedFiles, GLLVModels, LinearAlgebra

exp_values, _ = readdlm("structured-rank-exponential-responses.csv", ',', Float64; header=true)
exp_omissions, _ = readdlm("structured-rank-exponential-omissions.csv", ',', Int; header=true)
Y_exp = permutedims(exp_values)
exp_groups = repeat(1:40; inner=2)
exp_kernel = [0.65^abs(i-j) for i in 1:40, j in 1:40]
exp_folds = cld.(exp_groups, 10)
exp_mask = trues(size(Y_exp))
for (measurement, trait) in eachrow(exp_omissions)
    exp_mask[trait, measurement] = false
end
exp_sources = [
    SourceCovariance(exp_kernel + 1e-8I; groups=exp_groups, name=:phy, mode=:indep),
    SourceCovariance(Matrix{Float64}(I, size(exp_kernel)...);
                     groups=exp_groups, name=:tip, mode=:indep),
]
exp_options = (; family=GLLVModels.Exponential(), ranks=(phy=0:1, tip=1:2),
                mask=exp_mask, site_groups=exp_groups)
exp_bic = select_lv(Y_exp, exp_sources; exp_options..., criterion=:bic)
exp_cv = select_lv(Y_exp, exp_sources; exp_options..., criterion=:blocked_cv, folds=exp_folds)
[(; a.ranks, a.status, a.nobs, a.npar, a.bic) for a in exp_bic.attempts]
[(; a.ranks, a.status, a.blocked_cv) for a in exp_cv.attempts]
[(; a.ranks, f.fold, f.n_train, f.n_held, f.log_score, f.message)
 for a in exp_cv.attempts for f in a.folds]
[result.best === nothing ? nothing : result.best.ranks for result in (exp_bic, exp_cv)]
```

The log link models the mean. Gamma shape is fixed at one, so the information
criteria count the trait means and covariance parameters. Cell BIC uses 392
measured responses. With `:bic_sites`, BIC uses all 40 measured groups.
The blocked comparison has 294 training and 98 held responses in each fold.
You can store the omitted cells as `missing` and omit `mask`.

At the training fit, the blocked score subtracts the training Laplace log
likelihood from the joint Laplace log likelihood using observed curvature.
A positive held log density is valid. Lower `blocked_cv` favors better
held predictions. If any required fold lacks a score, the selector withholds
the winner and records the reason in that fold's `message`. Use the same
options with `fit_gllvm` to return the selected full-data fit.

## Compare ranks across three response families

Use the [simulated response table](assets/structured-rank-mixed-exponential-responses.csv),
[group kernel](assets/structured-rank-mixed-exponential-kernel.csv) and
[omitted cells](assets/structured-rank-exponential-omissions.csv) to compare ranks
for two Gaussian traits, one count and two positive amounts. Save the files
in your working directory. The first two traits share an estimated Gaussian
residual SD. The Poisson and Exponential means use log links. The Exponential
shape is fixed at one.

```julia
using DelimitedFiles, GLLVModels, LinearAlgebra

values, _ = readdlm("structured-rank-mixed-exponential-responses.csv", ',', Float64; header=true)
kernel, _ = readdlm("structured-rank-mixed-exponential-kernel.csv", ',', Float64; header=true)
omissions, _ = readdlm("structured-rank-exponential-omissions.csv", ',', Int; header=true)
Y = permutedims(values)
groups = repeat(1:40; inner=2)
folds = cld.(groups, 10)
mask = trues(size(Y))
for (measurement, trait) in eachrow(omissions)
    mask[trait, measurement] = false
end
sources = [
    SourceCovariance(kernel + 1e-8I; groups, name=:phy, mode=:indep),
    SourceCovariance(Matrix{Float64}(I, 40, 40); groups, name=:tip, mode=:indep),
]
family = [GLLVModels.Normal(), GLLVModels.Normal(), GLLVModels.Poisson(),
          GLLVModels.Exponential(), GLLVModels.Exponential()]
options = (; family, ranks=(phy=0:1, tip=1:2), mask, site_groups=groups)
bic = select_lv(Y, sources; options..., criterion=:bic)
cv = select_lv(Y, sources; options..., criterion=:blocked_cv, folds)
[(; row.ranks, row.status, row.nobs, row.npar, row.bic) for row in bic.attempts]
[(; row.ranks, row.status, row.blocked_cv) for row in cv.attempts]
[(; row.ranks, fold.fold, fold.n_train, fold.n_held, fold.log_score, fold.message)
 for row in cv.attempts for fold in row.folds]
```

Cell BIC uses all 392 measured responses and favors `(phy=0, tip=2)`
on this fixture. Blocked CV favors `(phy=1, tip=1)` when both replicates
of each group stay in the same fold. Each fold uses 294 training and
98 held responses. For a selected full-data fit, use the same options
with `fit_gllvm` and your chosen criterion.

## Compare ranks with a Bernoulli trait

The [mixed response table](assets/structured-rank-mixed-bernoulli-responses.csv)
replaces the fifth trait of the previous example with a binary response.
Save it in your working directory with the
[group kernel](assets/structured-rank-mixed-exponential-kernel.csv) and
[omitted cells](assets/structured-rank-exponential-omissions.csv).
`Bernoulli()` uses a logit link and one implicit trial per measured cell.
Each training set needs both outcomes for the binary trait.

```julia
using DelimitedFiles, GLLVModels, LinearAlgebra

values, _ = readdlm("structured-rank-mixed-bernoulli-responses.csv", ',', Float64; header=true)
kernel, _ = readdlm("structured-rank-mixed-exponential-kernel.csv", ',', Float64; header=true)
omissions, _ = readdlm("structured-rank-exponential-omissions.csv", ',', Int; header=true)
Y_binary = permutedims(values)
groups = repeat(1:40; inner=2)
folds = cld.(groups, 10)
mask = trues(size(Y_binary))
for (measurement, trait) in eachrow(omissions)
    mask[trait, measurement] = false
end
sources = [
    SourceCovariance(kernel + 1e-8I; groups, name=:phy, mode=:indep),
    SourceCovariance(Matrix{Float64}(I, 40, 40); groups, name=:tip, mode=:indep),
]
family = [GLLVModels.Normal(), GLLVModels.Normal(), GLLVModels.Poisson(),
          GLLVModels.Exponential(), GLLVModels.Bernoulli()]
options = (; family, ranks=(phy=0:1, tip=1:2), mask, site_groups=groups)
bic_binary = select_lv(Y_binary, sources; options..., criterion=:bic)
cv_binary = select_lv(Y_binary, sources; options..., criterion=:blocked_cv, folds)
[(; row.ranks, row.status, row.nobs, row.npar, row.bic) for row in bic_binary.attempts]
[(; row.ranks, row.status, row.blocked_cv) for row in cv_binary.attempts]
[(; row.ranks, fold.fold, fold.n_train, fold.n_held, fold.log_score, fold.message)
 for row in cv_binary.attempts for fold in row.folds]
```

The Bernoulli trait adds no dispersion parameter. Cell BIC compares 392
measured cells and selects `(phy=0, tip=1)` on this fixture. Blocked CV
selects `(phy=1, tip=1)` with 294 training cells and 98 held cells per
fold. If training for a fold contains only zeros or only ones for the
binary trait, inspect that fold's `message`. A failed required fold
withholds the blocked-CV winner.

## Compare Poisson counts and Gamma measurements

Use a vector of family markers in the same order as the trait rows.
This example assumes the first two rows of `Y` contain positive amounts
and the third row contains counts. The two named covariance sources
`phy` and `tip` share a measurement-to-group allocation.

```julia
family = [GLLVModels.Gamma(), GLLVModels.Gamma(), GLLVModels.Poisson()]
options = (; family, ranks=(phy=0:1, tip=0:1), site_groups=groups)
bic = select_lv(Y, sources; options..., criterion=:bic)
cv = select_lv(Y, sources; options..., criterion=:blocked_cv, folds)
```

Both components use the log link. Gamma adds one estimated shape per
Gamma trait. When a candidate is eligible, its fit stores those shapes
in `shapes` in Gamma trait order. Poisson adds no dispersion parameter.
Use `missing` or a Boolean `mask` for unmeasured cells. Each fit and
held score uses measured cells only. Keep every measurement of a group
in the same fold. The held score subtracts the training Laplace log
likelihood from the joint log likelihood at the training estimates,
including both Gamma shapes. If a required training fold lacks a
measured response for a trait, blocked CV returns no winner.

## Compare Gaussian measurements and NB2 counts

Compare ranks for one Gaussian measurement and two overdispersed count
traits. The simulated data have four observations per group. These
repeats separate the Gaussian residual SD from the group effects. Each
count trait estimates its own NB2 size. Keep measured zeros and omit
unmeasured cells. Assign every row from a group to the same fold.

Save the [response table](assets/structured-rank-mixed-gaussian-nb2.csv)
and [kernel](assets/structured-rank-mixed-gaussian-nb2-kernel.csv) in the
current directory.

```julia
using GLLVModels, LinearAlgebra, DelimitedFiles
G = GLLVModels
data, _ = readdlm("structured-rank-mixed-gaussian-nb2.csv", ','; header=true)
K = readdlm("structured-rank-mixed-gaussian-nb2-kernel.csv", ',', Float64)
groups, folds = Int.(data[:, 1]), Int.(data[:, 2])
Y = permutedims(map(x -> x == "NA" ? missing : Float64(x), data[:, 3:end]))
sources = [SourceCovariance(K; groups, name=:phy, mode=:indep),
           SourceCovariance(Matrix{Float64}(I, size(K)...); groups, name=:tip, mode=:indep)]
family = [G.Normal(), G.NegativeBinomial(2, 0.5), G.NegativeBinomial(4, 0.5)]
ranks = (0:1, 0:1)
automatic = fit_gllvm(Y, auto_rank.(sources); family, ranks, return_selection=true)
ic = automatic.selection
cv = select_lv(Y, sources; family, ranks, criterion=:blocked_cv, folds)
[(r.ranks, r.bic, r.bic_sites, r.status) for r in ic.attempts]
[(r.ranks, r.blocked_cv, r.status) for r in cv.attempts]
[(r.ranks, f.fold, f.n_train, f.n_held, f.log_score, f.message)
 for r in cv.attempts for f in r.folds]
fit = cv.best.fit
cv.best.ranks
```

![Blocked cross-validation loss above the minimum for each rank pair. Both pairs with tip rank one score within 0.04 loss units on the R fit.](assets/structured-rank-mixed-gaussian-nb2-cv.png)

Automatic fitting defaults to cell BIC, with 468 observed responses.
The positional rank vectors follow source order. Both sources share
the same groups, so the selector obtains those groups from the model. Each blocked fold trains on 30
groups (351 observed responses) and scores 10 groups (117 observed
responses). Both the Gaussian SD and NB2 sizes used for scoring come from
that fold's training fit. Both packages select `(phy = 0, tip = 1)` by
BIC and `(phy = 1, tip = 1)` by blocked CV on these data. In each package
the two candidates with tip rank one are within 0.04 loss units of
each other. Inspect the candidate and fold messages before
using the selected fit. The selector withholds the CV winner if a required
fold fails. Intervals from the selected fit are conditional on the chosen ranks.

### Add a Poisson count trait

Use the same sources and whole-group folds to compare the Gaussian
measurement, NB2 counts in the second trait row, and Poisson counts in
the third trait row. Save the [matching response table](assets/structured-rank-mixed-gaussian-poisson-nb2.csv)
in the current directory. Run this after the example above.

```julia
mixed, _ = readdlm("structured-rank-mixed-gaussian-poisson-nb2.csv", ','; header=true)
Y_mixed = permutedims(map(x -> x == "NA" ? missing : Float64(x), mixed[:, 3:end]))
family_mixed = [G.Normal(), G.NegativeBinomial(2, 0.5), G.Poisson()]
automatic = fit_gllvm(Y_mixed, auto_rank.(sources); family=family_mixed,
                      return_selection=true)
cv = select_lv(Y_mixed, sources; family=family_mixed, ranks=(0:1, 0:1),
               criterion=:blocked_cv, folds)
[(r.ranks, r.bic, r.status) for r in automatic.selection.attempts]
[(r.ranks, f.fold, f.log_score, f.message) for r in cv.attempts for f in r.folds]
```

### Combine Gaussian measurements, Gamma amounts and NB2 counts

Save the [matching response table](assets/structured-rank-mixed-gaussian-gamma-nb2.csv)
in the current directory. Run this after the Gaussian–NB2 example to reuse
its sources and rank candidates. The fit stores the Gaussian residual SD,
the NB2 size, and the Gamma shape separately.

```julia
mixed, _ = readdlm("structured-rank-mixed-gaussian-gamma-nb2.csv", ','; header=true)
Y_mixed = permutedims(map(x -> x == "NA" ? missing : Float64(x), mixed[:, 3:end]))
family_mixed = [G.Normal(), G.NegativeBinomial(2, 0.5), G.Gamma(3, 1)]
automatic = fit_gllvm(Y_mixed, auto_rank.(sources); family=family_mixed, ranks,
                      return_selection=true)
ic = select_lv(Y_mixed, sources; family=family_mixed, ranks, criterion=:bic)
cv = select_lv(Y_mixed, sources; family=family_mixed, ranks,
               criterion=:blocked_cv, folds=Int.(mixed[:, 2]))
@assert [r.bic for r in automatic.selection.attempts] ≈ [r.bic for r in ic.attempts]
[(r.ranks, r.bic, r.status) for r in ic.attempts]
[(r.ranks, f.fold, f.log_score, f.message) for r in cv.attempts for f in r.folds]
```

### Add a binary trait

Save the [four-trait response table](assets/structured-rank-mixed-gaussian-gamma-nb2-bernoulli.csv)
in the current directory. Use the same groups and sources. Each training
fold needs both binary outcomes. If a required fold cannot be scored, the
selector withholds the blocked-CV winner.

```julia
mixed, _ = readdlm("structured-rank-mixed-gaussian-gamma-nb2-bernoulli.csv",
                   ','; header=true)
Y_mixed = permutedims(map(x -> x == "NA" ? missing : Float64(x), mixed[:, 3:end]))
family_mixed = [G.Normal(), G.NegativeBinomial(2, 0.5), G.Gamma(3, 1), G.Bernoulli()]
automatic = fit_gllvm(Y_mixed, auto_rank.(sources); family=family_mixed, ranks,
                      return_selection=true)
cv = select_lv(Y_mixed, sources; family=family_mixed, ranks,
               criterion=:blocked_cv, folds=Int.(mixed[:, 2]))
[(r.ranks, r.bic, r.status) for r in automatic.selection.attempts]
[(r.ranks, f.fold, f.log_score, f.message) for r in cv.attempts for f in r.folds]
```

## Write the phylogenetic and ordinary terms in the formula

Pass a quoted Julia formula to `gllvm` to put each rank next to the
covariance term it controls. The `:(...)` form preserves the keywords
inside each term for `gllvm` to read. This example uses a supplied
phylogenetic matrix.
`kernel_labels` gives the group labels in the matrix row order, and
`data.group` maps each observation to a label. Julia takes traits in rows
and observations in columns.

| | R | Julia |
|---|---|---|
| Fixed phylogenetic rank one | `phylo_latent(0 + trait \| group, vcv = K, d = 1)` | `phylo_latent(0 + trait \| group, vcv=K, d=1)` |
| Select the phylogenetic rank | `phylo_latent(0 + trait \| group, vcv = K, d = "auto", unique = TRUE)` | `phylo_latent(0 + trait \| group, vcv=K, d="auto", unique=true)` |
| Select the ordinary rank | `latent(0 + trait \| group, d = "auto")` | `latent(0 + trait \| group, d="auto")` |

For the four-family fixture above, let `Y_mixed`, `groups`, `K` and
`family_mixed` denote the response matrix, group vector, phylogenetic
matrix and four family markers. Use the same response matrix that was
passed to the source-based fitter.

```julia
formula = :(y ~ 1 +
    phylo_latent(0 + trait | group, vcv=K, d="auto", unique=true) +
    latent(0 + trait | group, d="auto"))
result = gllvm(formula, Y_mixed, (; group=groups);
    kernel_env=(K=K,), kernel_labels=1:size(K, 1),
    family=family_mixed, return_selection=true)
result.selection.best.ranks
```

The corresponding R model uses the same four-response table and labelled
kernel. `responses(...)` selects the measurement columns and `trait`
identifies the response inside the structured terms.


```r
library(gllvmTMB)
asset <- function(name) system.file("extdata", name, package = "gllvmTMB")
mixed <- read.csv(asset("structured-rank-mixed-gaussian-gamma-nb2-bernoulli.csv"))
K <- as.matrix(read.csv(asset("structured-rank-mixed-gaussian-nb2-kernel.csv"),
                        header = FALSE))
groups <- seq_len(nrow(K))
dimnames(K) <- list(groups, groups)
mixed$group <- factor(mixed$group, levels = groups)
family <- list(measurement = gaussian(), count_a = nbinom2(),
               amount = Gamma(link = "log"), binary = binomial())
control <- gllvmTMBcontrol(se = FALSE)
missing <- miss_control(response = "include")
set.seed(5062)
formula <- responses(measurement, count_a, amount, binary) ~ 1 +
  phylo_latent(0 + trait | group, vcv = K, d = "auto", unique = TRUE) +
  latent(0 + trait | group, d = "auto")
fit <- gllvmTMB(formula, mixed, family = family, control = control,
                 missing = missing)
fit$select_lv$selected_ranks
```

Both routes chose phylogenetic rank zero and ordinary rank one on this
fixture. To fix a rank in the comparison, specify an integer on that
term and leave the other term automatic. With numeric ranks on both
terms, Julia fits complete Gaussian responses directly and uses a
single candidate for the other supported families. With an automatic term,
the same structured rank engine compares candidate ranks. A rank of zero retains the diagonal variances and
therefore requires `unique=true`.

### Fixed-rank animal relationship matrix

Use the same data and setup in each language. Here `A` is a supplied
relationship matrix among groups, in `groups` order. The example reuses
the fixture kernel for a controlled comparison. In an animal study,
supply the relationship matrix for the sampled individuals.

| R term | Julia term |
|---|---|
| `animal_latent(group, A = A, d = 1, unique = TRUE)` | `animal_latent(group, A=A, d=1, unique=true)` |

In R, run this after the four-family formula example above.

```r
A <- K
set.seed(5062)
animal_formula <- responses(measurement, count_a, amount, binary) ~ 1 +
  animal_latent(group, A = A, d = 1, unique = TRUE) +
  latent(0 + trait | group, d = 1)
animal_fit <- gllvmTMB(animal_formula, mixed, family = family,
                       unit = "group", cluster = "group",
                       control = control, missing = missing)
logLik(animal_fit)
```

In Julia, run this after the matching four-family Julia example.

```julia
A = K
animal_formula = :(y ~ 1 + animal_latent(group, A=A, d=1, unique=true) +
                    latent(0 + trait | group, d=1))
animal_fit = gllvm(animal_formula, Y_mixed, (; group=groups);
                   kernel_env=(A=A,), kernel_labels=1:size(A, 1),
                   family=family_mixed)
animal_fit.loglik
```

Both examples fix two ranks at one. They estimate two trait covariance
matrices, one for the supplied relationship matrix and one for ordinary
group effects. This mixed-family example uses a supplied `A` and numeric
ranks. R also supports constructing the
relationship from a pedigree or supplying its inverse on other animal
fitting routes.

For Gaussian formulas, one measurement per group can make
the ordinary trait diagonal and observation residual indistinguishable.
Julia requires `sigma_eps_fixed` in that case. R may automatically fix
a small residual SD. For a matched fit, specify the same positive SD
with `sigma_eps_fixed` in Julia and `known_sigma_eps` in R.

### Automatically choose animal and ordinary ranks

Use a supplied positive-definite animal relationship matrix `A`, with
one label for each row and column. The animal term and the ordinary
latent term use the same grouping column, with one measurement per group.
This example uses complete Gaussian responses and a known common
observation SD of 0.38. BIC uses the number of measured trait cells.
Among observed groups, the supplied relationship matrix needs enough
structure to distinguish animal covariance from ordinary group covariance.
The animal scale is fixed at one. On this dense fitting path, R adds
`1e-8` to the relationship matrix diagonal. Julia uses the supplied matrix.
The comparison uses the fixture at its recorded scale.

Save the [responses](assets/animal-fixed-a-Y-sites.csv), the
[relationship matrix](assets/animal-fixed-a-A-ordered.csv), and the
[site labels](assets/animal-fixed-a-labels.txt) in the same directory.
The response file has sites in rows and traits `a`, `b`, `c`, and `d`
in columns. The label file gives the order of response rows and of
the relationship matrix rows and columns.

**R**

```r
library(gllvmTMB)

labels <- readLines("animal-fixed-a-labels.txt")
A <- as.matrix(read.csv("animal-fixed-a-A-ordered.csv", header = FALSE))
dimnames(A) <- list(labels, labels)
wide <- read.csv("animal-fixed-a-Y-sites.csv", header = FALSE)
names(wide) <- c("a", "b", "c", "d")
wide$site <- labels
formula <- responses(a, b, c, d) ~ 1 +
  animal_latent(0 + trait | site, A = A, d = "auto", unique = TRUE) +
  latent(0 + trait | site, d = "auto", unique = TRUE)
control <- gllvmTMBcontrol(se = FALSE, aghq = FALSE, n_init = 1L)
fit <- gllvmTMB(formula, data = wide, known_sigma_eps = 0.38,
                 control = control, silent = TRUE)
fit$select_lv$selected_ranks

explicit <- select_lv(formula, data = wide, ranks = list(animal = 0:1, tip = 0:1),
                      criterion = "bic", known_sigma_eps = 0.38,
                      control = control, silent = TRUE)
explicit$selected_ranks
```

**Julia**

```julia
using GLLVModels, DelimitedFiles, LinearAlgebra

labels = readlines("animal-fixed-a-labels.txt")
A = readdlm("animal-fixed-a-A-ordered.csv", ',', Float64)
Y = permutedims(readdlm("animal-fixed-a-Y-sites.csv", ',', Float64))
formula = :(y ~ 1 + animal_latent(0 + trait | site, A=A, d="auto", unique=true) +
             latent(0 + trait | site, d="auto", unique=true))
result = gllvm(formula, Y, (; site=labels); kernel_env=(A=A,),
               kernel_labels=labels, sigma_eps_fixed=0.38, return_selection=true)
result.selection.best.ranks

sources = [
    SourceCovariance(A; groups=eachindex(labels), name=:animal, rank=1, unique=true),
    SourceCovariance(Matrix{Float64}(I, size(A)...);
                     groups=eachindex(labels), name=:tip, rank=1, unique=true),
]
explicit = select_lv(Y, sources; ranks=(animal=0:1, tip=0:1),
                     criterion=:bic, sigma_eps_fixed=0.38)
explicit.best.ranks
```

The four candidates give the same BIC winner in each language,
animal rank zero and ordinary rank zero. With `unique = true` in Julia
and `unique = TRUE` in R, rank zero retains separate variances for each
trait. Set a numeric `d` on either term to hold its rank fixed while
selecting the other. With `d = 0` and `unique = true` in Julia or
`unique = TRUE` in R, that term keeps its trait-specific variances
throughout the search.

All four Julia fits converged and received a BIC score. Check the
fitted model's curvature diagnostics before reporting Hessian-based
intervals.

### Estimate observation variance from repeat measurements

A difference between two measurements in the same group cancels both
group effects. These contrasts let the Gaussian model estimate a common
observation SD. Use the same grouping column in both terms and omit
`sigma_eps_fixed` in Julia or `known_sigma_eps` in R.

Download the [responses](assets/animal-replicated-Y-observations.csv),
[relationship matrix](assets/animal-replicated-A-ordered.csv),
[matrix labels](assets/animal-replicated-labels.txt), and
[measurement group labels](assets/animal-replicated-observation-groups.txt)
to the same directory. The response file contains 32 measurements of
four traits. The group labels pair its rows with the 16 labelled
relationship-matrix rows. Each group has two measurements.

**R**

```r
library(gllvmTMB)

labels <- readLines("animal-replicated-labels.txt")
A <- as.matrix(read.csv("animal-replicated-A-ordered.csv", header = FALSE))
dimnames(A) <- list(labels, labels)
wide <- read.csv("animal-replicated-Y-observations.csv", header = FALSE)
names(wide) <- c("a", "b", "c", "d")
wide$site <- readLines("animal-replicated-observation-groups.txt")
formula <- responses(a, b, c, d) ~ 1 +
  animal_latent(0 + trait | site, A = A, d = "auto", unique = TRUE) +
  latent(0 + trait | site, d = "auto", unique = TRUE)
fit <- gllvmTMB(formula, data = wide, silent = TRUE,
                 control = gllvmTMBcontrol(se = FALSE, aghq = FALSE, n_init = 1L))
fit$select_lv$selected_ranks
```

**Julia**

```julia
using GLLVModels, DelimitedFiles, LinearAlgebra

labels = readlines("animal-replicated-labels.txt")
site = readlines("animal-replicated-observation-groups.txt")
A = readdlm("animal-replicated-A-ordered.csv", ',', Float64)
Y = permutedims(readdlm("animal-replicated-Y-observations.csv", ',', Float64))
formula = :(y ~ 1 + animal_latent(0 + trait | site, A=A, d="auto", unique=true) +
             latent(0 + trait | site, d="auto", unique=true))
result = gllvm(formula, Y, (; site); kernel_env=(A=A,), kernel_labels=labels,
               return_selection=true)
result.selection.best.ranks
result.fit.sigma_eps

groups = Int.(indexin(site, labels))
sources = [
    SourceCovariance(A; groups, name=:animal, rank=1, unique=true),
    SourceCovariance(Matrix{Float64}(I, size(A)...);
                     groups, name=:tip, rank=1, unique=true),
]
explicit = select_lv(Y, sources; ranks=(animal=0:1, tip=0:1),
                     site_groups=site, criterion=:bic)
explicit.best.ranks
```

BIC counts 128 measured trait cells. Both fits select animal rank zero
and ordinary rank zero and estimate an observation SD of about 0.289.
The additional residual parameter brings the selected model to
13 free parameters.

### Hold a relatedness covariance fixed while choosing a latent rank

Reuse the labelled matrix, group column, and responses from the Gaussian
animal example above. To estimate a full cross-trait covariance for the
animal effect while selecting the rank of the ordinary effect, use
`animal_dep()` for the first term and `latent(..., d = "auto")` for the
second. Both terms use the same group column in this example.

**R**

```r
formula <- responses(a, b, c, d) ~ 1 +
  animal_dep(0 + trait | site, A = A) +
  latent(0 + trait | site, d = "auto", unique = TRUE)
result <- select_lv(formula, data = wide, ranks = list(0:1),
                    criterion = "bic", known_sigma_eps = 0.38,
                    control = control, silent = TRUE)
result$table[, c("tip", "status", "bic")]
```

**Julia**

```julia
formula = :(y ~ 1 + animal_dep(0 + trait | site, A=A) +
             latent(0 + trait | site, d="auto", unique=true))
result = gllvm(formula, Y, (; site=labels); kernel_env=(A=A,), kernel_labels=labels,
               ranks=(tip=0:1,), criterion=:bic, sigma_eps_fixed=0.38,
               return_selection=true)
[(row.ranks.tip, row.status, row.bic) for row in result.selection.attempts]
```

These Gaussian fits both choose rank zero for the ordinary effect.
With `unique = TRUE`, it still has a separate variance for each trait.
Use `animal_indep()` for a diagonal animal covariance.
For a fixed phylogenetic matrix, use `phylo_dep(..., vcv = K)` or
`phylo_indep(..., vcv = K)`. Julia binds the matrix through
`kernel_env=(K=K,)`. Its `kernel_labels` follow the matrix row order
in both cases.

These fixed relatedness formulas require complete Gaussian responses.
Only the ordinary latent term participates in rank selection. Set its
`d` to an integer to fit that rank directly.

### Choose animal ranks for Gaussian and NB2 traits

This example fits one Gaussian measurement and two negative-binomial
(NB2) count traits. Both terms group observations by the same repeated
site, and the animal term uses a supplied relationship matrix. The fit
estimates the Gaussian observation SD and separate NB2 size parameters
for the count traits. At least one Gaussian trait needs two measured
responses in the same group. Set `unique = true` in Julia or
`unique = TRUE` in R on both terms to retain trait-specific variances.

Download the [response table](assets/structured-rank-mixed-gaussian-nb2.csv)
and [relationship matrix](assets/structured-rank-mixed-gaussian-nb2-kernel.csv).
The matrix rows and columns follow the integer group labels. Keep
unmeasured cells as `NA` in R or `missing` in Julia. The example explicitly
retains measured zero counts. BIC counts 468 measured cells from 160
measurement rows. For a complete-case comparison, remove each row
with any unmeasured trait. That gives 444 measured cells from 148 rows
and keeps all 40 groups.

**R**

```r
library(gllvmTMB)

data <- read.csv("structured-rank-mixed-gaussian-nb2.csv")
A <- as.matrix(read.csv("structured-rank-mixed-gaussian-nb2-kernel.csv",
                        header = FALSE))
labels <- seq_len(nrow(A))
dimnames(A) <- list(labels, labels)
data$group <- factor(data$group, levels = labels)
# To use complete cases, uncomment the next line.
# data <- data[complete.cases(data[c("measurement", "count_a", "count_b")]), ]
formula <- responses(measurement, count_a, count_b) ~ 1 +
  animal_latent(0 + trait | group, A = A, d = "auto", unique = TRUE) +
  latent(0 + trait | group, d = "auto", unique = TRUE)
family <- list(measurement = gaussian(), count_a = nbinom2(), count_b = nbinom2())
control <- gllvmTMBcontrol(se = FALSE)
missing <- miss_control(response = "include")
set.seed(5062)
fit <- gllvmTMB(formula, data, family = family, control = control,
                 missing = missing, silent = TRUE)
fit$select_lv$selected_ranks

set.seed(5062)
selection <- select_lv(formula, data, ranks = list(animal = 0:1, tip = 0:1),
                       criterion = "bic", family = family, control = control,
                       missing = missing, silent = TRUE)
selection$selected_ranks
```

**Julia**

```julia
using GLLVModels, LinearAlgebra, DelimitedFiles
G = GLLVModels

data, _ = readdlm("structured-rank-mixed-gaussian-nb2.csv", ','; header=true)
A = readdlm("structured-rank-mixed-gaussian-nb2-kernel.csv", ',', Float64)
# To use complete cases, uncomment the next two lines.
# complete = vec(all(x -> x isa Real && isfinite(x), data[:, 3:end]; dims=2))
# data = data[complete, :]
groups = Int.(data[:, 1])
Y = permutedims(map(x -> x == "NA" ? missing : Float64(x), data[:, 3:end]))
family = [G.Normal(), G.NegativeBinomial(2, 0.5), G.NegativeBinomial(4, 0.5)]
formula = :(y ~ 1 + animal_latent(0 + trait | group, A=A, d="auto", unique=true) +
             latent(0 + trait | group, d="auto", unique=true))
fit = gllvm(formula, Y, (; group=groups); family, kernel_env=(A=A,),
            kernel_labels=axes(A, 1), return_selection=true)
fit.selection.best.ranks

sources = [
    SourceCovariance(A; groups, name=:animal, mode=:indep),
    SourceCovariance(Matrix{Float64}(I, size(A)...); groups, name=:tip, mode=:indep),
]
selection = select_lv(Y, sources; family, site_groups=groups,
                      ranks=(animal=0:1, tip=0:1), criterion=:bic)
selection.best.ranks
```

Both languages select animal rank zero and ordinary rank one with
either data treatment. Zero retains the trait-specific variances.
Inspect the candidate table and fitted diagnostics before using the
selected fit. The masked rank-one pair `(animal=1, tip=1)` showed the
largest numerical difference across packages on this fixture. Its
log likelihoods differed by about 0.000083, and the largest
trait-covariance entry difference was about 0.0017. The BIC winner
was the same.

Use the original masked data and the supplied folds to predict held-out
groups. Lower loss is better. If a required fold fails, the comparison
has no winner.

```julia
folds = Int.(data[:, 2])
cv = gllvm(formula, Y, (; group=groups); family, kernel_env=(A=A,),
           kernel_labels=axes(A, 1), ranks=(animal=0:1, tip=0:1),
           criterion=:blocked_cv, folds, return_selection=true)
[(row.ranks, row.blocked_cv, row.status) for row in cv.selection.attempts]
```

Blocked CV chooses `(animal=1, tip=1)` here, with a loss about 0.020
lower than the loss at the BIC-selected ranks. R also chooses `(1,1)`.

### Compare animal ranks across Gaussian, Gamma and NB2 traits

This example adds a positive Gamma trait to a Gaussian measurement
and an NB2 count. Use the [response table](assets/structured-rank-mixed-gaussian-gamma-nb2.csv)
and the same [labelled matrix](assets/structured-rank-mixed-gaussian-nb2-kernel.csv).
Both terms use the same grouping and retain trait-specific variances.
The fit estimates the Gaussian SD, the Gamma shape, and the NB2 size.
At least one Gaussian trait needs repeated measured responses within a
group to estimate the common Gaussian SD.

The main example retains all 468 measured cells across 160 rows.
The commented filter retains 444 cells across 148 complete rows.
Both inputs have 40 groups.

**R**

```r
library(gllvmTMB)

data <- read.csv("structured-rank-mixed-gaussian-gamma-nb2.csv")
A <- as.matrix(read.csv("structured-rank-mixed-gaussian-nb2-kernel.csv",
                        header = FALSE))
labels <- seq_len(nrow(A))
dimnames(A) <- list(labels, labels)
data$group <- factor(data$group, levels = labels)
# To use complete cases, uncomment the next line.
# data <- data[complete.cases(data[c("measurement", "count_a", "amount")]), ]
formula <- responses(measurement, count_a, amount) ~ 1 +
  animal_latent(0 + trait | group, A = A, d = "auto", unique = TRUE) +
  latent(0 + trait | group, d = "auto", unique = TRUE)
family <- list(measurement = gaussian(), count_a = nbinom2(), amount = Gamma(link = "log"))
control <- gllvmTMBcontrol(se = FALSE)
missing <- miss_control(response = "include")
set.seed(5062)
fit <- gllvmTMB(formula, data, family = family, control = control,
                 missing = missing, silent = TRUE)
fit$select_lv$selected_ranks

set.seed(5062)
selection <- select_lv(formula, data, ranks = list(animal = 0:1, tip = 0:1),
                       criterion = "bic", family = family, control = control,
                       missing = missing, silent = TRUE)
selection$selected_ranks
```

**Julia**

```julia
using GLLVModels, LinearAlgebra, DelimitedFiles
G = GLLVModels

data, _ = readdlm("structured-rank-mixed-gaussian-gamma-nb2.csv", ','; header=true)
A = readdlm("structured-rank-mixed-gaussian-nb2-kernel.csv", ',', Float64)
# To use complete cases, uncomment the next two lines.
# complete = vec(all(x -> x isa Real && isfinite(x), data[:, 3:end]; dims=2))
# data = data[complete, :]
groups = Int.(data[:, 1])
Y = permutedims(map(x -> x == "NA" ? missing : Float64(x), data[:, 3:end]))
family = [G.Normal(), G.NegativeBinomial(2, 0.5), G.Gamma(3, 1)]
formula = :(y ~ 1 + animal_latent(0 + trait | group, A=A, d="auto", unique=true) +
             latent(0 + trait | group, d="auto", unique=true))
fit = gllvm(formula, Y, (; group=groups); family, kernel_env=(A=A,),
            kernel_labels=axes(A, 1), return_selection=true)
fit.selection.best.ranks

sources = [
    SourceCovariance(A; groups, name=:animal, mode=:indep),
    SourceCovariance(Matrix{Float64}(I, size(A)...); groups, name=:tip, mode=:indep),
]
selection = select_lv(Y, sources; family, site_groups=groups,
                      ranks=(animal=0:1, tip=0:1), criterion=:bic)
selection.best.ranks
```

Both languages select animal rank zero and ordinary rank one by BIC
with either input. Each shortcut agrees with the explicit selector
in the same language. Some nonwinning candidates returned different
fitted log likelihoods across languages on this fixture. With the
original missing cells, the `(animal=1, tip=0)` log likelihoods differed by about
0.00048. With complete cases, the `(animal=1, tip=1)` log likelihoods
differed by about 0.0234. Inspect the candidate table and fitted
diagnostics before using a selected covariance.

Use the original masked data and the supplied whole-group folds to
compare predictions. Lower blocked-CV loss is better.

```julia
folds = Int.(data[:, 2])
cv = gllvm(formula, Y, (; group=groups); family, kernel_env=(A=A,),
           kernel_labels=axes(A, 1), ranks=(animal=0:1, tip=0:1),
           criterion=:blocked_cv, folds, return_selection=true)
[(row.ranks, row.blocked_cv, row.status) for row in cv.selection.attempts]
```

Blocked CV selects `(1,1)` here, with a loss about 3.94 lower than the
loss at the BIC-selected ranks. A required fold that fails leaves the
comparison without a winner.

### Spatial covariance

For Gaussian data on a triangular mesh, use the dedicated `spatial_latent`
fitter with a numeric rank. If you already have a spatial covariance matrix,
use `kernel_latent` through the fixed-kernel structure interface, or use
`SourceCovariance` to compare eligible ranks while holding that matrix fixed.

## Compare Poisson and NB2 counts

For a response matrix containing both Poisson and overdispersed count
traits, use `Poisson()` and `NegativeBinomial(r, 0.5)` in trait-row order.
For example, use the following family vector when the first two rows
are NB2 and the third is Poisson.

```julia
family = [GLLVModels.NegativeBinomial(1.0, 0.5),
          GLLVModels.NegativeBinomial(1.0, 0.5),
          GLLVModels.Poisson()]
options = (; family, ranks=(phy=0:1, tip=0:1), site_groups=groups)
bic = select_lv(Y, sources; options..., criterion=:bic)
cv = select_lv(Y, sources; options..., criterion=:blocked_cv, folds)
```

Both families use a log mean. Each NB2 trait estimates its own size
from the starting value `r`. Eligible fits have sizes strictly between
`1e-6` and `10000`, in NB2 trait order in `sizes`. Use `missing` or
a Boolean `mask` to omit unmeasured cells. Measured zeros remain in the
likelihood. Assign all measurements from each group to one fold. The
held log score uses the training fit's sizes in both the joint and
training likelihoods.

## Compare ranks for ordinal responses

Compare the contribution of a phylogenetic covariance source and a
group-specific covariance source to three simulated ordinal traits.
Save the [response table](assets/structured-rank-ordinal-responses.csv)
and [phylogenetic kernel](assets/structured-rank-ordinal-kernel.csv)
in your working directory. Each trait uses consecutive integer codes
starting at one. Traits can have different numbers of categories.

```julia
using DelimitedFiles, GLLVModels, LinearAlgebra

ordinal_table, _ = readdlm("structured-rank-ordinal-responses.csv", ',', Int; header=true)
K_ordinal, _ = readdlm("structured-rank-ordinal-kernel.csv", ',', Float64; header=true)
Y_ordinal = permutedims(ordinal_table[:, 2:end])
groups = ordinal_table[:, 1]
ordinal_folds = cld.(groups, 6)
ordinal_sources = [SourceCovariance(K_ordinal; groups, name=:phy, mode=:indep),
                   SourceCovariance(Matrix{Float64}(I, size(K_ordinal)...);
                                    groups, name=:tip, mode=:indep)]

ordinal_mask = trues(size(Y_ordinal))
for fold in unique(ordinal_folds)
    i = findfirst(==(fold), ordinal_folds)
    ordinal_mask[1, i] = false
    ordinal_mask[3, i + 1] = false
end
ordinal_options = (; ranks=(phy=0:1, tip=0:1), family=GLLVModels.Ordinal(),
                    link=LogitLink(), site_groups=groups, mask=ordinal_mask)
ordinal_grid = select_lv(Y_ordinal, ordinal_sources; ordinal_options..., criterion=:bic)
[(a.ranks, a.status, a.nobs, a.bic, a.message) for a in ordinal_grid.attempts]
ordinal_grid.best === nothing ? nothing : ordinal_grid.best.ranks
```

The mask omits two cells per fold, leaving 568 measured cells for BIC.
You can also enter `missing` in those cells and omit the `mask` argument.
To use cumulative probit, set `link=ProbitLink()` for every candidate.
Each trait has a fitted intercept and its first finite cutpoint fixed at
zero. Rank zero retains trait-specific variances. Measurements repeated
within groups help estimate these variances, and the two group kernels
must allow the sources to be separated.

For predictive selection, give all measurements from each group
the same fold label. Each training fit estimates its own cutpoints and
covariances from the measured training responses. A measured held category
outside the training map leaves that fold without a score.

```julia
ordinal_cv = select_lv(Y_ordinal, ordinal_sources; ordinal_options...,
                       criterion=:blocked_cv, folds=ordinal_folds)
[(a.ranks, a.status, a.blocked_cv) for a in ordinal_cv.attempts]
[(a.ranks, f.fold, f.n_train, f.n_held, f.log_score, f.message)
 for a in ordinal_cv.attempts for f in a.folds]
ordinal_cv.best === nothing ? nothing : ordinal_cv.best.ranks
```

Each fold has 426 measured training cells and 142 measured held cells.
The score approximates the joint log probability of the measured held
categories at the training estimates. An incomplete score table leaves the
selection without a winner.

## Compare right-censored Poisson ranks with missing counts

This example compares four rank pairs on the same five-response, 40-group
fixture used in the R tutorial. Two measurements from each group stay
together in one of four folds. The phylogenetic rank-zero candidate
retains a phylogenetic variance for each response.

`N` is zero for exact counts and holds the smallest possible count for
right-censored cells. For those cells `Y` also holds the limit. A Boolean
`mask` marks measured cells. You can also mark a cell as `missing` in
`Y` or `N`. Each training fold needs two observed groups, an exact count
and a positive count or limit for each response. The two covariance
kernels must stay distinct on each response's observed training groups.

```julia
using DelimitedFiles, GLLVModels, LinearAlgebra

assets = joinpath(pkgdir(GLLVModels), "docs", "src", "assets")
counts = first(readdlm(joinpath(assets, "structured-rank-censored-poisson.csv"),
    ',', Int; header=true))
site_groups = counts[:, 1]
folds = counts[:, 2]
Y = permutedims(counts[:, 3:7])
N = permutedims(counts[:, 8:12])
mask = permutedims(counts[:, 13:17] .== 1)

# The saved kernel gives the correlation at each distance between groups.
lag_correlation = vec(readdlm(joinpath(assets, "structured-rank-censored-poisson-kernel.csv"), ','))
n_groups = maximum(site_groups)
K = [lag_correlation[abs(i - j) + 1] for i in 1:n_groups, j in 1:n_groups]
sources = [
    SourceCovariance(K + 1e-8I; groups=site_groups, name=:phy, rank=1, unique=true),
    SourceCovariance(Matrix{Float64}(I, n_groups, n_groups);
        groups=site_groups, name=:tip, rank=1, unique=true)
]
options = (; family=CensoredPoisson(), N, mask, ranks=(phy=0:1, tip=1:2),
    criterion=:blocked_cv, folds, site_groups)
result = select_lv(Y, sources; options...)
result.best === nothing ? nothing : result.best.ranks
[(; row.ranks, row.blocked_cv, row.status) for row in result.attempts]
[(ranks=row.ranks, fold=fold.fold, n_train=fold.n_train, n_held=fold.n_held,
  log_score=fold.log_score, message=fold.message)
 for row in result.attempts for fold in row.folds]
```

The recorded run selected `phy = 1` and `tip = 1`. All 16 fold scores
used 294 measured training cells and 98 measured held cells per fit.
The held score subtracts the training Laplace log likelihood from the
joint one at the same training parameters. It uses exact count
probabilities and the probability of observing at least each recorded
limit. A failed required fold leaves a message in `row.folds` and
withholds the winner.

Use `result.best.fit` when a winner is available or request the
same full-data refit directly.
Any intervals computed from this model are conditional on the selected ranks.

```julia
fit = fit_gllvm(Y, sources; options...)
```

## Which combinations the named-source selector accepts

This table lists what the named-source selector accepted and refused
when R and Julia were run on the same small datasets. Each row is a
group of response families. Each column is a way of supplying the
covariance sources. Each cell gives two answers separated by a slash:
first the information scores (`aic`, `bic`, `bic_sites`), then
`blocked_cv`. The answer is `Both` (works in R and Julia), `R` (R
only), `Julia` (Julia only) or `Neither`.

For example, "Both / Julia" in the first row and first column means that for
Gaussian responses with an estimated SD and one named source, the information
scores work in R and in Julia, while blocked cross-validation works in Julia
only.

"Works" means the call scores the candidate ranks. It does not promise
a winner: a particular dataset can still fail a fit check and leave the
comparison without one. Where a combination is not available in R, R
either stops with a message or returns no winner and says the design
cannot be fitted. Julia stops with an `ArgumentError`.

| Response family | One named source | Two or more named sources, one grouping | Crossed groupings | Phylogeny plus ordinary pair |
|---|---|---|---|---|
| Gaussian, estimated SD | Both / Julia | Both / Both | Julia / Neither | Both / Julia |
| Gaussian, fixed SD (`known_sigma_eps` in R, `sigma_eps_fixed` in Julia) | Both / Julia | Both / Both | two groupings: Both / R; three: Julia / Neither | Both / Julia |
| Poisson | Both / Julia | Both / Both | Both / Both | Both / Julia |
| NB2 | Both / Julia | Both / Both | Both / Both | Both / Both |
| NB1 | Both / Julia | Both / Both | two groupings: Both / Both; three: Julia / Julia | Both / Both |
| Beta-binomial | Both / Julia | Julia / Julia | two groupings: Both / Both; three: Julia / Julia | Both / Both |
| Beta, binomial (logit, probit, cloglog), Bernoulli, ordinal (logit, probit), Gamma, Exponential, lognormal, Student-t, censored Poisson, truncated Poisson, truncated NB2, zero-inflated Poisson, NB2 and binomial | Both / Julia | Julia / Julia | Julia / Julia | Both / Both |
| Hurdle Poisson, NB2 and Beta; mixed Gaussian, Poisson, NB2, Gamma or binomial traits | Julia / Julia | Julia / Julia | Julia / Julia | Both / Both |
| Delta lognormal, delta Gamma, Tweedie | Neither | Neither | Neither | Both / Both |
| COM-Poisson | Neither | Neither / Both | Neither | Neither / Julia |
| Links other than the family default; Gaussian with NB1 traits; Beta with Gamma traits | Neither | Neither | Neither | Neither |

Read the table with these limits.

- Each cell comes from one small simulated dataset per family, run once
  in each language. The route is what the table records. A different
  dataset can change whether a winner is returned, not which route is
  taken.
- Part of the table is checked by a test in each package, and part is
  not. Each test reruns the same 34 small datasets and checks one family
  from each row (Gaussian with estimated SD, Gaussian with fixed SD,
  Poisson, NB2, NB1, beta-binomial, Gamma, zero-inflated Poisson, hurdle
  Poisson, a Gaussian and Poisson mixture, delta Gamma, Tweedie,
  COM-Poisson, Gamma with an inverse link, Gaussian with NB1 traits, and
  Beta with Gamma traits). It checks every column and one case for each
  distinct refusal message. It checks only whether the call is refused or
  takes the route, not whether a winner comes back. The other families
  in a row come from the one-time comparison and are not tested.
- The first answer in each cell covers `aic`, `bic` and `bic_sites`
  together. The R test runs all three on every cell that uses an
  information score. `aic` and `bic` take the same route on every cell.
  `bic_sites` differs in two places, both described below: crossed
  kernels in a family outside the crossed list, and the `animal_latent`
  route, which takes complete Gaussian BIC only. The Julia test runs each
  cell with `bic` and repeats `aic` and `bic_sites` on 60 of the 80 cells
  that use an information score. The other 20 (mostly crossed-kernel
  Gaussian, beta-binomial, NB1 and mixed cells) took more than about
  three seconds in a timing run and are tested with `bic` only. A one-off
  probe of all 80 cells took the same route with all three scores.
- The Julia test also runs 16 accepted-route cells that took 3 to 30
  seconds each (crossed-kernel Gaussian, beta-binomial, NB1 and mixed
  cells, and a few blocked CV cells). One accepted-route cell is not
  run: COM-Poisson with the phylogeny-plus-ordinary pair and blocked CV
  (about 40 seconds). A very small COM-Poisson example is tested in its
  place. The R test also covers the `animal_latent` route.
- Families that are in neither column are refused by name. R refuses
  `multinomial()` and `truncated_nbinom1()`; Julia refuses `Multinomial()`
  and `OrderedBeta()`. Each message reads "Named rank selection cannot
  score" followed by the family and the score, and appeared for every
  layout and both kinds of score we tried (one source, crossed and the
  phylogeny-plus-ordinary pair). R has no ordered Beta family and Julia has
  no zero-truncated NB1 family, so there is nothing to compare there.
  Any other family outside the table gets the same message, which we
  checked only for these three. Both tests pin it.
- Crossed NB1, NB2 and beta-binomial counts with a missing response are
  handled differently. R refuses them with "requires complete
  responses". Julia accepts them and scores them. Most of what Julia
  reports on these small datasets is not caused by the missing cell. With
  no missing response, blocked CV already recorded failed folds and
  returned no winner for NB2 (6 of 8 folds, with the information scores
  flagged incomplete) and for beta-binomial (2 of 8), each with a
  message that the fit's extra-spread parameter had shrunk to zero, so the model could not be told apart from a plain Poisson or binomial model. NB1 scored all 8 folds on the
  complete data. We tried two positions for the missing cell. With the first
  trait missing in the third column of the response matrix, NB1 failed 3 of 8
  folds and returned no winner, and the NB2 and beta-binomial counts matched
  the complete data. With the second trait missing in the seventh column, NB1
  scored all 8 folds and returned a winner, NB2 failed 4 of 8 and
  beta-binomial 2 of 8. Julia 1.10.14 and 1.13.5 gave the same counts. A
  beta-binomial cell with a single trial is different: both packages stop
  with an error before any fold is scored.
- COM-Poisson takes blocked CV only. R needs exactly two fixed kernels at
  one grouping and the default fitting controls, and refuses the
  `phylo_latent()` plus `latent()` spelling. Both packages score the
  checked model with two distinct fixed kernels at the same grouping.
  For this Julia route, both source matrices must assign each unit to
  the same single fitted group, and the projected kernels must be linearly independent.
  Julia also accepts the kernel and ordinary group source in the last column.
- In R, the phylogeny-plus-ordinary column is the pair
  `phylo_latent(vcv = ...)` plus `latent()` at one grouping. Julia takes
  the same pair as two `SourceCovariance` sources. The R `animal_latent`
  spelling is a further R-only route that accepts complete Gaussian
  BIC, and Gaussian with NB2 or Gaussian with Gamma and NB2 BIC or
  blocked CV; every other family is refused.
- The sweep over unnamed ordinary latent terms is outside this table.
  R uses `d_max`. Julia's matrix sweep uses `Kmax`, and its quoted wide
  Gaussian formula accepts `d_max` with `latent(..., unique = false)`.
  Use `criterion = :bic` for R's cell-count BIC or `criterion = :aicc`
  for corrected AIC. Use `exclude_nonpd = true` to apply R's Hessian
  eligibility rule. R and this option exclude ranks with a confirmed
  non-positive-definite Hessian and keep ranks with an unavailable Hessian.
- Fold labels work differently. Julia needs `site_groups` for blocked
  CV on dispersed, binomial, ordinal, zero-inflated, hurdle and grouped
  Poisson responses. R accepts `site_groups` only for crossed kernels
  with `criterion = "bic_sites"` and refuses it elsewhere.
- For crossed kernels with `bic_sites`, R refuses unless you supply
  `site_groups`, because crossed kernels have no shared site count.
- A refusal from R that says `site_groups` requires crossed kernels can
  also appear when the kernels are crossed but the family is outside the
  crossed list. Read the family row of this table first.

## Model and score limits

For a complete response matrix with both continuous traits and counts,
give `family` as a vector in trait-row order. For example,
`[GLLVModels.Normal(), GLLVModels.Poisson()]` assigns an identity link
to the first trait and a log link to the second. The Gaussian traits
share one estimated residual SD, available as `grid.best.fit.gaussian_sd`
when the comparison returns a winner. Use AIC or either BIC convention,
or pass `criterion=:blocked_cv`, `folds` and `site_groups`. Keep all
measurements from each group in one fold. The held-block comparison
uses the fitted residual SD from the corresponding training fold.

Gaussian information criteria and blocked selection accept missing response
cells or a Boolean `mask`. Masked Gaussian blocked selection requires one
measurement column per unit. The result records `observation_mask`. Supply
`sigma_eps_fixed` if the observed-cell diagonal check cannot rule out
confounding between source and residual variances.

For masked Gaussian information criteria with one measurement per group,
the default selector allows up to 500 L-BFGS iterations. If that attempt
reaches its limit, the selector can try up to another 500 BFGS iterations.
It accepts the retry if it converges at the requested gradient tolerance
and its log likelihood is no more than `1e-8` below the first attempt.
The fit reports the selected solver's iteration count. Supply
`iterations` or an explicit `optimizer` to disable this retry.

The dense count-response route uses linearly independent projected kernels
and requires latent sources to include diagonal trait variances. For
Bernoulli logit, omit `N` or supply a matrix of ones. Both outcomes must
occur for each trait. The selector records failed loading or fitted
saturation checks among the candidate diagnostics.

Right-censored Poisson information criteria take `family = CensoredPoisson()`
and a censor-limit matrix `N`. Set `N` to zero for exact counts and
to the positive integer limit for censored cells, with that limit also
in `Y`. You can use `censored_bounds_to_YN` to construct these matrices.
Use `missing` in either matrix or set that entry of a Boolean `mask`
to `false` to omit the cell.
An observed zero contributes the Poisson mass at zero. Cell BIC counts
measured cells and site BIC counts groups with measured cells.

The tested information-criterion cases include Gaussian identity, replicated
Bernoulli and multi-trial binomial logit, replicated NB2 log and a small Poisson
log grid. Three of six
Poisson candidates were eligible on that grid, giving a provisional winner.
For repeated measurements, pass `site_groups` to count distinct groups in
`:bic_sites`. In blocked selection, supply fold labels without
`missing` or `NaN`. Gaussian models use joint conditional densities.
For the checked Lognormal models, the score conditions the log responses
jointly and applies the held-response Jacobian. For Poisson with one
observation column per unit, the score is an approximation to the joint
held density from two Laplace evaluations at the training parameters.
NB2 with a log link uses the same joint target and an observed-curvature
Laplace approximation. Each fold estimates one negative-binomial size per
trait using its training groups. With NB2 counts in `Y`, pass
`family=GLLVModels.NegativeBinomial(1.0, 0.5)`, `criterion=:blocked_cv`,
`folds`, and `site_groups`. Give all measurements from a group the same
fold. Inspect `attempts[i].folds` for individual scores and messages.
If a required fold fails, the comparison withholds a winner. See
[`select_lv`](@ref) for admission rules and scoring methods.

### Positive continuous responses with missing measurements

For Lognormal responses, use `missing` in `Y` or pass a Boolean `mask`.
This synthetic example measures three positive traits twice in each of
16 groups. Four responses are missing. The group kernels stay fixed,
and each training fit estimates the log-scale residual SD.

```@example masked_lognormal_rank
using DelimitedFiles, GLLVModels, LinearAlgebra

asset = joinpath(pkgdir(GLLVModels), "docs", "src", "assets", "structured-rank-lognormal.csv")
values = readdlm(asset, ','; header=true)[1]
Y = permutedims(map(x -> x == "NA" ? missing : Float64(x), values))
g = 16
groups = repeat(1:g; inner=2)
folds = repeat(1:4; inner=8)
K = [0.6^abs(i-j) for i in 1:g, j in 1:g]
sources = [
    SourceCovariance(K + 1e-8I; groups, name=:phy, mode=:indep),
    SourceCovariance(Matrix{Float64}(I, g, g); groups, name=:tip, mode=:indep),
]
cv = select_lv(Y, sources; family=Lognormal(), ranks=(phy=0:1, tip=[0]),
                site_groups=groups, criterion=:blocked_cv, folds)
[(a.ranks, a.status, a.blocked_cv) for a in cv.attempts]
```

```@example masked_lognormal_rank
[a.folds for a in cv.attempts]
```

Give both measurements from a group the same fold label. Each training
fold needs two observed groups and a measured response from every trait. The score
conditions the measured log responses jointly and includes the change
of variables to the original scale. Each fold uses 69 measured
responses from 12 training groups and 23 measured responses from four
held groups. Examine the fold scores before interpreting a close
comparison. Separate optimizers can reach different estimates on the
same training data.

### Poisson counts with missing responses

For one observation column per unit, pass a Boolean `mask` or put
`missing` in the response matrix. Observed counts, including zeros,
contribute to the likelihood. Keep the same unit folds across ranks.
Each fold needs a positive training count for every trait and at least
one observed held count.

```@example structured_rank
poisson_y = permutedims(Float64.(read_traits("structured-rank-poisson.csv")))
poisson_units = collect(axes(poisson_y, 2))
poisson_mask = trues(size(poisson_y))
for (trait, unit) in enumerate((3, 13, 24, 35, 38))
    poisson_mask[trait, unit] = false
end
poisson_kernel = [0.65^abs(i - j) for i in poisson_units, j in poisson_units] + 1e-8I
poisson_sources = [
    SourceCovariance(poisson_kernel; groups=poisson_units, name=:phy, mode=:indep),
    SourceCovariance(Matrix{Float64}(I, length(poisson_units), length(poisson_units));
                     groups=poisson_units, name=:tip, mode=:indep),
]
poisson_cv = select_lv(poisson_y, poisson_sources; ranks=(phy=0:1, tip=0:1),
                       family=GLLVModels.Poisson(), criterion=:blocked_cv,
                       mask=poisson_mask, site_groups=poisson_units,
                       folds=repeat(1:4; inner=10))
[(attempt.ranks, attempt.status, attempt.blocked_cv) for attempt in poisson_cv.attempts]
```

```@example structured_rank
poisson_cv.attempts[1].folds
```

The fold table records observed training and held counts alongside
the log scores and messages. For observed-cell BIC, use
`criterion=:bic` and omit `folds`.

For NB1 log-link counts, pass `family=GLLVModels.NB1()`,
`criterion=:blocked_cv`, `folds` and `site_groups`. Keep a group's
measurements in the same fold. Each training set needs at least two
groups and a positive count for every trait. The selector estimates
each trait's dispersion on training data and holds it fixed for the
joint held score. Inspect `attempts[i].folds` for scores and messages.

For both NB1 and NB2, mark unmeasured cells with `missing` or a
Boolean `mask`. Observed zeros contribute to the likelihood. Keep
replicates of each group in the same fold and include at least one
measured count in each held fold. The fold table records training
and held cell counts alongside the scores.

For zero-truncated counts, pass `family=GLLVModels.TruncatedPoisson()`
or `family=GLLVModels.TruncatedNegBin2()`. Use `missing` or a Boolean
`mask` for unmeasured cells. Measured counts must be positive integers,
including one. Information criteria require a measured count above one
per trait. Cell BIC counts measured cells and site BIC counts groups
with measured cells.

For `criterion=:blocked_cv`, give every measurement of a group the
same fold label and supply `site_groups`. Each masked training trait
needs a measured count above one and observations in at least two
groups. Each held fold needs at least one measured count. The held
score subtracts the training Laplace log likelihood from the joint
Laplace log likelihood, both evaluated at the training estimates and
conditional on positive counts. The NB2 fit estimates one size per
trait and uses signed conditional curvature. Inspect `attempts[i].folds`
for measured cell and group counts, log scores and diagnostic messages.
A failed required fold withholds the winner.

For positive Gamma responses, pass `family=GLLVModels.Gamma(2.0, 1.0)`
with `criterion=:blocked_cv`, `folds`, and `site_groups`. Use `missing`
or a Boolean `mask` for unmeasured cells. Assign each group to one fold
and retain observations for every response and at least two training
groups. Each training set estimates a shape per response. The held
score uses those shapes and the training covariance estimates.
Inspect `attempts[i].folds` for measured counts and diagnostic messages.

For Beta logit responses, pass `family=GLLVModels.Beta(12.0, 1.0)`.
Use `missing` or a Boolean `mask` for unmeasured cells. Measured values
must lie in the supported interval `[1e-12, 1 - 1e-12]`. BIC counts
measured cells and site BIC counts groups with measured responses.
For `criterion=:blocked_cv`, supply `folds` and `site_groups`. Keep each
group in one fold. Each training fold needs at least two observed groups
and a measured response for every trait. Each held fold needs at least
one measured response. Each training fit estimates one precision per
trait. The held score is the joint Laplace log likelihood minus the
training Laplace log likelihood at the training fit. Both use measured
cells and signed observed curvature. The score can be positive. Inspect
`attempts[i].folds` for measured counts, scores and messages. A failed
required fold withholds the winner.

For grouped-binomial counts, pass `N`, `folds`, and `site_groups` with
`criterion=:blocked_cv`. Every cell must have at least two trials.
The selector keeps the successes and their denominators together when
it builds each training set. It uses the held denominators when it
evaluates the joint held-block density. Inspect `attempts[i].folds`
to compare fold scores and messages.

For beta-binomial logit responses, pass `family=GLLVModels.BetaBinom(4.0)`
and a matching trial matrix `N`. Mark unmeasured pairs with `missing`
in either `Y` or `N`, or pass a Boolean `mask`. Every `true` cell in an
explicit mask needs both values. Each measured pair needs at least two
integer trials. Zero successes are measured counts and retain their
denominators. Cell BIC counts measured pairs, and site BIC counts groups
with measured pairs.

For `criterion=:blocked_cv`, pass `folds` and `site_groups`. Keep each
group in one fold. Each training fold needs at least two observed groups
and both successes and failures for every trait. Each held fold needs
at least one measured pair. The held score uses signed observed curvature
and subtracts the training Laplace log likelihood from the joint Laplace
log likelihood at the training fit. This uses the measured trial counts and
the trait precisions estimated in that fold. Inspect `attempts[i].folds`
for scores, diagnostic messages, and the measured cell, group, trial, and
success totals for each masked split. A failed required fold withholds
the winner.

For Bernoulli data, use zero or one in each response cell and omit `N`
or supply a matrix of ones. Pass `folds` and `site_groups` for blocked
selection. Both outcomes must occur in every trait in a training fold.
The selector applies its loading and saturation checks to the training
fit before scoring the held groups. If a required fold fails, inspect
its message in `attempts[i].folds`.

For mixed responses, pass a family marker for each trait row of `Y`.
Use `GLLVModels.Normal()` for Gaussian traits,
`GLLVModels.Poisson()` for counts,
`GLLVModels.Exponential()` for positive measurements, and
`GLLVModels.Bernoulli()` for binary outcomes. A mix uses at least two
of these response laws. Poisson and Exponential traits
use log links. The Exponential shape is fixed at one, so it adds no
dispersion parameter. Bernoulli traits use a logit link and one implicit
trial per measured cell.
Repeated measured Gaussian responses within a group can distinguish the
shared Gaussian residual SD from the group covariance. In a mixture without
Gaussian traits, fitted variances come from the structured covariance.

Use `criterion=:bic` to compare information criteria and
`criterion=:blocked_cv` to evaluate held groups. Mark unmeasured cells with
`missing` or a Boolean `mask`. Use the same group folds for every candidate.
Each training set needs measured data for every trait and a positive
measured count for every Poisson trait. Every Bernoulli trait needs both
outcomes in the full data and in every training set. The held score subtracts
the training log likelihood from the joint log likelihood at that fold's
training estimates. Inspect `attempts[i].folds` for measured counts,
scores and any failed folds.

## Automatic rank selection with unnamed sources

Mark only the sources whose rank you want to compare. An unmarked source
retains its rank. For structured automatic selection, cell-based BIC is
the default. Set `criterion=:aic` to use AIC.

```julia
using GLLVModels, LinearAlgebra, Random
rng = MersenneTwister(41)
groups = repeat(1:12; inner=3)
K = [0.6^abs(i-j) for i in 1:12, j in 1:12]
phy = SourceCovariance(K; groups, mode=:indep)
tip = SourceCovariance(Matrix{Float64}(I, 12, 12); groups, mode=:indep)
Y = randn(rng, 3, 36)
result = fit_gllvm(Y, [auto_rank(phy), tip]; criterion=:aic,
                   ranks=(0:1, 0), return_selection=true)
[(row.ranks, row.status, row.aic) for row in result.selection.attempts]
```

The tuple follows the order of rank-bearing sources and needs no user-assigned names. The
result identifies the first source as `source_1` when names are duplicated.
Use `result.selection.source_terms` to inspect the mapping and
`result.selection.bic_sample_sizes` to see the counts used for BIC.
For whole-group blocked CV, pass the fold assignments and supply site groups
when the sources do not share an unambiguous grouping. To explore a large grid, narrow the candidate vectors or
raise `max_candidates` from the default of 100 on the automatic and
positional routes.
