# Wave 78 Gaussian likelihood for replicated observations

Base `44c8331`, branch `codex/w78-gllvmodels-jl-parity`. Gaussian replication
slice of [#1280](https://github.com/itchyshin/GLLVModels.jl/issues/1280).

For each group of observations sharing every source projection row, scale its
mean residual by the square root of the group size. Factor the covariance of
those scaled means. The within-group residual contrasts have independent
variance `sigma_eps²`. Their squared norms and determinant contribution
complete the marginal Gaussian density. The constant uses the original
number of response cells.

| Reference | Log likelihood |
| --- | ---: |
| Base R ML at residual SD `2^-28` and source variance 1.25 | 62.44839449332817 |
| Base R REML at the same variances | 62.78575762163001 |
| Base R ML at the exact optimum | 63.06210013220829 |
| gllvmTMB 0.8.0 ML at its optimum | -11.01919660616588 |
| gllvmTMB 0.8.0 REML at its optimum | -10.43507407529355 |

The first three rows use four pairs with group means `[-1.25, -0.25, 0.75,
1.75]` and within-pair disturbances `±2^-28`. Base R evaluates `dnorm`
on the normalized sums and differences. An intercept contributes information
`8/(2*tau² + sigma_eps²)`. The REML log likelihood adds half the
difference between `log(2*pi)` and the log of that information.

The last two rows use two traits, four groups and three measurements per
group. On Totoro, R 4.6.1 fitted
`y ~ 0 + trait + indep(0 + trait | unit)` with both `REML` settings.
Both optimizers returned code 0. Each R fit agreed with its analytic optimum
within `2e-14`. The Julia test fits ML and evaluates the restricted criterion
at the analytic REML variances by integrating the two intercepts.

At residual SD `2^-28`, the base Julia evaluator returned `-Inf` and the
public fitter rejected the start. The new regression also checks covariance
derivatives against a dense reference, unit and source order, response units,
and a fixed slope that varies within replicate groups.

Mac timing at four traits and 96 observations, one BLAS thread and 30 warm
objective evaluations with the projection cached:

| Repeats per group | Median before | Median after | Bytes before | Bytes after |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.23 ms | 1.10 ms | 5,905,504 | 5,905,504 |
| 4 | 1.17 ms | 0.049 ms | 5,905,504 | 415,456 |

The timings cover one objective evaluation with fixed inputs.
