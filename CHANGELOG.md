# Changelog

All notable changes to GLLVModels.jl are documented here.

## GLLVModels.jl v0.3.1

- **Beta-hurdle: responses below 1e-6 and above 1 − 1e-6 keep their own density.** The positive part of `BetaHurdle` (`fit_beta_hurdle_gllvm`, `beta_hurdle_marginal_loglik_laplace`, `residuals`) no longer clamps the response to [1e-6, 1 − 1e-6].
  A response beyond the clamp was scored at it, so the Λ = 0 marginal of one `y = 1e-8` cell was 2.30 above the exact independent log-likelihood and its Dunn-Smyth residual sat at the clamp.
  The guard is now the plain Beta family's (`[1e-12, 1 − 1e-12]`, for exact 0/1 data only). Values for responses inside [1e-6, 1 − 1e-6] are bit-identical.
- **The multivariate precision bridge checks its inputs before fitting and takes `coefficient_names`.** A whole-numbered real `d` from R is accepted; non-real or non-finite responses, Boolean tip indices or numeric controls, and interval methods other than `none` or `wald` are an `ArgumentError`.
- **Structured Delta rank fits: `coef`, `GLLVModels.isconverged` and a one-line display.**
  `predictor`, `link` and `optimizer` also accept their string names, as in gllvmTMB.
  - Missing or `NaN` `site_groups` labels, unknown optimizers and iteration counts that are
    not whole numbers now stop with an `ArgumentError` before any candidate is fitted.
- **`fit_dep_gllvm`: R's family, link and Hessian names, and input checks (refs #2227).**
  `family` may be `:gaussian` or `"gaussian"`, `link` and `hessian` take symbols or strings.
  An empty `Y`, a `λ_init` that is not a `p × p` matrix with a finite lower triangle, and a
  non-positive or non-finite `σ_eps_init` raise `ArgumentError`. The `σ_eps_init` check also
  applies without `λ_init`, where `main` does not use the value and fits correctly. A
  `λ_init` of another shape but the same packed length (3 × 1 when `p = 2`) was also
  accepted as a start before.
- **`gaussian_profile_nll`: stable ML profile likelihood for exact REML comparison (refs #1280).**
  The profile objective reused cached GLS cross-products between the negative log-likelihood and coefficient recovery; when fixed effects nearly explained the response, cancellation could distort the profile. Whitening now shares the small Woodbury factor for a QR solve on the whitened design, and the residual energy comes from whitened Gaussian residuals with a cancellation guard. Dense base R reproduces the pinned gllvmTMB ML and REML values within 6e-11 at matched covariance ratios on the wave fixture.
  `profile_recover` and Gaussian fits with fixed effects `X` use the same solve. For a full-rank `X`, the returned values differ from before only where cancellation affected them. For a rank-deficient `X` the likelihood and residual SD are those of the independent columns, and `profile_recover` returns one solution with zeros for redundant columns (before: an unidentified solution, or `SingularException` for a duplicated column).
- **`getLV`, `predict` and `residuals` on `NB1Fit` take whole-numbered real counts (refs #1893).** They took only an integer-typed `Y`, so `getLV(fit, Float32.(Y))` was a raw `MethodError`. A whole-numbered `Float64` or `Float32` matrix now gives exactly the scores of the `Int` matrix. `getLV` on `NBFit` and `NB1Fit` refuses an observed value that is not a finite whole number >= 0 with an `ArgumentError` naming the cell, and does not read unobserved cells.
- **`getLV` on grouped fits warns when a unit's mode search did not converge (refs Q-F6-3).** For a valid but extreme response (for example a Gamma response of 1e30) the mode search fails and the generic fallback returned its last point, with no message: that unit's score was exactly 0.0. `getLV` now prints one warning per call that names the units whose mode search did not converge. The returned values are unchanged.
- **`getLV` on grouped-dispersion fits: responses outside the family's support are refused.** `getLV` on an `NBGroupedFit`, `NB1GroupedFit`, `BetaGroupedFit`, `GammaGroupedFit` or their `Cov` versions scored any number it was given. A `NaN` response gave a score of exactly 0 (the mode search stops at its start), and a negative count, a negative Gamma response, or a Beta response of 0 or 1 gave a shifted finite score; a `NaN` in `X` at an observed cell of a covariate fit also gave 0. The fitters refuse all of these. A Gamma response of exactly 0 (for example a small value after rounding) is still accepted by `getLV`: its score is the limit of y -> 0+. A Beta response rounded to exactly 0 or 1 is refused, because its score can be far from that of the unrounded value. `getLV` now stops with the same `ArgumentError` as the fitters (`getLV: Y[2, 3] = -4 is outside the count support ...`), and with an `ArgumentError` naming the trait and unit when the offset, or `Xγ` on a covariate fit, is not finite at an observed cell. Cells the mask marks unobserved are still not read, and scores for valid data are unchanged. `test/auto/test_grouped_getlv_values.jl` pins this for the eight fit types.
- **`fit_isdm_gllvm`: checked ranks, limits and starts, and more extractors (refs #2206).**
  `IsdmFit` gains `coefnames`, `modelmatrix`, `response`, `dof`, `dof_residual`, `deviance`,
  `aic` and `bic`, and the starts may be spelled `Lambda_init` and `log_diag_init`. These now raise
  `ArgumentError` or `DimensionMismatch`: a rank outside `0:p`; a Boolean `K`, `iterations`,
  `newton_maxiter` or `g_tol`; negative `iterations`; `g_tol = Inf`; `newton_maxiter` below 1
  when `K > 0`, or negative when `K = 0`; a `NaN` or infinite value in a start the model uses,
  including a single `-Inf` log SD; and a wrongly shaped start, including a `b_init` that is
  too long in a model with no latent factor. Some of these give a correct answer on `main`
  today, for example a Boolean read as 0 or 1, or extra `b_init` entries that are ignored.
- **`isdm_table`: `trait` and `unit` may be strings, and `n_trials` may name a column.** This
  matches gllvmTMB. `n_trials` values that are not integers, and `weights` that are not finite
  non-negative numbers, stop with an `ArgumentError`. `fit_isdm_gllvm` called with a formula
  still takes `trait` and `unit` as symbols.
- **`fit_kernel_indep_gllvm`: `groups` may be given by keyword, and unusable arguments are an `ArgumentError`.**
  Bad `groups`, `common`, `rho`, `iterations`, `g_tol` or an unsupported keyword are named before fitting.
  Complete `Y` and `K` with a missing-capable or mixed element type are accepted.
- **`fit_kernel_latent_gllvm` accepts keyword `groups`, `d` / `num_lv`, and Gaussian `family` / `link` labels.** With keyword `groups` the rank defaults to one, as in gllvmTMB `kernel_latent(unit, K, d = 1)`; positional `groups` still needs an explicit rank. Non-finite `K`, fewer than two units and non-logical `unique` are now refused with an `ArgumentError`.
- **`communality`, `correlation`, `link_residual` and `sigma_y_site` work on grouped-dispersion NB2 fits with covariates (`NBGroupedCovFit`, refs #1497).** They used to stop with a `MethodError`, as did `extract_communality` and `extract_correlations`.
  Each trait uses the dispersion of its own group, `trigamma(r)`. The design `X` is optional, because this residual does not depend on the fitted mean.
- **Structured ordinal rank fits have `coefnames`, `isconverged`, a compact printed summary and `extract_cutpoints`.** The rank selector also takes the optimizer as a string, and refuses a non-Boolean or mis-shaped mask, Boolean numeric controls and a missing measured response with an `ArgumentError`.
- **`ordination_uncertainty` of a Gaussian fit accepts `level = :B` (and `"B"`).**
  It is gllvmTMB's older name for `:unit`; the result still reports `level = :unit`.
- **`fit_phylo_latent_poisson_gllvm`: `num_lv` alias for `d`, extractors and input checks (refs #2214).**
  The fit gains `loglikelihood`, `coef`, `dof` and `nobs`. These now raise `ArgumentError`:
  a `d` and `num_lv` that disagree; a Boolean rank, `iterations`, `newton_maxiter`, `g_tol`
  or `newton_tol`; negative `iterations`; `newton_maxiter` below 1; a non-finite or
  non-positive `newton_tol`; a non-finite or wrongly sized `start`; and a `Y` with no traits
  or no observations. Some of these give a correct answer on `main` today: `d = true` fits
  rank 1, and negative `iterations` evaluates the fit at the start.
- **`linkfun`, `linkinv` and `mu_eta` accept link names; `Exponential` has a default link (refs #2221).** The six implemented links can be named by string or symbol, as in gllvmTMB.
  `default_link(Exponential())` is now `LogLink()`, matching gllvmTMB's `exponential()`; it previously had no method.
  The logit and complementary log-log inverse links and their derivatives stay finite at extreme linear predictors.
- **`ridge_path`: per-trait stability verdict, as in gllvmTMB.** `GLLVModels.ridge_path_verdict`
  labels each trait `interior`, `penalty-determined` or `insufficient`, and the multi-line
  display of a path prints these labels under the table.
  - `ridge_path` now stops with an `ArgumentError` on: `loading_ridge` passed next to `tau`
    (it replaced the ridge at every grid point, so the `tau` labels were wrong), a
    value that is zero or infinite only after conversion to `Float64` in `tau`, data with no
    traits, and `trait_names` given as a single string. Repeated trait names are accepted;
    the per-trait classification is then not given.
- **`screen_control`, `screen_gllvmtmb`, `screen_table`: names as symbols or strings (refs #2189).**
  Module, separation and table names also take a unique prefix, and `screen_table` takes
  `table` as a keyword. `screen_control` now refuses a Boolean used as a count
  (`rare_warn_n`, `rare_strong_n`, `discordant_warn_n`, `discordant_strong_n`), as a threshold
  or probability (`prevalence_warn`, `prevalence_strong`, `phi_warn`, `phi_strong`,
  `hamming_rate_warn`) or as `separation_tolerance`. Before, these were read as 0 or 1
  (only `true` for the tolerance) and gave a result. Other invalid controls raise
  `ArgumentError`. Warning and strong thresholds are still not ordered against each other.
- **`fit_gaussian_reml(...; algorithm = :lbfgs)`: a collapsed residual scale is reported as not converged.** With no residual left to describe (for example one site) `σ_eps` runs to zero and the REML likelihood has no maximum, but the `:lbfgs` search could return `converged = true` with `σ_eps` near 1e-8. It now keeps the estimates, sets `converged = false` and warns. The default `:ai_reml` algorithm and ordinary fits are unchanged.
- **`spatial_latent` checks its inputs before fitting.** Empty or non-finite `Y`, `nodes` or `locs`, wrong shapes, an unknown keyword and `rho` outside [0, 1] are an `ArgumentError`. In the quoted term, `d` may be a whole-numbered real (`d = 2.0`) and semicolon keywords are read; a flag the term omits is taken from the keyword of the same name.
- **`spde_mesh_grid`: unusable input is now an `ArgumentError`.** This covers non-finite or non-numeric
  coordinates, limits or `pad`, an empty point set, limits with equal endpoints or not two values, and a
  grid too narrow for distinct nodes (for example a constant axis with `pad = 0`). A negative `pad` and
  decreasing limits are still accepted.
- **Tweedie log-density: accurate at small dispersion (refs #1177).** At a small `φ` (or a large response) the normalising series was cut off at a fixed number of terms, so `tweedie_logpdf` and the Tweedie likelihoods were too low, and a `φ` small enough could overflow an integer.
  When the series is wide, `sqrt((p - 1) * j*) >= 100` with `j* = y^(2-p) / (φ (2-p))`, the normaliser is now evaluated by quadrature. Below that switch the direct sum is used as before. Refit a Tweedie model whose estimated `φ` is very small relative to its responses.
- **Two-part and zero-inflated Laplace kernels: accurate `log(1 − π)` at a large occurrence predictor.** In the delta-lognormal, delta-Gamma, hurdle-Poisson, hurdle-NB, Beta-hurdle, ZIP, ZINB and ZIB kernels (and the `zi_*()` routes that reuse them) the term is computed as `−η − log(1 + e^{−η})` once the occurrence predictor η is above 8.
  The old `log1p(-π)` lost about `eps·e^η` per cell (1e-7 at η = 20, 2e-3 at the cap of 30), which made the per-site mode search fail and the Laplace value `-Inf` at parameter values where gllvmTMB's objective is finite.
  Values at η ≤ 8 are bit-identical.
- **`fit_latent_unique_unit_gaussian`: `num_lv` is accepted as another name for `K`.** Giving both with
  different values is an `ArgumentError`, as are a non-finite `Y` or `X` and an unusable `g_tol`,
  `iterations` or `confint` level. The fit also has `GLLVModels.isconverged`.
- **New export `calibrated_confset` (refs #2308).** Experimental bootstrap likelihood-ratio inversion for a complete Gaussian model with a known kernel, known observation variances and supplied ranks. Targets are `:communality` (default), `:variance`, `:repeatability` and `:correlation`. Components are grid approximations; continuous coverage still needs separate validation.
- **New exports `meta_V`, `meta_known_V` and `MetaVTerm` (refs #1665).** Experimental formula markers for a known sampling covariance, matching gllvmTMB's `meta_V`. `type = "exact"` is the implemented mode; `type = "proportional"` is refused. `meta_known_V` is a deprecated alias and warns once per session. The marker does not store `V` and does not fit a model.
- **New export `auto_rank` (refs #2060).** Marks a latent or independent `SourceCovariance` for automatic rank selection in `fit_gllvm`. Other sources in the vector keep their fixed ranks.
- **New exports `gengamma`, `GenGamma`, `GenGammaFit`, `gengamma_independent_loglik` and `fit_gengamma_independent` (refs #1670).** Experimental generalised-gamma family matching gllvmTMB's `gengamma`. `fit_gllvm` does not fit it; `fit_gengamma_independent` fits the independent-trait model with no latent variable. `gengamma_logpdf` was already recorded in the folded notes.
- **New exports `fixed_effect_priors`, `FixedEffectPriorTable`, `gllvmTMBcontrol` and `GllvmTMBControl` (refs #1679).** Experimental twins of the R prior helpers. `fixed_effect_priors` builds independent normal coefficient priors and does not fit a model. This `gllvmTMBcontrol` slice stores `fixed_effect_priors` and `priors` only.
- **New exports `screen_control`, `screen_gllvmtmb`, `screen_gllvmTMB` and `screen_table` (refs #1676, #2077).** Experimental pre-fit binomial screen, the Julia twin of gllvmTMB's `screen_gllvmTMB`. `screen_gllvmTMB` is an alias of `screen_gllvmtmb`. The screen flags constant and sparse traits, duplicate pairs and rank-deficient designs; it does not remove traits. `separation = "fixed"`, `known_groups` and the formula parser are outside this slice.
- **New export `simulate_site_trait` (refs #2083).** Simulates a multi-trait site-by-species Gaussian community, mirroring `gllvmTMB::simulate_site_trait()`. Optional site covariates, spatial, phylogenetic and two-tier reduced-rank terms are supported. Match `truth.z_W` rows by label when comparing with R.
- **New exports `phylo_rr`, `phylo_indep`, `fit_phylo_latent_keyword`, `fit_gr_keyword`, `PhyloLatentKeyword` and `GrKeyword` (refs #1673).** Experimental formula markers and fit wrappers for phylogenetic latent and independent terms. `phylo_rr` is a deprecated alias of `phylo_latent` and warns once per session. `fit_phylo_latent_keyword` calls `fit_phylo_latent_gllvm`; `fit_gr_keyword` calls `fit_kernel_indep_gllvm`.
- **New exports `make_mesh`, `get_crs`, `GllvmTMBMesh` and `add_utm_columns` (refs #1672).** Experimental spatial prep helpers matching gllvmTMB's mesh and CRS functions. Folded notes already record later `make_mesh` and `add_utm_columns` repairs.
- **New column-coefficient types `ColumnCoefTerm`, `ColumnCoefTable` and `GaussianColumnCoefFit`.** Companion types of the folded `column_coef` / `fit_gaussian_column_coef` notes. `phylo_coef`, `animal_coef`, `kernel_coef` and `spatial_coef` parse; they are not routed onto the existing dependence fitters.
- **Companion types and likelihoods for other exports added since v0.3.0.** `GllvmRidgePath` (`ridge_path`); `MiDiscreteFit` (`fit_mi_discrete_gllvm`); `MultinomialLatentFit` and `multinomial_latent_marginal_loglik` (`fit_multinomial_gllvm_latent`); `PerTraitRandomSlopeFit` (`fit_per_trait_random_slope_gaussian`); `SPDEIndepFit` (`spatial_indep`); `TruncatedNegBin1Fit` and `truncated_nbinom1_marginal_loglik_laplace` (`fit_truncated_nbinom1_gllvm`); `UnitLatentUniqueGaussianFit` and `unit_latent_unique_marginal_loglik` (`fit_latent_unique_unit_gaussian`); `UnitTierGaussianFit` (`unit_tier_gaussian_loglik`).
- **Behaviour change: `communality(fit)` now defaults to `denominator = :tier` (refs #1633).** On a Gaussian `GllvmFit`, the default divides the unit-tier shared variance by the unit-tier total, matching `gllvmTMB::extract_communality(level = "unit")`. Pass `denominator = :site` for the previous per-site variance denominator.
- **The v0.3.0 all-zero-species warning note now records the later Poisson `converged` rule (refs #1422).** The released sentence said the warning changed no `converged` flag. The note now says the warning itself still changes no fitted number, and that a later change makes a Laplace `fit_poisson_gllvm` fit report `converged = false` when every species is all zero.

- **`fit_delta_gamma_gllvm` / `fit_delta_lognormal_gllvm`: a stalled line search is not reported `converged = true`.** A fit that the optimiser abandoned on a zero step (a line search that ran into a failed site search) is flagged: the verdict now also needs the relative gradient `max|∇| / max(1, |objective|)` at the last iterate to be at most 1e-3 (measured on 132 delta fits: at most 5.2e-5 at an optimum, at least 2.7e-2 at a stalled fit).
  On positive data in large units under `predictor = :shared` such a fit stopped after two iterations at a log-likelihood of −672667.6 where gllvmTMB's `delta_gamma()` reaches −4018.69; it now returns `converged = false` with a warning.
  Only the verdict changes; estimates and log-likelihoods are the same. It can also turn a fit on data of ordinary scale from `converged = true` to `false` under `predictor = :shared`, when the search stalled there too.
- **`fit_gaussian_reml` with `algorithm = :ai_reml`: exact closed form on common trait-specific site designs (refs #2172).**
  When every trait has the same number of site-level coefficients on a common design (trait intercepts only, for example), the fitter now optimises QR error contrasts instead of rescaling a PPCA warm start. It includes the log volume of the stacked fixed-effect design, returns `converged = false` when no positive residual variance maximises the restricted likelihood, and matches gllvmTMB within machine precision on the wave fixture. Median fit time at 100 traits fell from 161 ms to 119 ms on the benchmark design.
- **Ctrl-C is no longer swallowed by bare `catch` blocks in the phylogenetic, grouped and missing-predictor fitters (refs #1049).** An interrupt raised inside
  one of them was turned into the block's fallback (a `1e12` objective value, `NaN` or `nothing`) and the run
  carried on. These blocks now rethrow `InterruptException` first. Every other error is handled as before, so no
  estimate, log-likelihood or verdict changes.
- **Binomial logit Laplace: correct values and mode search for cells with |η| above 27.6 (refs #870).** The probability was clamped to [1e-12, 1 - 1e-12], so a wrong-side cell there scored log(1e-12) instead of about -30 and pulled the mode search with a score far below the true one; the objective then disagreed with its own gradient. The clamp no longer applies to the logit link in the shared Laplace core and in the AGHQ Stage 1a site evaluator. Everything built on the shared core can therefore change for such cells, including random row effects (`row_random_marginal_loglik_laplace`: -55.26 to -57.98 in a two-cell example at η = ∓29) and the latent modes used after fitting. A fit whose optimiser passes through the tail can follow a different path even if it ends inside it. The same holds for the inner search for the latent modes: a value can change even where the final mode is well inside the bound. The covariate and constrained-ordination marginal, the AGHQ Binomial adapter and other routes with their own likelihood code (for example grouped, mixed-family and phylogenetic fits) keep the old clamp. Above η = 10 the logit score and log density are now computed from η (in the core and in `binomial_laplace_grad`), because 1 - μ loses digits there and the value became uneven in the parameters. The ±30 clamp on η is unchanged.
- **`fit_gllvm_cov(...; N)`: a trial matrix whose shape differs from `Y` is now a `DimensionMismatch`.** The shape of `N` was never checked. A wider `N` was accepted and its extra columns ignored, a taller one was read by its first rows (a Binomial fit then returned `loglik = -Inf` or a fit against the wrong trial counts), and a shorter one was a raw `BoundsError`. `fit_mixed_gllvm` already refused these.
- **`fit_dep_gllvm`, `fit_indep_gllvm` and `fit_per_trait_random_slope_gaussian`: refuse a
  rank-deficient fixed-effect design (refs #2333, refs #2334).** `X = ones(n)` could pass the
  earlier check when `n` was large and return coefficients of order 1e13, and the per-trait
  random-slope fitter had no check: it could report `converged = true` for a column of ones or
  duplicated columns. All three now throw an `ArgumentError` when the intercept plus `X` does
  not have full column rank.
- **Post-fit calls on a grouped-shape Gamma fit (`GammaGroupedFit`).** `simulate`,
  `ordination_uncertainty`, `latent_score_sd`, `extract_Sigma`, `rotate_loadings` and
  `extract_rotated_loadings_table` now work on it. This is the fit that
  `gllvm(@formula(y ~ 1), ...; family = Gamma())` returns since it fits one shape per trait;
  these calls raised a `MethodError` on it. Each trait uses its own shape (#2332).
- **Gamma fits: a shape of `1e8` or more is now reported as not converged, as in gllvmTMB.**
  Applies to `fit_gamma_gllvm`, `fit_gamma_gllvm_grouped` and `fit_gamma_gllvm_grouped_cov`
  (before: above `1e12`). The estimates and log-likelihoods do not change. Near-deterministic
  data whose large shape is well identified are now not converged too. Beta is unchanged.
  What you see: `converged = false` (also in `summary`, the printed fit, `sanity_multi`,
  `check_gllvmTMB`, `gllvmTMB_diagnose`, the `converged` row of `diagnostic_table` and the R bridge
  result), a warning that names the limit (in place of the "above 1e5" warning), and a warning from
  `aic`, `bic` and `loglikelihood` that the fit did not converge. `confint` (Wald, the default),
  `vcov`, `stderror` and `coeftable` refuse such a fit; through the R bridge, without `X_lv`,
  `ci_method = "wald"` makes the whole call fail. Unchanged: profile and bootstrap intervals,
  `confint_lv_effects` (all methods; bootstrap refits are not dropped for the limit), and the `K`
  that `select_lv` chooses, its `pdHess` flag and `require_converged = true`. `select_lv` shows
  `conv = FALSE` for such a rank and says in `attempts` that it finished at a limit.
- **A grouped Gamma fit with a large shape that does not converge now says why (refs #2322).** When the shape α is above 1e5 and the search stops at a point that cannot be confirmed as a maximum, `fit_gamma_gllvm_grouped` and `fit_gamma_gllvm_grouped_cov` warn and name the groups. Before, such a fit could report `converged = false` with a warning that said `converged` was not affected by the large shape. Estimates and `converged` do not change.
- **Documented: at `K = p` the Gaussian residual SD is not identified (refs #2326).** `fit_gaussian_gllvm` accepts as many factors as traits, but then every residual SD from 0 to the square root of the smallest eigenvalue of the fitted covariance gives the same log-likelihood. The docstring and the pitfalls page now say so. No behaviour changes.
- **Beta-binomial fitters refuse a link they do not support (refs #1161).**
  They take `LogitLink()`, `ProbitLink()` or `CLogLogLink()`; any other link now gives an
  `ArgumentError`. Before, a log link returned a log-likelihood of `-Inf`, and some other
  unsupported links were fitted and returned a number.
- **LV predictor targets refuse an empty or non-finite design (refs #2246).** A design with no predictor column,
  or with a missing or non-finite value, is now an `ArgumentError` that names the predictor matrix.
- **`fit_gaussian_mi_fiml` with as many factors as traits (`K = p`) is computed stably (refs #2325). Results can change.** When the residual SD went towards 0, the likelihood lost its precision. The fit then stopped with an internal `AssertionError` or, with missing responses, could report `converged = true` with a `logLik` far above the value at its own estimates. The site covariance is now factorised directly whenever there are at least as many loading columns as observed responses. In the comparison run, fits that were correct before kept their `logLik` to within 1e-4. With `K = p` the residual SD is still not identified separately from the loadings.
- **`miss_control` and `impute_model` accept symbols and Gaussian aliases.** `miss_control(predictor = :model)` works like the string form, and `impute_model` accepts `family = Normal`, `:gaussian` or `"gaussian"` as well as `Normal()`.
- **`impute_model` refuses formulas it cannot fit.** It now throws an `ArgumentError` when the missing predictor appears on the right-hand side, when a covariate is repeated (in a hand-built `FormulaTerm`), or when the right-hand side is empty (`x ~ 0`).
- **`fit_mixed_gllvm` warns when an NB2 trait's size reaches the Poisson limit (refs #1023).** Before, such a fit
  could end with `r` of 1e13 and `converged = true` with nothing on screen. A trait with `r` above 1e6 is now named
  in a warning, as in the grouped NB2 routes. Estimates, log-likelihood and `converged` are unchanged.
- **Structured mixed-rank Exponential cells are evaluated on the log scale (refs #2244).** The fit no longer
  rejects a valid Exponential mean below 1e-12, or a predictor outside [-30, 30], when the likelihood is finite.
- **NB1 score and curvature keep accuracy for counts above 10000 near the Poisson limit (refs #1838).** The digamma
  and trigamma differences now use term-by-term Stirling series when `r = μ/φ` is at least 20.
- **`fit_nb1_gllvm_grouped`: extra starts when one species carries a factor (refs #2353).**
  The fit could stop at the lower of two optima, and `n_init` did not always reach the higher one.
  When one species carries more than 90% of a factor's squared loadings, the fit is now also
  started with that factor on each other species (at most 10), and the result is replaced only when
  its log-likelihood is higher.
- **Ordinal shared-cutpoint, per-trait-covariate and phylo `X_lv` routes: stricter `converged` (refs #1290).** The shared-cutpoint and covariate routes are checked by the finite-difference gradient and Hessian; the phylo `X_lv` route keeps its predicted log-likelihood gain test and adds the Hessian and boundary checks. `Optim.converged` is no longer sufficient, and a runaway (Heywood) loading reports `converged = false`. Shared-cutpoint and covariate fits with an unobserved category or coinciding cutpoints keep their previous flag, and `convergence_status` still names them `:boundary`. A phylo `X_lv` fit with an unobserved category (including an empty middle category) now reports `converged = false` with status `:boundary`. In small samples many fits with very large loadings now change from converged to not converged. The shared-cutpoint `X_lv` fit now works internally on covariate columns of unit root mean square, so `converged` no longer depends on a covariate's units (`alpha_lv` is still returned in those units). The phylo `X_lv` boundary check no longer uses a fixed cut on `sigma2_phy`, which depended on the units of the tree's branch lengths. Public fit structs keep the same fields. The finite-difference Hessian adds run time: at 20 to 30 traits, per-trait-covariate fits took about two to three times as long and shared-cutpoint fits about 1.5 times (single timings on a busy server). In review probes, a few ordinal fits ended slightly lower in log-likelihood than before (by up to 0.4, with a rare dummy or a year covariate), and fits with a runaway loading are now reported as not converged.
- **`fit_per_trait_random_slope_gaussian` and `slope_sd_ci` depend less on the units of `Y` (refs #2335).** The fit could stop below the optimum and report `converged = true`, and the intervals of small-unit data were all `NaN`. When the median within-trait residual SD of `Y` (after `X`) is below about 1/90 or above about 90, the fit now also runs a second set of starts in a power-of-two unit and keeps that fit if it is better, so estimates, `loglik` and `converged` can change for such data, and fit time rises. `converged` can go from `true` to `false`, and `slope_sd_ci` can return `NaN` bounds where it gave intervals before (seen near a zero SD). The intervals are computed in that unit. Data of ordinary size give the same numbers as before. With a tiny intercept SD and a large slope SD, the fit still depends on the units of `Y`.
- **`fit_gaussian_pervar_gllvm`: seeded restarts when a fit ends at a zero unique variance (refs #736).**
  The likelihood can have several optima. On the default EM route, a fit that ends unconverged or
  with a unique variance at zero is now also started from 5 random points with fixed seeds, and the
  result is replaced only when a numerically stable recomputation of the restart's log-likelihood
  agrees with it and is higher. Other fits are unchanged.
- **`fit_gaussian_gllvm` with `K_phy > 0`: restart when the default start ends at `Λ_phy = 0` (refs #1163).**
  This covers `fit_phylo_dep_gllvm`, `fit_animal_dep_gllvm` and `fit_animal_latent_gllvm`.
  A default-start fit whose phylogenetic loadings collapse to zero is now restarted from four
  sets of lower-triangular loadings, two of them built from the trait means, and the higher point is kept, so such fits can report a
  different, higher log-likelihood than before. Fits with an explicit `λ_phy_init`, with
  `has_phy_unique = true` or with `X_lv` are unchanged.
  The restarts do not search every point: a restarted fit can still be a local optimum
  and report `converged = true`, so compare a few `λ_phy_init` values when the
  phylogenetic loadings matter.
- **`confint(fit, Y; method = :profile)`: a bound no longer falls back onto the Wald bound.** The search refits from the previous solution on each side; when the refit at the outer bracket point ended in another local optimum (binary, Beta and ordinal fits), later refits stayed there, reported a deviance above the cutoff, and the returned bound was the Wald bound, short of the crossing (by 18% of the half-width in one Bernoulli probit example) with status `:profile`. A refit that reports a deviance at or above the cutoff is now repeated from the fitted values and the better optimum kept. Defaults and tolerances are unchanged.
- **`fit_gaussian_reml` now searches by AI-REML by default (refs #2172).** The model and the REML criterion are unchanged; only the search differs. Ask for the earlier search with `algorithm = :lbfgs`.
  The bridge's Gaussian `reml = true` route uses the new default too. `g_tol` now matters only when L-BFGS has to finish a fit, and the reported `iterations` counts AI-REML steps plus any L-BFGS steps (0 when the answer has a closed form).
  Data with no REML maximum (two identical traits and many axes, for example) give `converged = false`, sometimes with `reml_loglik = -Inf` and `NaN` coefficients; L-BFGS often stopped with an error there.
- **SPDE fitters: a stop with a large gradient is `converged = false` (refs #1220).** With coordinates on a 1e-3 scale, `fit_spde_latent_gllvm` stopped after a few steps, about 150 log-likelihood units below the optimum, with `converged = true`: Optim stopped on an unchanged step and objective beside the region where the marginal cannot be evaluated. A fit that did not meet the gradient test and whose gradient is larger than both 1 and the negative log-likelihood is now flagged and warns. The same test applies to `fit_spde_gaussian`, `spatial_indep` and `spatial_scalar`. Estimates and log-likelihoods are unchanged. The default starts follow the mesh extent and do not stop there on these data; the rule covers explicit starts and other stops with a large gradient, such as some response scales far from 1. It does not catch every poor stop: with a response scaled by 1e-8, `fit_spde_gaussian` and `spatial_indep` can still stop far below the optimum with `converged = true`, as before.
- **Behaviour change: results differ from before for Gamma and Beta spatial latent fits (refs #1227).** `fit_spde_latent_gllvm`, and `spatial_latent` and `spatial_dep` which call it, now estimate one shared Gamma shape or Beta precision.
  - Before, the value on the `family` argument was held fixed, `dispersion` was `NaN`, and a fit could still report `converged = true`. The value on `family` is now ignored, so a known value can no longer be fixed.
  - Estimates, `loglik`, `aic`, `bic`, predictions and intervals change, and the parameter count is one higher.
  - gllvmTMB estimates one value per species, so results need not match R exactly.
- **`fit_studentt_gllvm`: new `n_init` keyword for several starts (refs #1153, #2173).** The single
  default start can end several log-likelihood units below a better maximum while reporting
  `converged = true`, for example with the default shared scale. `n_init = k` fits from `k` starts
  and keeps the best; it also passes through `fit_gllvm`. The default stays at `1`, so existing
  results do not change. A start that did not converge and has a σ below 0.001 of the response spread
  (a scale running to zero) ranks below all others, so that its large log-likelihood does not win.
  Among the rest, a converged start, or one with an estimated `ν` at the Gaussian limit (returned
  with `converged = false`), is chosen over any other, even one with a higher log-likelihood.
  When no start converges, the start with the highest log-likelihood is kept, and it can have a σ
  close to zero (above the 0.001 threshold); do not read its estimates.
  With several starts, only the warnings of the returned fit are shown.
- **Zero-truncated NB2 with per-trait dispersion: a site mode search that stopped short is continued (refs #503).**
  On some sites the search stopped away from the mode and the site returned a finite, wrong
  log-likelihood. Such a site is now continued with damped Newton steps, and the new point is used
  only when its log posterior is higher. Sites already at the mode are unchanged. Very flat sites can
  still stop short of the mode within the step limit.
- **`gllvm_anova` and `compare_fits_dep_vs_two_psi` / `compare_fits_indep_vs_two_psi` refuse variational fits (refs #1193). Behaviour change.**
  A fit from a `fit_*_gllvm_va` fitter stores the ELBO, a lower bound, in `loglik`, and has the same type as a Laplace fit. These comparisons used to accept it and report a likelihood-ratio p-value, or AIC and BIC differences, with no warning, also for a variational fit against a Laplace fit. They now throw an `ArgumentError` that names the variational argument and asks for Laplace fits. The deprecated `compare_dep_vs_two_psi` / `compare_indep_vs_two_psi` forward to the same code. Comparisons of non-variational fits are unchanged; `compare_fits_Sigma_table` and `compare_loadings` still accept variational fits; `aic` / `bic` still warn. Not covered: `variance_lrt` takes two numbers and cannot know where they came from.
- **`fit_zip_gllvm` no longer stops at a lower optimum that the warm start of the `zi_poisson()` route avoids (refs #739).** With `hessian = :observed` (the default), the fit is run once more from that second start and the higher log-likelihood is kept, provided it is off the Laplace breakdown guard. On 8 species x 100 sites (K = 1) of simulated zero-inflated counts the fit goes from -1470.27 to -1413.04, the value of `fit_zi_gllvm` with `ZiPoisson()`. Fits where the second start ends no more than 1e-4 higher are unchanged. A zero or constant offset gives the same fit as no offset. The default fit takes longer (about 1.1 to 2.4 times in rough timings on a shared machine), and so do the calls that use it, including bootstrap refits and the bridge. Not covered: `hessian = :fisher`, covariate fits, and data on which both starts stop short.
- **The missing-`X` error of the Beta, Gamma and ordinal covariate fits names only calls that exist (refs #2339).** The message and the keyword `predict` docstrings of `BetaGroupedCovFit`, `GammaGroupedCovFit` and `OrdinalPerTraitCovFit` pointed to `residuals`, which has no method for these types, and to `getLV` with `X` as if it took a keyword. They now read `getLV(fit, Y, X)`, `predict(fit, Y, X)` or `fitted(fit, Y, X)`. Text only; no method is added. <!-- slop-ok: GLLVModels NEWS fragments require a bold first-line label -->
- **Gamma, Exponential and Beta fitters: a `Matrix{Any}` response no longer gives `loglik = -Inf`.** The shared helper `_sanitize_unobserved` promises a concrete element type, but with no mask it returned the response matrix as it came. A `Matrix{Any}` (from a table or a file reader) or a `Matrix{Union{Nothing, Float64}}` holding ordinary `Float64` values therefore reached the objective with an abstract element type, and `fit_gamma_gllvm` (also through `fit_gllvm(Y; family = Gamma())`), `fit_exponential_gllvm` and `fit_beta_gllvm` returned `loglik = -Inf`, `converged = false`, with no error or warning. The no-mask path now narrows an abstract element type to the promoted value type, as the masked path already did. A matrix with a concrete element type is returned unchanged, without a copy.
- **Ordinal, ZIP, ZINB, hurdle, Student-t, lognormal, variational Poisson and Gaussian fitters accept a response matrix with an abstract element type (refs #1852).** A `Matrix{Any}` or `Matrix{Real}` of ordinary numbers used to give a raw `MethodError` (`no method matching fit_zip_gllvm(::Matrix{Any}; ...)`, and `no method matching one(::Type{Any})` from `fit_gllvm(Y; family = Normal())`). It is now narrowed to its concrete type and fitted, with the same logLik as the concrete matrix. A loose matrix that holds a non-number (a `String`, `nothing`) is an `ArgumentError` naming the cell and its type. A concretely typed `Y` takes the same path as before.
- **`add_utm_columns`: a `utm_crs` that is not a WGS84 UTM code is now refused.** Only EPSG 32601 to 32660 (north) and 32701 to 32760 (south) are implemented. Any other code was read as zone `epsg % 100` in the southern hemisphere, so `utm_crs = 26910` (NAD83 UTM 10N) returned a northing 10 000 km off and `3857`, `4326` or `110` returned coordinates in an unrelated zone, with no error. These now throw an `ArgumentError`, as does a non-integer `utm_crs`. Results for the implemented codes are unchanged. `test/auto/test_add_utm_columns_crs_1214.jl` covers it. This includes codes that returned the right coordinates before because they end in the zone number, such as the Australian `28356` and `7856` (zone 56 south); the message names the WGS84 code to use (`32756`).
- **`simulate` on a binomial AGHQ fit: trials missing at unobserved cells no longer block the draw (lane f8-08).** When `N` held no usable count at a cell that is also unobserved (for example `N` and `Y` both `missing` there), the fit stored `NaN` trials at that cell and `simulate(fit, n)` threw "simulation trials must be finite nonnegative integers". Every draw of `confint(fit, Y; method = :bootstrap)` failed the same way, so the interval came back with zero converged replicates and `NaN` bounds. Stored non-finite trials are now drawn as zero trials; those cells are masked in every refit. An explicit `N`, and a new site count with unknown trials, are validated as before.
- **`fit_poisson_gllvm` / `fit_binomial_gllvm` with `aghq`: the fit keeps its training offset (lane f8-08).** An AGHQ fit was built with `fit.offset = nothing` even when an offset was supplied. `link_residual` has no AGHQ branch and reads that field, so on a Poisson AGHQ fit with a log-exposure offset it used fitted means without the offset (on the regression data 1.71 where the Laplace fit of the same data gives 0.094). The AGHQ fit now stores the offset (finite everywhere; zero at an unobserved cell whose supplied offset was not finite), as the Laplace fit does. Estimates, `loglik`, `predict`, `getLV`, `confint` and `simulate` on AGHQ fits are unchanged.
- **EXPERIMENTAL, `fit_gllvm`: binomial fixed-effect priors under eligible AGHQ (refs #1697).**
  The penalty is added outside the quadrature. `loglik` stays the unpenalised
  AGHQ marginal at that point. Laplace fits are unchanged, and `confint` on
  the penalised AGHQ fit stays refused. The check against gllvmTMB is one fit with
  three traits; one intercept, close to zero, differs by 5.4e-6, just over the limit
  used for the others, and is not compared.
- **`loglikelihood`, `dof`, `aic`, `bic(fit, n)`, `bic(fit, Y; mask)` and `nobs(fit, Y; mask)` now work for `NBGroupedAGHQFit`, `TweedieGroupedAGHQFit`, `DeltaGammaAGHQFit` and `OrdinalPerTraitAGHQFit`.** These fits already stored a `loglik` and a parameter count but every generic raised `MethodError`, including a fit made with `aghq = 1` (which returns the AGHQ type holding the Laplace estimate). `select_lv` with these families and `aghq` set no longer stops at its first `aic` call. Same conventions as the other fits: `aic = 2k - 2ll`, `nobs` is the observed-cell count, `bic(fit, Y)` uses it. Decision Q-F8-7, G8.
- **AGHQ conditional-mode check no longer fails from rounding at high site curvature (lane f8-08).** The Poisson, binomial, NB2, Tweedie and Delta-Gamma AGHQ adapters accepted a conditional mode only if `max|∇ logjoint| <= mode_gradient_tol` (1e-7). The gradient is a difference of terms of the size of the site curvature, so in Float64 it stalls near `eps * curvature` with the mode correct to the last bit: Poisson counts near 1e7 to 1e9 under a log-exposure offset leave 1e-7 to 3e-6. With an offset of 18 every adaptation failed and the Laplace fit was returned with a warning. With an offset of 15 the run from the Laplace optimum failed, the synthetic second start passed, and its abandoned point was returned as the AGHQ fit (`loglik = -410024` where the Laplace fit has -2750, `converged = false`). A mode is now also accepted when the Newton step it still implies, `H \ ∇`, is at most `1e-12 * max(1, |z|)`. `mode_gradient_tol` and its default are unchanged, and a mode search that stops short by more than that is still refused. On the offset-15 data the AGHQ fit is now at -2749.689, the value gllvmTMB reports.
- **`OrdinalPerTraitAGHQFit`: the free-parameter count includes the cutpoints (lane f8-08).** The type had no `_nparams` method, so the count fell to the generic fallback (intercepts and loadings) and left out the free cutpoints: 8 where the Laplace fit of the same model counts 16 (4 traits, 4 categories, `K = 1`). The count is now `p + (pK - K(K-1)/2) + Σ(C_t - 2)`, the same as `OrdinalPerTraitFit`, also for a fit that retained Laplace (`aghq = 1` or a declined request). The NB2, Tweedie and Delta-Gamma AGHQ fit types already had their own method.
- **NB2 and Poisson AGHQ fits: a run that moved and then failed no longer replaces a converged Laplace fit (refs Q-F8-2).**
  When the selected AGHQ run moved from its start but stopped on `:adaptation_failed` or `:optimizer_failed` before converging, `fit_nb_gllvm_grouped_aghq` and `fit_poisson_gllvm(...; aghq)` now return the converged Laplace fit with one warning, as the ordinal AGHQ fitter already did. `integration.actual` is `:laplace` and `integration.reason` is the run's stop reason. Binomial, Gaussian, Tweedie and Delta-Gamma AGHQ fits are unchanged.
- **`fit_gaussian_reml` gains `algorithm = :ai_reml`, an average-information search for the Gaussian REML fit (refs #2172).**
  When every trait has its own coefficients for one site-level design (trait
  intercepts only, for example) `:ai_reml` uses the closed-form optimum and runs no search. If the search
  cannot finish, L-BFGS takes over; a fit without a maximum returns `converged = false`. `GaussianREMLFit` has two new fields, `algorithm` and `fallback_used`.
- **The warning for an all-zero Poisson response agrees with the fit (refs #1422).** When every observed count of every
  species is zero, the fit reports `converged = false`, but the warning still said that `converged = true` does not mean
  the intercepts are identified. It now says that the fit is reported as not converged. A Poisson fit with adaptive
  quadrature (`aghq`) still reported `converged = true` for such data; it now reports `false` too, with the same
  estimates. When only some species are all zero, the text and the flag are as before.
- **`augmented_phy` refuses a tree with fewer than two tips (decision Q-F14-3).** `augmented_phy(";")` and `augmented_phy("A;")` returned a one-tip tree, and `sigma_phy_dense` and `gaussian_marginal_loglik_sparse_phy` then failed with a raw index error. The constructor now throws an `ArgumentError` ("the tree must have at least two tips"). Trees with two or more tips are unchanged. `test/auto/test_augphy1_1215.jl` pins this.
- **Ctrl-C now stops five more post-fit and source-fit calculations (refs #1049).** Five catch blocks in the source-fit,
  Destination-B post-fit and grouped non-Gaussian post-fit code swallowed the interrupt. Other errors are handled as
  before. Many other catch blocks in the package still do this.
- **`fit_beta_binomial_gllvm`, `fit_beta_binomial_gllvm_grouped` and `fit_beta_binomial_gllvm_grouped_cov`: a fractional or infinite trial count `N` at an observed cell is an `ArgumentError` naming the cell (refs #1861).** `N = 5.5` used to give a finite fit (the likelihood uses `lgamma`) and `N = Inf` gave `loglik = -Inf, converged = false` with no message. Whole-valued floats such as `5.0` are accepted and give the same fit as integer `N`; a bad count at a cell hidden by `mask = false` or a `missing` response is still not read.
- **`predict` on `BetaBinomialGroupedFit` and `BetaBinomialGroupedCovFit` takes `mask`, and reads `missing` cells of `Y` as unobserved.** The mask is forwarded to `getLV`, which already accepted it, so the site scores of a fit made with masked cells no longer use the placeholder values at those cells. `getLV` on both types also reads `missing` cells as unobserved. With no mask and a complete `Y` the results are unchanged.
- **`fit_beta_binomial_gllvm` with one trial per observed cell now reports `converged = false` and warns that φ is not identified (refs Q-F10-6).** With `N` omitted, or every observed cell having `N <= 1`, the beta-binomial pmf is Bernoulli(μ) for every φ, so the objective is flat in φ and the returned φ was the start value (10), reported as converged. The numbers are unchanged. The fit now returns `converged = false` and prints one warning that names φ and points to `fit_binomial_gllvm` or to trial counts above one. Fits with any observed cell above one trial are unchanged. `test/auto/test_bbn1_1215.jl` pins this. `fit_beta_binomial_gllvm_grouped` applies the same rule to each dispersion group. Because bootstrap refits of such a fit are not converged either, `confint(...; method = :bootstrap)` now returns NaN bounds for it. Wald `confint` and `vcov` refuse it, as they do any fit that did not converge (refs #1608).
- **Beta-binomial log-likelihoods use the raw curvature of every cell.** The Laplace
  log-likelihood of `fit_beta_binomial_gllvm`, `fit_beta_binomial_gllvm_grouped` and
  `fit_beta_binomial_gllvm_grouped_cov` replaced negative cell weights by a tiny positive
  number, which made it wrong whenever some counts lie far from their fitted mean. It now
  uses the weights as they are, so the log-likelihood and the estimates of such fits
  change; fits without such cells keep their values. Every fit with such cells now gives
  a warning that counts them; the refits of a bootstrap interval do not repeat it.
  `converged` is not affected by it (#1209).
- **`residuals` now works for the beta-binomial fits: `residuals(fit, Y; N)` for `BetaBinomialFit` and `BetaBinomialGroupedFit`, `residuals(fit, Y, X; N)` for `BetaBinomialGroupedCovFit` (refs #1149).** These fits had `predict` and `getLV` but `residuals` raised `MethodError`. `type = :dunnsmyth` (default) draws `u` uniformly on `[F(y - 1), F(y)]` of the beta-binomial with `N` trials and shapes `a = mu phi`, `b = (1 - mu) phi`, summed from the package's own pmf (`betabinomial_logp`), and returns the normal quantile of `u`; `type = :pearson` returns `(Y - N mu) / sqrt(N mu (1 - mu) (1 + (N - 1) / (1 + phi)))`. The linear predictor is the one `predict(...; type = :link)` returns. The two grouped fits also take `mask` (the latent mode is searched under it and masked cells are `NaN`); all three take `rng`. Observed responses must be integer counts in `0:N`, as the fitters require; anything else is an `ArgumentError`. Checked against gllvmTMB `residuals(type = "randomized_quantile")` on two simulated data sets (5 traits, 60 units, 8 to 20 trials, one latent factor, one precision per trait, without and with a shared covariate): at gllvmTMB's estimates both ends of every cell's CDF interval agree to about 1e-10, and from Julia's own fit to about 2e-5. gllvmTMB has no single-precision beta-binomial model, so `BetaBinomialFit` is checked against the one-group grouped fit instead. New methods only; no existing result changes.
- **Beta-binomial fits: wrong shapes and impossible counts stop with a clear error (refs #1843).**
  In `betabinomial_marginal_loglik_laplace` and its grouped version, loadings and intercepts for
  fewer traits than `Y` has dropped the extra traits from the log-likelihood with no message, and
  an `N`, `mask` or `offset` with too few columns was read past its end. These are now a
  `DimensionMismatch`, also in `getLV`. `getLV` and `predict` also refuse a count above its number
  of trials, which is what leaving out `N` gives; the message says so.
- **`getLV` and `predict` on a `BetaBinomialFit` take a `mask`.** Cells marked `false` are not used
  for the latent scores.
- **Bootstrap intervals for a Beta-hurdle fit no longer lose replicates to draws that round to 1.** The parametric-bootstrap simulator of `BetaHurdleFit` in `src/confint_family.jl` drew the positive part as a raw `Beta(μφ, (1−μ)φ)` variate. In Float64 such a draw rounds to exactly `1.0` with probability about `eps^((1−μ)φ)`, which is not small for a low-precision fit or a mean near 1. `fit_beta_hurdle_gllvm` refuses a response of `1.0`, so the refit of that replicate threw and the replicate was dropped without a message (18 of 40 replicates kept in the example in the test file's header). The draw is now kept inside the open interval with `clamp(y, nextfloat(0.0), prevfloat(1.0))`, as the ordered-beta simulator already does. `test/auto/test_beta_hurdle_bootstrap_sim_support_f824.jl` covers it.
- **`getLV`, `predict` and `residuals` for `BetaHurdleFit` refuse the `Y` that `fit_beta_hurdle_gllvm` refuses.** The three methods re-find each site's mode from `Y`. A `NaN` or negative entry was scored as an observed absence and a value `>= 1` was clamped to `1 - 1e-6`, so all three returned finite numbers for invalid data. They now throw the fitter's `ArgumentError` (value, index, support) and a `DimensionMismatch` for a `Y` with the wrong number of rows. Same pattern as the Delta-lognormal and Hurdle-Poisson post-fit checks (refs #1548). Results for valid `Y` are unchanged.
- **A `BigFloat` or `BigInt` response matrix is now accepted by the public fitters.** `fit_gllvm`, `fit_gaussian_gllvm`, `fit_poisson_gllvm`, `fit_nb_gllvm`, `fit_nb1_gllvm`, `fit_binomial_gllvm`, `fit_gamma_gllvm`, `fit_exponential_gllvm`, `fit_beta_gllvm`, `fit_ordinal_gllvm` (`BigInt` levels), `fit_zip_gllvm`, `fit_zinb_gllvm`, `fit_zib_gllvm`, `fit_hurdle_poisson_gllvm`, `fit_hurdle_nb_gllvm`, `fit_tweedie_gllvm`, `fit_studentt_gllvm`, `fit_lognormal_gllvm` and `fit_gllvm_cov` convert such a matrix (also with `missing`) to `Float64` (`BigFloat`) or `Int` (`BigInt`) at the top, since every fit object stores ordinary numbers. Before, they ended in a raw LAPACK `MethodError` (`svd!`, `eigen!`). A `BigInt` too large for `Int`, or a finite `BigFloat` too large for `Float64`, is an `ArgumentError` that names the cell. `NaN` is treated as in a `Float64` matrix. An ordinary `Float64` or `Int` response takes the same path as before. Other fitters are not covered yet.
- **`family = Binomial(n)` with `n` other than 1 now needs a matching `N`, or the call stops.** The fitters read trial counts from the `N` keyword only, so the `10` in `Binomial(10)` was silently ignored: without `N` the data were treated as one-trial, and with another `N` the `N` was used. Now both calls throw an `ArgumentError`, including calls that used to return a fit. This holds for `fit_gllvm`, `gllvm`, the other fitters that take `N` (covariate, row-effect, species-specific, fourth-corner, constrained, quadratic, reduced-rank, phylogenetic, spatial, coevolution, grouped and missing-predictor), `cv_gllvm` and the structured rank search. Write `family = Binomial()` and pass `N`. A cell that is not observed (`missing` in `Y`, or `false` in `mask`) is not checked. (refs #1523)
- **A Binomial fit remembers its trial counts.** `fit_binomial_gllvm` and
  `fit_binomial_gllvm_va` now keep the trial counts `N` on the fit (`fit.trials`), and
  `getLV`, `predict`, `residuals`, `simulate`, `ordination`, `ordination_uncertainty`,
  `latent_score_sd`, `link_residual`, `sigma_y_site`, `confint` and `confint_lv_effects`
  use them when you give no `N`. Before, these calls assumed one trial per cell, so for a
  fit made with several trials `getLV` returned wrong scores and `simulate` drew only 0s
  and 1s, without a warning. A call on fewer or other sites still works: a trait's count is
  reused when it is the same at every training site (one trial per cell included). When the
  counts differ between sites, such a call now asks for `N` instead of assuming one trial.
  Results of calls that pass `N`, and of fits with one trial per cell, do not change
  (#1475).
- **Binomial trial counts `N` are checked at observed cells.** A fractional or infinite count is now an `ArgumentError` naming the cell in `fit_gllvm_cov`, `fit_gllvm_speciescov`, `fit_fourthcorner_gllvm`, `fit_rrr_gllvm`, `fit_constrained_gllvm`, `fit_quadratic_gllvm`, `fit_roweffect_gllvm`, `fit_row_random_gllvm`, `fit_mixed_gllvm` and the other fitters that share the family support check. These fitters used to return `loglik = -Inf, converged = false` with no message. A count hidden by `mask = false` is still not read.
- **`fit_gllvm`: `K = true` or `K = false` is refused on every route (refs #1294, #1291).**
  A model with one family per trait (`family = [...]`) read `true` as one latent variable
  and `false` as none, and a Multinomial fit accepted `false`. Both now stop with an
  `ArgumentError` that names `K`, as the other routes already did. On the
  one-family-per-trait route a negative or non-integer `K` gives the same error. Integer
  values of `K` work as before.
- **`bootstrap_ci`, `confint(...; method = :bootstrap)`: a `Σ_phy` or `X` that cannot be simulated from is an `ArgumentError`.** On a phylogenetic Gaussian fit, a `Σ_phy` that is singular or not positive definite raised a bare `PosDefException`, even when the fitter had accepted it. A `Σ_phy` or an `X` holding `NaN` or `Inf` ran every refit and returned all-`NaN` bounds with the "refits were dropped" warning. Each case is now refused before any refit, with a message that names the argument.
- **`bootstrap_ci`: Ctrl-C stops the bootstrap.** Each replicate refit ran in a
  `try` whose `catch` logged and skipped any error, including
  `InterruptException`, so an interrupted bootstrap kept refitting. It now rethrows
  `InterruptException`; other refit errors still leave that replicate as `NaN`.
- **`bootstrap_ci` on a fit type it has no route for is a clear `ArgumentError`.** `bootstrap_ci(fit; y = Y)` and `bootstrap_ci(fit, Y)` on, for example, a `PoissonFit` stopped with a raw `MethodError`. The message now names the call to use, `confint(fit, Y; method = :bootstrap)`, or `method = :wald` for the fits that have no bootstrap intervals. `bootstrap_ci` on Gaussian fits, and `bootstrap_ci(fit, Y)` on ZIP and ZINB fits, are unchanged (refs #1494, refs #1595).
- **`bootstrap_ci`: a name in `parms` that matches no term raises `ArgumentError`, before any refit.** With a vector such as `parms = ["sigma_eps", "sigma_esp"]` the unknown name was dropped and the result held the known term alone, with no message; `parms` was also resolved only after all `n_boot` refits had run, so a wrong single name cost the whole bootstrap before it was reported. Names are now resolved first, and every unmatched name is listed in the error. A non-name entry (for example an integer) raised `MethodError` and is an `ArgumentError` too.
- **`bootstrap_ci`: `parms` accepts a `Symbol` or a vector of `Symbol` and `String` (refs #1876).**
  `bootstrap_ci(fit; parms = :sigma_eps)` was a `TypeError` from the keyword's type annotation; `confint` (`parm`) and `profile_ci` already took a `Symbol`. A `Symbol` now selects the same terms as the equal `String`, alone or in a vector, mixed or not. Anything that is not a `String`, `Symbol` or vector of those is an `ArgumentError` naming `parms`.
- **Bootstrap intervals for identity-link Gamma, GP-1, Tweedie, Exponential and random-row-effect fits: the simulated mean is no longer capped at 30.** The parametric-bootstrap simulators of `GammaFit`, `GP1Fit`, `TweedieFit`, `ExponentialFit` and `RowRandomFit` in `src/confint_family.jl` passed the linear predictor through the link-blind `_clamp_eta(η)`. Under `IdentityLink` the predictor is the mean, so `confint(fit, Y; method = :bootstrap)` drew every trait with a mean above 30 from a mean of 30. They now use the link-aware `_clamp_eta(link, η)` (#1154). Draws under any other link are unchanged. `test/auto/test_bootstrap_sim_identity_clamp_f824.jl` pins the simulated row means of all five at means 12 to 80.
- **`bridge_fit(family = "gamma")` without `X` fits one shape per trait, as gllvmTMB (Q-F16B-1).** The no-X Gamma route used one shape for all traits; gllvmTMB (`engine = "tmb"`) fits one per trait, as the Gamma + X, NB2 and Beta bridge routes already do. `df`, `dispersion_group` and `dispersion_group_id` now carry the per-trait shapes. The `X_lv` route keeps one shared shape.
- **`bridge_fit`: `gradient_max` is no longer `0.0` for NB1, beta-binomial, ZIP, ZINB and ZIB fits.**
  The payload field is the largest absolute gradient of the fit's own negative log-likelihood at the estimates. For these five families (with and without `X`, nine routes) it was exactly `0.0` on every fit, converged or not: the rebuilt objective does not accept ForwardDiff dual numbers, catches its own failure and returns the constant `1e12`, so the derivative of a constant was reported. A beta-binomial fit that stopped with `converged = false` after 114 iterations reported `gradient_max = 0.0`. An all-zero ForwardDiff result is now retaken by central differences on the same objective (`2 * length(θ)` evaluations, about one optimiser iteration), so the field holds the gradient (4.6e-6 on that fit). Routes whose objective is differentiable by ForwardDiff (Poisson, binomial, NB2, Beta, Gamma) are unchanged, as are the routes that report `NaN` because no objective can be rebuilt. Test: `test/auto/test_bridge_gradmax_fd_1214.jl`.
- **`bridge_fit` rejects arguments it would silently drop (refs #741).** The
  phylo-precision diagnostic hook now throws `ArgumentError` for `d != 1`, `X`,
  `X_lv`, `mask`, `N`, `trait_names`, `unit_names`, `ci_method != "none"`,
  `reml = true` and `coef_fixed`-style options, matching the multivariate branch.
  `reml = true` throws on every route except one-part Gaussian without
  `X`/`X_lv`/`sources`, and a non-`Dict` `options` throws instead of being
  ignored.
- **Masked Gaussian fits through the bridge estimate the trait means.** `bridge_fit` with
  `family = "gaussian"` and a `mask` fixed each trait mean at its average over the observed
  cells, which is not the maximum-likelihood mean, so the log-likelihood was too low (by 0.03
  to 0.31 in the runs of the report) and did not match gllvmTMB. The means are now estimated
  together with the loadings. `alpha`, `loglik`, AIC, BIC and the loadings of such fits
  change; fits of complete data do not (#1159).
- **`bridge_fit` (Gaussian, `X_lv`): the fit no longer depends on the mean of the latent-score predictor. Behaviour change when an `X_lv` column has a non-zero mean.**
  The route centred `y` on its trait means and fitted the zero-intercept model with the `X_lv` it was given. The maximum likelihood trait intercept is the trait mean minus `lv_effects` times the predictor mean, so that was the maximum likelihood fit only for predictors of mean 0. On 4 traits by 80 units with a predictor of mean 2.9, the bridge returned logLik -349.466 and `lv_effects` of 0.089, 0.069, -0.044, 0.034, where the joint fit (and gllvmTMB 0.9.0 with `engine = "tmb"`) gives -334.439 and 0.893, 0.689, -0.443, 0.343. `X_lv` columns are now centred for the fit and the Wald interval, and the payload is reported in the caller's frame: `alpha` is the trait intercept at `X_lv = 0` (equal to gllvmTMB's trait fixed effects), `scores_mean = X_lv * alpha_lv`, and `alpha + loadings * scores_mean'` is the fitted mean. `loglik`, `lv_effects`, `alpha_lv`, `loadings`, `sigma_eps`, `Sigma`, `scores_innovation` and the `lv_effects` interval are now the same for `X_lv` and `X_lv .+ c`. With `X_lv` columns of mean 0 the result is as before (then `alpha` is the trait mean). A constant `X_lv` column is left as supplied. The `note` text says what `alpha` is. Not changed: the non-Gaussian `X_lv` routes (they estimate the intercepts), and `fit_gaussian_gllvm(Y; X_lv)` called directly, which keeps its zero-mean contract. Test: `test/auto/test_bridge_xlv_uncentred_1214.jl`.
- **`fit_multinomial_gllvm_latent`: an unordered categorical response with one latent factor per site (experimental; refs #1649, #1682).**
  It has no covariates and one factor only. At least one site needs two or more observations;
  otherwise the call throws an `ArgumentError`, because the loadings cannot be estimated.
- **`confint` and `vcov` accept `CensoredPoissonFit` (refs #1651).** Wald and
  profile intervals are available for right-censored Poisson fits, and the Wald
  standard errors match `gllvmTMB` 0.9.0 on a stored data set. `method = :bootstrap`
  throws an `ArgumentError`, because the censoring limits of the uncensored cells are
  not known. `CensoredPoissonFit` gains the fields `Yc` and `Nc` (the censoring design
  of the fit), so its positional constructor takes nine arguments instead of seven.
- **`getLV`, `predict`, `fitted` and `residuals` work for right-censored Poisson fits and for Tweedie fits with one power per species (refs #1139).**
  For a `CensoredPoissonFit` they use the censoring limits the fit was made with, so the training `Y` is enough; for other data give `censored`, or `lower` and `upper`. Fitted values are the mean count before censoring. Both fits now also keep their training `offset`.
- **`fit_gllvm(Y; X = ...)`: a clear error for families that take no `X` there (refs #1575).** The
  call ended in a raw `MethodError`. The message now names the calls that fit covariates for that
  family, or says that there is none yet. `X = nothing` is the same as leaving `X` out.
- **`bic(fit)` on a Poisson fit or a `fit_gllvm_cov` fit is a clear error (refs #1546, refs #1561).**
  These fits do not store the number of observations. The message asks for `bic(fit, Y)` or
  `bic(fit, n)`.
- **`gllvm(Y; ...)` without a formula is a clear error (refs #1578).** The message names
  `fit_gllvm(Y; family, K)`, which takes a matrix.
- **`coef_table`: the two-sided p-value is computed from the upper tail, `2 * ccdf(Normal(), |z|)` (refs #1798).** The old `2 * (1 - cdf(Normal(), |z|))` rounded to exactly `0.0` once `|z|` passed about 8.3. Stored p-values for large `|z|` are now the true small values (for `z = 9`, `2.257e-19`, as R's `2 * pnorm(-abs(z))`). `tidy` and `summary` read the same table. Values for moderate `|z|` agree with the old formula to rounding, and the printed table is unchanged (it shows `<1e-4`).
- **`coef_table`: the printed table shows an infinite value as `Inf` / `-Inf`, not `NaN` (audit, no issue).** A non-finite standard error and the unbounded Wald interval ends it produces were all printed as `NaN`, the same text as an undefined z or p-value. The stored numbers are unchanged; only the `show` formatter is fixed.
- **`coeftable(fit; y = Y)` works for a Gaussian `GllvmFit`, and `coeftable(fit)` without data now says what is missing (refs #1515).** The table is the same as `coeftable(fit, Y)`. `coeftable(fit)` on a fit that does not keep its training matrix is an `ArgumentError` naming `coeftable(fit, Y)`; it was a `MethodError`.
- **`fit_coevolution_glm`: new `rng` keyword for the starting loadings.** `rng::AbstractRNG = Random.default_rng()`; the starting `Λ` is drawn with `randn(rng, T, d)`. The default is the global RNG as before, so existing calls are unchanged; `rng = Random.Xoshiro(seed)` makes a call reproducible without `Random.seed!`.
- **`fit_coevolution_gaussian` and `fit_coevolution_blockna` estimate a free mean per trait (decision G9, Q-F18-4; see #2005).** The trait means are
  estimated by generalised least squares under the species kernel and profiled out of the
  matrix-normal likelihood (maximum likelihood, not REML), instead of being fixed at zero.
  Adding a constant to a trait now changes only its mean (`Y .+ 100` used to give a different
  `logLik` and `σ`, or a `PosDefException` in `fit_coevolution_blockna`). The returned
  NamedTuple gains a field `mu` (length-`T` trait means); `Λ`, `σ`, `logLik`, `converged`
  keep their names and meaning, but `logLik` and the estimates on un-centred data change.
  `fit_coevolution_blockna` is now optimised over `σ`, not `log σ`: when the likelihood is
  highest at `σ = 0` (common with `d` equal to the traits per lineage) the fit used to creep
  along a flat ridge and could end with `converged = false`; it now converges in tens of
  iterations and `σ` is zero to rounding. A few fits reach a different maximum.
- **`fit_coevolution_blockna` and `fit_coevolution_glm` stop with an error that names the wrong argument (refs #1857).** `fit_coevolution_blockna` refuses a `missing`, NaN or Inf response cell, `d` larger than the number of traits, and kernel blocks that cannot belong to one species covariance; a cross block 3 times too large used to return a fit with `converged = true`. `fit_coevolution_glm` refuses a `K_star` that is not positive definite, which used to return `loglik = -Inf` and the random starting loadings with no message. Both refuse a kernel with a non-finite entry or one that is clearly not symmetric. This includes a kernel stored as one triangle: the upper triangle alone used to give the right fit, and the lower triangle alone was read as a diagonal kernel. Pass the full symmetric matrix. Kernels that are singular because `rho = 1`, or slightly off because of rounding, still fit in `fit_coevolution_blockna` as before.
- **`fit_coevolution_glm` with the Normal family and identity link no longer depends on the units of `Y` (refs #2049).** The linear predictor was capped at 30 in size, and the start values were on an absolute scale, so data in large units could come back `converged = true` with the loadings at zero. The fit is now made in units of the response standard deviation. **Healthy Normal coevolution fits move too, in about the 7th digit** of the loadings and dispersion.
- **`column_coef`: Gaussian IID response-column coefficients (refs #1649).**
  `column_coef`, `phylo_coef`, `animal_coef`, `kernel_coef`, and `spatial_coef` parse the gllvmTMB bar markers. `fit_gaussian_column_coef` fits the IID Gaussian source, and `column_coef` on that fit returns the `term` / `Estimate` / `Std.Err` / `status` table. The other four sources parse and are refused at fit time.
- **`fit_gaussian_column_coef` starts from its intended values.** The fit never stored the starting
  values of the covariance, so it started from arbitrary memory contents. Some fits then stopped with
  "did not find a finite optimum" or `AssertionError: isfinite(phi_c) && isfinite(dphi_c)`, and
  repeating the same call could work. Repeated calls now give the same result.
- **`fit_gaussian_column_coef`: repeating a call now gives the same fit (refs #1649).** The
  starting values for the coefficient covariance were written into a copy, so each search
  started from whatever was in the computer's memory. Now and then an ordinary table stopped
  with `AssertionError: isfinite(phi_c) && isfinite(dphi_c)` or with "did not find a finite
  optimum", or gave a different answer, and the same call then worked when it was repeated.
  It could also return `converged = true` with a wrong answer (a coefficient variance of zero
  and a lower log-likelihood). Please run again any fit made with this function between
  6 December 2026 and this change.
  The starting values are now the intended ones. Estimates that had converged to the best
  fit stay the same to about 7 digits or better.
- **`fit_gaussian_column_coef`: a table with almost no residual variation no longer stops with
  an `AssertionError`.** A search that fails from one starting value is dropped and the others
  are used. If all of them fail, they are tried once more with a backtracking line search, and a
  result is used only if it is a stationary point. Otherwise the error says what to check in the
  data. For such tables,
  look at `converged` before you use the fit. Even with `converged = true`, a coefficient
  variance of zero can be a poorer answer on small or badly scaled tables; scale predictors to
  a standard deviation near 1 and compare.
- **`getLV` / `predict` for `COMPoissonFit` take `mask` and read `missing` in `Y` (refs Q-F11-6).** The fitter already accepted a `mask` or `missing` cells, but the post-fit calls did not: a `NaN` placeholder in a masked cell made that site's mode search fail and the score came back as 0 with no error, and `missing` was a `MethodError`. `getLV(fit, Y; mask = M)` and `predict(fit, Y; mask = M)` now drop unobserved cells (from `mask`, from `missing`, or both) from the per-site mode search. With a complete `Y` and no `mask` the result is unchanged.
- **`confint` checks the trial counts and the design on covariate, row-effect and quadratic fits.** A Binomial fit with several trials called without `N`, or an `N` or `X` that was too small, returned all-NaN standard errors and bounds with no message; these now raise `ArgumentError`. A larger `N` or `X` used to work, by reading its first `p×n` block; it is now refused too, so pass exactly the arrays given to the fitter. `bootstrap` with `N` left out on a multi-trial fit, which refitted on one trial, also stops. `confint` still needs `N` passed in: it does not read the counts stored on the fit.
- **`confint` on the non-Gaussian families: Ctrl-C now stops the call, and errors that were hidden are reported (#774).**
  Every objective evaluation and every profile or bootstrap refit ran in a `catch` that also caught
  Ctrl-C, so an interrupted call carried on and could return `NaN` limits. The interrupt now stops the
  call, also when it lands inside a refit or an inner mode search. The family fitters stop in the same
  way (refs #1718), and so do the Gaussian profile intervals, the derived-quantity intervals and the
  repeatability intervals. Not covered: the phylogenetic, co-evolution and missing-predictor fitters,
  fits with `grouping` terms, the Gaussian random-slope and unit-level unique-variance fitters, the
  score-uncertainty bootstrap (`ordination_uncertainty`), refits with a confirmatory loading held fixed
  (`loading_profile`, and some fits in `suggest_lambda_constraint`), the standard-error status in
  `summary(fit, Y)`, `sanity_multi`, `profile_cross_rho` and `bootstrap_temporal`, where Ctrl-C can still
  be taken for a failed evaluation. With `parallel = true` on Julia 1.10,
  a bootstrap ends only when the other threads have finished their replicates. Any other
  error still counts as a failed evaluation, so no interval changes. The result of `confint(fit, Y)`,
  `confint_speciescov`, `confint_fourthcorner`, `confint_rrr`, `confint_constrained`,
  `confint_spde_latent` and `confint_lv_effects` has a new last field `first_error`: `nothing`, or the
  message of the first such error. When there was one, the call gives one warning with the number of
  errors. `vcov(fit, Y)` gives the same warning. Code that compares the whole result with a fixed set of
  fields needs the new field added.
- **`confint`, `vcov`, `profile_ci`, `tmbprofile_wrapper` and `profile_ci_derived` ask for `X` on a Gaussian fit made with a design (refs #1293).**
  Leaving `X` out gave intervals that could not be used, with no message. It is now an `ArgumentError`. Fits
  whose coefficients are all held at zero, trait-intercept fits and fits that kept their data (with a `mask`)
  still need no `X`.
- **`confint_lv_effects` on a Gaussian or shared-cutpoint ordinal fit refuses data that are not the fit's.** Another `Y`, the units of `Y` in another order, or another `X_lv` returned finite intervals with `pd_hessian = true` and no message. These calls are now an `ArgumentError`, for every method, as they already were for Poisson, binomial, NB2, Gamma and Beta fits. An ordinal fit made with a mask or with `missing` cells is refused too, on its own data: before, the masked call returned intervals of the all-cells log-likelihood.
- **`confint`, `stderror`, `vcov`: a `mask` is refused on the fit types whose interval code cannot use one.** For ZIP and ZINB fits (with or without covariates), ZIB fits without covariates, hurdle Poisson and NB, delta Gamma and lognormal, Beta hurdle, lognormal, Student-t, quadratic, row-random and multinomial fits the `mask` keyword was dropped without a message, so `confint(fit, Y; mask = M)` returned the intervals of the all-cells objective, equal to the unmasked ones to the last digit. The interval code has no mask route for these types (one of their fitters, `fit_delta_gamma_gllvm_va`, does take a mask), so the keyword is now an `ArgumentError`, as it already was for covariate, row-effect, per-trait ordinal covariate, Tweedie, beta-binomial and ordered-beta fits. A mask with no `false` entry still passes.
- **`confint`, `stderror`, `vcov`: a fit made from a `Y` with `missing` cells gets its intervals from that `Y`, for every fit type with a mask route.** The fitters read `missing` as unobserved, but the interval code was handed `Y` unchanged. Binomial, NB2, NB1, Beta and Gamma with one shared dispersion, Exponential and generalised-Poisson fits stopped with a message about an offset mismatch; truncated Poisson and NB2, and the grouped-dispersion fits (NB2, NB1, Beta, Gamma, beta-binomial, with or without covariates) stopped with a raw `MissingException` or `MethodError`. The same call with the cells marked by `mask` already worked. `(Y, mask)` is now resolved once, as the fitters resolve it, so both spellings return the same result. With 12% of the cells missing the standard errors agree with gllvmTMB 0.9.0 to 2e-6 (largest absolute difference, one simulated data set per model) on ten models (NB2, NB1, Beta, Gamma, truncated Poisson and NB2, beta-binomial, binomial with and without trials, NB2 with a covariate). For these fit types a `mask` given together with `missing` cells is intersected with them, so it cannot bring a `missing` cell back. The fit types whose interval code has no mask route are covered by the entries for ordinal fits and for #2006.
- **`confint`, `stderror`, `vcov`: six more fit types get their intervals from a `Y` with `missing` cells (refs #2006).** `TweedieFit`, `BetaBinomialFit`, `OrderedBetaFit`, `RowEffectFit`, `GllvmCovFit` and `OrdinalPerTraitCovFit` are made by fitters that read `missing` as unobserved, but the interval code was handed `Y` unchanged, so every standard error and bound was `NaN`, with no message. The `missing` cells are now unobserved in the Wald Hessian and the profile too, and the bootstrap refits leave the same cells out (they used every simulated cell, so the bootstrap intervals were too narrow; `RowEffectFit` has no bootstrap). A `Y` with nothing missing gives the same result as before, bit for bit, for a fit made from that `Y`; a fit made with `mask` and then given the complete `Y` used to get intervals computed from every cell and is now refused (pass `missing` in the masked cells instead). For a continuous response (Tweedie, ordered beta, and Beta, Gamma or Exponential row-effect and covariate fits) that last call warns and still returns its intervals, because a `Y` rounded after the fit cannot be told apart by a strict limit. Not changed: an explicit `mask` keyword is still refused for these six fit types. Refused with an `ArgumentError` for every method, because the numbers would belong to another model: a `Y` whose `missing` cells do not reproduce the fit's log-likelihood (a fit that also left cells out through `mask`, or a `Y` with more cells blanked than the fit saw), and a row-effect fit whose first column, the reference, has no observed cell.
- **`confint`, `stderror`, `vcov`: a log-likelihood that cannot be evaluated on the data given is an `ArgumentError`.** The interval code replaces a marginal that throws by a large constant, which is right inside a search but not at the estimates: every standard error and bound came back `NaN` with `pd_hessian = false` and no message. Wald and profile calls now stop and say so, with the number of `missing` cells when the interval code of that fit type cannot read them. (Covariate, row-effect, beta-binomial, Tweedie, ordered-beta and per-trait ordinal covariate fits, where this happened most, now get their intervals from a `Y` with `missing` cells: see the entry for #2006.)
- **`confint`: a `parm` vector with a group name the fit does not have raises `ArgumentError`.** `confint(fit, y; parm = ["sigma_eps", "sigma_B"])` on a fit without a diagonal term returned the `sigma_eps` row alone, with no message, while `parm = "sigma_B"` raised. The entry that matches no term is now named in the error, as the scalar form and `bootstrap_ci(; parms)` already do. This also stops a call that used to return rows: `parm = ["beta", "Lambda"]` on a fit without covariates returned the `Lambda` rows and now names `beta` in an error; ask for `"Lambda"` alone. A vector that repeats a group (for example `["Lambda", "Lambda_B"]`) still returns the repeated rows.
- **`confint`: a `parm` vector whose entries are not names raises `ArgumentError`.** `confint(fit, y; parm = [1, 2])` reached `String(::Int)` and raised `MethodError`. The shared selector now says that entries must be term names (String or Symbol) and points to `confint(fit, y).term`.
- **`confint`, `vcov` and `coeftable` on a non-Gaussian fit without `Y` say that `Y` is needed (refs #1585).**
  Leaving out the response matrix used to stop with a raw `MethodError` or `UndefKeywordError`. The message
  now names `Y` and shows the call, for example `vcov(fit, Y)`.
- **`confint`, `vcov` (Gaussian, Wald): a mis-shaped `y`, `X` or `Σ_phy` is an `ArgumentError`.** `confint(fit, y)` and `vcov(fit, y)` rebuild the likelihood from these arguments. A `y` whose rows are not the fit's traits (a transposed matrix, for example), a `Σ_phy` that is not `p × p` or holds a non-finite value, or an `X` with the wrong number of sites or a `NaN` made the likelihood throw inside the Hessian step, and the call returned all-`NaN` bounds with `pd_hessian = false`, as if the model were badly identified. An `X` with too few coefficient columns raised a `BoundsError`. Each case now names the argument and the shape the fit needs. Extra trailing columns of `X`, and a `NaN` in the column of a coefficient fixed at zero, are still ignored. A missing `X` or `Σ_phy` is not changed here.
- **Wald `confint` for model parameters, and `vcov`, refuse a fit that did not converge (refs #780, #1608).**
  They now raise an `ArgumentError` that contains "did not converge". Before, they returned
  intervals or a covariance matrix taken at a point that the optimiser had not confirmed as a
  maximum. `stderror`, `coef_table`, `standard_errors` and `confint_inspect`, which call them,
  raise the same error, and so does `bridge_fit` with `ci_method = "wald"` when it has no `X_lv`.
  On such a Gaussian fit, `tidy(fit, Y)` and `summary(fit, Y)` keep the estimates and show `NaN`
  standard errors, and `sanity_multi` reports `max_se = missing`.
  `select_lv(...; pd_hessian = true)` gives `missing` for a rank that did not converge.
  `confint_lv_effects`, which `bridge_fit` uses when it has `X_lv`, does not check convergence. Nor
  do `slope_sd_ci`, `repeatability_wald_ci`, `confint_spde_latent`, `confint_speciescov`,
  `confint_fourthcorner`, `confint_rrr`, `confint_constrained`, `flag_unreliable_loadings`
  called on a fit, and `confint` and `vcov` on a
  `fit_latent_unique_unit_gaussian` fit or on a unit-tier fit from `fit_dep_gllvm` or
  `fit_indep_gllvm`. Wald intervals for derived quantities and loadings
  (`parm = "communality"`, `"icc"`, `"rho"`, `loading_ci`) are refused only on a Gaussian fit that
  keeps its data record (mask, offset or `aghq`). Profile and bootstrap intervals are not refused
  for this reason, also through `bridge_fit(...; options = Dict("ci_method" => "profile"))`.
  A zero-inflated fit from `fit_zi_gllvm` that stops at the limit where its Laplace value is no
  longer usable is reported as not converged, so it is refused too. This is common in small data sets.
  Results for a converged fit do not change. A Student-t fit with an estimated `ν` above 1e6
  (`fit.nu_boundary`) is not refused, although its `converged` flag is `false`. Nor is a
  zero-inflated NB2, hurdle NB2 or row-effect fit whose only fault is an NB2 size the data cannot
  estimate (`fit.size_flagged`): only `r` has no standard error (refs #2020, #2046).
- **`confirmatory_lambda`: build a confirmatory loading-constraint matrix (refs #1649).**
  `suggest_lambda_constraint` and `suggest_lambda_constraints` build the
  lower-triangular, pin-top-one, and none scaffolds, and the varimax, Wald,
  and profile retention conventions on an ordinary Gaussian fit, on a
  within-unit Gaussian block, and on a repeated-measures `TwoLevelFit`.
  Free cells are `NaN`. Pass a unit matrix to `fit_gaussian_gllvm` as
  `lambda_constraint`, and a within-unit matrix to `fit_twolevel_gaussian`
  as `lambda_constraint_W`; the `TwoLevelFit` keeps its pins, so `aic`/`bic`,
  the Wald routes and the bootstrap refits treat pinned loadings as fixed. On a fitted model the comparison helper's
  default is `varimax_threshold` and `wald_retention`, matching gllvmTMB
  0.9.1. Trait names and `d` alone still default to the three scaffolds.
  On a `TwoLevelFit` the Wald route no longer decides `hessian_pd` by the sign
  of an eigenvalue that is zero in exact arithmetic. Directions that leave
  both covariances unchanged (a tier with more loading and unique parameters
  than covariance entries) are taken out analytically. Which of the other
  directions the data determine is decided by a fixed cut, not by the
  gradient left at the fit (which is rounding, so the same fit could gain or
  lose standard errors with the BLAS kernel or a relative 1e-12 change of the
  data): with loadings in units of each trait's total standard deviation and
  unique variances on the log scale, a direction counts as determined when
  its curvature exceeds 1e-3. The number is this package's own choice, set
  from measured fits; the literature gives no accepted cut. Where the
  optimiser stopped is rounding too, so a unique variance counts as at zero
  when setting it to exactly zero lowers the log-likelihood by at most 5e-4
  (not by its value, and not by an eigenvector), and unless every direction
  is determined by a wide margin the curvatures are taken at the stationary
  point next to the fit, reached by Newton steps along every direction with
  a curvature above half the cut. Quantities that depend on a direction
  below the cut, and the standardised loadings of a trait whose unique
  variance is at zero, get `NaN` standard errors and are not pinned, the
  others keep theirs, and `hessian_pd = false` is kept for a curvature that
  is negative by more than the accepted error. Whether a quantity depends on
  an exactly flat direction is judged in the variances themselves, not their
  logarithms, so a fit that stopped at the end of a flat curve (one unique
  variance of an over-parameterised tier at zero) gets `NaN` for every loading
  of that tier, as a fit that stopped inside the curve does. A fit with
  `converged = false`, or that is not next to a stationary point (the
  log-likelihood there differs from the fit's by more than 5e-4), gets no
  Wald standard errors and no pins. A converged fit with every direction
  determined by a wide margin gives the same numbers as before. A level with
  two or more factors whose tier has an exactly flat direction (for example
  pins that leave a factor two free loadings) gets `NaN` for every entry: the
  varimax rotation is computed from loadings that move along that direction.
  A standard error computed with
  a unique variance at zero is conditional on that variance staying at zero,
  as in gllvmTMB. On a level with two or more factors such numbers were
  measured to be up to several times too small, so every entry of that level
  gets `NaN`; on a level with one factor they are kept unless the boundary is
  weakly held (the likelihood falls slowly as the variance is raised) and
  that would make the standard error more than 10 percent too small. The
  rules are cautious: they can also remove a standard error that would have been
  usable, above all when a unique variance is small but not zero (2 of 90
  simulated healthy data sets lost theirs this way). The
  note of the suggestion says which of these rules removed numbers, except for
  the loading of a trait whose own unique variance is at zero on a level with
  one factor. A fit
  made with `center = false` is judged on the likelihood it maximised (mean
  held at 0) instead of getting `NaN` everywhere. A pinned two-level fit uses the
  same extra starts, and the same rule for which run is returned, as a fit
  without pins.
- **`confirmatory_lambda`: a species may have no group, and more ways to write the call (refs #1649).** A `missing` entry in `group` used to stop with an error; that species is now free on every axis, as in gllvmTMB.
  `loads_on`, `anchors` and `axis_labels` can also be given by position in R's order, species and anchors can be symbols, group codes can be numbers (`1`, `1.0` and `"1"` are the same group), and `anchors = :auto` does the same as `anchors = nothing`.
- **Confirmatory loadings: a species with all-zero loadings and a group with no species are handled (refs #1732).**
  The varimax rotation divided by zero for a species with no loading and gave `NaN`. The automatic choice of
  anchor species no longer counts a group that is in the loading table but has no species in the data.
- **A Gamma or Beta species that has its own dispersion and the same value in every observed cell is an error (refs #1267, #1143).** Such a species has no finite maximum-likelihood dispersion. The fit used to run the dispersion towards infinity and return a meaningless log-likelihood, sometimes with `converged = true`. `fit_beta_gllvm_grouped`, `fit_gamma_gllvm_grouped`, their `_cov` forms, and the `fit_gllvm`, `gllvm(formula)` and `bridge_fit` routes that use them now throw an `ArgumentError` that names the species; so does a dispersion group in which every species is constant. Drop the species, or put it in a dispersion group with a species that varies. An `offset` does not lift the refusal. `cv_gllvm` stops with the same error when a species is constant in the training part of one fold, even if it varies in the full data; this affects the Beta family by default. The default `fit_gllvm(Y; family = Gamma())`, with one shape shared by all species, is not affected.
- **Gaussian fits warn, once per session, when a trait has the same value in every observed cell (refs #1568, #1577).** Such a trait (all zero, for example) shows nothing about how the traits vary together. When the value is 0, or each trait has an intercept, its loadings go to about zero and it lowers the residual SD that all traits share. Without an intercept, any other value goes into the loadings and the residual SD. The estimates and `converged` do not change. `fit_gaussian_pervar_gllvm` warns too: there the residual variance of such a trait can go to zero, where the log-likelihood has no upper limit, and the estimates for the other traits can be wrong too. The warning about large trait means without `X` (#1444) now looks at observed cells only and takes an `offset` off first.
- **`gaussian_marginal_loglik_contrasts` checks the rows of `Λ_B`.** Too few rows were read out of bounds. A matrix with a row count other than `p` now raises `ArgumentError`, as the dense `gaussian_marginal_loglik` already does. This includes a matrix with no columns and the wrong row count, such as `zeros(0, 0)`, which used to return the correct value: pass `zeros(p, 0)`.
- **`converged`: a search that could not move is no longer reported as converged in eight fitters (refs #505).**
  A line search that stops because `x` or the objective no longer changes counted as
  convergence, whatever the gradient was. A new shared rule, `_fit_verdict(res, objective)`,
  tests such a stop: it loses the flag when a point is found near the stopping point that
  lowers the objective by more than 1e-3 (up to 1e-2 when the objective itself is rough).
  The decrease that is there, `g' H^-1 g / 2`, does not depend on the units of the data or
  of the parameters. The search for it starts from a step in those units and can miss it, so
  `converged = true` means that no better point was found nearby, not that there is none.
  A fit that stopped on its gradient test is not examined and costs nothing extra. The rule
  itself changes only the flag: estimates, log-likelihood and iteration counts are as
  before. Fitters that now pass their objective: `fit_studentt_gllvm`, `fit_quadratic_gllvm`,
  `fit_nb_gllvm`, `fit_fourthcorner_gllvm`, `fit_gamma_gllvm_grouped`,
  `fit_gamma_gllvm_grouped_cov`, `fit_zip_gllvm_cov` and `fit_rrr_gllvm`. Every other fitter
  is unchanged. Expect more fits to read "not converged", above all `fit_zip_gllvm_cov` and
  `fit_quadratic_gllvm` fits, `fit_studentt_gllvm` fits with estimated degrees of freedom,
  and grouped Gamma, ZIP and negative binomial fits with a covariate that is not centred and
  scaled (`fit_rrr_gllvm` and `fit_fourthcorner_gllvm` centre and scale it themselves, refs
  #1882). Functions that read the flag follow it:
  `fit_studentt_gllvm` sends a fit that loses it to the existing rescaled retry, so that
  fitter can now return the retry's estimates where it returned the stalled ones;
  `select_lv` chooses `best_k` among converged fits only, so it can choose another rank, or
  stop with an error when no rank is left; `sanity_multi` reports the fit as not converged;
  `fit_nb_gllvm` and `fit_gamma_gllvm_grouped` with `n_init > 1` still return the start with
  the highest log-likelihood when it stalled, now with `converged = false`, unless a converged
  start is within 1e-3 of it; and
  the parametric bootstrap (`confint` and `confint_lv_effects`) leaves out a replicate whose
  refit did not converge. The maths is in
  `docs/dev-log/decisions/convergence-verdict-stationarity.md`.
- **`fit_hurdle_poisson_gllvm` warns about a species with no non-zero count (refs #1519).** Neither
  intercept of such a species can be estimated, although the fit can report `converged = true`.
  No estimate changes.
- **Negative-binomial fits with covariates: the warning at the Poisson limit is corrected
  (refs #1603).** It said that the other estimates are unaffected. The latent loadings can take up
  overdispersion there, and the warning now says so. No estimate changes.
- **The hurdle and zero-inflated count fitters refuse counts that are not whole numbers.** `fit_hurdle_poisson_gllvm`, `fit_hurdle_nb_gllvm`, `fit_zip_gllvm`, `fit_zip_gllvm_cov`, `fit_zinb_gllvm`, `fit_zinb_gllvm_cov`, `fit_zib_gllvm` and `fit_zib_gllvm_cov` (and `fit_gllvm` / `gllvm` with those families) throw an `ArgumentError` naming the cell. **Behaviour change:** before, a value such as `0.5` or `Inf` gave a returned fit with `loglik = -Inf` and `converged = false`.
- **`fit_ordinal_gllvm_pertrait_cov`, `fit_gllvm_speciescov`, `fit_zib_gllvm_cov`: the fit no longer depends on the units or origin of a covariate.** These three fitters ran L-BFGS with a finite-difference gradient over the covariate coefficients on the raw scale of `X`. With a covariate recorded in large units the search stopped below the maximum, and at larger scales it reported `converged = true` there. Measured against the fit of the same data with the covariate standardised: ordinal per-trait (p = 4, n = 150) `converged = false` at `300 * (x + 5)`, `converged = true` 0.32 log-likelihood units low at `1e4 * x`, and `converged = true` after 2 iterations with both slopes exactly 0 (50 units low) at `1e6 * (x + 50)`; species-specific slopes (Poisson, p = 4, n = 120) `converged = true` 8.8 units low at `1e4 * x`; zero-inflated binomial `converged = true` 25.9 units low at `1e4 * x`. The optimiser now works on a centred and scaled copy of `X` (`_standardise_cov_design`: an exact reparametrisation, since every trait has its own intercept) and the intercepts and slopes are transformed back, so they are still reported for `X` as supplied. A column that is constant within every trait is left as it is. The formula and bridge routes that call these fitters get the same behaviour.
- **Malformed covariance matrices and low-rank parts stop with a named error.** Ordinary symmetric matrices are
  passed on unchanged, so ordinary fits are unchanged.
- **`GllvmCovFit` keeps the Binomial trial counts; `simulate`, `getLV`, `predict` and `fitted` default to them.** `fit_gllvm_cov(Y; family = Binomial(), X, N = N)` followed by `simulate(fit, X)` with no `N` drew Bernoulli values in 0:1 with no message. The fit now stores `N` (new last field, `nothing` for other families; the old 12-argument constructor still works) and the four post-fit calls use it when no `N` is passed. An explicit `N` wins. If the call has a different number of sites from the stored multi-trial `N`, an `ArgumentError` asks for `N`. Non-Binomial fits and fits with `N = 1` are unchanged.
- **`getLV`, `predict` and `fitted` of `GllvmCovFit`, `RowEffectFit`, `GllvmSpeciesCovFit` and `FourthCornerFit` take `mask` and read `missing` cells of `Y` as unobserved (refs #1409).**
  Before, the fitters dropped masked cells but the post-fit mode search read every cell, so the placeholder stored at a masked cell moved the latent scores (by up to 8.3 on a Poisson covariate fit) and the link-scale prediction (by up to 0.42 on a row-effect fit); `mask = M` and `missing` in `Y` were `MethodError`s. The mask is derived from `missing` cells of `Y`, combined with an explicit `mask` as the fitters do, and passed to the per-site mode search; a value is still returned at every cell. A complete `Y` with no `mask` gives the same numbers as before. These types have no `residuals` method.
- **`extract_cross_correlations`: multiple correlation of a nominal block (refs #1649, #2064).**
  `extract_cross_correlations(Sigma, block_idx; is_covariance = true)` applies the gllvmTMB multiple-correlation formula to a trait covariance that you supply. It is the formula only: GLLVModels.jl cannot fit a multinomial trait with latent variables, so the covariance has to come from elsewhere, such as a gllvmTMB fit. A matrix whose diagonal is not 1 is an error unless `is_covariance = true`. `block_indices` applies the same formula to the columns of a Gaussian fit. Calls with `traits_i` and `traits_j` return the same values as before.
- **`make_cross_kernel`: a `missing` entry in `A_H`, `A_P` or `W` now gets the documented `ArgumentError` (audit, no issue).** The inputs were converted to `Matrix{Float64}` before the finite / non-missing check, so a `missing` entry threw a bare `MethodError` from the conversion. The check now runs first; NaN and Inf were already refused and still are.
- **`profile_cross_rho` reads `:converged` only (Shinichi, 15 Dec 2026).** The refit result is checked for a `:converged` field, as the docstring says; the undocumented `:convergence` fallback is removed. Before, an optim-style `convergence = 0` (success) counted as not converged and `convergence = 1` (failure) as converged. A refit result with no `:converged` field is treated as not converged, as before.
- **`profile_cross_rho`: the reference log-likelihood is the best eligible refit (Shinichi, 15 Dec 2026).** `relative_logLik` and `delta_deviance` now use the largest `logLik` among eligible refits (converged, positive-definite Hessian, finite `logLik`) and are `NaN` on every other row, as gllvmTMB does. Before, a non-converged refit with the highest `logLik` set the reference, so the `delta_deviance == 0` row and `best_rho` disagreed and `profile_cross_rho_ci(table.rho, table.delta_deviance)` was centred on the non-converged point. When every refit is eligible the columns are unchanged. The docstring states the new definition.
- **`select_lv`: NB1 and beta-binomial rank selection for two crossed sources (#2094).**
  Complete NB1 counts with crossed sources now build the random-effect loading
  from the source factors, and held scores tolerate round-off in a singular
  covariance. NB1 fits with shared or nested groups keep their previous
  numerical route. In NB1 blocked cross-validation, a held log score that is
  positive or not finite now stops that fold with a message. Complete NB1
  fold tables also report the training and held cell and group counts. The
  rank-selection guide adds one NB1 and one beta-binomial example with two
  fixed crossed kernels and ranks zero and one.
- **`cv_gllvm`: a `Y` with `missing` cells runs for every supported family.** The cells were left out of the folds, but for Poisson, negative binomial, Binomial, Gamma, Beta and Exponential the fold fits and the site scores were handed `Y` itself and stopped with a raw `MethodError` (`Cannot convert Missing`). The same data with the cells marked by `mask` ran. The `missing` cells now hold a placeholder that no fold fit and no score reads, and both spellings give the same folds, log-likelihood, predictions and residuals. Gaussian calls are unchanged.
- **`cv_gllvm` docs: `loglik` is a plug-in log-density, and the `:random` note on `residual_std` is
  corrected (refs #1212).** `CVResult.loglik` and `fold_logliks` score each held-out cell at one
  estimated latent score (0 for a held-out site), or, for a held-out species, at the mean intercept
  of the training species (with `X`, at the mean from `X`) with no latent term. They are not marginal
  predictive log-densities, and the docstrings now say so. The `:random` note no longer says that a
  Gaussian fold fit fills in the held-out cells. Its example values for `residual_std` were measured
  again and now come with the simulated design, because the value depends on the loadings. Only text
  changed; the returned values are the same.
- **`CVResult.residual_std`: 1 is no longer given as its target (refs #1212).** Cross-validation scores
  held-out cells at estimated values, so this number is usually above 1 even when the fitted model is
  correct, for `split = :random`, `:site` and `:species` (for 0/1 data the last two are often close to 1).
  The docstring now gives the reason for each split
  and, for Gaussian site and species splits, the value to expect. The printed summary no longer says
  "target ≈ 1". Only text changed; the returned values are the same.
- **`cv_gllvm` refuses `X_lv` and `row_eff`.** The fold fits used them but the held-out scoring left them out, so the score did not describe the fitted model; `row_eff = :none` and `X_lv = nothing` are still accepted. For the Gaussian family `pervar = true` and `disp_group` are refused too. Calls that used to return a result now raise `ArgumentError`.
- **`select_lv(...; delta_restarts=true)` adds an optional training-only restart for masked `DeltaGamma` blocked CV, using the same replacement rule as `delta_restarts = TRUE` in the R selector.** It applies to the `(phy = 1, tip = 0)` candidate in each training fold: the default fit competes with two fits started from the `(0, 0)` and `(0, 1)` training fits, and a restart must raise the training log likelihood by more than `1e-8` to replace it. The result gains `restart_attempts`, one row per fold and start; the R selector records different fields and iteration budgets for the same attempts. The default is `false` and leaves every score unchanged. Non-`DeltaGamma` families, unmasked data, a custom optimizer, fewer than 500 iterations (R also refuses a non-default optimizer, and its restarts always use `nlminb`) and combinations with the other restart options are refused with an `ArgumentError`. On the recorded masked fixture, the restart makes the Julia and R selectors agree on both omission patterns (both select `(0, 0)`; largest fold-score gap 0.047).
- **`DeltaLogNormal`: the log-likelihood is finite for very small positive responses (refs #1243, refs #1319).** The positive-part predictor of this family is a mean on the log scale, so the usual limit of 30 on its size cut off the exact mode once `log y` was far below -30 (three cells at 1e-50 gave a log-likelihood of `-Inf` and `converged = false`). The limit for `DeltaLogNormal` traits is now set per site so that it always contains the mode; every other two-part family keeps 30. Fits with the default `predictor = :separate` are unchanged on most data. A search that passes through predictors beyond 30 can take a different path and stop at a different value. This happens mainly when the likelihood has no finite maximum, for example a species whose positive values are all equal, or rare species with per-species `sdlog` that share only a few sites; it can happen at any response size.
- **`fit_delta_lognormal_gllvm(...; predictor = :shared)`: a search that stops below a known point of the model is run again from that point (refs #1319).** The start of the shared predictor is the midpoint of the occurrence logit and the mean log response. For responses near 1e-6 or 1e-8 the two are far apart, and the search could stop where the line search could not move, far below the optimum, with `converged = true` (for example a log-likelihood of 2178.3 where 2731.9 is reached now). The fitter now compares its result with the point that has the predictor at the occurrence logit and the matching `sdlog`, and searches again from there when the result is lower. In 820 further simulated fits not known to have an unbounded likelihood (response scales 1e-8 to 1000), 17 ended higher than before this change, 802 were the same to 1e-3, and one ended 0.64 lower (with an offset, responses near 1e-6). In 240 fits at response scales 1e5 and 1e6, 13 ended higher and 5 ended lower, by 5 to 29 units; in those 5 the earlier fit had one species with an `sdlog` near 0. When the second search runs, `iterations` counts that search only. `predictor = :separate` is not touched.
- **`fit_delta_lognormal_gllvm`: a fit on data with no finite maximum is no longer reported as converged (refs #1243, refs #1319).** With one sdlog per species (`disp_group = :species`, the default), a species whose positive values are all equal, up to rounding, on the scale the model sees (`log y - offset`), or that has one positive value, lets its sdlog go to 0 while the log-likelihood rises without limit. The same holds for one common sdlog when every species with positive values is like that. The search then stops at an arbitrary point (an sdlog from 1.7e-3 down to 5e-324 in simulations), and it reported `converged = true` in 180 of 210 such default fits. The fit now returns the same estimates, `loglik` and iteration count with `converged = false` and one warning that names the species. With `predictor = :separate` no parameter point is a maximum on such data, so every such fit is reported. With `predictor = :shared` a proper local maximum can exist beside the rising path, and the fit is reported only if the log-likelihood was still rising along that path when the search stopped, or if that sdlog had run out of the number range, below 1.5e-154 (60 of 210 simulated fits; the other 150 are left as they were). Fits on other data are not touched. `select_lv` cannot choose a fit whose log-likelihood has no upper bound, so under the defaults it now stops with an error on such a table; leave the named species out first. Not covered: for `K >= 1` the likelihood is also unbounded when two species are both positive at one site only, and in similar cases for larger groups, which is common in sparse tables. Many of those searches run away as well and are still reported as they were. The conditions are derived in `docs/dev-log/decisions/2026-12-22-delta-lognormal-unbounded-likelihood.md`.
- **`confint(fit, Y; method = :bootstrap)` for a `DeltaLogNormalFit`: one warning per call about such data, with the number of draws kept (refs #1649).** A species with few positive values often has only one in a simulated table, and the refit of that draw is then reported as not converged and left out. The refits no longer print a warning each. One warning after the last draw says how many draws were kept, how many were left out for this reason, how many failed otherwise, and which species caused it. With fewer than 10 draws kept every bound is `NaN`, as before, and the warning says so. The kept draws and the intervals are those of the rule above; the message changes no number. The intervals can therefore differ from earlier ones for a fit that is itself reported as converged, when one of its species has few positive values.
- **Rank selection for `DeltaGamma` and `DeltaLogNormal` now finishes a retry that stopped just short of `g_tol`, instead of refusing the rank straight away.** When a fitted source SD is close to zero and a larger value fits better, the default optimizer starts again from the larger value. That retry could reach the better solution and still end with a gradient slightly above `g_tol` (1.17e-6 against 1e-6 on the recorded masked example). The candidate was then marked incomplete and no rank was chosen. Whether this happened depended on the processor and the Julia version. The retry now gets the same finishing steps as the first fit. `g_tol` is unchanged, and a single fit that was accepted before is unchanged. Some rank candidates that were refused before can now be scored and chosen. With `delta_restarts=true`, a restart that was refused before can now win and change that fold's score.
- **`profile_ci_total_variance`, `profile_ci_derived`: three faults in the constrained refit and its search (refs #1649).**
  On `fit_gaussian_gllvm(Y; K = 1, has_diag = true, X = X)` 4 of 16 lower bounds for the total trait variance were 1.8% to 10% above the exact profile bound, with `method = :profile` and no flag. On 1,890 simulated bounds, 109 were more than 0.2% from the exact bound (up to 23%) and 45 were `NaN`.
  First, the opening trial step of a penalty stage can put a unique variance near `exp(-64)` next to a loading near `-120`. There the Woodbury form of the Gaussian likelihood has no correct digit; it returned a negative log-likelihood near `-1e13`, the line search accepted it, and the refit failed or ended at a wrong point. The refit now evaluates the likelihood from a Cholesky factor of the trait covariance whenever a loading variance is more than `1e6` times its unique variance. The value is the same, and below that ratio the code path is unchanged.
  Second, the search read a failed refit as a deviance above the cutoff and put the bound there. A bound is now reported only when a refit that succeeded has a deviance at or above the cutoff on its outer side. Otherwise that side is `NaN` and `method` is `:partial` or `:failed`, as the parameter profile `profile_ci` already does.
  Third, the unique variance of a trait is `σ²_eps + σ²_B[t] + σ²_W[t]` with `σ²_eps` shared, so two traits with no variance of their own are tied to each other, and the log-scale gradient that would untie them is zero. A refit that reached that state stopped 0.10 to 0.15 log-likelihood units above the constrained optimum (bounds 0.6% to 0.9% short). The refit now moves the split of the unique variances off that floor, which leaves the covariance unchanged, and runs its last stage again. A fit that is itself in that state is left alone: its log-likelihood is the maximum of the tied model, and a released refit measured against it would give an interval that is too wide.
  The 16 bounds are now within 4.8e-5 (relative) of the exact profile bound. On the 1,780 simulated bounds from fits at the likelihood maximum the largest relative difference is 2.3e-3 and 99% are within 8e-4. The same refit serves the communality and correlation intervals: of 141 checked bounds, 22 were more than 0.001 from the exact bound before the change and 1 is now (a correlation, 0.004 short). In a larger simulation 516 of 744 communality bounds that were wrong or `NaN` became right, but 12 of 2,872 that were within 0.001 no longer are, still with `:profile` (the largest loss seen in any check was 0.037).
  A call to `profile_ci_derived` without `bounds` can still return a point just outside the natural range of the quantity (1.04 for a proportion near 1), because a refit counts as successful when it is within 0.05 of the requested value. Where it returned the point at which the refits stop working, that side is now `NaN` with `:partial`. With `bounds`, as in the public interval functions, such a side is the edge of the range if the deviance there is at or below the cutoff, and `NaN` otherwise. A communality or correlation above about 0.9999 therefore usually has a `NaN` lower bound now, where 0.95 (the edge of the tolerance) was reported.
  Not repaired: `profile_ci_phylo_signal` (5 of 42 checked bounds were 0.007 to 0.045 from the exact bound, from a different cause), a fit that is itself tied, which can stop below the likelihood maximum with `converged = true`, and a communality lower bound that is reported as 0.95 (the edge of the 0.05 tolerance) with `:profile` when the exact bound is elsewhere.
  The same search serves `profile_ci_phylo_signal`, `loading_profile_exploratory`, `loading_ci(...; method = :profile)` and `confint(...; method = :profile)` for phylogenetic signal. `confint` gives `:partial` or `:failed` in its `status` column. `loading_ci` has no such column: a side that was not found is `NaN` there, while `method` still reads `:profile`.
- **Delta-Gamma AGHQ: the large-shape Gamma density stays finite when `exp(eta_c)` over- or underflows (refs #1175).**
  From shape 1e3 the AGHQ cell evaluated the stable Gamma density at `mu = exp(eta_c)`. That gave
  `NaN` once `exp(eta_c)` overflowed or underflowed, and `-Inf` when `y / mu` was below about 1e-16,
  although the density is finite. The cell now uses a log-mean form, `log r = log(y) - eta_c`, outside
  the range where the old call is accurate. Values are bit-identical where `mu` is a normal float
  and `1e-3 < y / mu < 1e300`, so ordinary fits do not move.
- **`fit_gamma_gllvm`, `fit_beta_gllvm`, `fit_lognormal_gllvm`: a dispersion that runs past its bound is reported as not converged.** With exactly constant responses (or one site) the Gamma shape, the Beta precision or the lognormal log-scale sigma has nothing to describe, the likelihood has no maximum, and the fits returned `converged = true` with shape 5.6e70, precision 1.3e154 or sigma 5e-32. The fits now keep those numbers and the log-likelihood but set `converged = false` and print one warning that names the parameter, when the shape or precision is above 1e12 or the log-scale sigma is below 1e-12 of the log-response scale (at least 1). Gamma and Beta responses with almost no spread (a relative spread of about 1e-6 puts the shape or precision past 1e12) are flagged in the same way. Ordinary fits are unchanged. `test/auto/test_dispbound_1215.jl` pins it.
- **Dispersion start values are checked at entry (Q-F11-3).** A non-finite or non-positive `r_init`, `φ_init`, `α_init`, `ν_init` or `σ_init`, a Tweedie `p_init` outside (1, 2), and a Student-t `nu_init <= 1` now stop with an `ArgumentError` that names the fitter and the argument, in the NB, NB1, Beta (Laplace and VA), ordered-Beta, Gamma, truncated NB2 (shared and per-trait), Conway-Maxwell-Poisson, Tweedie, Beta-binomial (plain, grouped, grouped with covariates) and Student-t fitters. A `σ_init` or `nu_init` vector with `disp_group = :shared`, or of the wrong length with `:species`, is refused the same way. Before this most of these gave `loglik = -Inf` with `converged = false` and no message, or a raw `DomainError`, `MethodError` or `BoundsError`. A few still gave a fit: an `r_init` of `Inf` or 0 in `fit_truncated_nbinom2_gllvm_pertrait`, a `nu_init` of `Inf` in `fit_studentt_gllvm`, and a `σ_init` or `nu_init` longer than the number of traits with `disp_group = :species` could reach the default fit, and a shared `nu_init` of 1 could give a worse fit with `converged = true`. These are refused now too. Valid starts and the default start are unchanged. `test/auto/test_dispstart_1215.jl` pins it.
- **Tests: the docs check for the `gllvm` default rows now reads only the convention table (refs #1333).** The check added with #1202 searched from the table marker to the end of `docs/src/gllvmtmb-parity.md`, where a later section repeats three of the five defaults, so it kept passing for those rows if they were deleted from the table. It also threw a `MethodError` when the marker was missing instead of failing once. It now reads only the table rows between the marker and the next heading. Test only; no behaviour change.
- **Docs: the gllvmtmb-parity convention table now lists five more `gllvm` 2.0.15 defaults that change the model (refs #1202).** Binomial and Beta default to a probit link in `gllvm`, `scale.X = TRUE`, fourth-corner traits are standardised, the Tweedie power is fixed at 1.1 unless `Power = NULL`, and Laplace is refused for ordinal. Documentation and one docs test only; no behaviour change. Not covered: offset orientation, fourth-corner coefficient order, `lv.formula`, `num.RR`, `quadratic` and `studyDesign`, which the issue also lists or leaves unchecked.
- **Docs: mixed-family fits estimate one Gaussian SD per trait, gllvmTMB one shared `sigma_eps` (refs #1226).** The gllvmtmb-parity page and the `fit_mixed_gllvm` docstring now say so, and that with two or more Gaussian traits `logLik`, `df`, `aic` and `bic` are not expected to match across the two, and the sign of the `aic` difference is not fixed. Documentation and one docs test only; no behaviour change. Not covered: whether a shared-sigma option is wanted (a design question), and the comparison with the single-family `pervar = true` fit.
- **Infrastructure: docstrings and docs pages no longer let a bare underscore open an italic span (refs #1021).** In Julia's Markdown parser a bare underscore in prose (`Σ_phy ... K_B`, `family_id 16 ... some_name`) can pair with a later underscore, drop both from the rendered text and swallow any ``[`f`](@ref)`` link in between. 61 docstrings in 40 files of `src/` and 8 pages in `docs/src/` now put the identifier in backticks, with no change to wording or code. The new `test/auto/test_docstring_bare_underscore_emphasis.jl` parses every docstring and docs page and fails on any italic or bold span delimited by underscores, so the latent form cannot return. Documentation and test only. Audit follow-up (12 Dec): the guard compared the parsed span with the raw source, so a span that crossed a line break or began next to a code span was missed; the `bridge_capabilities` docstring still rendered four italic spans and lost every `X_lv`. The guard now compares in the parser's form, and the 9 docstrings and 2 docs pages it then caught are fixed (`X_lv`, `unit_obs`, `sigma_eps`, `σ²_eps`, `Λ_phy`, `σ_phy`, `q_lv×K`, `snake_case`). A second testset requires `X_lv` to be in backticks in every docstring.
- **`em_fit_phylo` and `em_fit_phylo_squarem`: restart when `σ_phy` stalls at zero (refs #1179).**
  The EM fitters could return a collapsed fit with `σ_phy = 0` and `converged = true`.
  They now restart once from a `Σ_phy`-scaled value and keep the restarted fit
  when it improves the log-likelihood with a non-collapsed `σ_phy`. Set
  `phy_unique_boundary_restart = false` to skip this restart. A fit that remains
  stalled has `EMPhyloFit.sigma_phy_boundary = true` and `converged = false`.
  Default starting values and the gradient fitters are unchanged.
- **`extract_communality(fit::GllvmFit; level = :unit_obs)`: `NaN`, not 0, when the fit has no within-unit loading block (Wave 7B audit item W7G-19).** With `K_W = 0` and `has_diag = true` the fit stores a positive `σ²_W` but has no reduced-rank term at the within-unit tier, so the W shared variance is 0 and the ratio came out as 0 for every trait, although the package's own tier-presence check treats that tier as folded into the unit tier. gllvmTMB returns `NULL` for a tier without a reduced-rank term. The value is now `NaN` for every trait whenever `K_W = 0`, which is what a fit with `K_W = 0` and `has_diag = false` already returned (0 / 0). Behaviour change: 0 becomes `NaN` in that one case. The return type is still a vector; `level = :unit`, `level = :total` and fits with `K_W > 0` are unchanged. Whether this case should return `nothing` to mirror R's `NULL` is left to the maintainer.
- **`extract_latent_scores`: `rotate` and `component` are reserved, so a forwarded keyword can no longer replace the native innovation score (Wave 7B audit item W7G-17).** The extractor sets `rotate = false` and, on the seven fit types whose `getLV` has the keyword, `component = :innovation`, then forwarded `kwargs...` after them. The rightmost keyword wins in Julia, so `extract_latent_scores(fit, y; rotate = true)` returned rotated scores and `component = :total` added the fitted score mean on a fit with `X_lv`. gllvmTMB's `rotate = "none"` path returns the native scores. Behaviour change: any `rotate` other than `false` and any `component` other than `:innovation` now throws an `ArgumentError` that points to `getLV`, at either `level`. `rotate = false` and `component = :innovation` are accepted and change nothing; on fit types whose `getLV` has no `component` keyword, `component = :innovation` is now accepted too (it raised a `MethodError`). Calls that pass neither keyword return the same values as before.
- **`extract_Sigma_B(fit)` and `extract_Sigma_W(fit)`: the gllvmTMB names for the two covariance tiers (refs #1649).** They return `(Sigma_B, R_B)` and `(Sigma_W, R_W)`, the same matrices as `extract_Sigma` at `level = :unit` and `level = :unit_obs`.
  On a Gaussian fit with `has_diag = true` and `K_W == 0`, `Sigma_B` already contains `Sigma_W`, so do not add them.
- **`extract_Sigma` works on Poisson, binomial, NB2, Beta and Gamma fits (refs #1650).** It returns the trait covariance on the latent scale, `ΛΛᵀ` plus the link residual variances, as gllvmTMB's `extract_Sigma()` does by default. Pass the response matrix: `extract_Sigma(fit, Y)`. A Poisson fit keeps the mean fitted count of each trait, so `extract_Sigma(fit)` works without `Y`. The fits themselves do not change.
- **`extract_Sigma_table`: `measure` and `entries`, as in gllvmTMB (refs #1649).** `measure = :correlation` lists correlations instead of covariances, and `entries` chooses the cells: `:unique` (the default), `:all`, `:upper`, `:lower`, `:offdiag` or `:diag`.
  With either option, `part = :unique` lists the unique variance of each trait. All four options also take strings. A call without `measure` and `entries` returns the same rows as before.
- **`confint(fit, Y; method = :wald)`, `vcov`, `stderror`: standard errors no longer depend on the units of a covariate or parameter.** The finite-difference observed-information Hessians (`_fd_hessian`, and `_grad_fd_hessian` on the exact-gradient routes) used a fixed absolute step (`1.2e-4` and `6e-6`) for any parameter smaller than 1. For a sharply determined parameter, such as the coefficient of a covariate recorded in large units, that step was as long as the standard error itself, so the differences were not a curvature at the optimum. On a Poisson fit with one covariate (p = 3, n = 80), multiplying the covariate by 1e4 gave slope standard errors 42%, 66% and 9% too large with `pd_hessian = true`; shifting it by five standard deviations as well gave values six times too small or `NaN`. The step is now shortened per coordinate when it is long against that coordinate's own curvature (`h * sqrt(H_ii) > 0.05`, shortened to `0.01`). A step is never lengthened, so problems where the default step was already short enough return the same Hessian bit for bit, and a stencil arm that fails still gives `NaN`.
- **Binomial and ordinal fits store `gradient_norm` (refs #1050).** `fit.gradient_norm` is the largest absolute gradient of the optimiser's objective at the estimate, so you can check how close to an optimum a fit stopped: near 0 at an optimum, `Inf` when the search failed, `NaN` when it is not recorded (fits by adaptive quadrature).
  The types are `BinomialFit`, `OrdinalFit`, `OrdinalPerTraitFit`, `OrdinalPerTraitCovFit` and `OrdinalPerTraitAGHQFit`. Estimates and `converged` are unchanged, and older calls of the constructors still work.
- **`fit_phylo_gaussian`: `Float32`, `Float16` and `BigFloat` trait vectors are accepted.** Both methods passed `collect(float.(y))` to a worker that takes `Vector{Float64}`. `float` keeps `Float32`, `Float16` and `BigFloat`, so a trait vector of one of those types ended in a raw `MethodError` naming the internal worker `_fit_phylo_gaussian_lbfgs`. The vector is now collected as `Float64`, and the fit equals the fit of the same values stored as `Float64`. Integer, rational and `Float64` inputs are unchanged.
- **Parity: penalised objective and prior nll of fixed-effect-prior MAP fits (refs #1649).**
  Pin the gllvmTMB `optimization_nll` and `fixed_effect_prior_nll` of the
  probit-binomial and Gaussian (K = 0 and K = 1) prior fits, plus the logit and
  shared-slope fits, and the prior SDs carried into each. `confint` refusal on a
  prior-penalised fit now matches gllvmTMB, which withholds calibrated intervals
  there. Tests and fixtures only; no engine change.
- **Start values: a `Float32` `β_init` / `Λ_init` no longer puts the fit in single precision.** `fit_exponential_gllvm`, `fit_truncated_poisson_gllvm`, `fit_censored_poisson_gllvm` and the variational `fit_poisson_gllvm_va` / `fit_exponential_gllvm_va` converted user start values with `float.(x)`, which keeps `Float32`. These fitters have no `Float64` dispersion entry in the parameter vector, so the vector, and with it the whole optimisation, ran in `Float32`: the log-likelihood came back as a `Float32` value (about 7 digits) with `converged = true`, and the variational Poisson fitter ended in a raw `MethodError` while building the fit. Start values are now collected as `Float64`, so a `Float32` start gives exactly the fit of the same values stored as `Float64`.
- **`predict` for `@formula` Beta, Gamma, and Ordinal covariate fits (refs #1529).** `BetaGroupedCovFit`, `GammaGroupedCovFit`, and `OrdinalPerTraitCovFit` now accept in-sample `predict(fit, Y, X)`, the keyword form `predict(fit, Y; X = X)` used by `GllvmCovFit`, and population-level new-site `predict(fit, X)` with the latent at its prior mean `z = 0`. Omitting `X` on the two-argument call throws `ArgumentError`. Defaults stay `:response` for Beta and Gamma and `:class` for Ordinal.
- **Fits made with `gllvm(@formula(...), ...)` keep the names of their coefficients (refs #1189).** The default Gaussian fit and the fits with covariates have `coefficient_names`, for example `trait_1`, `x1` and `g3: b`. A fit from a long table also has `species_names`, in the order of the intercepts. `coef_table`, `coeftable` and `tidy` show these names in place of `beta[1]` and `gamma[1]`, so code that looks up a row of a formula fit by the old label needs the new one. `confint` and its `parm` keep the old labels. No estimate, standard error or log-likelihood changes. Fits with `pervar = true`, and fits without covariates of a family other than `Normal()`, keep no names yet.
- **Formula front end: an unsupported function term inside an interaction gets the named error (refs #1190).**
  `y ~ 1 + (scale(x1) & x2)` stopped with a raw `MethodError`, because the named `ArgumentError` added
  for unsupported function terms only looked at top-level terms. Function terms inside interaction
  terms and inside other function terms are now collected too, and `pervar = true` gives the same
  message. Supported terms such as `log(x2) & x3` fit as before.
- **`gllvm(formula, Y, data)`: an `Int8`, `UInt8` or `Int16` covariate no longer wraps around inside a function term.** StatsModels applies a function term such as `temp^2` or `abs2(temp)` to the column as it is stored, so on a narrow integer column the arithmetic wrapped (`Int8(12)^2 == -112`) and the design matrix held the wrapped values. `gllvm(@formula(y ~ 1 + abs2(temp)), Y, (temp = Int8.(temp),); family = Normal(), K = 1)` returned `converged = true` at log-likelihood `-352.03` where the same column as `Int64` gives `-344.89`, with no error or warning. The site-design builders (`_build_site_modelmatrix`, `_pervar_formula_design`) now widen `Int8`, `Int16`, `Int32`, `UInt8`, `UInt16` and `UInt32` columns (also with `missing` in the element type) to `Int64` before the design is built. Values, factor levels and coefficient names are unchanged; `Bool`, 64-bit and wider integer columns and all other columns are passed through as they are.
- **`predict(fit, Y)` and `getLV(fit, Y)` work on the training data after `gllvm(@formula(...), Y, data; family = Normal(), pervar = true)` (refs #1417).**
  The formula builds the design itself, but the fit asked the caller for it. A `GaussianPerVarFit` now keeps the design it
  was fitted with (new fields `X` and `n`), also when you passed `X` as a matrix, and uses it for a `Y` with the training
  number of sites. For other sites pass their design as `X`, also when their number is the same. An `X` that does not have
  the size of `Y` is now a `DimensionMismatch`. Estimates do not change.
- **`gllvm(@formula(y ~ 1), ...; family = Normal(), K = 0, priors, weights)`: `weights` is now refused with an `ArgumentError`.** The Gaussian intercept-only prior-table route returned before the weights check, so any `weights` value (even all-NaN) was accepted and silently ignored. `fit_gllvm` already refused the same call.
- **`gllvm(@formula(...))`: a misspelled `numlv` keyword and an `offset()` formula term are a named `ArgumentError` (refs #1190).**
  `numlv` on `@formula(y ~ 1)` stopped with a raw `MethodError`; the message now points to `K`. A function of
  your own called `offset` used in the formula was fitted as a covariate with an estimated slope; it is now
  refused with a pointer to the `offset` keyword. Your own functions called `scale` or `poly` still work.
- **`gllvm(@formula(y ~ x - 1), ...)` is refused on every `gllvm` formula route (refs #1248).** StatsModels parses `x - 1` as a covariate shifted by one, not as a no-intercept formula. The `ArgumentError` says to write `1 + x` to keep species intercepts, and names `0 + x` / `-1 + x` only where intercepts can be dropped (`family = Normal()`, or grouping or `phylo` terms).
- **`gllvm(@formula(y ~ 1), ...; family = Gamma())` fits one shape per trait.** It used to
  fit one shared shape, while `y ~ 1 + x` fitted one per trait, so comparing the two mixed
  the covariate with a change of dispersion model. Both now have one shape per trait, as in
  gllvmTMB, and the log-likelihood, the degrees of freedom and the estimates of `y ~ 1`
  Gamma fits change. Add `disp_group = nothing` for the old fit. `y ~ 1` fits
  with another link (`IdentityLink()`, `InverseLink()`) keep one shared shape, and so do
  `fit_gllvm` and `fit_gamma_gllvm` (#1237).
- **`fit_gamma_gllvm_grouped_cov`: unidentified large shapes report not converged (refs #1451).**
  When a fitted shape is above `1e5` and the Laplace log-likelihood is nearly flat in
  `log α`, the fit keeps the maximised log-likelihood and reports `converged = false`.
  A large shape that the data still identify, as on near-deterministic responses, stays
  converged. The `1e5` warning itself still does not change `converged`.
- **`fit_gllvm(Y; family = Normal(), link = IdentityLink())` and `fit_gaussian_gllvm(Y; K, link = IdentityLink())` now run instead of raising a `MethodError` (refs #1631).** The Gaussian fitters used to forward `link` into the closed-form fitter, which has no such keyword. `link = IdentityLink()` is now accepted and gives the same fit, bit for bit, as leaving `link` out; any other link on a Gaussian response raises an `ArgumentError` that names `IdentityLink()`. Not covered: `pervar = true` still raises a `MethodError` for `link`.
- **Gaussian likelihood evaluators: all-integer arguments no longer raise `InexactError`.** `gaussian_marginal_loglik`, `gaussian_reml_loglik`, `gaussian_grouped_intercept_loglik`, the random-slope kernel behind `fit_gaussian_random_slope` and `gaussian_pervar_marginal_loglik` took their working type from `promote_type` over the data and the parameters. With an integer response matrix and integer parameter values (for example `gaussian_pervar_marginal_loglik(Y, [1; 0; -1;;], fill(4, 3))`) that type was `Int`, and the first non-integer intermediate raised a raw `InexactError`. The working type is now `float(promote_type(...))`, so an all-integer call returns the same `Float64` value as the call with floating-point arguments. Calls that already had a floating-point argument, `Float32` calls and dual numbers are unchanged.
- **`fit_gaussian_gllvm` with a mask, `missing` responses or an offset no longer depends on the units of `Y` (lane f8-08).** The masked/offset refit and the Gaussian AGHQ outer loop stop on absolute gradient tolerances, and the gradient in `β` and `Λ` is proportional to `1/scale(Y)`. With `Y` in units of about 1e8 and 30 % of cells masked the refit stopped at the mean-imputed warm start, 5 to 10 log-likelihood units short of the optimum, with `converged = true` (1e6: 0.01 to 0.04 units short); with `Y` in units of 1e-3 or smaller it reported `converged = false` at the optimum. Both optimisers now work in `Y / unit`, where `unit` is the power of two nearest the warm-start fit's marginal SD, so the fit, the log-likelihood (up to `-n_obs * log(scale)`) and `converged` are the same in any units. `unit` is 1, and no number changes, when that SD lies between 0.71 and 1.41. With the default optimiser, a refit that the line search and the final BFGS pass leave within `100 g_tol` of the gradient test is finished with Newton steps (optimizer stage `:mask_offset_newton`), because a line search cannot resolve the objective below its rounding. `fit.optim_result` of a masked or offset fit is the optimiser's record in working units; `fit.pars`, `fit.logLik` and `fit.integration` are in the units of `Y`.
- **`getLV`, `predict`, `residuals`, `ordination` and `extract_latent_scores` on a Gaussian fit made on complete data: a `missing` cell in `Y` is an `ArgumentError` with one axis too (refs #2061).** With one axis (`K = 1`) the score of such a site came back as `missing`, and so did its predictions and residuals; with two or more axes the call stopped with a `MethodError`. Both now stop with the number of missing cells, the first one, and how to leave those sites out. A fit made from a `Y` with `missing` cells keeps its mask and scores such sites as before, and results on a complete `Y` do not change.
- **`ordination_uncertainty`: Gaussian `GllvmFit` method, with parameter uncertainty by default (refs #2061, refs #1649).**
  `ordination_uncertainty(fit::GllvmFit, y)` returns the conditional posterior covariance of each site's latent score in the native `rotate = :none` orientation, as `scores`, `se` and `cov`. The default `parm_uncertainty = true` adds a delta-method term for uncertainty in the fitted parameters, which gllvmTMB's `ordination_uncertainty` always includes. `parm_uncertainty = false` holds the fitted parameters fixed; it does not match R, and its standard errors are smaller. A `has_diag` fit takes the information in the identified parameters (mean coefficients, log total residual variance and loadings), so its standard errors are finite when that information is positive definite. If the Cholesky factorization of the information fails, `se` and `cov` are `NaN`, with a warning. Rounding can let a fit that is not identified, such as four traits with two axes and `has_diag = true`, pass that check; its standard errors are then arbitrary and often very large, without a warning. The bootstrap method for the non-Gaussian fits is unchanged.
- **`fit_gaussian_pervar_gllvm` (`pervar = true`) says when a unique variance ended at zero (refs #736).** A trait that the latent variables explain completely, or a trait with the same value at every site, drives its own variance to zero, and the fit reported `converged = true`. The estimates and the log-likelihood are kept, `converged` is now `false`, and a warning names the trait. Small data sets will often be flagged: in simulated data without such a trait (6 to 10 traits, 60 or 100 sites) this was 2 to 16 of 40 fits with the true number of latent variables and 22 to 31 of 40 with one more.
- **A Gaussian phylogenetic fit at a limit is no longer reported as converged (refs #1163, #1179).** When the whole phylogenetic effect ends at zero, or when a fit with phylogenetic loadings has parameters that the data do not identify (checked at every size, as before), `fit_gaussian_gllvm` keeps the estimates and the log-likelihood, sets `converged = false` and says why in a warning. `convergence_status(fit)` is then `:boundary` or `:degenerate`. The second start that every such fit now gets (#2067) is on the scale of the data and of the tree, so it also frees a phylogenetic standard deviation that fell to zero although a better fit exists. Data with no phylogenetic signal will often end at zero, and that result is kept too.
- **`select_lv`: new optional restarts, and two `kernel_latent` terms in a quoted formula.**
  All three restart switches are off by default and apply only to blocked
  cross-validation on the layouts listed in the `select_lv` help.
  `gaussian_restarts=true` gives each Gaussian fit for two kernel sources three
  attempts of at most 500 iterations each. `count_restarts=true` tries alternative
  starts for NB1 and zero-inflated NB2 counts with unmeasured cells; the starts
  share the `iterations` value among them. `nb1_restarts=true` is the NB1-only
  form of `count_restarts=true`; supply only one of the two. A quoted `gllvm`
  formula with Gaussian responses can now hold two
  `kernel_latent(group, K=K, name="source", d=1, unique=true)` terms on the same
  grouping, with distinct names and a fixed `sigma_eps_fixed`. Use `d="auto"`
  with `ranks` to choose the ranks.
- **`fit_gaussian_gllvm`: a finite `loading_ridge` is refused where it cannot be applied (lane f8-08).** With a mask that hides at least one cell, `missing` responses, an `offset`, or an eligible `aghq` request, the fitter maximises an unpenalised objective, so `loading_ridge` reached only the closed-form warm start and the returned fit was the unpenalised one, with no message. These combinations now raise an `ArgumentError` that contains "finite loading_ridge" (the phrase `ridge_path` rethrows on). Complete-data fits, a mask that hides nothing, `aghq = 1` and `loading_ridge = Inf` are unchanged.
- **Gaussian `confint`, `vcov`, `stderror`, `coef_table`: a Hessian that is singular to rounding gives `NaN`, not an error or a huge standard error (refs #1927).** With one trait and one factor only `Lambda^2 + sigma_eps^2` is identified, so the Hessian is singular. The calls stopped with a raw `SingularException`, or returned standard errors near 1e7 with `pd_hessian = true`. They now return `NaN` with `pd_hessian = false`. The test puts each parameter in its own unit first, so it does not depend on the units of `Y` or `X`, and other fits keep their standard errors. Rounding can still hide the singularity in a few one-trait fits.
- **Gaussian covariate fits: `converged` is now judged by the log-likelihood still to gain, and a stalled fit is continued (refs #1632).** With a covariate column on a large scale (for example multiplied by `1e4` or `1e6`), the Gaussian profile fit stopped on the step-size test after two iterations, with a log-likelihood short of the optimum, and returned `converged = true`. With the response in large units or a covariate in small units the gradient test was already met at the start values, which were returned as a converged fit. A finished stop of this fitter, on the profile route and on the latent-covariate (`X_lv`) route, is now judged by the log-likelihood still to gain there, predicted from the gradient and the curvature (`g' |H|^-1 g / 2`): at most `1e-6` is converged. That quantity is in log-likelihood units, and it is computed with the regression coefficients (`β`, and each column of `alpha_lv`) expressed on an orthonormal basis of their design, so neither the scale of a covariate column nor an offset in it changes the verdict: a fit at its optimum whose gradient cannot fall below `g_tol` (the gradient of a slope grows with the scale of its column) keeps `converged = true`, and a slope stopped short is no longer hidden by a large offset (a year, a Julian day, a UTM coordinate), which makes it nearly collinear with the intercepts. The check first uses the curvature of each parameter on its own, which costs a few gradient evaluations, and passes a predicted gain of at most `1e-12` on that basis; otherwise the full Hessian decides for up to 100 optimised parameters, and in larger models the cheap value decides alone: at most `1e-12` on the profile route, at most `1e-6` on the `X_lv` route, where a large fit that is short along correlated parameters can therefore still pass. On the profile route a stop with more to gain is continued from where it stopped: first on the gradient test alone while that is unmet (the masked route already did, #735), then in the coordinates of the verdict scaled by the curvature of each parameter. On the `X_lv` route such a stop is reported as not converged and left where it is (the continuation was tried there and was not safe: a line-search error or an absurd log-likelihood in 5 of 720 trial fits), so a latent-covariate fit that used to stop far short with `converged = true`, for example with the latent covariate multiplied by `1e4` and the response by `1e-4`, now says `converged = false`. Each extra solve is recorded as a `:gradient_polish` or `:scaled_polish` optimizer stage, `n_iter` counts the iterations of all solves, and `iterations` bounds each solve, not their sum (up to eight solves; a fit whose first stop passes takes none). Not continued and not converged: a run that ends on the iteration cap; a run that the optimizer abandons without meeting a stopping test (seen with the response in small units and a covariate in large units); and a fit whose design columns cannot be told apart to half of working precision (for example an offset of about `1e8` times the spread of a covariate, or a duplicated column of `X_lv`), where rounding leaves the log-likelihood itself uncertain by more than `1e-6`. Not covered by the verdict: a fit with a finite `loading_ridge`; a fit resting on a saddle or another local optimum, where the gradient is near zero, which predicts no gain and is still reported as converged; and, with `X_lv`, the near-collinearity of an offset latent covariate with trait intercepts in `X`, which acts through the loadings and is not removed by the change of coordinates.
- **`gengamma_logpdf`: whole-number arguments and very large or very small values work (refs #1733).**
  Whole-number arguments are converted to floating point first, so the result no longer depends on
  the argument type. When `sigma * y` is too large or too small for the number type, the density uses
  `log(sigma) + log(y)`. Ordinary values are unchanged.
- **`getLV` on a fixed row-effect fit stops when `Y` has another number of sites (refs #1565, refs #1572).** The fit holds one row effect for each site it was fitted to. With more columns `getLV` read past the end of them and returned finite scores that could change from call to call; with fewer it used the first effects, whichever sites the columns were. It now throws a `DimensionMismatch`, as `predict` does, and so do `ordination` and `extract_latent_scores`. Scores for the fitted sites do not change. Random row effects are not tied to the fitted sites and still score any sites.
- **Grouped Binomial fits with one trial per cell and a latent term with `unique = true` now drop the unique variances and say so with an `@info` message (refs #1314).** This applies at `:unit`, and at `:unit_obs` or `:cluster` when every column has its own label; with repeated columns per label at those levels `unique = true` is kept, because the repeats identify it. The unique variances are not identified from binary data, so the fit is the latent-only model, as in R `gllvmTMB`; the result has no `Psi`, and `fit.terms`, the parameter labels and the parameter count change accordingly for these fits. Binomial fits with more than one trial per cell, other families, and latent terms without `unique` are unchanged. Behaviour change.
- **`communality`, `link_residual`, `sigma_y_site` and `correlation` now work on `GammaGroupedFit`, `BetaGroupedFit` and `StudentTFit` (refs #1690).** These calls raised a `MethodError` on the default Beta fit and on Gamma with `disp_group = :species`; `StudentTFit` had `link_residual` only. The grouped fits use each trait's own shape or precision (`α[group[t]]`, `φ[group[t]]`), the fit's stored offset and the same Σ = ΛΛᵀ + diag(σ²_d) construction as the ungrouped fits. `link_residual(::StudentTFit, Y)` also accepts `mask` (ignored; σ²_d does not depend on the mean). New methods only: no existing method or value changes. Not covered: the `*GroupedCovFit` types (covariate fits), and NB-family grouped fits (#1497, separate open work).
- **Grouped Gaussian fits: scale-aware start (refs Q-F16B-2).** `fit_grouped_gaussian` started the group SDs at a fixed `0.25` and the latent loadings at O(1). On a response of size `1e4` or more that start sits where the likelihood is flat in the group variance, the gradient is about `1e-9`, and LBFGS stopped at once with `converged = true` about 15.7 log-likelihood units below the maximum. When the residual SD of the mean-only fit is above 1, the group SDs now start at `0.25` times it and the loadings at `0.5` times it. A response with residual SD of 1 or less keeps the old start unchanged. `fit_joint_phylo_grouped_gaussian` scales its loading start the same way.
- **Grouped-dispersion fitters: an unknown `hessian` symbol is refused.** `fit_nb_gllvm_grouped`, `fit_nb1_gllvm_grouped`, `fit_beta_gllvm_grouped`, `fit_gamma_gllvm_grouped` and their `_cov` versions accepted any symbol for `hessian`. A typo such as `hessian = :obsrved` raised the kernel's `ArgumentError` inside the objective, where the failure guard turned it into the sentinel on every evaluation, so the call returned the warm start with `loglik = -Inf`, `converged = false` and no message. The eight fitters now stop before fitting with `ArgumentError: <fitter>: hessian must be :fisher or :observed; got :obsrved`, as `fit_tweedie_gllvm_grouped` already did. Fits with `:fisher` or `:observed` are unchanged. `test/auto/test_grouped_hessian_symbol.jl` pins the refusal for all nine fitters.
- **Grouped-dispersion fitters: non-finite start values are refused.** `fit_nb_gllvm_grouped`, `fit_nb1_gllvm_grouped` and `fit_beta_gllvm_grouped` checked the shape of `β_init` and `Λ_init` but not their values. A `NaN` or `Inf` in `β_init` ended in a raw LAPACK error from the warm-start SVD (`ArgumentError: invalid argument #4 to LAPACK call`, or `LAPACKException(4)`), and a `NaN` or `Inf` in `Λ_init` put every objective evaluation on the failure sentinel, so the call returned the start with `loglik = -Inf`, `converged = false` and no message. Both now stop before fitting with `ArgumentError: <fitter>: β_init must be finite; got NaN at index 3` (or the `Λ_init` row and column). Fits from finite start values are unchanged. `test/auto/test_grouped_init_finite.jl` pins the refusal for the three fitters, and for `Λ_init` on `fit_gamma_gllvm_grouped` and `fit_tweedie_gllvm_grouped`, which now take it too.
- **Grouped-dispersion kernels and `getLV`: a mis-shaped `mask`, `offset`, `X`, `Y` or `β` is refused.** `nb_grouped_marginal_loglik_laplace`, `nb1_grouped_marginal_loglik_laplace`, `gamma_grouped_marginal_loglik_laplace`, `beta_grouped_marginal_loglik_laplace`, both methods of `tweedie_grouped_marginal_loglik_laplace`, and `getLV` on the grouped NB2, NB1, Gamma and Beta fits (with and without covariates) read `mask` and `offset` one column at a time without checking their shape. A matrix with fewer columns than `Y` was read past its end and the call returned a finite value: for one NB2 example, -402.44 against the correct -447.00 with a short mask, and two different values on two calls with a short offset. A design `X` with fewer units than `Y` in `getLV(fit, Y, X)` was read the same way, and a length-1 `β` was used as one shared intercept. All of these now throw `DimensionMismatch` naming the argument and both shapes; `getLV` with a `Y` that has more traits than the fit throws `DimensionMismatch` instead of a `BoundsError`. Calls with correctly shaped arguments return the same values as before. `test/auto/test_grouped_kernel_shapes.jl` covers every kernel and fit type. **Some calls that returned the correct value now stop:** a `mask` or `offset` with more columns than `Y`, and a length-1 `β` meant as one shared intercept (write `fill(b, p)`).
- **`fit_beta_gllvm_grouped`, `fit_gamma_gllvm_grouped`, `fit_nb1_gllvm_grouped`, `fit_tweedie_gllvm_grouped`: new `n_init` keyword.** As on `fit_nb_gllvm_grouped`: `n_init` starts, the highest log-likelihood wins (converged fits first). The default `n_init = 1` is the single-start fit, bit for bit; on small data with strong overdispersion use `n_init = 5`. The Gamma and Tweedie fitters also gain `Λ_init` (p x K starting loadings) so that start 1 can be user-supplied, as on the other grouped fitters.
- **Grouped Gaussian and non-Gaussian fits: `hessian_positive_definite` uses a relative tolerance (refs Q-F16B-3).** The flag was `min_eigenvalue > 0`, so a variance on its boundary gave `true` or `false` on rounding noise of either sign (the same data could report `true` with a smallest eigenvalue of 3.5e-9 on one seed and `false` with -3.7e-15 on another). It is now `true` only when the smallest eigenvalue of the observed curvature exceeds `1e-8` times the largest, each parameter measured in its own unit so that the flag does not depend on the units of `Y` or `X` (a plain eigenvalue ratio would report `false` for every healthy fit with `Y` near 1e4). `hessian_min_eigenvalue` and the estimates are unchanged. `fit_joint_phylo_grouped_gaussian` is not changed.
- **`getLV`, `predict` and `residuals` of the grouped-dispersion fits accept the `Y` with `missing` that the fitter accepted.** For the NB2, NB1, Gamma, Beta and Tweedie fits, `getLV` and whichever of `predict`, `fitted` and `residuals` the fit already has derive the mask from `missing` cells of `Y` (combined with an explicit `mask`), so `getLV(fit, Ym)` equals `getLV(fit, Yfilled; mask = M)`. `residuals` is `NaN` at unobserved cells. Counts stored as whole floating-point numbers are accepted, as the fitters accept them; a fraction is refused with an `ArgumentError`. An integer `Y` without `missing` or a mask behaves as before. Grouped covariate fits other than NB2 still have no `residuals`.
- **`predict(fit::GroupedNonGaussianFit, new_design; type = :link)` on a Binomial fit no longer requires `N`.** The linear predictor does not use the trials, so `:link` works on a new design without them; an `N` that is passed is still checked. `type = :response` and `:mean` on a new design still require an explicit `N`.
- **`residuals(fit, Y)` now works for `GammaGroupedFit`, `BetaGroupedFit` and `NB1GroupedFit` (refs #1149).** These grouped-dispersion fits had `predict` and `getLV` but `residuals` raised `MethodError`. The new methods use the formulas of the shared-dispersion `GammaFit`, `BetaFit` and `NB1Fit` methods, with species `t` reading its own group's dispersion (`α[group[t]]` or `φ[group[t]]`): `type = :dunnsmyth` (default) and `type = :pearson`, with `mask` and `offset` passed to `predict` and masked cells returned as `NaN`. The NB1 method also takes `rng` and `N`, as `residuals(::NBGroupedFit, Y)` does. Checked against gllvmTMB `residuals(type = "randomized_quantile")` on one simulated data set per family (5 traits, 60 units, one latent factor, one dispersion per trait): at gllvmTMB's estimates the residuals (Gamma, Beta) and the CDF interval ends (NB1) agree to about 1e-9, and from Julia's own fit to about 4e-5. Not added here: the covariate fits (`GammaGroupedCovFit`, `BetaGroupedCovFit`, `NB1GroupedCovFit`) and the other fit types listed in #1149. New methods only; no existing result changes.
- **Gamma and Beta fits with one shape or precision per trait: a value that ran away is reported (refs #1451).** When the latent variables fit some traits exactly, or a trait has no spread, its Gamma shape or Beta precision can grow without limit. Above `1e12` the fit now keeps its numbers, sets `converged = false` and names the groups. Smaller large shapes (above `1e5`) still give only the earlier warning.
- **`fit_grouped_nongaussian` (and the grouped non-Gaussian routes of `fit_gllvm`): a warm-started inner solve that fails is repeated from a cold start.**
  Each inner Laplace solve starts from the random-effect mode of the last successful evaluation (`warm_start_inner = true`, the default). After a long line-search step that mode can lie far from the current parameter value and put the linear predictor outside the kernel's domain before the first Newton step. The warm solve then failed where a cold solve succeeds, the objective returned its failure value, and since the stored mode was never replaced every later evaluation failed as well. The outer search stopped on that plateau after two or three iterations and the fit was returned with `converged = false`, far below the maximum. On 24 simulated NB2 data sets (3 traits, 40 groups of 3, random-effect SD 2.5) 13 default fits ended this way, 16 to 155 log-likelihood units below the fit obtained with `warm_start_inner = false`; one returned -1006.22 where the maximum is -968.67. A warm solve that fails or does not converge is now repeated cold, so the starting point no longer changes the value of the objective. Fits that never met a failed warm solve are unchanged. Test: `test/auto/test_grouped_warm_cold_retry_1214.jl`.
- **A `missing`, `NaN` or `nothing` grouping label is now refused with an `ArgumentError`** in `fit_twolevel_gaussian`, `twolevel_marginal_loglik`, `fit_gaussian_random_slope`, `fit_poisson_random_slope` and the other callers of the shared grouping coder. Every such label used to be coded as one extra level, so the unlabelled observations were silently pooled into a single group and the fit returned `converged = true`.
- **A Gaussian fit in which a trait keeps almost no residual variance is no longer reported as converged (refs #1284).** When a trait shares more than 99.9% of its variance with the latent variables (a Heywood case), `fit_gaussian_gllvm` and `fit_gllvm` with `Normal()` keep the estimates, set `converged = false` and name the trait in a warning. So does `fit_lognormal_gllvm`, which judges it on the log scale. A fit with a finite `loading_ridge` is checked too; the `convergence` column of `ridge_path` is still the optimiser's own code. Three new functions say why a Gaussian fit is not converged: `convergence_status(fit)` gives `:converged`, `:boundary`, `:degenerate` or `:not_converged`; `boundary_params(fit)` names the parameters at a limit; `heywood_traits(fit)` gives the trait numbers. `convergence_status(fit; y)` also checks the curvature; give `X` or `Σ_phy` as well if the fit was made with them. The first two also work for ordinal fits, where they report cutpoints that coincide. Only fits with one residual variance shared by all traits are checked for a Heywood case.
- **`fit_hurdle_poisson_gllvm`: a fit with an all-zero species is reported as not converged (refs #1470).** Its presence intercept has no finite estimate and its count intercept stays at the start value. The fit already warned and returned `converged = true`; it now keeps the same numbers and sets `converged = false`. Bootstrap refits are not flagged.
- **Hurdle-Poisson and Hurdle-NB: the zero-truncated count kernel is accurate at a small count mean.** Both kernels formed `1 − P(0)` as `1 - p0`, which loses its leading digits once `μ = exp(η^c)` is small (relative error about `eps/μ`). At `η^c = −30` the Hurdle-Poisson log-density was off by 1.7e-4 per positive cell and its score had the wrong sign (1.7e-4 against a true −4.7e-14); at `η^c = −20` its Fisher weight was negative; the Hurdle-NB score was off by 1.4e-3 at `η^c = −30`. `1 − P(0)` is now `-expm1(log p0)`; Hurdle-NB takes its truncated mean, variance and log-pmf from the `TruncatedNegBin2` kernel, which already computes them that way. At ordinary means the Hurdle-Poisson values, and the Hurdle-NB values at a moderate `r`, move only at rounding level. At a large `r` the old Hurdle-NB value was itself off (at `r = 1e8` the largest log-density error was 2.7e-7, 9.4e-7 and 7e-6 on three grids of cells) and moves by that much, so a Hurdle-NB fit to data near the Poisson limit can stop at another `r` with nearly the same log-likelihood. The standalone `TruncatedPoisson` kernel (`truncated_poisson.jl`) has the same `1 - p0` form and is not changed here.
- **`loglikelihood`, `dof`, `aic`, `bic(fit, n)`, `bic(fit, Y; mask)` and `nobs(fit, Y; mask)` now work for `OrderedBetaFit`, `QuadraticFit` and `MixedFamilyFit` (refs #1149).** These three fits stored a `loglik` but every generic raised `MethodError`. Same conventions as the other fits: `aic = 2k - 2ll`, `nobs` is the `p*n` observed-cell count, `bic(fit, Y)` uses it. The parameter count `k` is the one already coded for `OrderedBetaFit` and `QuadraticFit`; for `MixedFamilyFit` it is `beta + reduced Lambda + n_disp` (one dispersion per dispersion-carrying trait). Not added here: `residuals` for the types in the issue, and `coef`, `coeftable`, `stderror`, `deviance`, `simulate`.
- **`link = IdentityLink()` is refused with `ArgumentError` on the shared-dispersion covariate and row-effect routes (refs #2044).** `fit_gllvm_cov` and `fit_roweffect_gllvm` returned `loglik = -Inf`, `converged = false` for identity-link calls, with no message saying why. They now say that the identity link is not supported on the route yet, and name the family and the default link to use.
- **`link = IdentityLink()` now stops with an error where such fits are still wrong (refs #1881, refs #1905).** This holds for Exponential responses in every fitter and for `fit_row_random_gllvm`. These fits could be badly wrong for means above 30 and still report convergence.
- **`predict` and bootstrap draws no longer cap identity-link means at 30 (refs #1881, refs #1905).** The phylogenetic, coevolution and spatial latent (`fit_spde_latent_gllvm`) fitters, the AGHQ site value and `latent_score_sd` no longer cap them either.
- **`imputed` now reports the standard error that gllvmTMB reports, so its values are larger than before (refs #2070, #1649).**
  `imputed(fit, x; y).std_error` for a `fit_gaussian_mi_fiml` result now includes the uncertainty in the fitted parameters; in the comparison data the old values were 1 to 7 percent too small. `predict_missing(fit, x; y).se` still treats the parameters as known. The standard error is 0 where `x` is observed, where gllvmTMB reports `NA`. If it cannot be computed, missing entries get `NaN` and `status = :information_not_pd`.
  Both functions now refuse an `x`, `y` or `Z` that is not the data of the fit.
- **`ppca_init`, `em_fa`, `fit_gaussian_gllvm`: integer responses no longer overflow in the second moments.** `y * y'` and `y .^ 2` on an integer matrix were evaluated in the element type of `y`, so `Int8`, `Int16` and `Int32` responses (an R integer matrix arrives as `Int32`) wrapped around without an error. `ppca_init` returned wrong loadings and `σ_eps`, `em_fa` returned a log-likelihood near `-3.7e7`, and `fit_gaussian_gllvm` on an `Int8` matrix reported `converged = true` at a log-likelihood 1100 units below the fit of the same data stored as `Float64`. Integer matrices are now widened to `Float64` before any moment is taken; other element types are unchanged.
- **Ctrl-C is no longer swallowed by bare `catch` blocks in 4 source files.**
  `fit_verdict.jl`, `grouped_laplace.jl`, `model_comparison.jl` and
  `flag_unreliable_loadings.jl` turned any error, including `InterruptException`,
  into a fallback (`Inf`, `nothing`, `missing`, a failure record). These 18 sites
  now rethrow `InterruptException` first; other errors take the same fallback.
- **`isdm_sources`, `isdm_source`: `Bernoulli()` with `CLogLogLink()` is now accepted for detection data and gives the same fit as `Binomial()` (refs #2071).** Only the family is used: in `Bernoulli(0.3)` the 0.3 is ignored without a message, because the fit estimates the probabilities. A negative effort in `offset(log(effort))` now stops with an `ArgumentError` that says every effort must be positive, instead of a `DomainError`.
- **An `offset()` in `fit_isdm_gllvm` or `isdm_table` that takes `log`, `sqrt` or `^` of a value outside its domain is now reported as a non-finite offset, with the row number**, not as a raw `DomainError`. `predict(fit; newdata = d)` returns `NaN` on such a row without a message, as it already did for a `NaN` in the column; it used to stop. gllvmTMB also gives `NaN` there, with an R warning.
- **`isdm_table`: a missing trait or unit label, or a missing, NaN or Inf covariate, is now refused with an `ArgumentError`.** A row with an observed response and a missing `cell_id` used to join a made-up unit named `"missing"` (and a missing `trait` became a trait level), silently. A NaN or Inf covariate was admitted and stopped `fit_isdm_gllvm` inside LAPACK; a missing covariate gave a raw `KeyError`. Rows with a missing response are still dropped first, as before.
- **`fit_gllvm(Y; phylo = precision, grouping = terms, residual_mode = :shared)` fits one residual variance for all traits (refs #1279, #1115).** Before, the joint phylogenetic and grouping route always estimated one residual variance per trait. The default stays `:trait` and gives the same fit as before. With `:shared` the model has one residual parameter, as in gllvmTMB's Gaussian route, and post-fit functions, intervals and bootstrap refits use the same setting. The likelihood and `extract_phylo_signal` were compared with gllvmTMB 0.7.1 on one simulated data set (8 species, 3 sites, 3 traits); other designs were not compared.
- **Grouped-dispersion kernels refuse a dispersion entry that is not finite and positive (refs Q-F6-6).** `nb_grouped_marginal_loglik_laplace`, `nb1_grouped_marginal_loglik_laplace`, `gamma_grouped_marginal_loglik_laplace`, `beta_grouped_marginal_loglik_laplace` and both methods of `tweedie_grouped_marginal_loglik_laplace` returned `NaN` or `-Inf` for an `Inf` entry of the dispersion vector, and threw a raw `DomainError` for a zero, negative or `NaN` entry. They now throw an `ArgumentError` naming the argument and the trait, next to the shape check. The fitters' objectives catch kernel exceptions and are unchanged.
- **Known-V meta-analysis (`_fit_gaussian_known_v`, internal): a heterogeneity variance of zero is reported as not converged, without a standard error (refs #2019).**
  When the data show no variation beyond the known `V`, `sigma2` ends at its lower limit, zero.
  The fit used to say `converged = true` with a meaningless standard error (for example
  `se_log_sigma = 81377`). It now returns `converged = false`, `NaN` for `se_log_sigma` and
  `se_sigma2`, and one warning that names `sigma2`. `beta`, `se_beta`, `sigma2` and `loglik` are
  as before. This is common: about 6 in 10 simulated meta-analyses of 10 or 40 studies without
  extra variation end there. The limit follows the size of `V`, so a zero is also recognised when
  the effects are in small units and `V` is large. Fits with `sigma2` above the limit are unchanged.
- **`fit_binomial_gllvm` / `fit_poisson_gllvm` (and `fit_gllvm` for `Binomial()` and `Poisson()`): a Laplace fit now warns once when its log-likelihood is more than 2 units above the 9-node adaptive Gauss-Hermite value at the fitted parameters.** This is the warning half of gllvmTMB's Laplace audit (its threshold is 2); the fit is not refitted and `loglik`, `converged` and every other returned value are unchanged (gllvmTMB refits by default, this package does not). Runs only for `aghq = false`, `1 <= K <= 3`, no `X_lv` (Poisson also: log link, no `weights`; Binomial: logit, probit or cloglog). A failed or non-finite quadrature gives no warning. Not audited: NB2, Tweedie, ordinal, delta-Gamma, Gaussian and every other Laplace fitter, which have no existing quadrature marginal evaluated at given parameters.
- **The Laplace gradient functions check the sizes of `Y`, `β`, `N` and `mask`.** `poisson_laplace_grad`, `binomial_laplace_grad`, `nb_laplace_grad`, `gamma_laplace_grad` and `beta_laplace_grad` could read past the end of a `mask` or `N` with too few columns and return a finite, wrong gradient; they now throw an `ArgumentError`. **Behaviour change:** a `mask` or `N` with more columns than `Y` gave the correct gradient before and is now refused too.
- **`marginal_loglik_laplace` and the family wrappers over it check the shapes of `N`, `mask`, `offset`, `weights`, `Λ`, `β` and `zs`.** The site loop takes column views of `N`, `mask`, `offset` and `weights` under `@inbounds`, and none of their shapes was checked, so an argument with fewer columns than `Y` was read past its end and the value returned was garbage, with no error. Measured on main with a 3 x 6 `Y` (no `--check-bounds=yes`): `binomial_marginal_loglik_laplace` with a 3 x 3 trial matrix gave -1.6e15 where the value is -12.46, and with a 1 x 6 trial matrix -2.6e14; `poisson_marginal_loglik_laplace` with a 3 x 3 mask gave -15.82 where the value is -31.60, with a 1 x 6 mask -26.06, with 3 x 3 weights NaN, with a 3 x 3 offset a `DomainError` or a wrong value; a length-1 `β` was stretched over the traits (-30.95); a `zs` shorter than the number of sites gave -33.97 on one run and a segmentation fault on another; extra columns of `N` or `mask` were ignored. Each of these is now a `DimensionMismatch` that names the argument and both shapes: `N`, `mask`, `offset` and `weights` must be p x n like `Y`, `Λ` must have p rows, `β` length p and `zs` length n. This reaches every wrapper that forwards to `marginal_loglik_laplace` (`poisson_`, `binomial_`, `nb_`, `nb1_`, `gamma_`, `beta_`, `exponential_`, `tweedie_`, `gp1_`, `studentt_`, `truncated_poisson_` and `censored_poisson_marginal_loglik_laplace`, and the row-random marginal). Arguments of the documented shape are unchanged, bit for bit (the check reads sizes only), including `K = 0`, a `Y` with no column, and a `zs` entry of the wrong length, which still falls back to a fresh mode solve. A 1 x n `offset` used to broadcast over the traits and gave the same value as the p x n one; it is now refused like the other shapes, as the docstring says p x n. No default or tolerance changes. Not changed: `laplace_loglik_site` (the per-site function, which takes vectors) and the fitters (which already check `mask`).
- **`marginal_loglik_laplace`: a negative or non-finite weight at an observed cell is an `ArgumentError` (row Q-F09-4).** `weights = -ones(p, n)` on binary data returned a positive "log-likelihood" and NaN weights returned `NaN`, with no message. The wording is the fitters' rule for their `weights` keyword. Weights at masked cells are still ignored, and zero weights are allowed.
- **`link_residual` on a Poisson fit: `missing` cells are left out of the trait mean (refs #1844).**
  With `missing` cells in `Y` and no `mask`, the fitted mean of a trait was averaged over the
  missing cells too, so the link residual, `sigma_y_site`, `communality` and `correlation` differed
  from the same call with the matching `mask`. Both calls now give the masked result. A `mask`
  that marks a `missing` cell as observed is an error. Data without missing cells are unchanged.
- **`link_residual` (Poisson, log link): a mean that is not finite and positive gives `NaN`, not `0.0` (refs #1795).** `0.0` is the limit as the mean goes to infinity and reads as "no link residual", so a trait with no fitted mean (for example no observed cell under the extractor's `mask`, or an all-zero trait in an `X_lv` fit) got a `communality` of exactly 1 and correlations scaled by the loadings alone. gllvmTMB returns `NA` here (`extract-sigma.R`). `sigma_y_site`, `communality` and `correlation` now give `NaN` for that trait only; the other traits, and every trait with a positive finite mean, are unchanged.
- **NB2, NB1, GP-1, Gamma and Tweedie fitters refuse a link they do not support (refs #1161, #1390).**
  Logit, probit and complementary log-log links now give an `ArgumentError`; before, some of these
  fits returned `converged = true` for a meaningless model. `IdentityLink()` and `InverseLink()`
  stay available on the ungrouped fitters. The fitters with a dispersion per group or per trait take
  `LogLink()` only, also with `hessian = :fisher`, because the other two links failed on many data
  sets. This includes `fit_gllvm` with `disp_group`, and `fit_gllvm` for NB1, whose default is one
  dispersion per trait; for a shared dispersion with another link call `fit_nb1_gllvm`.
- **`confint`, `vcov` on a lognormal fit made with an `offset` use the offset.** `fit_lognormal_gllvm` takes an `offset`, but the interval code rebuilt the log-likelihood from `Y` alone: `confint(fit, Y)` returned intervals for a model the fit was not made with, with no message, and `confint(fit, Y; offset = O)` was refused. Pass the same offset as in the fit, `confint(fit, Y; offset = O)`; the Wald, profile and bootstrap methods all use it. A call without the offset, or with another one, is now an `ArgumentError`, as for the other fit types that take an offset. Fits made without an offset are unchanged.
- **`fit_lognormal_gllvm` refuses keywords for terms that its result cannot hold (refs #1914).**
  `X`, `X_lv`, `alpha_lv_init`, `K_W`, `K_phy`, `has_diag = true` and `has_phy_unique = true` were
  passed on and estimated, but the returned fit holds only the intercepts, loadings and residual
  SD. Its `loglik` was that of the larger model, and AIC counted the parameters of the smaller
  one, so do not use results from such calls. They are now an `ArgumentError` that says how to fit
  the larger model on the log scale with `fit_gaussian_gllvm`.
- **`fit_gaussian_structured` and `fit_temporal_gllvm`: a `missing`, `NaN` or `nothing` group label is now refused with an `ArgumentError`.** The group column of an `indep` / `dep` / `scalar` / `kernel_*` term, and the `unit`, `unit_obs` and `(1 | g)` columns of the temporal route, used to code every unlabelled row as one extra level, so those rows were pooled into a single group and the fit returned `converged = true`. With a kernel term the missing label was aligned to the last row of `K`.
- **`make_mesh(type = :kmeans)`: the lattice now covers the data (decision G9, 15 Dec).** The 15 x 15 lattice was laid over the k-means centres only, so a small `n_knots` left observations outside it and the call stopped with "lies outside the mesh" (32 of 50 uniform 30-point data sets at `n_knots = 3`). It is now laid over the bounding box of the data and the centres together, padded by 20%, so every observation is inside the mesh as in R. Node positions and the projector of every k-means mesh move. `test/auto/test_make_mesh_kmeans_bbox_1215.jl` covers it.
- **`make_mesh(type = :kmeans)`: start centres are drawn from the distinct coordinates.** They were drawn from the data rows, so long data (each site repeated once per trait) often gave two identical start centres and the call stopped with "empty k-means cluster" (34 of 50 seeds on a 30-site, 5-trait table). `n_knots` is now capped at one fewer than the number of distinct coordinate rows, as in R, and a table with a single distinct coordinate gets a named `ArgumentError`. **On data with repeated coordinates the mesh can change for a seed that already worked**, because the start draw is now over distinct rows. Data with no repeated coordinate gives the same mesh as before. `test/auto/test_make_mesh_kmeans_distinct_1214.jl` covers it.
- **`make_phy`: a tree with an internal node numbered below a tip had the wrong tips (refs #1724).**
  The function took nodes `1:n_leaves` as the tips. If an internal node had one of those
  numbers, it stood in for a real tip, and the phylogenetic covariance was wrong with no
  message: in a three-tip example two covariances were 0.5 where the tree gives 0. The tips are
  now the nodes without children, in order of node number, and `PrecisionPhy(phy)` uses the same
  tips. **Refit any model that used such a tree.** `leaf_names`, and the rows of `Y`, must
  follow the same order, and the default names now carry the node number (`L1`, `L3`, `L4`).
  Trees with the tips numbered `1:n_leaves`, and trees from `augmented_phy`, are unchanged. An
  edge list whose number of tips is not `n_leaves`, and `leaf_names` of another length, are now
  errors.
- **`select_lv`: a masked Gaussian candidate that hits the iteration limit is now retried with BFGS (refs #2084).**
  This changes a default. It applies when you compare ranks with `aic`, `bic` or
  `bic_sites` on Gaussian data that has missing cells and one measurement per group.
  The default fit allows up to 500 L-BFGS iterations. A candidate that stops at that
  limit is now fitted once more with BFGS, with the same limit and the same gradient
  tolerance. The new fit replaces the first one only if it converged and its log
  likelihood is no more than `1e-8` below the first. A rank that used to be rejected
  because it stopped at the limit can therefore become eligible, and the selected
  rank can change on such data. On the shared two-kernel example, rank (2,2) was
  rejected at a gradient norm of 2.36e-6 before and now qualifies; the selected
  rank (1,1) is unchanged. Passing `iterations` or `optimizer` turns the retry
  off. Blocked cross-validation is not changed: it already retried a training fold
  that had not converged with BFGS.
- **`matern_correlation`: the separation `r` must be finite and non-negative.** `κ` and `ν` were already checked but `r` was not: a negative `r` failed inside SpecialFunctions with a `DomainError`, `r = Inf` with an `AmosException`, and `r = NaN` silently returned `NaN`. Each now throws an `ArgumentError` that names the value. Valid separations give the same correlation as before. `test/auto/test_matern_correlation_r_guard_1213.jl` covers it.
- **`make_mesh(type = :cutoff_search)` builds only the mesh it returns (refs #1730).** Candidate meshes
  are compared by their size first, so the search no longer asks for very large meshes that it then
  drops. The chosen mesh is the same.
- **`block_V` is exactly symmetric, and the Poisson known-covariance fit copes with large counts (refs #1729).**
  The two halves of each block could differ in the last digit, and the fitter then refused the matrix.
  With large counts, the search for the row effects could step so far that the Poisson mean was no longer
  finite. It now takes a shorter step there.
- **`fit_mi_discrete_gllvm`: one missing discrete predictor, exact K-state sum (refs #1649).** Fits a Gaussian response with ONE missing unit-level predictor of `K >= 3` levels, modelled by a baseline-category softmax (`predictor = :categorical`) or a cumulative-logit model with increasing cutpoints (`predictor = :cumulative_logit`), as gllvmTMB's `mi(x)` with `categorical()` / `cumulative_logit()`. The new file `src/missing_predictor_discrete.jl` is standalone; no latent variables, no non-Gaussian responses yet. Audit follow-up (12 Dec): cumulative-logit category log-probabilities are computed in a stable log form (they were stuck at `log(floatmin)` with zero gradient once the linear predictor sat about 37 or more from a cutpoint), a trait with no observed cell is refused with an `ArgumentError` naming it (it used to return its start value 0 as an estimate), and `traits` may be a tuple.
- **EXPERIMENTAL: `fit_gllvm_mi` can estimate one dispersion per trait (refs #1649).**
  The new keyword `disp_group = :species` does this for NB2, Gamma and Beta responses, as gllvmTMB does. A vector of integers, one per trait, gives traits with the same number one common dispersion. The default, `:shared`, is the fit you already had. When a trait's counts are no more variable than Poisson counts, its NB2 size has no finite estimate, so the size and its standard error differ from gllvmTMB while the log-likelihood agrees; read such a size as "Poisson".
- **`fit_gaussian_mi_fiml`: the fit no longer depends on the units or origin of `y`, `x` or `Z` (refs #1970, #2070).**
  The optimiser now works in standard units. `x` and each column of `Z` are centred and divided by
  their SD. `y` is centred by trait and divided by one common scale, its spread about the lines on `x`.
  The estimates, the conditional modes in `eblup_x` and `logLik` are mapped back exactly to the units of
  the data. Before, a refit with `x` in thousandths or in thousands usually stopped short of the maximum
  with `converged = false`, and a refit with `x` or `y` in millionths could report `converged = true` far
  below it.
  A change of units of `y` means one factor for all traits, with any shift per trait.
  In ordinary units the fit agrees with the old one within optimiser tolerance, with four exceptions.
  (1) With several local maxima, or when `σ_eps` runs to 0 (`K = p - 1` and very few sites with `x` and
  every response) or `σ_x` does (observed `x` constant, or an exact linear function of `Z`), the fit can
  end elsewhere than before, and still differently in different units.
  (2) So can a run that the optimiser does not finish. That was seen with a slope of 500 or more residual
  SDs of `y` per SD of `x`, and with traits on very different scales, where the new fit can end lower than
  the old one. (3) With `K = p`, always so with one trait, the data fix `Λ Λ' + σ_eps² I` but not `σ_eps`
  and `Λ` separately, and those two change. (4) When columns of `Z` repeat each other or the intercept,
  `μ_x` and `γ` change; `μ_x + Z γ` does not.
  The loadings `Λ` are fixed only up to sign and rotation, and the new fit often returns them with
  other signs or rotated than the old one; `Λ Λ'` agrees.
  `g_tol` applies to the gradient in standard units. A complete `y` stored as
  `Matrix{Union{Missing,Float64}}` is accepted (it stopped with a `MethodError`), and a constant column of
  `Z` gets the coefficient 0.
- **Missing-predictor fitters: `K` above the number of traits is an `ArgumentError`, not a `BoundsError`.** `fit_gaussian_mi_fiml`, `fit_gaussian_mi_phylo` and `fit_gllvm_mi_multi` checked `K ≥ 1` only. Their warm start takes the `K` leading eigenvectors of a p × p matrix, so `K > p` ended in `BoundsError: attempt to access 4-element Vector{Int64} at index [1:5]` from inside the fitter. They now refuse `K > p` up front with a message that gives `K` and `p`; `K = p` fits as before. `fit_gllvm_mi` has the same gap and is left for the lane working on that function. Tests are in `test/test_missing_predictor_fiml.jl`, `test/test_missing_predictor_phylo.jl` and `test/test_missing_predictor_multi.jl`.
- **`predict_missing(fit, x; y)` and `imputed(fit, x; y)`: a residual SD of exactly 0 is accepted.**
  Both calls used to stop with "σ_eps > 0" for a fit whose `σ_eps` is 0. They now return the
  conditional mean and standard error when the covariance of the observed responses of each site
  is still positive definite, as it can be with as many factors as traits. A site covariance that
  is not positive definite is still an error. `fit_gaussian_mi_fiml` itself is unchanged.
  The parameter part of the `imputed` standard error (refs #2070) holds the SD at 0 and takes
  `Λ Λᵀ` as the whole residual covariance; if that is singular, missing entries get `NaN` and
  `status = :information_not_pd`.
- **`miss_control` / `impute_model`: experimental front end for one modelled missing predictor (refs #1649).**
  A Gaussian `impute_model(@formula(x ~ z))` with `miss_control(predictor = "model")` is checked and then fitted by the existing `fit_gaussian_mi_fiml`. `response = "drop"` removes sites with no observed response and shortens `eblup_x`. Discrete, grouped, and phylogenetic predictor models are not in this slice.
- **Beta response with a missing predictor: the site mode search no longer stops at a saddle (refs #1717).**
  Beta's observed weight can be negative, and plain Newton could then end at a stationary
  point that is no maximum, or not settle at all. Such a site scored `-Inf`, or a value at a
  point that is not the mode. A second search with halved, always ascending steps now takes
  over for those sites only. Sites the first search solves keep their value to the last bit,
  and the other families are unaffected. The search is still local: where a site has two
  modes it may return the lower one.
- **Beta response with a missing predictor: a site whose first mode search meets a negative weight is searched from several starts, and the higher mode is kept (refs #2103).**
  The search still begins at the prior mean. When it meets a negative observed weight, the site
  can have two modes; it is then also searched from ±2 prior standard deviations along each
  coordinate of `(z, x_missing)` and from the two opposite corners. A restart is kept only when
  it is a proper mode with a higher log-posterior. Sixteen ordinary fits kept their logLik and took
  about as long as before; a fit where many sites meet a negative weight, as with many responses
  near 0 or 1, takes longer. The site `Beta(10, 1)`, `y = [0.013, 0.98]`
  now returns `z ≈ -2.8306`, `x ≈ -1.4153` (Laplace value `-43.769`) rather than the lower mode
  at `z ≈ 2.5116` (`-46.425`). A site whose weights stay positive costs one search as before and
  keeps its value to the last bit, so a second mode there is not looked for. Other families are
  unchanged.
- **Missing-predictor fitters: bad inputs raise `ArgumentError` instead of a silent `-Inf` fit or a raw error.** `fit_gaussian_mi_fiml`, `fit_gaussian_mi_phylo`, `fit_gllvm_mi` and `fit_gllvm_mi_multi` now refuse a predictor with a single observed value (the start for its standard deviation was NaN: `fit_gaussian_mi_fiml`, `fit_gllvm_mi` and `fit_gllvm_mi_multi` returned `logLik = -Inf`, `converged = false` with no message, and `fit_gaussian_mi_phylo` raised a `PosDefException`) and a non-finite predictor entry (`x`, a column of `X`, or an entry of `Z`); `missing` and NaN still mark a missing predictor value. `fit_gaussian_mi_phylo` also refuses a `missing` or NaN response (it was a raw `MethodError` or a LAPACK error) and a non-symmetric `A` (it was accepted; an asymmetry up to 1e-5 of the largest entry still is). `fit_gllvm_mi` refuses `K > p` (it was a raw `BoundsError`).
- **`fit_mixed_gllvm`: Normal traits with means beyond 30 in absolute value are no longer fitted against a clamped mean.** The mixed-family kernels capped the linear predictor at +-30 for every link, including the identity link of a Normal trait, where the predictor is the mean itself. Such a fit returned wrong intercepts and residual SDs with `converged = true`, and `mixed_marginal_loglik_laplace` returned `-Inf` at the true parameters. The kernels now use the link-aware clamp, which leaves identity-link predictors alone. The mean of each cell counts, not the average of the trait: data with mean 20 and SD 8 were also fitted wrongly. Fits in which no cell's mean goes beyond 30 in absolute value are unchanged.
- **`residuals(fit, Y)` now works for `MixedFamilyFit` (refs #1149).** The mixed-family fit had `predict` and `getLV` but `residuals` raised `MethodError`. Each trait uses the formula of the single-family fit of its own family (`GllvmFit` for Normal, `PoissonFit`, `BinomialFit`, `NBFit`, `GammaFit`, `BetaFit`) with that trait's dispersion: `type = :dunnsmyth` (default) draws `u` uniformly on `[F(y - 1), F(y)]` for a count or binomial trait and uses `u = F(y)` for a Normal, Gamma or Beta trait; `type = :pearson` returns `(y - E[y]) / sqrt(Var[y])`. Keywords `rng`, `N` (trial counts) and `offset` are those of `predict(::MixedFamilyFit, Y)`. A `missing` cell is `NaN` and consumes no random draw; an observed response outside its family's support is an `ArgumentError`, as in `fit_mixed_gllvm`. Checked against gllvmTMB `residuals(type = "randomized_quantile")` on one simulated data set (6 traits: gaussian, poisson, binomial 0/1, nbinom2, Gamma, Beta; 80 units; one latent factor): at gllvmTMB's estimates both ends of every cell's CDF interval agree to about 1e-10, and from Julia's own fit to about 1e-5 (logLik within 1e-8). Not compared with R: a binomial trait with more than one trial (checked against the Binomial CDF instead) and fits with an offset. New method only; no existing result changes.
- **`MixedFamilyFit`: the fit stores the Binomial trial counts `N`, and post-fit calls default to them.** `fit_mixed_gllvm(Y; N = ...)` keeps `N` in a new last field `fit.N`; `predict`, `getLV`, `link_residual`, `sigma_y_site`, `correlation` and `communality` use it when called without `N` (before, they silently assumed one trial per cell; on a 5-site check the fitted probabilities were 0.328 with `N` and 0.143 without). An explicit `N` still wins. If `Y` has a different number of sites than the stored `N` and no `N` is passed, an `ArgumentError` asks for `N`. Fits with no `N` or `N = 1` give the same results as before. The old 11 and 12 argument constructors still work.
- **`fit_multinomial_gllvm`: a one-column `Y` with as many rows as categories now fits
  (refs #1826).** The search read such a matrix as a one-hot table, and the fit came back with
  `loglik = -Inf` and `converged = false`. It now gives the same fit as the vector `vec(Y)`. A
  category code too large for an integer is an `ArgumentError`.
- **`fit_multinomial_gllvm` with a declared category that has no observations now reports `converged = false` and warns (refs Q-F10-1).** For `n_categories` larger than the categories present in `y`, the coefficients of the empty category have no finite maximum and ran to minus infinity until the gradient fell under `g_tol`, so their values depended on the tolerance; the fit was still reported as converged. The numbers and the log-likelihood are unchanged. The fit now returns `converged = false` and prints one warning naming the empty categories. Fits where every declared category occurs are unchanged. `test/auto/test_multiempty_1215.jl` pins this. Bootstrap refits are not flagged, so a simulated data set that loses a rare category is still used and `confint` is unchanged.
- **`MultinomialFit` post-fit: `getLV` returns an `n×0` score matrix (refs #1552).** After a converged `fit_multinomial_gllvm`, `predict`, `fitted`, `residuals`, and `simulate` already ran on the training data. `getLV(fit, Y)` now exists as well: v1 is fixed-effects softmax with no latent variables, so the result is an `n×0` matrix rather than a `MethodError`. `rotate` is accepted and ignored. `extract_latent_scores` on a `MultinomialFit` returns the same empty scores. Covariate `predict` and `residuals` still need the training `X`.
- **`fit_gaussian_sources`, `fit_phylo_latent_gllvm` and `fit_gaussian_reml` refuse `missing` and NaN in `Y` with a named `ArgumentError` (refs #1147).** A `Union{Missing,T}` matrix used to stop with a `MethodError` (the first two at dispatch; REML when the eltype still included `Missing` even if no cell was missing). Each now names the fitter and the first offending cell, matching `em_fa`. A Union eltype with nothing missing is converted and fits like the plain matrix. These fitters still have no `mask`.
- **`fit_nb_gllvm_grouped_cov`: a covariate that is `NaN` or infinite at an unobserved cell no longer stops the fit (refs #1770, #1214).** Such a value is allowed at a cell that `mask` or `missing` marks unobserved (the Gamma, Beta and NB1 grouped covariate fitters accept it). With `starts = :both` (the default) the least-squares second start still read it, and the fit stopped with a linear algebra `ArgumentError` that did not name the covariate. When a covariate is not finite at an unobserved cell, that start now sets the unobserved cells to their trait's observed mean first. Every fit whose covariates are all finite, masked or not, is unchanged bit for bit; there the second start still reads the covariate values at unobserved cells. `test/auto/test_nb_cov_ols_start_mask.jl` pins both.
- **Bootstrap intervals and `simulate` for negative-binomial fits at the Poisson limit no longer draw all-zero data.** The NB2 samplers drew through `NegativeBinomial(r, r / (r + mu))`. That probability rounds to 1 once `r` is above about `1e16 * mu`, where every draw is 0 (and is already 10% off in the mean near `1e16 * mu`). Fits on counts with no overdispersion stop at such an `r`, so `simulate(fit, n)` and the data sets behind `confint(fit, Y; method = :bootstrap)` were all zeros; the zero-truncated sampler ran 10,000 rejections per cell and returned 1. The shared samplers (`NBFit`, `NB1Fit`, `ZINBFit`, `ZINBCovFit`, `ZiFit` with the `zi_nbinom2` family, the truncated NB2 and hurdle NB2 fits, and the covariate and row-effect fits that carry an NB2 or NB1 family) now draw `Poisson(mu)` once `r >= 1e12 * max(mu, 1)` (NB1: `phi <= 1e-12`; the three zero-inflated fits: `r >= 1e8 * max(mu, 1)`). Above that size the draws for a given seed change, also where the old ones were still usable; below it they are unchanged. Not changed here: the grouped NB2 and NB1 bootstrap adapters.
- **`fit_nb_gllvm_grouped`: `group` now defaults to `1:p` (one dispersion per species).** The other grouped fitters already had this default; the NB2 fitter threw a raw `UndefKeywordError`. An explicit `group` is unchanged.
- **`communality`, `correlation`, `link_residual` and `sigma_y_site` work on NB2 fits with one dispersion per group or trait (refs #1497).** They used to stop with a `MethodError`. Each trait uses the dispersion of its own group, `trigamma(r)`, as gllvmTMB does.
  When a group's `r` is very large (no more spread than a Poisson), that residual is close to 0 and the communality close to 1, as already happens for the shared-dispersion NB2 fit.
  `extract_communality(fit, Y)` and `extract_correlations(fit, Y)` now also accept these fits, the grouped Gamma and Beta fits and the Student-t fit.
- **NB residuals at the Poisson limit (refs #1149).** Dunn-Smyth residuals of row-effect NB2,
  grouped NB1 and hurdle NB2 fits, and the NB2 cell score and residual of `cv_gllvm`, no longer
  go wrong when the fitted data show no overdispersion (size near infinity, or NB1 φ near 0).
  They were formed from the rounded success probability r / (r + μ).
  The held-out log-likelihood that `cv_gllvm` reports for such NB2 fits therefore changes
  (refs #1871).
- **`confint` / `vcov` on `NBFit` and `NB1Fit`: a dispersion at the Poisson limit is always conditioned out of the Wald Hessian.** The two shared-dispersion adapters did not set the known-boundary flag that the grouped NB2 and NB1 adapters set (`r` or `phi` above `1e6` or below `1e-6`). At the Poisson limit the likelihood is flat in the log dispersion, so the finite-difference curvature there is zero up to rounding, and the result followed its sign: `NaN` with a `boundary_terms` entry when negative, but `pd_hessian = true`, a standard error of several hundred to several thousand log units and the interval `[0, Inf]` when positive (seen with `r` at `1e7`, `1e8` and `1e10`). The dispersion now always has `NaN` standard error and bounds there, is listed in `boundary_terms`, and `pd_hessian` is `false`; the other terms keep their intervals. Fits with the dispersion inside `(1e-6, 1e6)` are unchanged. The rule does not look at the means, so one rare case loses a usable interval (refs #1880): with means near `1e9` a size such as `r = 2.8e6` is still estimable (log-scale standard error about 0.1) and its interval is now `NaN` too.
- **NB1: the Laplace marginal is right for counts of about 1e8 and above.** The NB1 expected-information weight is a sum over the count distribution, taken over a window of 28 standard deviations and capped at 2e5 terms. Past the cap (`μ (1 + φ)` above about 5e7) `_nb1_fisher_mu` fell through to an older path whose value is too large by the factor `(1 + φ) / φ`: 1.5 at `μ = 1e8, φ = 2` and 101 at `μ = 1e9, φ = 0.01`. The weight sets the Newton step of the per-site mode search, so the steps were that much too short, the search ran out of iterations, and the marginal was evaluated away from the mode with no error: `nb1_marginal_loglik_laplace` on 6 traits by 30 sites of counts near 1e9 with `φ = 0.05` returned `-390510.6` where the value is `-2442.4` (checked against direct quadrature of the site integrals), and `-2930007185.0` against `-2555.9` at counts near 3e9 with `φ = 0.01`. Past the cap the same expectation is now summed on a stride of `σ / 32` counts (about 1000 terms at any mean), with the pmf taken relative to its value at the mean so nothing large is subtracted; it agrees with the uncapped sum to 1e-12. Weights inside the cap are computed exactly as before. Not changed: a size `r = μ / φ` below 100 past the cap, and the `1e-12` floor on the weight, which binds once `μ (1 + φ)` passes 1e12.
- **`fit_constrained_gllvm`, `fit_gllvm_speciescov`, `fit_fourthcorner_gllvm`, `fit_roweffect_gllvm`, `fit_row_random_gllvm`: an NB2 size above 1e6 now gives `converged = false`, and its standard error is `NaN` (refs #2020).**
  Above 1e6 the NB2 size `r` is at the Poisson limit: the data show no overdispersion and the
  likelihood is flat in `r`. These fitters returned for example `r = 3.5e10` with
  `converged = true`. All estimates are kept and one warning names `r`. The Wald intervals
  (`confint_constrained`, `confint_speciescov`, `confint_fourthcorner`, and `confint` on the two
  row-effect fits) give `NaN` for `r` only; the other terms keep their standard errors, computed
  with `r` held at its estimate. In the bootstrap of a random row effect, a refit at the limit
  still counts for every other term. Gamma, Beta and NB1 fits are not affected.
- **`fit_nb_gllvm_va` gets the dispersion verdict of `fit_nb_gllvm` (row Q-F09-6).** A fitted `r` above 1e6 (the Poisson limit) warns once; `r` below 1e-6 warns once and sets `converged = false`. On Poisson data the VA fit used to end at `r` near 1.8e7 with `converged = true` and no message. Estimates and the ELBO are unchanged.
- **`nobs(fit, Y)` and `bic(fit, Y)` count the observed cells of a masked Gaussian fit when `Y` is imputed (refs #1408).** With a `Y` of the training size that no longer allows `missing`, they counted every cell without a warning. A Gaussian fit that keeps its training data now uses its own mask; an explicit `mask` still wins.
- **`nobs(fit, Y; mask)` and `bic(fit, Y; mask)`: a mask with the wrong number of cells now throws `DimensionMismatch` (refs #1629).** Before, the count was `count(mask)` whatever its shape, so such a mask returned a wrong cell count and a wrong BIC without any error. The check covers all three matrix methods: the general one, the one for `OrderedBetaFit`, `QuadraticFit` and `MixedFamilyFit`, and the one for the four fit types that adaptive quadrature returns (`NBGroupedAGHQFit`, `TweedieGroupedAGHQFit`, `DeltaGammaAGHQFit`, `OrdinalPerTraitAGHQFit`). A mask of the size of `Y`, or a vector with one entry per cell such as `vec(mask)`, gives the same value as before. A matrix mask of another shape, such as a transposed one, is refused even when it has the right number of cells. For a fit made from a response vector `y`, the mask is a vector or a one-column matrix of length `length(y)`.
- **NaN or Inf in `Y` is refused by name on seven more fitters that take no `mask` (refs #1147).** The `ArgumentError`
  now gives the fitter, the number of bad cells and the first one, as `em_fa` already did. `em_fit_phylo`,
  `em_fit_phylo_squarem` and `fit_twolevel_gaussian` used to say only "matrix contains Infs or NaNs";
  `fit_coevolution_gaussian` spoke of a response without variation; `fit_lognormal_gllvm` named another fitter and
  another cell for Inf; `fit_precision_multivariate` and `fit_grouped_gaussian` named no cell. The new message holds for
  any real element type, `Matrix{Real}` included, and for `fit_precision_multivariate` also when `Y` is
  transposed, a view or sparse. Fits on finite data are unchanged.
- **`fit_phylo_glm` and `fit_phylo_latent_gllvm` say when the phylogenetic effect ended at zero (refs #1645).** The estimates are kept, but `converged` is now `false` and a warning says so. `fit_phylo_glm` has a new field `convergence`, whose `status` is then `:boundary`; `fit_phylo_latent_gllvm` gives `stopping_reason = :boundary`. Expect this often from `fit_phylo_glm`: each species has its own intercept, which can take up the whole species effect.
- **`ordered_beta_marginal_loglik_laplace` checks the shapes of `Λ`, `β` and `mask`, and that `c0 < c1` and `φ > 0`.** With fewer rows in `Λ` than in `Y` the extra traits were left out with no message, and a `mask` with too few columns was read past its end. **Behaviour change:** two calls that returned the correct value now stop with a `DimensionMismatch`: a `mask` with more rows or columns than `Y`, and a length-1 `β` used for equal intercepts (write `fill(b, p)`). The fitter is unaffected.
- **`fit_ordered_beta_gllvm`: a run-away precision is no longer reported as converged (refs #1583).**
  Data whose observed interior values (0 < y < 1) are all identical are refused with an
  `ArgumentError`. For nearly identical values (0.5 plus noise of 1e-9) the optimiser still ran to
  `φ ~ 1e13` or more and returned `converged = true`. A fitted `φ` above `1e12` (or non-finite)
  now returns `converged = false` and `loglik = -Inf`. Fits with real variation are unchanged.
- **`confint`, `stderror`, `vcov`: `OrdinalFit` and `OrdinalPerTraitFit` accept an explicit `mask` (refs #1900).** The mask was refused with an `ArgumentError`. It now reaches the same masked objective that a `missing` cell uses, is combined with any `missing` cells of `Y`, and is passed to bootstrap refits. A fit made from a completed `Y` plus `mask = M` gives the same table as the fit made from `Y` with `missing` at the masked cells. `OrdinalPerTraitCovFit` and the other fit types that have no mask route still refuse it.
- **`confint`, `stderror`, `vcov`: an ordinal fit made from a `Y` with `missing` cells gets its intervals from the observed cells.** `fit_ordinal_gllvm` and `fit_ordinal_gllvm_pertrait` read `missing` as unobserved, but the interval adapters passed `Y` on unchanged, so every standard error and bound was `NaN`, with no message. They now resolve `Y` as the fitter does. Checked against gllvmTMB 0.9.0 on a per-trait probit fit with 40 of 320 cells missing: standard errors within 3.3e-5 (relative). An explicit `mask` keyword is still refused for these fit types.
- **`fit_ordinal_gllvm`, `fit_ordinal_gllvm_pertrait` (and `fit_gllvm(...; family = Ordinal())`): a warning when a category below the largest observed code has no observation.** Such a category (an interior gap, a missing bottom level, a trait with one observed level) leaves the cutpoints around it unidentified; the fit ran to a boundary and returned `converged = true` with no message. The warning names the trait and the empty codes, as gllvmTMB's does. No estimate changes.
- **`fit_ordinal_gllvm`, `fit_ordinal_gllvm_pertrait`, `fit_ordinal_gllvm_pertrait_cov`: accept a `Union{Missing, Float64}` response matrix (refs #1191).**
  The mask is derived from `missing` and whole-valued floats are converted to `Int`, so the fit equals the `Union{Missing, Int}` fit; a non-whole or non-finite observed cell is an `ArgumentError`. The three fitters now send `mask` through the shared `_resolve_obs_mask`, so a bad `mask` gets the shared named error instead of a `MethodError` from `_check_ordinal_trait_observed`.
- **Ordinal fits (logit and probit): very unlikely categories are now scored exactly (refs #1719).** The probability of an observed category was held at 1e-12 or above, so the log-likelihood stopped falling there while the search still moved as if it did. Probabilities are now computed on the log scale down to 1e-300, as in gllvmTMB. Log-likelihoods, estimates and intervals can change when some observed category is very unlikely under the fitted model, mostly with the probit link; other fits agree with the earlier ones up to rounding.
- **Ordinal fits with cutpoints for each trait: a failed search for the latent scores is reported (refs #1750).** When no shorter step improved a site, the search took an untested step, which could be far worse than the starting point, and the log-likelihood was computed there. It now keeps the last good point. If this happens at the fitted values, `fit_ordinal_gllvm_pertrait` and `fit_ordinal_gllvm_pertrait_cov` keep the estimates, set `converged = false` and say at how many sites the search failed.
- **`fit_ordinal_gllvm`, `fit_ordinal_gllvm_pertrait`, `fit_ordinal_gllvm_pertrait_cov`: new keyword `C` fixes the category count (refs #1648).** The default `C = nothing` infers the count from the largest observed code, as before (identical fits). A given `C` must be at least the largest observed code (per trait for the per-trait fitters; one integer or a length-`p` vector), else `ArgumentError`. A category with no observation is weakly identified, so its cutpoint can run to the boundary of the search and the fit may report `converged = false`. `confint(...; method = :bootstrap)` for the three fit types now refits every replicate with the fit's own `C`, so a replicate in which a rare top category did not occur is no longer dropped (measured on main: 4 traits, top category about 5% of cells, 60 sites, `n_boot = 40` kept 31 of 40).
- **Docs: `confint` works in Julia on per-trait ordinal and grouped Tweedie fits
  (refs #1187).** The README, the parity table, the confidence-interval page and the
  roadmap called these intervals unavailable or a follow-up. For grouped Tweedie, Wald and
  profile intervals hold the power at its fitted value; the bootstrap estimates it again
  if the fit did. The R bridge still refuses intervals for per-trait ordinal fits. No
  code changes.
- **`residuals(::OrdinalFit, Y)`: new `X_lv` keyword for fits made with `X_lv`.** `residuals(fit, Y; X_lv = X)` forwards `X_lv` to `getLV`, so the Dunn-Smyth residuals use the same linear predictor (latent-mean term included) as `predict(fit, Y; X_lv = X)`. Before, such a fit had no residuals: the call without the keyword threw and the call with it was a `MethodError`. A fit made without `X_lv` gives the same residuals as before.
- **`fit_ordinal_gllvm`: the search for each site's latent score no longer stops at a point that is not the mode (refs #1801).** With moderate or strong loadings the undamped Newton step overshot, and the log-likelihood was then taken around a wrong point with no message. The step is now halved until the site log-posterior does not fall, as the per-trait ordinal fitter already does. Sites that were solved before give the same score up to about 6e-7 with the logit link and 8e-6 with the probit link. The extra check costs time: four test fits took 1.3 to 1.8 times as long as before.
- **`fit_ordinal_gllvm` and the phylo `X_lv` ordinal fitter: `converged` now requires the gradient test (refs #1290).** Shared-cutpoint ordinal fits (including the `X_lv` route) and the phylo `X_lv` ordinal point fitter no longer report `converged = true` from `Optim.converged` alone; they also require the gradient test used by the other ordinal and phylo fitters (#1290).
- **`ordination`, `ordiplot`: scoring fewer sites than latent axes keeps every axis (audit, no issue).** With `n < K` sites the thin SVD gave a `K × n` rotation, so `sites` and `species` lost `K - n` columns, `sites * species'` no longer equalled the fitted `S * L'`, and `axis_prop` had length `n`. With `n < K` the rotation now comes from the full SVD (`K × K`, orthogonal) and `axis_prop` is padded with zeros to length `K`; fits scored on `n >= K` sites are unchanged.
- **Test fixtures: P1 `gllvmTMB` R fixture generators verify both package version `0.7.1` and the pinned git commit through a shared provenance guard (refs #825).** No runtime, fitting, or public API behaviour changes. Three generators keep their old form: `gen_bridge_readback_p1.R` (it checks the pinned commit itself), and `gen_mc_simulate_p1.R` and `extract_latent_scores_p1/generate_fixture.R` (a fingerprint of each is stored in recorded evidence).
- **Infrastructure: the P1 `gllvmTMB` commit guard now also covers `test/parity/fixtures` and `tools/**/*_p1*.R` scripts that load `gllvmTMB` (refs #1652, #825).** Four P1 scripts outside `test/fixtures` now source `test/fixtures/p1_gllvmtmb_guard.R` and call `p1_assert_gllvmtmb()`, and `test/auto/test_p1_gllvmtmb_guard_825.jl` discovers and checks them alongside `test/fixtures`. Five scripts whose sha256 is stored in a tracked record are left unchanged and exempt; the test checks that each still matches its record.
- **`pedigree_to_A`, `pedigree_to_Ainv_sparse`: numeric labels match across number types (refs #2047).** Labels were compared as printed, and `string(1.0)` is `"1.0"`, so integer ids with Float64 sire and dam columns (what a numeric conversion gives when the parent columns hold missing values) matched no parent: `pedigree_to_A` silently returned the identity matrix, and `pedigree_to_Ainv_sparse` threw `ArgumentError: missing parent id`. A whole-number float or rational now takes the integer spelling (`"1"`), as R's `as.character()` does, so `3` and `3.0` are one animal. String labels are never rewritten. An untyped empty pedigree now returns a 0 x 0 matrix instead of a `MethodError`.
- **`pedigree_to_A` and `pedigree_to_Ainv_sparse` accept a table given as rows (refs #1731).**
  A vector of named tuples works like a table given as columns. `pedigree_to_Ainv_sparse` now stops with
  an `ArgumentError` when an `id` is `missing`; it used to treat it as an animal called "missing".
- **EXPERIMENTAL: `fit_per_trait_random_slope_gaussian` fits Gaussian random slopes with separate standard deviations for each trait (refs #1649).**
  Each trait has its own, independent standard deviation on every column of `Z`, with one shared residual SD. `slope_sd_ci(fit)` then returns one Wald interval, made on the log scale, per trait and term. Both match gllvmTMB's diagonal route, `unique(0 + trait + (0 + trait):x | unit)`; its shared-loadings and phylogenetic slope routes have no counterpart here. `slope_sd_ci` on a `GaussianRandomSlopeFit` is unchanged. A design in which the residual SD cannot be separated from the random effects, such as a random intercept with one observation per group, is refused, and a fit whose residual SD runs to zero reports `converged = false`.
- **`fit_gaussian_pervar_gllvm`: `K < 1` and a one-site `Y` are `ArgumentError`s.** `K = 0` (or negative) and a one-column `Y` stopped on an `@assert`, so the caller saw a raw `AssertionError: K ≥ 1` or `AssertionError: Need n_sites ≥ 2 for per-species variances`, also through `fit_gllvm(Y; family = Normal(), pervar = true, ...)`, and the checks would vanish if assertions were compiled out. Both are now `ArgumentError`s that name the argument and the value. Nothing else changes: two sites and `K = 1` fit as before. `test/test_gaussian_pervar.jl` covers each case.
- **`fit_gaussian_pervar_gllvm` with a mask: a sparse trait no longer ends the fit in a raw `AssertionError`.** The masked route (`mask = ...`, or `missing` in `Y`, also reached through `fit_gllvm(Y; family = Normal(), pervar = true, mask = ...)`) minimises with Optim's default Hager-Zhang line search, which asserts that every trial value is finite, while its objective returned `Inf` wherever a unique variance had underflowed to zero or the covariance did not factor. When a trait had only one to three observed cells a step reached that region and the call died with `AssertionError: isfinite(phi_d) && isfinite(gphi)` from inside LineSearches (6 traits by 30 sites, trait 1 observed at 2 sites, K = 1; and at 3 sites, K = 2). The search runs as before, and only when it stops with that error is it run again with the package's finite barrier value there, so the line search backs off and a fit is returned. Calls that returned before give the same fit. A rescued fit whose unique variance ended at zero says so in a warning and is `converged = false`; the reported `loglik` is still evaluated at the returned estimates. If the second search ends at a covariance that cannot be factorised, the call stops with an error naming the trait seen at the fewest sites. `test/test_fix_1107.jl` covers these cases and an unchanged fit.
- **`fit_gaussian_gllvm` with `has_phy_unique`: a search for a better mode of the phylogenetic scales (refs #2067, #1649, #1179).**
  The likelihood of this model has local optima. All sites share one draw of the phylogenetic effect, so the signed scales `σ_phy` of all traits are fitted to one vector, the trait means, and each sign pattern of the scales can hold an optimum of its own. A fit could stop at a lower one and be returned as converged. After the restarts of #2067 the fitter now searches the scales and the fixed effects with the site covariance held fixed, which needs no pass over the data, and restarts the optimiser only from a point that is already below the fitted optimum on the full likelihood. The restart is kept only when it ends at a higher log-likelihood, and the estimates of such a fit change. On 240 simulated data sets with 10 to 20 traits 56 fits ended higher, by 0.002 to 5.66 log-likelihood units, and none lower; fits below the better of two gllvmTMB fits (`n_init` 1 and 10) went from 48 to 1. On 1500 further data sets 265 ended higher and none lower, and fits below gllvmTMB went from 190 to 0. On 2403 data sets with 3 to 8 traits 123 ended higher and none lower. On 1385 data sets made for the review, with other kinds of `Σ_phy` and fixed effects, 470 ended higher and none lower, and fits below gllvmTMB went from 421 to 19 (by up to 0.47). A fit for which the search finds nothing is returned unchanged. Total fit time rose by a factor of 1.02 and 1.05 on the two sets with 10 to 20 traits and by 1.10 with 3 to 8 traits (1.03 without `has_diag`). With negative entries in `Σ_phy` and fixed effects it rose by 1.3 to 1.8. A fit that had not converged is restarted too, because the search improves any point that is not yet an optimum: of 138 such fits in the third set 109 were restarted and 100 then converged, and the restarted ones took 1.46 times as long. The search is a heuristic and does not prove a global optimum: with a `Σ_phy` that has negative entries, 5 of the 240 fits still end below the best value known, by up to 0.55. With `has_diag = true` it helps less, because the site covariance is held fixed during the search: on 300 of the review's data sets fits below gllvmTMB went from 153 to 81, 14 of them by more than 1 unit. When a covariance cannot be factorised during the search, the earlier fit is returned. The optimiser record lists the restart as a `:phy_mode_search` stage. Fits with `X_lv` take another path and are not searched. No argument, export or default changes. The mathematics is in `docs/dev-log/decisions/2026-12-22-phy-unique-modes.md`.
- **`fit_gaussian_gllvm` with `has_phy_unique`: a second restart repairs partly collapsed fits (refs #2067, #1649).**
  The restart added in #2067 runs only when every `abs(σ_phy)` is below 1e-3 times `σ_eps`. A fit whose `σ_phy` collapsed in part was still returned as converged, in one case 19.29 log-likelihood units below the optimum that gllvmTMB reports. After the sign flips the fitter now builds one more start in closed form: the trait means of `y - Xβ₀` go to `σ_phy`, scaled for one draw with covariance `Σ_phy`, and a PPCA of what is left gives `Λ` and `σ_eps`. It restarts from that start only when its negative log-likelihood is already below the fitted optimum, and then repeats the sign flips. A fit that needs no restart pays one likelihood evaluation and is returned unchanged. The restart is kept only when it ends at a higher log-likelihood, and the estimates of such a fit change. With 10 or more traits this happened in 16 of 40 benchmark fits and in 27 of 240 fits of a second set; the share depends on `Σ_phy`. A better mode can still be missed when the closed-form start is not already below the fitted optimum. The optimiser record lists the restart as a `:phy_saddle_escape` stage, the same label as the first restart. Fits with `X_lv` take another path and are not restarted. No argument, export or default changes.
- **`fit_phylo_gaussian`: a constant response is refused with an `ArgumentError` (decision Q-F13-5).** A constant `y` has no maximum-likelihood variances; the fit used to return `μ = NaN`, both variances 0 and `negll = Inf`, not converged. It now throws at entry, as `fit_branch_re` does. A response that varies, however slightly, is still fitted. The sentinel test that pinned the old not-converged result now expects the error.
- **Phylogenetic Beta fits with latent-variable predictors no longer report a stalled fit as converged (refs #1816).** `converged` now uses the same verdict as the
  binomial, NB2 and Gamma fits, which also checks the gradient. Estimates, log-likelihood and iteration count are unchanged; only the `converged` flag can differ.
- **`fit_phylo_dep_gllvm` checks `σ²_phy` and refuses `Σ_phy` together with a non-default `σ²_phy` (decision Q-F13-4).** With `Σ_phy` supplied, `σ²_phy` was ignored without a message, and `σ²_phy = -1` or `NaN` ended in a raw `PosDefException`. The function now throws an `ArgumentError` when `σ²_phy` is not finite and positive, and when `Σ_phy` is given together with a `σ²_phy` other than the default 1.0 (give only one; if `Σ_phy` is already scaled, leave `σ²_phy` out). This also stops a call that used to give the intended fit: a `Σ_phy` already scaled by 2 passed together with `σ²_phy = 2`. A call with only `Σ_phy`, or only a valid `σ²_phy`, is unchanged. `test/auto/test_phydep_1215.jl` pins the messages.
- **`phylo_glm_marginal_loglik`: no more values such as -1e14 (refs #1935).** When the intercepts
  were far below the data, the first step of the search for the phylogenetic effects went much
  too far, and the function returned the value at a point far from the mode, with no message
  (-1.6e14 for a three-species example with counts of 200 and intercepts of 0). The step is now
  halved until it no longer goes downhill. `fit_phylo_glm` uses the same function. Where the old
  search reached the mode, the value is the same up to rounding.
- **`fit_phylo_glm` and `phylo_glm_marginal_loglik` check the shapes of `N` and `β`, and `fit_phylo_glm` checks `σ²_phy_init`.** A short `N` or `β` was read past its end. **Behaviour change:** an `N` with more columns than `Y` gave the same fit as the correctly sized one before and is now refused with an `ArgumentError`.
- **`em_fit_phylo`: a `Σ_phy` that is not the covariance of the tree `phy` is refused
  (refs #1828).** When both were given, `Σ_phy` was ignored with no message. It must now agree
  with `sigma_phy_dense(phy)` to a relative 1e-3, so a rounded matrix is still accepted. Use
  `force_dense_estep = true`, or leave out `phy`, to fit with `Σ_phy`. A `λ_init` that is not
  `p × K_B` is an error too; it used to change the rank of the fit.
- **`em_fit_phylo` and `em_fit_phylo_squarem`: an all-zero or non-finite `σ_phy_init` is refused
  (refs #1936).** From an all-zero start the phylogenetic effect stays at zero, and the fit came
  back with `converged = true`. A start with some zeros gives a warning.
- **`fit_phylo_latent_gllvm`: a `vcv` (or `A`) or `Ainv` that is not symmetric or not finite is
  refused (refs #1937).** Only the upper triangle of `vcv` was read, so a matrix that was not
  symmetric was fitted as if it were. A difference up to 1e-5 of the largest entry counts as rounding.
- **`fit_relaxed_clock`: variance settings that are not positive are refused (refs #1858).** A zero
  or `NaN` variance ran all iterations and returned a fit full of `NaN`. `τ²_floor = 0` and
  `fix_τ² = Inf` are still allowed.
- **New `fit_phylo_latent_poisson_gllvm(Y, species; d = 1, tree)` and `PhyloLatentPoissonFit`: multi-trait Poisson phylogenetic latent-factor fit, the Julia twin of gllvmTMB `phylo_latent(species, d = K, tree = tree, unique = FALSE)` with `family = poisson()` (scorecard row `str_phylo_latent_poisson`).**
  `Y[t, o] ~ Poisson(exp(beta[t] + sum_k Lambda[t, k] * g_k[species(o)]))`, `g_k ~ N(0, A)` with `A` the unit-height tree correlation, integrated out by a joint Laplace approximation over the augmented tree nodes. It is a separate function: the Gaussian `fit_phylo_latent_gllvm` is unchanged. On the scorecard data (40 species, 4 traits) it matches gllvmTMB 0.9.0 to `|dlogLik| = 1.4e-8`, `beta` to 7e-6 and `Lambda Lambda'` to 2.5e-5. Scope: log link, `tree` source only, no covariates, no unique term, no standard errors or `confint`, no bridge route; `Sigma_phy = Lambda Lambda'` is the identified summary (not `Lambda`). The inner mode search accepts a step whose change in log posterior is within rounding error; a strict test stopped one of 12 simulated fits 0.108 log-likelihood units low (refs #1658). By default the fit is run from two starts, one fixed and one from the data, and the better optimum is kept; a lower optimum is still possible on some data. Test: `test/auto/test_phylo_latent_poisson.jl`.
- **`fit_phylo_latent_gllvm`: a fit at its optimum could report `converged = false` (refs #822).** When L-BFGS stalls with the largest gradient entry just above `g_tol`, the fitter takes a Newton step and kept it only if the objective did not rise. At such a stall the step can be worth less than the objective resolves, so the comparison ranked rounding noise and the step was refused. Which fits were hit depended on the BLAS kernel and thread count: on 1,800 simulated fits (30, 50 or 80 species, tree and matrix routes, Julia 1.13.1 and 1.10.14) 18 to 21 per setting reported `converged = false`, each with at most `7e-11` of log-likelihood left to gain. A Newton point whose objective is higher by at most `1000 * eps() * max(1, |nll|)` is now accepted when it lowers the largest gradient entry. 14 to 19 of those fits per setting now report `converged = true`; their log-likelihood changes by at most `3.0e-11`. None of the fits in that study that converged before changed. A fit that already needed the Newton steps to converge can change in its last digits, and a changed fit can end with a log-likelihood lower by at most `1000 * eps() * max(1, |nll|)`. `g_tol` and the rule that `converged = true` needs `gradient_norm <= g_tol` are unchanged.
- **`fit_phylo_latent_gllvm`: a `Y` in large or small units is now also fitted on a standardised scale.** The default start has a fixed size, so with `Y` in units of 1e4 the search stopped after about five iterations with `converged = true` and the phylogenetic covariance near zero, tens of log-likelihood units below the optimum. When no `start` is given and the within-trait standard deviation of `Y` is outside 0.1 to 10, the fitter now also fits the standardised response. The band only decides when this second fit is tried; inside it the fit is as before. The first fit is kept unless the second log-likelihood is higher by more than 1e-6, or the second converged at the same value and the first did not. When the second fit is returned, `iterations` counts its search. In very small units a correct optimum can still report `converged = false`, because `g_tol` is an absolute bound.
- **The private phylogenetic Poisson fitter with latent-score predictors survives a bad trial step (refs #947).** `_fit_phylo_poisson_xlv` now gives Optim an objective that returns a large finite value when a trial step fails or is not finite, as the NB2, binomial and Gamma fitters do.
  Ctrl-C stops it, except when it lands inside one of the inner matrix factorisations, where it is
  still taken for a failed step. Results on valid data are unchanged.
- **`fit_gaussian_mi_phylo`: optional residual SD in the covariate model, and new `phylo_signal_mi` (refs #1649).** `nugget = true` fits gllvmTMB's phylogenetic covariate model `x = α + sd_x g_x + e`, `g_x ~ N(0, A)`, `e ~ N(0, σ_mi² I)`, and the result adds `sd_x`, `sigma_mi`, `nugget` and `variable`. The default `nugget = false` keeps the one-variance model and its result unchanged. `phylo_signal_mi(fit; variable, threshold = 0.1, warn = false)` returns gllvmTMB's effective Pagel lambda `sd_x² / (sd_x² + sigma_x²)` with `variable`, `sd_x`, `sigma_x`, `weak` and `threshold`, and matches gllvmTMB 0.9.2 on the fixture in `test/fixtures/phylo_signal_mi/`.
- **`phylo_signal` and its intervals need a `p×p` `Σ_phy`.** A matrix with more rows than traits was read by its first `p` diagonal entries, which was right only if those happened to be the traits in order; it now raises `ArgumentError`, as does a smaller one. From a full tree matrix, pass the rows and columns of the traits in trait order, `Σ_phy[idx, idx]`.
- **`fit_phylo_latent_gllvm` (refs #1218): refuse ultrametric trees whose augmented precision is too ill-conditioned to store in `Float64`.** When the shortest branch makes `precision_logdet_check` disagree with the analytic shipped `log_det` by more than the limit of that check, the sparse `tree` route of this Gaussian fitter now throws `GJL-GATE-PHYLO-TREE-PRECISION-FLOAT64` with the shortest branch length and points to `fit_kernel_indep_gllvm` / `fit_kernel_dep_gllvm` with the tip correlation matrix instead of the generic log-det admission gate. `fit_phylo_latent_poisson_gllvm` is unchanged.
- **Trees with very short branches are fitted when only rounding is in the way (refs #1218).** The check that compares the tree's stored log-determinant with a recomputed one used a fixed limit of `1e-8`. Two tips on very short branches make the recomputed value less exact than that, so valid trees were refused. The limit now grows with the rounding error of the matrix, up to `1e-4`, and a wrong value is still refused. Trees with branches down to about `1e-10` of the tree height are now fitted by `fit_phylo_latent_gllvm`, `fit_gllvm(...; phylo = ...)` and the R bridge. Shorter ones still stop with `GJL-GATE-PHYLO-TREE-PRECISION-FLOAT64`. No fit that ran before changes.
- **Gamma and Beta phylo xlv Laplace marginals: the mode search uses the larger of the observed and Fisher weight (row Q-F13-3).** The Newton loop used the Fisher weight only. When y is far from the mean it crawled, and at the default `maxiter = 80` the marginal came back as `-Inf` where `maxiter = 500` finds the mode. The search now takes `max(observed, Fisher)` as the NB2 route does; the mode, and the final log-determinant, are unchanged. `test/auto/test_newtonw_1215.jl` pins one Gamma and one Beta case.
- **Phylo xlv Laplace marginals (NB2, binomial, Poisson, Beta, ordinal): a Newton step that rounding refused at every length no longer ends the mode search (refs #1623).** The search halves a step until the log posterior does not fall. Near the mode the gain of a step is below the rounding error of the log posterior while the step is still above `tol`, so the comparison is decided by rounding. When it refused all 30 lengths the marginal was `-Inf`, and the packed objective returned `1e12`, at a point where the mode exists. A finite-difference gradient that touches such a point is about `1e12 / h` (the 5e17 behind the `test_phylo_xlv_verdict.jl:77` failure), and a fit that meets one stops there. In 240 fits of simulated data (6 species, 30 sites, 40 per family) 88 met it: 16 of 40 NB2 fits ended with `stop_reason = :gradient_at_failure_value`, and Beta and Poisson fits, which have no stall check yet, reported `converged = true` up to 80 log-likelihood units below the optimum. The full step is now taken when three things hold: its predicted gain is at rounding level (at most `sqrt(eps)` times the size of the log posterior), the log posterior fell by no more than that, and the largest score component shrank. Any other refusal is still a failed search. A search whose line search accepts a step does not reach the new code: the fits that never met the failure are identical to the last bit (152 of 152 on Julia 1.10.12, 158 of 158 on 1.13.1).
  Not changed: the Gamma search, which has its own allowance; refusals that are not at rounding level (33 in the same 240 fits, mostly binomial and ordinal, at steps from 5e-4 to 85); failures by iteration limit or Cholesky at counts or trials near 1e5 (Poisson, binomial) and at Gamma shape near 2000; and the exit on a halved step, which can return before the mode is reached, so the marginal is uneven (about 1e-8 at the two verdict points, larger at large counts).
  Test: `test/auto/test_phylo_xlv_roundoff_step_1223.jl` (fixed data and fixed parameter points; before the repair the NB2 objective returns `1e12` at 36 to 72 of its 200 points in each of ten Julia and processor configurations, and the file passes in all ten, with and without `--check-bounds=yes`).
- **Internal phylogenetic fitters with latent-variable predictors: several starts and a stricter convergence rule (refs #1218, #1623).** The six fitters (binomial, NB2, Gamma, Poisson, Beta, ordinal; not exported) now search from up to three starts and keep the highest log-likelihood. `converged` is `true` only when slope and curvature at the stop predict that at most `1e-4` log-likelihood units are still to be gained. Before, a gradient of 1% of the objective was accepted, and Poisson and Beta had no gradient check. `stop_reason` says why a search ended, for all six. Some fits end at a higher log-likelihood than before. Their Gamma and ordinal tests now run with the suite.
- **`plot_Sigma_table`, `plot_Sigma_heatmap`, `plot_correlations`: plot-ready data twins of the gllvmTMB covariance-table plots (experimental, refs #1649).** Each returns `(data, meta)`, the rows R keeps in `attr(p, "gllvmTMB_data")` plus the `gllvmTMB_meta` fields, from a fit or a Tables.jl table, with no plotting dependency (as `ordiplot`). Style/eye arguments, `link_residual` and interval computation are not carried over; `plot_Sigma_comparison`, `plot_anisotropy`, the loadings plots and the `plot()` methods are still missing.
- **Fix: the plot-data twins read a Tables.jl input once, and `plot_correlations` always reports `estimate = correlation`.** A one-pass table (a row iterator) used to lose all its rows, and an input table with its own `estimate` column overrode the correlation.
- **`fit_poisson_gllvm`: an all-zero response is no longer reported as converged (refs #1422).** When every species has only zero counts in its observed cells, no intercept has a finite maximum-likelihood value under the log link (under the identity link the maximum is not unique), so the Laplace fit now returns `converged = false`. The estimates, the finite `loglik` and the existing warning do not change. Data with at least one non-zero observed count keep the verdict they had. A fit that actually runs AGHQ still reports the AGHQ optimiser's own flag.
- **Side effect on bootstrap intervals of Poisson fits to very sparse data (refs #1422).** `confint(fit, Y; method = :bootstrap)` on a Laplace fit uses converged refits only, so a
  simulated replicate in which every count is zero is now dropped.
  `confint_lv_effects(...; method = :bootstrap)` does not check the flag and does not change. For very sparse data the interval can move and `n_converged` can be smaller. Example: one species, 20 sites, one non-zero count, 200 replicates; 182 replicates are used instead of 200 and the lower bound of the intercept goes from -15.08 to -10.39. Intervals do not change when every replicate has a non-zero count.
- **`select_lv` stops with an error on an all-zero Poisson response (refs #1422).** On the default route it used to return `K = 1`. No such fit is reported as converged now, so
  there is no `K` to choose, and the error says that every observed count is zero. With `aghq`
  or `row_eff` the fits keep their own flag, and `select_lv` can still return a `K`. `fit_gllvm` with `K` left out goes through `select_lv` and stops with the same error; with an explicit `K` it still returns a fit.
- **Identity-link Laplace fits: means above 30 are no longer capped.** The Laplace kernels in `src/families/laplace.jl` (`_laplace_mode_logpost`, `_laplace_mode`, `laplace_loglik_site`) clamped the linear predictor to [-30, 30] for every link. Under the identity link the predictor is the mean, so `fit_poisson_gllvm(Y; K, link = IdentityLink())` fitted every trait with a mean above 30 against a mean of 30 and returned a wrong logLik, loadings near zero and `converged = true`. The kernels are family-generic, so Gamma, NB2, NB1, Tweedie and GP-1 fits with `link = IdentityLink()`, and `fit_gllvm` and the row-effect fitters on top of them, were capped the same way. The kernels now use the link-aware `_clamp_eta(link, η)` added for #1154; the parametric-bootstrap count simulator in `src/confint_family.jl` (`_glm_simulate_counts`) does the same. Every other link keeps the ±30 overflow guard, so those fits are unchanged. `test/auto/test_poisson_identity_eta_clamp_f824.jl` pins the zero-loading closed form (Poisson, Gamma, NB2), the Poisson K = 1 marginal against direct quadrature, and recovery at means 12 to 80.
- **`select_lv`: `:aic`, `:bic` and `:bic_sites` on complete Poisson counts now work when the combined covariance of the counts is singular.**
  This happens, for example, with crossed groups such as site by year, or when
  several measurements share the same groups in every source. Rounding can then
  make a zero eigenvalue slightly negative, and the fit used to stop with "initial
  Laplace likelihood is unavailable". Blocked cross-validation already accepted
  this case. Such candidates can now be fitted, so a winner can appear or change.
  A comparison can take minutes, and some candidates may not converge; check the
  comparison table before relying on the chosen ranks. A covariance with a clearly
  negative eigenvalue is still refused.
- **`predict` and `residuals` of `NBFit`, `NB1Fit`, `GP1Fit`, `BetaFit` and `GammaFit` take `mask` and read `missing` cells of `Y` as unobserved (refs #1971).**
  Before, `getLV` took a `mask` but `predict` and `residuals` did not (a `MethodError`), and `predict(fit, Y)` read the placeholder stored in a masked cell as data, which moved the latent scores. The mask is passed on to `getLV` and is derived from the `missing` cells of `Y` when you do not give one. `residuals` returns `NaN` at unobserved cells; `predict` still returns a fitted value at every cell. A `mask` that marks a `missing` cell as observed gives an `ArgumentError`. With a complete `Y` and no `mask` the numbers are unchanged. `getLV` also takes `missing` cells for `GammaFit` (refs #1483); for the other four fits it still needs `mask` and a `Y` without `missing`.
- **Post-fit methods of a Laplace Poisson fit: a `mask` cannot mark a `missing` cell observed.** `getLV`, `predict` and `residuals` on a `PoissonFit` took an explicit `mask` that marks a `missing` cell of `Y` as observed and read that cell as a count of 0, so the site score and prediction were those of different data (a score of 0.114 where 0.045 is right), with no message. They now raise the `ArgumentError` the fitter raises for the same mask, naming the first such cell; `confint` raises it in place of its objective-mismatch error. Masks that leave the missing cells unobserved, and calls with no mask, are unchanged.
- **`getLV` and `predict` on a Binomial or Gamma Laplace fit take a `Y` with `missing` cells (refs #1483).** The `missing` cells are left out of the latent-mode search, as for Poisson, so the training matrix of a fit with missing data can be passed back. Before, Binomial stopped with "requires integer-valued responses" and Gamma with a `MethodError`. `predict` on a Gamma fit now takes `mask`. `residuals` still refuses `missing` for a Binomial Laplace fit, and `ordination_uncertainty` refuses it for both; a Binomial fit made with `aghq` takes it in both functions, as before. For `residuals` of a Gamma fit see the entry for refs #1971.
- **`getLV` / `predict` on row-effect, random-row, species-covariate, fourth-corner, constrained-ordination and quadratic fits: a response outside the family support is now an `ArgumentError`.** These methods compute conditional modes given `Y` with a mode search that has no error path. A NaN cell left the whole site at `z = 0` with no error, and a Binomial count above the trial count (what omitting `N` gives after an `N > 1` fit) returned a finite, wrong ordination. Both are refused with a message naming the cell; a trial matrix without the rows of `Y`, or with fewer columns, is a `DimensionMismatch` (extra columns are ignored, as before). The row-effect, species-covariate and fourth-corner methods take `mask` and read `missing` cells as unobserved, and those cells are not checked. The random-row, constrained-ordination and quadratic methods take no `mask`: at a cell that was masked in the fit, put a valid value, which is then used as an observed response. The quadratic methods check a Binomial response against the trial counts stored in the fit or passed as `N`. Valid calls are unchanged.
- **`getLV` and `predict` refuse a `mask`, trial count `N` or design `X` of the wrong size (refs #1219).**
  An array smaller than `Y` was read past its end and a larger one was used in part, with no message. They
  now throw a `DimensionMismatch` that names both sizes. The `mask` check covers the Poisson, Binomial, NB,
  Beta, Gamma and zero-truncated count fits; `N` is checked for Binomial and covariate fits, and `X` for
  covariate fits. `N` on a Poisson fit is still ignored.
- **Two-part post-fit methods refuse out-of-support `Y` (refs #1548).** `predict`, `fitted` and `residuals` called with a data matrix on a delta-lognormal, hurdle-Poisson, delta-gamma, hurdle-NB, ZIP or ZINB fit used to accept a value the fitter rejects (a negative value, NaN or Inf, for example `-0.25` for delta-lognormal or `-1` for hurdle-Poisson) and returned finite numbers that scored it as a zero. They now throw an `ArgumentError` that names the value and its index, with the same support rule as the fitter. Valid data gives the same output as before.
- **Poisson and NB2 post-fit methods accept whole-number `Float64` counts (refs #1442, #1443).** The fitters already took a `Float64` matrix of whole numbers, but `getLV`, `predict`, `fitted` and `residuals` then refused the same matrix: `PoissonFit` with an `ArgumentError`, `NBFit` with a `MethodError`. They now apply the same rule as the binomial methods, and a fractional or negative entry in a `Float64` matrix without a `mask` gives an `ArgumentError`. A whole number too large for `Int` (for example `1e20`) at an observed cell gives an `ArgumentError` that names the cell. Results for integer matrices are unchanged. NB1, GP-1 and ordinal fits still need an integer matrix.
- **`predict` docstrings now say where the response scale clamps η to [-30, 30] (documentation only).** Twenty `predict` methods (Exponential, Tweedie, `GllvmCovFit`, SPDE latent, row effect, row random, constrained ordination, fourth corner, RRR, species covariates, quadratic, grouped NB2, Beta-binomial, COM-Poisson, ordered Beta) compute the response from η clamped to [-30, 30] (with the identity link the repaired methods do not clamp, and their docstrings say so); gllvmTMB returns the unclamped inverse link, so the two differ only when |η| > 30. Behaviour is unchanged. The other `predict` methods in `src/postfit.jl` (Binomial, Poisson, NB2, NB1, GP1, Beta, Gamma, the two-part and zero-inflated fits) do not clamp the returned response and are not edited.
- **`predict_missing(fit, Y)` now returns the `missing` cells of `Y` when no `mask` is given.** It used to build its cell list from the `mask` keyword alone, so a fit made from a `Y` with `missing` entries got a zero-row result, although the fitters and `predict` both read `missing` as unobserved. A `mask` that marks a `missing` cell as observed is refused with an `ArgumentError`, as in the fitters; that cell used to be left out silently. A complete `Y` with no mask still gives zero rows.
- **`predict(fit, X)` with a design but no responses gives a clear error on fits that
  cannot predict new sites (refs #1192).** NB2, NB1 and beta-binomial grouped-dispersion,
  species-specific, zero-inflated, constrained-ordination and fourth-corner covariate
  fits, and Gaussian fits with a design, now throw an `ArgumentError` that names the fit types that
  can predict from a design alone and, where one exists, the call for predictions at the
  observed sites. Before, the call failed with a `MethodError`. The page "Working with a
  fit" lists the fits that support new-site prediction. No working call changes.
- **`predictive_check`: p-values no longer depend on the element type of `y`.** The observed statistic was computed in the element type of the response, so for a `Float32` response the mean was accumulated in single precision (`79.41999816894531` where the `Float64` simulated draws give exactly `79.42`). Exact ties between the observed and a simulated statistic, which count on both sides of the two-sided p-value, were broken, and `predictive_check(fit, Float32.(Y))` returned p-values up to 0.25 away from `predictive_check(fit, Y)` for the same fit and seed (19 of 20 seeds differed on a binomial fit with `nsim = 50`). The statistic of a response row that is neither `Float64` nor integer is now taken on its `Float64` values, in the masked and unmasked paths. Integer and `Float64` responses are read as before.
- **`predictive_check(fit, y)` reads the `missing` cells of `y` as unobserved when no `mask` is given.** The call used to stop with a raw `TypeError: non-boolean (Missing) used in boolean context`; it now gives the result of `predictive_check(fit, y; mask = observed_mask(y))`. A `mask` that marks a `missing` cell as observed is an `ArgumentError`, as in the fitters.
- **Malformed prior tables, unique-variance priors and sparse precision matrices stop with a named error.** Blank or
  non-text names, a matrix or string given as names, a `loading_ridge` of `NaN` or `-Inf`, a non-finite Gamma rate and
  corrupt sparse storage are refused, where some gave an obscure failure or a silent wrong value. With a Gaussian prior
  table, `response_names` must now be a vector or tuple of strings or symbols: a generator, which used to be accepted,
  is refused.
- **`profile_ci_derived`: the interval no longer depends on the units of the quantity or on how small its standard error is.**
  The constrained refits used a penalty of fixed weight `1e6`, the search a first step of at least `0.01` and the bisection an
  absolute width of `1e-4`. For a quantity that carries the units of the data (`profile_ci_total_variance`,
  `loading_profile_exploratory`, `loading_ci(method = :profile)`) the same data multiplied by `1e-3` gave a loading interval of
  about `[-35, 31]` (in units of the scale) where `[0.76, 0.98]` is right, and multiplied by `1e3` a total-variance interval of
  `[1.354, 1.401]` where `[1.139, 1.684]` is right; a communality fitted to many sites was too wide. The schedule is now divided
  by the squared distance of a target more than 1 from the estimate, a refit that misses its target by more than 1% of that
  distance is tightened by multiplier updates (in coordinates whitened by the observed information when it is positive definite),
  the first step is at most four Wald standard errors, and the bisection width is relative to the distance of the bound from the
  estimate. Refits that already met the 1% tolerance, and bounds between 0.05 and 10 from the estimate, are computed as before.
  When the search of a quantity with a natural edge (a phylogenetic signal close to 1) runs past the edge without a bound inside
  it, the range between the estimate and the edge is now searched too, so a bound just below 1 is reported instead of 1 or `NaN`.
- **`profile_ci`: the interval no longer depends on the units of a covariate or of the response.** The first step of the bracket walk had an absolute floor of 1e-3 and the root finder stopped at a bracket narrower than 1e-4, both on the working scale of the parameter. For a parameter whose standard error is far below 1e-4 (a coefficient of a covariate in large units, a loading when `y` is in small units) the bound returned was the midpoint of a bracket still many standard errors wide: with one covariate multiplied by 1e3 the 95% interval for its coefficient was 20% too narrow, at 1e4 three times too wide and at 1e5 about thirty times too wide, each with `method = :profile`. The step is now the Wald step itself and the x tolerance is capped at 1e-3 of it; for a step of 0.1 or more the tolerance is the previous 1e-4. `confint(...; method = :profile)` on a Gaussian fit without a retained record and the trace of `tmbprofile_wrapper` use the same rule. `grid_extent = NaN` no longer returns `(NaN, NaN, :failed)`.
- **`profile_ci`: Gaussian loading intervals no longer depend on the units of `y` (refs #2115).** Constrained refits of a Gaussian `GllvmFit` stopped on a relative change of the negative log-likelihood and on a raw gradient. Both depend on the units of `y`, so a refit with `y` in large units could stop short of its minimum: the deviance came out too large and the bound landed too close to the estimate, still labelled `method = :profile`. On the issue fixture, multiplying `y` by 1e3 pulled the `Lambda_B[3,2]` upper bound from 2.20 Wald SE to 1.04. The relative objective test is now off, matching `fit_gaussian_gllvm`, and a stop that still has log-likelihood to gain is continued in curvature-scaled coordinates. Distances from the estimate to each loading bound, in Wald SE units, now match across `y`, `1e-3 .* y` and `1e3 .* y`.
- **`profile_ci_variance`: `level` must be in (0, 1).** `level = 0` or `1` used to return a meaningless interval without an error (`level = 1` gave an upper bound near 1.3e8), and `level = 1.5`, `-0.1` or `NaN` failed inside Distributions with a `DomainError` or an unrelated message. It now throws an `ArgumentError` that names the bad value. Valid levels give the same interval as before. `test/auto/test_profile_ci_variance_level_1213.jl` covers it.
- **`profile_cross_rho_ci`: a bound needs a pair of grid points that brackets the threshold (refs #1799).** When the best grid point was itself above the threshold (a coarse or flat profile), the function extrapolated through it and returned a lower bound above the estimate and an upper bound below it, both flagged as bounded; equal neighbouring values gave a bound of -1. A crossing now needs an inner point at or below the threshold and an outer point at or above it, as in gllvmTMB's `profile_cross_rho_ci()`, and equal ordinates return the inner point. A side with no bracket returns its grid edge with `*_bounded = false`. Profiles whose best point is below the threshold give the same result as before.
- **`profile_curve_targets`: an integer target outside the term list raises `ArgumentError`, before any curve is run.** A target of `0`, or one past the last packed term, indexed the term names directly and raised `BoundsError`, and only after the curves of the targets before it had been computed. A target that is neither an integer nor a name (for example `1.0`) raised `MethodError`. Every target is now resolved first.
- **Family `confint(...; method = :profile)`: step and tolerances on the parameter's own scale (row Q-F2-5).** The family profile route kept the absolute first-step floor (1e-3) and the root finder's absolute x tolerance (1e-4) that `profile_ci` dropped in the same PR. For a coefficient of a covariate in large units the upper end of the interval came out 12% closer to the estimate than the same problem in unit-scale covariate units (a zero-inflated Poisson fit with the covariate multiplied by 1e3). The route now uses the same step and tolerance rule as `profile_ci`. At ordinary scales the step and tolerances are the previous constants. The `phylo_*_xlv` profile routes are not changed here; see the PR text. `test/auto/test_profconst_1215.jl` pins the route on a stub objective with an SE from 1 down to 1e-7.
- **`profile_ci` (Gaussian `GllvmFit`): the interval of a loading, or of `sigma_phy[t]`, stays on the fitted sign branch.** Every constrained refit now starts from the solution at the nearest point already solved on that side (the fitted values for the first step), in the bracket walk and in the root search, so the search can no longer move to the sign-flipped column. Before, a bound could be the mirror image of the other bound, found after a refit landed on the flipped column and returned with `method = :profile`: with K = 3, p = 7, n = 30 and a loading estimated at -0.14 the interval was (-0.425, 0.425), and on the fitted branch it is (-0.425, 0.181). The trace of `tmbprofile_wrapper`, `profile_curve_targets` and `profile_phylo_signal` takes the same walk and ends just past each bound, which is now one of its points. Fits with a mask, an offset or `aghq` use another route, which is not changed. Intervals of healthy fits do not change beyond the accuracy of the root search, which is now finer (for small data sets the deviance at a bound is within about 1e-5 of the cutoff, before 1e-3). An interval that reaches zero means the sign of that loading is not determined.
- **`extract_proportions(::GllvmFit)` counts `σ_eps²` in the default denominator (Shinichi, 15 Dec 2026).** The default (`component = :shared`, `level = :unit`) now divides by the tier total plus the Gaussian observation variance `σ_eps²`, the `residual` component that gllvmTMB 0.9.0 reports, instead of returning `1.0` for every trait on a fit with no diagonal or W tier. For such a fit it equals `level = :total`. A fit with `has_diag = true` and `K_W == 0` is unchanged, because its identified unit denominator `sigma_y_site(fit)` already contains `σ_eps²`. The docstring line saying R never counts `σ_eps²` and the matching paragraph in `docs/src/postfit-extractors.md` are corrected. `extract_communality` and `extract_correlations` are unchanged.
- **`fit_quadratic_gllvm(...; link = IdentityLink())`: means above 30 are no longer capped at 30 (refs #1154).** The per-site mode search and the site Laplace value clamped the linear predictor to [-30, 30] whatever the link, so an identity-link fit to counts with means of 60 to 80 returned `converged = true` at a log-likelihood of -17140 (the log-link fit of the same data reaches -2667). They now use the link-aware clamp; `predict` on the response scale returns those means too; it capped them at 30. Log and logit links are unchanged.
- **`fit_quadratic_gllvm`: the per-site mode search is damped and reports convergence (refs #1244).** The search took undamped Gauss–Newton steps and returned whatever point it held after `maxiter`; with the quadratic predictor it could cycle or run away (z near 7e4 on a 6-species Poisson site), and the site's Laplace value was then finite and wrong (-2.7e9 against -15.87 by quadrature). Fits stopped below the linear fit they nest with `converged = true`. The search now takes Newton steps on the full curvature with backtracking, and `quadratic_loglik_site` returns `-Inf` at a site whose mode is not certified. The Poisson cell of #1244 goes from -3806.43 to -3777.55 (linear fit: -3782.96). Quadratic fits can change: values that came from a non-stationary point are replaced.
- **`fit_quadratic_gllvm`: a site the mode search cannot certify gets a second search that follows negative curvature (refs #1244).** Where the curvature of the site objective is not positive definite, the search steps with the Gauss-Newton matrix. Near a saddle that step is tiny: at two NB2 sites with two factors the search needed 117 and 134 steps, stopped at its limit of 100, and `quadratic_loglik_site` returned `-Inf` at parameter values where a mode exists. Such a site now gets a second search from the origin whose step comes from the eigen decomposition of the curvature matrix (the Newton step where an eigenvalue is positive, the same length uphill where it is negative, at most 1 per direction); it certifies the two sites in 9 and 8 steps. A stationary point where the curvature is not positive definite is certified only if the search cannot leave it: before, a local minimum could be certified (a symmetric Poisson site returned -23.15 against -11.62 by quadrature). On 48000 simulated sites the number without a certified mode falls from 51 to 6.
  Quadratic fits can change, also fits that had converged without a warning: in simulation most of those moved by more than 0.0001 in log-likelihood, more of them up than down, and a few fell by tens of units. A higher value is not proof of a better fit, because the Laplace value can be far from the integral where the curvature is strong.
- **`fit_quadratic_gllvm(...; family = Beta())`: fewer sites without a value when species have a narrow tolerance (refs #1244).** The Beta mean was held at 1e-6 or more, which a species reaches about five tolerances from its optimum. There the log density was flat but its score was not, the mode search failed, and `quadratic_loglik_site` returned `-Inf` even at the parameters that made the data. The quadratic model now limits only the linear predictor (to 30 either way). Values and fits change where a species is that far from its optimum; sites beyond the limit of 30 can still have no value.
- **`fit_quadratic_gllvm`: a fit that ends below the linear fit it contains is no longer `converged` (refs #1244, #1610).**
  The check runs for Poisson, NB2, Gamma, Beta and binomial responses. It changes only the
  `converged` flag, not the estimates. A shortfall of up to `10 * g_tol` (0.0001 by default)
  counts as a tie. Each quadratic fit that stops normally now also runs one linear fit, whose
  own warnings are not shown; if that fit cannot be done, a warning says that the check was
  skipped. NB2 fits with a latent factor lose the flag often when the counts show no
  overdispersion: the search then stops up to about 0.05 log-likelihood units short.
- **`getLV` / `predict` on a `QuadraticFit` now use the Binomial trial counts (refs #1906).** Both methods took one trial per cell, so a Binomial `N = 10` quadratic fit returned scores far outside the true range and fitted probabilities off by up to 0.98. `QuadraticFit` stores `N` in a new last field (the 9-argument constructor still works), `fit_quadratic_gllvm` sets it, and both methods default to it. They also take an `N = nothing` keyword, and an explicit `N` wins. If `Y` has a different shape from the stored `N` and no `N` is passed, an `ArgumentError` asks for it. Non-Binomial and one-trial fits are unchanged.
- **R-style options on `confint`, `bootstrap_Sigma` and `confint_inspect` for Gaussian `GllvmFit` (refs #2080).** `confint(fit, y; r_defaults = true)` uses profile intervals unless a `method` is given. `bootstrap_Sigma(fit; r_compat = true)` returns the table of `bootstrap_Sigma_r` with R's defaults; `what` other than `:Sigma` needs it and is otherwise an error. `confint_inspect` takes `parm` before or after `y` and passes `grid_extent`, `max_expand`, `max_bisect`, `profile_iterations` and `profile_g_tol` to the profile; R's `ystep`, `ytol` and `parm_range` are refused by name. Calls without these options are unchanged.
- **R-style options on the extractors (refs #2081).** `getLoadings`, `extract_loadings` and `getLV` for Gaussian fits take `rotate = :none`, `:varimax` or `:promax` (or strings) and `level`. `extract_lv_effects` takes `r_defaults = true` (axis effects first, as in gllvmTMB) and returns an interval table when `method`, `Y` and `X_lv` are given. `extract_correlations` takes `tier`, including `:all`. `extract_proportions` on a `GllvmFit` takes `format = :long` or `:wide` for every variance component. All defaults are unchanged.
- **`fit_poisson_random_slope` and `fit_gaussian_random_slope` now check their inputs.** A NaN, Inf, fractional or negative count, and a NaN, Inf or `missing` entry in the slope design `Z`, are each an `ArgumentError` that names the entry. The Poisson fitter used to stop with a raw `InexactError` or return `loglik = -Inf, converged = false` with no message; the Gaussian fitter returned the same for a bad `Z` and reported a NaN response as LAPACK's "matrix contains Infs or NaNs".
- **`select_lv`: one table of accepted and refused combinations, shared with R.**
  The rank-selection guide lists the response families, source layouts and scores
  that named-source selection accepts in Julia and in the R package gllvmTMB, and
  marks each combination that is available in only one language. It states that the
  optional restarts (`gaussian_restarts`, `count_restarts`, `nb1_restarts`) are off
  by default, that the default can pick a different rank from R on the shared count
  examples and can withhold a winner on simulated Gaussian data, and how far
  the second-mask comparisons reach. The table also records that R takes
  COM-Poisson blocked CV for two fixed kernels at one
  grouping, while Julia needs a kernel source plus an identity group source.
- **`rank_sum_z`: tie-corrected variance, as R's `wilcox.test(correct = FALSE)`.** Ties were ranked by midrank but divided by the untied standard deviation, so |z| was too small whenever values tied (`a = [1,1,1,2,2,3]`, `b = [2,3,3,3,4,4,4]`: -2.500, now -2.579). Data without ties give the same value as before.
- **`fit_gaussian_reml` checks the fixed-effect design.** A design whose columns were not linearly independent (a duplicated or rescaled column, a covariate plus the intercept, an all-zero column, a second constant column) ended in a raw `PosDefException` from the REML log-determinant or a raw `SingularException` from the OLS start. A saturated design, with as many coefficients as responses (`q = p*n`), leaves no error contrasts: the restricted likelihood is the constant 0, and the fit returned `reml_loglik = 0.0` with `converged = true`. The fitter now refuses both up front with an `ArgumentError` that gives the rank found or the two counts, and reports a non-finite `X` in its own words. Full-rank designs and `q = 0` fit as before. `test/test_reml.jl` covers each case.
- **`fit_gaussian_reml`: no more false convergence when the residual SD is small.** When the residual SD was small beside the loadings, the first step of the search could leave the region where the REML criterion can be computed. The fit then stopped near its start and reported `converged = true`. In 288 simulated data sets this happened in 0 of 96 with a residual SD of 1, 50 of 96 with 0.1 and 64 of 96 with 0.01; the restricted log-likelihood was too low by more than 0.001 in each. The search now uses the HagerZhang line search and reached the best known answer in all 288. A search that stops early is now checked before it is reported as converged. Releases before the analytic gradient stopped with a `PosDefException` on such data. ML fits are unchanged.
- **`residuals(fit::GllvmFit, y)` on a `has_diag` / `K_W` Gaussian fit divides by the conditional SD of `y` given the latent scores (Q-F4-1, refs #792).** The scale is `sqrt(diag(Σ_y_site − ΛΛ'))`, the SD that `getLV` and `predict` condition on, instead of `σ_eps`. On a plain fit the two are equal (to 1e-12), so plain residuals do not move. With `has_diag = true` the old scale left the residual SD by trait at 0.84 to 1.69; it is now 0.83 to 0.99. This differs from gllvmTMB, which divides by `σ_eps` after putting the unit-level effects into the fitted mean. Not covered: Alt A (posterior mean of the unique effects in `predict`).
- **`residuals` for Poisson and Binomial Laplace fits returns `NaN` at every unobserved cell (refs #1151).** A cell with `mask` false, a `missing` cell of `Y`, or (weighted Poisson fit) a zero-weight cell now gets `NaN` for every `type`, as R returns `NA` and as the AGHQ path already did. Before, the Laplace path returned a finite residual computed from the placeholder stored in `Y` there, which moved with that placeholder. A sum or mean over residuals must now skip `NaN` (for example `sum(abs2, filter(!isnan, r))`), otherwise it is `NaN` itself. Observed cells keep their values, and with a fixed `rng` the Dunn-Smyth stream is the same as before. `residuals(::BinomialFit, Y)` now also accepts `missing` in `Y` on the Laplace path.
- **`predict`, `fitted` and `residuals` on Poisson and binomial fits refuse impossible responses
  (refs #1513).** A negative count, or more successes than trials, gave finite fitted values with
  no meaning. For a binomial fit made with trial counts this includes a call without `N`; the
  message says to pass it. Unobserved cells are not checked.
- **`predict` on a row-effect fit needs as many sites as the fit (refs #1572).** A `Y` with one
  site was spread over all sites of the fit. It is now a `DimensionMismatch`.
- **`extract_proportions`: an unknown `level` for the shared component is refused (refs #1813).**
  Any level other than `:total` was read as `:unit`, with no message. The levels are `:unit` (or
  `:B`) and `:total`.
- **`extract_coevolution_modules` checks its matrix and trait numbers (refs #1950).** A matrix that
  is not symmetric gave results with no message. It is now an `ArgumentError`, as are a matrix
  that is not finite, an empty trait list and a trait number outside the matrix.
- **A `NaN` or `Inf` in `X_lv` is refused by the Gaussian fit (refs #1654).** The fit came back with
  `logLik = -Inf`. The message now names the first bad cell.
- **A Gaussian fit made with a finite `loading_ridge` gives no interval, Wald included (refs #1991).** `fit_gaussian_gllvm(y; K = 1, loading_ridge = 0.3)` now records the ridge in `fit.pars.loading_ridge`. It is a penalised (MAP) estimate, but `confint` took the Hessian of the unpenalised likelihood at it and reported `pd_hessian = true`, `profile_ci` profiled the unpenalised likelihood, and the bootstrap refits dropped the ridge. `confint`, `vcov`, `standard_errors`, `profile_ci`, `tmbprofile_wrapper`, `bootstrap_ci`, `loading_ci`, the `*_wald_ci` functions, `loading_profile`, `flag_unreliable_loadings` and the parameter part of `ordination_uncertainty` now throw an `ArgumentError` naming `loading_ridge`, as `BinomialFit` already does. Point estimates and fits without a ridge are unchanged. A `lambda_constraint` fit with a pinned value is refitted without the ridge, so it keeps its intervals.
- **`rotate_loadings` and `extract_rotated_loadings_table`: new `X = nothing` keyword for fits with fixed effects.** On a `fit_gaussian_gllvm(y; K, X = X)` fit both functions stopped with the `getLV` error about fixed effects and had no way to supply `X`. The keyword is forwarded to `getLV(fit, Y; X = X, rotate = false)` for the scores; the rotated loadings do not depend on it. Without `X` the same error is raised, and fits without fixed effects give identical results.
- **`rotate_loadings` and `extract_rotated_loadings_table` now accept the one-part non-Gaussian fits (Q-F5P2-3).** `PoissonFit`, `NBFit`, `BinomialFit`, `GammaFit`, `BetaFit` and `OrdinalFit` gave a `MethodError`; gllvmTMB returns the rotated table for every family. The rotation uses the fit loadings and `getLV(fit, Y; rotate = false)`, as for `GllvmFit`; `loading_scale = :standardized` divides each trait row by `sqrt.(diag(sigma_y_site(fit, Y)))`. Same keywords and `level = :unit` scope as the Gaussian method.
- **`residuals(fit, Y)` now works for `RowEffectFit` and `RowRandomFit` (refs #1149).** The fits with a community row effect, fixed (`fit_roweffect_gllvm`) or random (`fit_row_random_gllvm`), had `predict` and `getLV` but `residuals` raised `MethodError`. The fitted mean is the one `predict` returns (`eta = beta + rho_s + Lambda z` at the Laplace mode of each site), and each cell uses the formula of the single-family fit of the fit's family (`PoissonFit`, `BinomialFit`, `NBFit`, `GammaFit`, `BetaFit`) with the fit's one dispersion: `type = :dunnsmyth` (default) draws `u` uniformly on `[F(y - 1), F(y)]` for a count or binomial fit and uses `u = F(y)` for a Gamma or Beta fit; `type = :pearson` returns `(y - E[y]) / sqrt(Var[y])`. Keywords `rng` and `N` (trial counts). A response outside the family's support is an `ArgumentError`, and so is a family other than these five. Checked against gllvmTMB `residuals(type = "randomized_quantile")` for Poisson on one simulated data set (6 traits, 50 units, one latent factor), with a fixed row effect (`value ~ 0 + trait + site + latent(...)`) and a random one (`(1 | unit)`): at gllvmTMB's estimates both ends of every cell's CDF interval agree to about 1e-10, and from Julia's own fit to about 1e-5 (logLik within 1e-8). Not compared with R: NegativeBinomial, Binomial, Gamma and Beta row fits, whose single shared dispersion gllvmTMB does not fit; those are checked against the family CDF and variance at the fit's own fitted means. New methods only; no existing result changes.
- **`fit_roweffect_gllvm` (`fit_gllvm(...; row_eff = :fixed)`) now stops with an `ArgumentError` when a site has no observed cell.** The row effect of such a site cannot be estimated; the fit used to return `converged = true` and count it in `dof`, so AIC was 2 too high per empty site. Drop the empty columns. This covers the fixed row-effect route only (refs #1369).
- **`fit_roweffect_gllvm` and `fit_row_random_gllvm` refuse `NB1()` before optimisation (refs #1238).** These routes used to run the full fit and then fail building `RowEffectFit` / `RowRandomFit` with `MethodError: Cannot convert NB1 to Distribution`. They now throw an `ArgumentError` naming the five supported family markers. The response-support check still runs first, so an out-of-support cell still names `Y[t, i]`.
- **`fit_rrr_gllvm(...; link = IdentityLink())`: means above 30 are no longer capped at 30 (refs #1154).** `rrr_marginal_loglik` clamped the linear predictor to [-30, 30] whatever the link. Under the identity link the linear predictor is the mean, so a fit to counts with means of 65 to 80 returned `converged = true` at a log-likelihood near -20000 (about -2850 at the true means), with the loadings and reduced-rank coefficients left at their start. `predict(...; type = :response)` of the reduced-rank, row-effect, random-row, species-covariate, fourth-corner, constrained-ordination and quadratic fits had the same cap and returned 30 for every fitted mean above 30. Both now use the link-aware clamp; log and logit links are unchanged.
- **Laplace inner solve: `_safe_solve` rethrows `InterruptException`.** The bare
  `catch` that turns a singular inner Newton system into a graceful stop also
  swallowed a Ctrl-C that landed in that solve. The solve now passes it on. Other solve
  errors still return `nothing` as before.
- **R scaffold `gllvm_julia()`: NB1 with a row effect stops before any fit (refs #1271).** `gllvm_julia(family = "negative.binomial1", row.eff = "fixed"` or `"random")` mapped NB1 to the NB2 marker and dispatched to the row-effect fitters before the NB1 branch, so the request silently fitted NB2 and then died in a Julia `FieldError` while reading the dispersion. After the family is looked up, and before the link check or any fit, the call now stops with an R error that names the family and the option and says what to use: `row.eff = "none"` with NB1, or `family = "negative.binomial"` (NB2) to keep the row effect. NB1 without a row effect and every other family are unchanged. Draft PR #1261 refuses `NB1()` with a row effect on the Julia side; this scaffold path never passes that marker, so the R stop is needed in addition. `test/auto/test_gllvm_julia_nb1_roweff_guard_1271.jl` pins the message and the pre-fit placement.
- **`latent_score_sd` for the Poisson, NB2, binomial, Gamma and Beta fits takes `rotate` (default `true`), in the same basis as `getLV` (Q-F5P2-2).** The SDs are `sqrt.(diag(R' * A_s^-1 * R))` with `R = rotation(fit)`, as the Gaussian method already did. Before, these five methods always returned the SDs of the unrotated axes while `getLV(fit, Y)` rotates by default, so for K >= 2 the two defaults described different axes. Pass `rotate = false` for the old numbers (pair them with `getLV(...; rotate = false)`). K = 1 is unchanged.
- **`select_lv` can still choose a fit that ended at a limit of the model (refs #736, #1284, #1464).** Such fits now say `converged = false`: a trait without residual variance, a species with only zeros in a ZIP, ZINB or hurdle Poisson fit, a Beta-binomial precision when every trial count is one, or an NB2 size the data cannot estimate (ZINB, hurdle NB2 and row-effect fits, refs #2046, #2020). Their log-likelihoods can be compared like any other, so they stay candidates and the choice of `K` is as before. This also holds for `fit_gllvm` without `K`. The chosen fit then has `converged = false`, the `conv` column shows `FALSE`, and the entry in `attempts` says why. A fit whose search failed still cannot be chosen. Neither can a fit whose log-likelihood has no upper bound, for example with `pervar = true` and a trait that has the same value at every site; `select_lv` stops with an error if no other fit is left, so leave that trait out first.
- **`select_lv`: `weights` raises an `ArgumentError` at once (refs #2043).** It used to fit K = 1 and then stop with the `aic` error for weighted fits, which does not say what to change. The message now says that weights are not supported when `select_lv` chooses K, and to call `fit_gllvm` with a chosen `K` instead.
- **Printing a fit with latent-score predictors (`X_lv`) also shows the effect of each predictor on each trait (refs #1713).** The table has one row per trait and the numbers of `extract_lv_effects(fit)`, with the trait intercepts beside them where the fit has them (an ordinal fit has cut points instead, and a Gaussian fit without an intercept has none).
  The fit and the compact one-line form are unchanged.
- **`simulate(fit::GllvmCovFit, X; N)` checks the trial counts of a Binomial fit.** `N` must hold finite non-negative integers (integer-valued floats are accepted), else an `ArgumentError` naming `N`. A wrongly shaped `N`, including the full training `N` passed with only some of the sites in `X`, raises `DimensionMismatch`. Draws for valid input are unchanged.
- **`simulate`: an `offset` keyword for offset fits, and `LognormalFit` stores its offset (refs #1785).**
  `simulate` for `NBFit`, `GammaFit`, `BetaFit`, `ExponentialFit`, `DeltaLogNormalFit`, `DeltaGammaFit`, `LognormalFit` and the Laplace `BinomialFit` takes `offset = O`, a `p × n` matrix for the `n` being simulated (wrong shape: `DimensionMismatch`; non-finite: `ArgumentError`). With no keyword the stored training offset is used at the training site count, and any other `n` on an offset fit is refused with a message that asks for `offset`. `LognormalFit` gains a last field `offset` (the 8-argument constructor still works), so a Lognormal fit made with an offset no longer simulates as if the offset were zero. Fits made without an offset simulate exactly as before.
- **`simulate` on a Laplace `PoissonFit` draws with the stored training offset (refs #1525).** It drew as if the offset were zero, so `simulate` and `predictive_check` disagreed with `predict`. At the training site count the stored offset is now used, and a constant one at any `n`; otherwise `offset` is needed, and the keyword is accepted on these fits. A stored non-zero offset that is non-finite at masked cells is refused. Fits without an offset draw exactly as before.
- **`simulate_unit_trait` refuses a `psi_B` or `psi_W` that is negative or not finite.** A negative entry was drawn as variance 0 while `truth` reported the negative value. With the default output, a negative `psi_W` made positive by `sigma2_eps` (for example -0.3 with 0.5) drew correct data and now stops too. The same finite check applies with `r_compat = true`, where `Inf` was accepted.
- **`simulate_unit_trait`: new keyword `r_compat` (refs #1649).** With `r_compat = true` the function
  follows gllvmTMB's `simulate_unit_trait`: intercepts are random when omitted, loadings and `psi` terms
  that are omitted are left out, the number of latent variables comes from the loading matrices, a single
  `psi` value is recycled over traits, and the result is a long table plus the true values, with `psi_W`
  kept apart from `sigma2_eps`. The default is `false`, and the default output for a fixed seed is unchanged.
- **`simulate`: `X_lv` given to a fit made without `X_lv` raises `ArgumentError`.** For a Laplace `PoissonFit`, `NBFit`, `GammaFit`, `BetaFit`, `BinomialFit` or `OrdinalFit` made without `X_lv`, `simulate(fit, n; X_lv = M)` returned ordinary draws and never read `M`, with no message; `predictive_check(fit, y; X_lv = M)` forwards it the same way. It now refuses with "this fit was not made with X_lv", as the AGHQ Poisson and Binomial routes already do. `predict` and `getLV` still accept the same `X_lv` on such a fit and ignore it. A call that passed an `X_lv` it did not need returned correct draws before and now stops: leave `X_lv` out.
- **`fit_gllvm` with `family = Normal()` refuses a 1 x 1 response.** One species at one site cannot carry a mean as well as latent factors. It now throws an `ArgumentError` that points to `fit_gaussian_gllvm`, with or without `X`. **Behaviour change:** before, such a call either failed with a raw `AssertionError` or returned a degenerate fit.
- **`fit_rrr_gllvm`, `fit_constrained_gllvm`, `fit_fourthcorner_gllvm`: the fit no longer depends on the units or origin of the site covariates (or the units of the species traits).** The three fitters ran L-BFGS with a finite-difference gradient over their covariate coefficients on the raw scale of the design. With a covariate recorded in large units the search stopped below the maximum: at `300 * (x + 5)` it ended `converged = false` 0.02 (reduced rank), 0.01 (constrained) and 4e-4 (fourth corner) log-likelihood units low, and at `1e5 * x` it reported `converged = true` 7.4, 4.1 and 16 units low (Poisson, p = 5, n = 120, K = 1). They now search on a centred and scaled copy of the design (`_standardise_site_design`; the species traits of the fourth-corner model are scaled only) and transform `β`, `B` and `C` back, an exact reparametrisation, so the coefficients are still reported for the design as supplied. A constant column is left as it is.
- **`slope_sd_ci`: checks `y`, `grouping` and `Z` against the fit, returns failed rows for a singular `Σ_b`, and reports an indefinite Hessian as non-PD.** A `grouping` shorter than `size(y, 2)` or a `Z` with extra rows used to give a finite, wrong interval flagged `pd_hessian = true`; the call now throws an `ArgumentError` starting `slope_sd_ci: ` when `size(y, 1)`, `length(grouping)`, `size(Z, 1)`, `size(Z, 2)` or the number of groups disagrees with the fit. A singular `fit.Σ_b` (a variance on its boundary) used to throw a raw `PosDefException`; it now returns one row per SD with `NaN` bounds, `pd_hessian = false` and `method = :failed`. The Hessian is inverted only when positive definite, as in the other transformed-Wald helpers, so a saddle point is `:failed` rather than a finite interval. Results for a valid converged fit are unchanged.
- **`gaussian_marginal_loglik_sparse_phy`: the docs now say the result is always `Float64`.** The file header said the value "is still returned in the input promoted eltype". It is not: the sparse solve runs in `Float64`, so `BigFloat` inputs are rounded on entry and a `Float64` comes back. The behaviour is unchanged; the header comment and the docstring now state it, and point to the dense `gaussian_marginal_loglik` for extended precision.
- **Sparse phylogeny entry points refuse a negative `σ²_phy`, a non-positive `σ²_eps` and a response with zero sites (decision Q-F14-1, Q-F14-4).** `gaussian_marginal_loglik_sparse_phy` and `build_sparse_phy_state` returned a finite number for `σ²_phy < 0` (for example -47.3 at `σ²_phy = -0.05`), and `build_node_perspecies` accepted `σ²_eps <= 0`. They now throw an `ArgumentError` that names the argument and the value; `σ²_phy = 0` stays legal. A `y` with `size(y, 2) == 0` returned `NaN` (the site mean is 0/0) in `gaussian_marginal_loglik` with a phylogenetic block, in `gaussian_marginal_loglik_sparse_phy`, in `gaussian_marginal_loglik_contrasts` and in `build_sparse_phy_state`; these four now throw an `ArgumentError`. The dense call without a phylogenetic block is unchanged. `test/auto/test_sparsephy_1215.jl` pins the messages.
- **`spatial_cov`: `coords`, `sill` and `nugget` must be finite.** `range` and `sill` were checked to be positive and `nugget` non-negative, but not finite. A `NaN` or `Inf` coordinate gave `NaN` covariances, and `sill = Inf` or `nugget = Inf` gave `Inf` entries, all returned as a matrix without an error. Each now throws an `ArgumentError`. Finite inputs give the same matrix as before. `test/auto/test_spatial_cov_finite_1213.jl` covers it.
- **`spde_fem`: a triangle index outside the node table is refused (refs #1385).** The assembly loop runs with bounds checks off, so an index larger than the number of nodes, or below 1, could read memory outside `nodes` instead of stopping. `spde_fem` now throws an `ArgumentError` that names the triangle row, the index and the node count. Valid meshes give the same matrices as before.
- **`spde_mesh_delaunay`: the mesh keeps the triangles along its outer edge, so spatial fits can change (refs #1221, #1340).**
  The helper triangle that starts the construction was too small, and some triangles on the convex hull of the
  points were lost. In a check on 36 simulated spatial data sets, the fit moved in 13, healthy fits included: the
  log-likelihood changed by between 9.8 units down and 1.5 units up. The two values belong to different meshes, so a
  lower one is not a worse fit. Very thin point sets (hull far longer than wide) can still lose or overlap triangles.
- **SPDE fits that run to the `κ → ∞` ridge are now reported `converged = false` (`fit_spde_gaussian`, `fit_spde_latent_gllvm`, `spatial_indep`, `spatial_scalar`).** On weak-signal data the optimiser can follow the ridge with `τκ²` fixed (independent node effects) until the precision is about to overflow, where the finite-difference gradient is zero, and the fit was returned as converged with, for example, `κ = 2.7e77`. When `κ̂` is above `1e3 / h` (`h` the shortest mesh edge), the fitted range is far below one mesh edge and neither `κ` nor `τ` is estimated: the numbers are kept, `converged` is `false`, and one warning names `κ`. The log-likelihood is the supremum along the ridge, so the mean structure is still usable; `κ`, `τ` and anything derived from them are not.
- **`confint_spde_latent` and `coef_table` on an `SPDELatentFit`: `Lambda` and `tau` get `NaN` standard errors and bounds (refs #1228).** Only the ratio `Lambda / tau` is identified, so the Hessian in all parameters is singular. Rounding alone decided whether `Lambda` and `tau` came back as `NaN`, with a standard error in the hundreds, or with one that looked usable: four simulated data sets of the same design gave 0.41, `NaN`, 511 and 0.34 for `tau`. The estimates stay in the table. The rows for `beta`, `kappa` and the dispersion now come from the information with `tau` held at its estimate, which does not change what these rows mean, and `pd_hessian` refers to that information.
- **`spde_latent_marginal_loglik`, `fit_spde_latent_gllvm`: the shapes of `N`, `β`, `Λ`, `A` and `Q` are checked.** The joint-Laplace kernel reads `N[t, s]` without a bounds check and broadcasts `β`, `Λ` and the weights against `Y`. A `p × 1` trial-count matrix was read past its end (garbage trial counts when bounds checks are off, a raw `BoundsError` when they are on); a length-1 `β` broadcast to a different model and returned a finite log-likelihood with no error; a one-row projector `A` stopped with an error that did not name the cause; and `fit_spde_latent_gllvm(N = 5)`, a vector `N` or a `p × 1` `N` stopped with a raw `BoundsError`. Each is now a `DimensionMismatch` naming the argument (`ArgumentError` for an `N` that is not a matrix). `spatial_latent` and `spatial_dep` get the checks through the fitter. Correct shapes give the same value as before. `test/auto/test_spde_latent_shapes_1214.jl` covers it.
- **`fit_spde_latent_gllvm`: zero responses no longer stop the fit for NB1, generalised Poisson and Tweedie.** The warm start takes `linkfun(link, y)` for a family without its own start rule, so a zero under the log link started at `-Inf`, the SVD of the start matrix received `NaN`, and the call stopped with a raw `ArgumentError: invalid argument #4 to LAPACK call`; the same data shifted away from zero fitted. A cell on the boundary of the link now starts at the smallest finite link-scale value of its trait. Cells that were finite are untouched, so fits that ran before start where they did. `spatial_latent` and `spatial_dep` get the fix through the fitter. `test/auto/test_spde_latent_zero_start_1214.jl` covers it.
- **`fit_spde_gaussian`, `spatial_indep`, `spatial_scalar`: a fit that leaves `κ` and `τ` at their start on the "no field" plateau is `converged = false`.** `κ_init = τ_init = 1` are absolute (a field variance of about 0.08). For a response with a standard deviation in the thousands the likelihood is flat in `(κ, τ)` at that start, so the optimiser fitted the mean and the nugget, left `κ = τ = 1` and stopped; the fit object said `converged = true` while the log-likelihood was tens of units below the optimum that `τ_init = 1 / sd(y)` reaches. The verdict is now `false` when every Matérn coordinate is within 1e-4 (log scale) of its start and the fitted field changes the log-likelihood by less than 1e-3. Estimates and `loglik` are unchanged; fits that move, and restarts at an optimum, keep `converged = true`. If a rescaled fit still reports no field, the data may contain no detectable spatial field. The start itself is not changed here. `test/auto/test_spde_no_field_start_1214.jl` covers it.
- **aic / bic of an SPDELatentFit no longer count tau as a free parameter (refs #1228).** The likelihood is invariant under (Lambda, tau) to (c Lambda, c tau), so the count is now p + rr_theta_len(p, K) + 1 (kappa) plus dispersion, matching gllvmTMB, which maps log_tau_spde off. aic is 2 lower and bic log(n) lower than before. confint_spde_latent is not changed.
- **SPDE fits (`fit_spde_latent_gllvm`, `spatial_latent`, `spatial_dep`, `fit_spde_gaussian`, `spatial_indep`, `spatial_scalar`): the default start no longer depends on the unit of the coordinates (#1220).** `κ` and `τ` started at 1 whatever the unit, so the same data could fit well in kilometres and stop far from the optimum in another unit: 152 log-likelihood units short, with `converged = true`, on a domain of size 0.001.
  When `κ_init` and `τ_init` are left out, `κ` now starts at `1 / extent` and `τ` at `extent^(α - 1)`, where `extent` is the largest side of the box around the mesh nodes and the sites. On a domain of extent 1 the start is the same as before; elsewhere fitted values can change. In `fit_spde_gaussian`, `spatial_indep` and `spatial_scalar`, `τ` instead starts where the field variance is half of `var(y)`, at the starting `κ`. A value you give is used as it is, and `κ_init = 1, τ_init = 1` gives the old start.
- **`fit_spde_gaussian`, `fit_spde_latent_gllvm`: `κ_init`, `τ_init` and `K` are checked.** A start of `0`, `Inf` or `NaN` for either Matérn scale put a non-finite value in the start vector, and the call returned a fit object with `loglik = -Inf` and no error; a negative start stopped with a raw `DomainError` from `log`, and `fit_spde_latent_gllvm(K = 0)` with a raw `MethodError`. Each now throws an `ArgumentError` naming the argument. `spatial_indep` already refused `0` and negative starts and now also refuses `Inf`; `spatial_latent` and `spatial_dep` get the checks through the fitter. Valid starts give the same fit as before. `test/auto/test_spde_start_validation_1214.jl` covers it.
- **`fit_spde_gaussian`, `spatial_indep`, `spatial_scalar`: the default start of `τ` now follows the units of the response (refs #1220).** `τ_init` now defaults to `nothing`: the start is the `τ` whose field variance is half of `var(y)` (`τ₀ = 1 / (κ₀ * sqrt(2π var(y)))`, `κ₀` the starting `κ`), the way the nugget starts at `0.5 var(y)`. Before, `τ_init = 1` was an absolute value, so a response with a large SD (for example `y * 1000`) ran to the `κ → ∞` ridge or never left the start, and was still reported converged. An explicit `τ_init` is still an absolute value. `fit_spde_latent_gllvm` is unchanged (its response is on the link scale). Fits whose response has SD near 1 start at a slightly different `τ`, so their iteration counts and optimiser paths can differ at optimiser-noise level.
- **`spde_projector`: a `tris` entry outside `1:N` is refused (refs #1807).** It indexed `nodes` with the
  entries of `tris` under `@inbounds`, with no check that they are node indices. It now throws an
  `ArgumentError` naming the first bad entry, and also checks that `nodes` is `N × 2`. `spde_fem`
  already refused such an entry. Valid meshes are unchanged.
- **Beta-binomial and ordered-beta start values are checked for shape (refs #1947).** A `β_init` or `Λ_init` of the wrong shape in `fit_beta_binomial_gllvm` and `fit_ordered_beta_gllvm` is now a `DimensionMismatch`; it used to shift the packed start vector, so the search started somewhere the caller did not ask for. A vector `φ_init` in the three beta-binomial fitters and `fit_ordered_beta_gllvm`, and a non-finite `c0_init` or `c1_init`, are now an `ArgumentError`. `c1_init = -Inf`, and on data with no ones `c1_init = Inf`, could still reach the default fit; both are refused now too. Valid starts and the default start are unchanged.
- **`spatial_cov`: integer coordinates no longer wrap around; `relatedness_cov` returns Float64 for a Float32 matrix.** `spatial_cov` subtracted two coordinate rows in the element type of `coords`. With unsigned integer coordinates (`UInt8`, `UInt16`, `UInt64`) a negative difference wrapped around (`0x01 - 0x05 == 0xfc`), and with `Int8` a difference beyond 127 did the same, so the covariance was wrong with no error: for six sites on a 9 by 9 grid and `range = 3`, entry `[1, 2]` was `3.2e-37` for `UInt8` and `0.0` for `UInt64` coordinates where the `Int64` and `Float64` value is `0.0904`. Integer and rational coordinates are now subtracted exactly and the difference is then converted to `Float64`, so `Int64` coordinates above 2^53 (time stamps in nanoseconds, for example) keep their differences. Other coordinates are converted to (at least) `Float64` first, which gives `Float32` coordinates double-precision distances. `relatedness_cov` kept the element type of a `Float32` matrix, so it returned `Symmetric{Float32}` where the docstring says `Float64`, rounded the `1e-6` jitter to `9.5e-7`, and lost it entirely beside a diagonal of 64 or more (a singular block then failed `cholesky`). It now works in `Float64`. `Float64` and `BigFloat` inputs give the same matrices as before, and so do `Int64` inputs unless a coordinate difference did not fit in `Int64`.
- **`fit_studentt_gllvm` with estimated degrees of freedom tries one more start (refs #1153).** The default start (`ν = 3`) could stop several log-likelihood units below the best fit and still report `converged = true`: on one 5 by 30 data set it gave -234.62 where gllvmTMB gives -228.19. The fitter now runs one more optimisation with every estimated `ν` reset to 10 and keeps it only if the likelihood improves. Fits with estimated `ν` take longer, and some will move to a higher log-likelihood. Fits with a fixed `ν` are unchanged.
- **`fit_gllvm(Y; family = StudentTFamily(...), disp_group = <vector>)`: a vector that puts several traits in one group is now an `ArgumentError`.** The Student-t route dropped the grouping vector and fitted one scale per trait, so `disp_group = [1, 1, 1, 2, 2, 2]` returned six scales, bit-identical to `disp_group = :species`, with no message. The other grouped families (NB2, NB1, Gamma, Beta, Tweedie) honour the vector; no Student-t fitter has grouped scales. A vector of distinct labels (one group per trait) still gives the per-trait fit.
- **Student-t fits with estimated degrees of freedom now have Wald standard errors (refs #1153).** `confint(fit, Y; method = :wald)` and `vcov(fit, Y)` refused any `StudentTFit` whose `ν` was estimated. They now return the intercepts, loadings and scales. `ν` has no reported standard error, and the call warns once to say so. A component with `ν > 1e6` is conditioned out of the Hessian because the likelihood is flat there. `method = :profile` and `method = :bootstrap` still throw `ArgumentError` when `ν` was estimated. The fit itself is unchanged by this entry.
- **`fit_studentt_gllvm`: a `link` other than `IdentityLink()` is an `ArgumentError` (refs #1864).** The Student-t location is unconstrained, the start values are on the identity scale, and no other link was ever validated, in line with gllvmTMB, which refuses `student(link = "log")`. A `LogLink()` call used to be accepted; with a scale per trait (the `fit_gllvm` default when `nu` is estimated) it could return `loglik = -Inf`, or a fit hundreds of log-likelihood units low with `converged = true`. With a shared scale it could also work; that call is refused too. The refusal comes before the responses are read. `test/auto/test_stsigma_1215.jl` covers it.
- **`fit_studentt_gllvm`: a scale that runs to zero with one site or on equal responses is no longer reported as converged (refs #1864).** With one site, with a constant response matrix, or when many responses in a trait are exactly equal (for example zeros), the Student-t likelihood can rise without limit as `σ` goes to 0. The search then stops at an arbitrary `σ`, often a tiny one, and the fit used to come back with `converged = true` and a `loglik` that is not a maximum (5 traits at one site, `nu = 4`, `K = 0`: `σ` = 1.6e-162, `loglik` = 1857.9). Such a fit now gives a warning that names the scale and the reason, and returns `converged = false`. With many equal responses, a larger fixed `nu`, such as `nu = 4`, can give the likelihood a maximum.
  A fit is reported when no response differs from its trait's value. It is also reported when the log-likelihood is higher by more than 0.5 with `σ` divided by e², when `σ` has shrunk onto many equal responses, or when a point that fits the equal responses exactly has a log-likelihood higher by more than 0.5 at `σ` divided by e²; in these three cases only if a new search from a smaller `σ` does not come back to the fit's `σ`. So a proper local maximum at an ordinary `σ`, as rating or rounded data can have, stays converged, although the likelihood can be higher at a `σ` near zero. A fit that is reported can have an ordinary `σ` too.
  The first of the three rules also reports a search that stopped at a `σ` far too large, which happens with gross outliers and a scale per trait, or with nearly noise-free data. Refitting with `β_init` and `Λ_init` from that fit and `σ_init` at half its `σ` can then find a higher likelihood. Estimates and `loglik` are returned as before.
  `fit_gllvm(Y; family = StudentTFamily(...))` uses the same fitter. A run-away fit without equal responses, for example with `K + 1` sites or fewer or data of exact low rank, can still say `converged = true`.
- **Student-t `simulate` and bootstrap intervals: locations beyond ±30 are no longer capped.** `simulate(fit::StudentTFit, n)` and the parametric-bootstrap simulator behind `confint(fit, Y; method = :bootstrap)` passed the linear predictor through the link-blind `_clamp_eta(η)`, which caps it at ±30. A Student-t fit uses the identity link, so the predictor is the location itself: draws for a trait fitted at location 50 were centred on 30. Both now use the link-aware `_clamp_eta(link, η)` that the fitter and the marginal already use (#1154). Fits whose locations lie inside [-30, 30] draw exactly as before. `test/auto/test_studentt_simulate_identity_clamp_f824.jl` pins location equivariance of both simulators.
- **Temporal routes: a named error in place of a raw `InexactError`.** An AR1 series whose occasions span 2^63 or more (for example occasions `1e19`, `2e19`, `3e19`) stopped with a raw `InexactError` in `fit_temporal_gllvm`, and so did a `forecast_temporal` occasion 2^63 or more after the first fitted one. Both now throw a `TemporalContractError` that says the gap or the forecast lag is too large. The size of the occasions themselves is not limited: integer Unix nanosecond stamps still fit, if they are far enough apart (occasions are read as `Float64`, which at that size holds only multiples of 256 ns). `profile_temporal` checks its step arguments: `ystep = 0` or `NaN` stopped with a raw `InexactError`, and a negative `ystep` or `ytol`, or `h = 0`, took no step and returned `missing` bounds; each is now an `ArgumentError`. `test/auto/test_temporal_inexact_1214.jl` covers it.
- **`tmbprofile_wrapper`: `estimate` is on the same scale as `lower` and `upper` (refs #1649).**
  For a log-SD term such as `"sigma_eps"` the estimate is now `exp` of the packed value,
  matching the back-transformed bounds; it was on the log scale. `theta` (the profile
  curve) stays on the working scale. Other terms are unchanged.
- **`tmbprofile_wrapper`: the trace of an intercept-design fit is no longer a single point, and `level` is validated.** On a fit from `fit_gllvm(Y; family = Normal(), K)` called without `X`, every constrained refit of the trace threw for want of the intercept design and was swallowed, so `theta` and `nll` held only the estimate while `lower` and `upper` (from `profile_ci`, which supplies the design) were correct. The wrapper now supplies the same design, so `profile_curve_targets` and `profile_phylo_signal` get it too. `level` outside (0, 1) raised a `DomainError` from the quantile (or an unrelated `ArgumentError` for `NaN`); it is now the same `ArgumentError` as in `profile_ci`.
- **`fit_truncated_nbinom2_gllvm_pertrait`: the Laplace breakdown guard of the shared-`r` fitter (decision Q-F11-2).** The per-trait fitter now takes `eigmin_floor` (default `GLLVModels.TRUNCNB2_LAPLACE_EIGMIN_FLOOR` = 0.1; `-Inf` disables it), applies it inside the objective, and reports a fit whose smallest site precision eigenvalue ends within 10% of the floor with `converged = false` and one warning. Before, such a fit could be reported converged at a Laplace value that is not a usable log-likelihood. Not covered: the moment-start retry of the shared-`r` fitter, which is not repeated here.
- **Binomial trial counts `N` and group ids accept whole-valued reals (refs #1861).** `fit_binomial_gllvm`, `fit_binomial_gllvm_va` and the Binomial `getLV` / `predict` / `residuals` / `latent_score_sd` accept `N` as a real matrix such as `Float64.(N)` and give the same fit as the Integer matrix. An observed cell must hold a finite whole number >= 0, else an `ArgumentError` names the first bad cell; `missing` or `NaN` at an unobserved cell (mask false or `missing` in `Y`) is ignored. The grouped-dispersion fitters (`fit_nb_gllvm_grouped`, Beta, Gamma, NB1, Tweedie and their `_cov` forms) accept `group = [1.0, 1.0, 2.0]` and `fit_gllvm(...; disp_group = Float64[...])` accepts whole-valued floats; a fractional or non-finite id is an `ArgumentError`. Not covered: the group ids of the beta-binomial fitters, `N` in `rotate_loadings` and `extract_rotated_loadings_table`, and `confint` of a Laplace fit, where `N` may be `Float64.(N)` but a `NaN` or `missing` count at an unobserved cell is still an error.
- **Zero-truncated NB1: `TruncatedNegBin1()` and `fit_truncated_nbinom1_gllvm` (refs #1649).** Experimental, shared `φ`, log link, `y ≥ 1`, matching the semantics of gllvmTMB's `truncated_nbinom1()` constructor, whose fitter still refuses it. Density, `P(Y = 0)` and mean are pinned to an R reference (`test/fixtures/truncated_nbinom1/`).
  `loglikelihood`, `dof`, `nobs`, `aic` and `bic` work on the fit; prediction, residuals, scores and intervals are not available yet.
- **Zero-truncated count fits keep their training offset and gain `getLV`, `predict` and `residuals` (refs #788).** `TruncatedPoissonFit`, `TruncatedNegBin2Fit` and `TruncatedNegBin2PerTraitFit` accepted `offset` at fit time but dropped it and had no post-fit methods. Each now stores the p x n training offset in a new last field `offset` (`nothing` when none was given; positional constructors without it still work and give `nothing`), and has `getLV`, `predict` and `residuals` with the same offset rules as `PoissonFit` / `NBFit`: the default call uses the stored offset, an explicit `offset =` overrides it, and a different-size `Y` without an `offset` is refused. `predict(...; type = :link)` is the untruncated linear predictor and `type = :response` (default) is `exp(eta)`, the untruncated mean, which is what gllvmTMB's `predict(type = "response")` returns for `truncated_poisson()` / `truncated_nbinom2()`; the new `type = :mean` is the zero-truncated mean `mu / (1 - P(0))`. `residuals` gives Dunn-Smyth residuals under the zero-truncated CDF, or `:pearson` with the truncated mean and variance. No fitting behaviour, default or tolerance changes. Issue #788 stays open: `CensoredPoissonFit` and `TweediePerTraitPowerFit` still keep no offset and have no post-fit methods, and the training-data digest and `simulate`-at-an-offset items are not done. The bridge capability rows are unchanged. Audit follow-up on the new methods: the NB2 Dunn-Smyth residual no longer goes through `NegativeBinomial(r, r/(r+mu))`, whose success probability rounds to 1 once `mu/r < 1e-16` and made every residual of that trait `NaN` (a large fitted `r`, or `eta` at the lower clamp); it now uses the regularized incomplete beta with both `r/(r+mu)` and `mu/(r+mu)` computed from `mu/r`. The zero-truncated Poisson mean and variance used by `type = :mean` and `:pearson` no longer cancel at a tiny `mu` (the mean was below 1 at `mu = exp(-30)`). `type = :response` clamps `eta` to `[-30, 30]` like the other `predict` methods, so it equals gllvmTMB's `exp(eta)` only inside that range; the docstring now says so.
- **`fit_tweedie_gllvm`: a `BigFloat` or `BigInt` `φ_init` / `p_init` no longer gives a wrong fit reported as converged.** The start values `log(φ_init)` and `logit(p_init - 1)` kept the type of the argument, so `φ_init = big(1.0)` or `p_init = big(1.5)` made the whole parameter vector `BigFloat`. Every objective call then failed inside the Laplace solve and was replaced by the penalty value, the optimiser saw a flat surface and stopped, and the fit came back `converged = true` at log-likelihood `-696.0` where the `Float64` start gives `-552.8`. The two start values are now converted to `Float64`. `Float64`, `Float32`, `Rational` and integer start values give the same fit as before.
- **Tweedie: a `Float32` response no longer gives `loglik = -Inf`.** `tweedie_logpdf` converted its arguments with `float`, which leaves `Float32` and `BigFloat` values as they are, and the normalising-series helper accepts `Float64` only. A `Float32` `y` therefore raised a `MethodError` from `tweedie_logpdf` and `tweedie_marginal_loglik_laplace`, and because the fitters catch errors in the objective, `fit_tweedie_gllvm` and `fit_tweedie_gllvm_grouped` on a `Float32` response matrix returned `loglik = -Inf`, `converged = false` with no error or warning. Plain real arguments are now converted to `Float64`, the documented return type, so a `Float32` response gives the same fit as its `Float64` copy. `tweedie_cdf` has the same conversion and is left for the PR that rewrites it.
- **`fit_tweedie_gllvm_grouped`: values at cells the `mask` marks unobserved are not read.** The fitter replaced `missing` cells by a placeholder but left the cells an explicit `mask` marks unobserved as they were. A negative code there (for example `-999`) passed the response check, which skips unobserved cells, and then stopped the warm start with a `DomainError` from `log`. Unobserved cells now get the same placeholder as `missing` ones, as in the NB2, NB1, Beta and Gamma grouped fitters, so the fit is the same whatever those cells hold. An out-of-support value at an observed cell is still refused, and fits without a mask are unchanged. `test/auto/test_tweedie_grouped_masked_placeholder.jl` pins this.
- **`fit_tweedie_gllvm_grouped` accepts `missing` in `Y`.** Its signature was `Y::AbstractMatrix{<:Real}`, so a response matrix holding `missing` (element type `Union{Missing, Float64}`) was a raw `MethodError: no method matching fit_tweedie_gllvm_grouped(::Matrix{Union{Missing, Float64}}; ...)`, also through `fit_gllvm(Y; family = TweedieED(...), disp_group = :species)`. The body already replaces `missing` with a placeholder and derives the observation mask from it, and the other eight grouped fitters take `Y::AbstractMatrix`. The signature is now `Y::AbstractMatrix`. A fit of a `Y` with `missing` cells equals the fit of the same data with those cells marked `mask = false`; fits of complete data are unchanged. `test/auto/test_tweedie_grouped_missing.jl` pins this for the three power contracts.
- **`tweedie_grouped_marginal_loglik_laplace`: a scalar `power` outside (1, 2) is refused.** The method that takes one shared `power` did not check it, while the method that takes a vector of powers does. `power = 1` returned `NaN`, a `NaN` or infinite `power` returned `-Inf`, `power = 2` was a raw `InexactError`, and a power above 2 or below 1 a raw `DomainError`. The scalar method now throws `ArgumentError: the Tweedie power must be finite and strictly between 1 and 2; got 1.0`, like the vector method. Values for a power inside (1, 2) are unchanged, and `fit_tweedie_gllvm_grouped` is not affected (it calls the vector method). `test/auto/test_tweedie_grouped_scalar_power.jl` pins this.
- **Docs: Tweedie Wald and profile intervals hold the estimated power fixed (refs #1020).** There
  is no interval for the power. A fit with `power_group = :species` agrees with gllvmTMB's fit with
  `latent(..., unique = FALSE)`, but its Wald intervals are narrower, because gllvmTMB's standard
  errors include the power; the dispersion `phi` is affected most. Fits with one shared power are a
  different model and should not be compared with it. The confidence-interval page, the parity page
  and the `confint` docstring now say that the power is held. `method = :bootstrap` estimates the
  power again in every replicate, unless it was fixed in the fit. No result changes.
- **`tweedie_logpdf` and the Tweedie fitters: the density is no longer too low at very small dispersion `φ` (refs #1177).** The normalising series was cut after 5000 terms on either side of its largest term. The cap is now `clamp(10√j + 100, 5000, 400000)` with `j` the index of the largest term, in both the Laplace and the AGHQ (`_tweedie_logA_ad`) routine. Values are unchanged wherever the old cap was not reached, which includes ordinary fits.
  Below `φ` of about 1e-9 the series is still cut short. Fits whose dispersion runs to zero take longer.
- **`fit_gllvm(Y; family = TweedieED(...), K, offset)` and `fit_tweedie_gllvm(Y; K, offset)`: the shared-dispersion Tweedie fit now takes an `offset`.** It is added to the linear predictor on the log link (`η = β + offset + Λz`), as the per-species Tweedie route already does, and replaces the raw `MethodError` the call ended in before. The fit keeps its training offset in `fit.offset`, and `getLV`, `predict`, `residuals` and `simulate(fit, n)` of a `TweedieFit` use it (stored offset at the training size, an `offset` keyword for new data). `confint(fit, Y)` and `vcov(fit, Y)` use the stored offset too; you may also pass it, `confint(fit, Y; offset = O)`, as for other families. An `offset` that is not the one the fit was made with is refused. Without an offset the fit is unchanged.
- **`fit_twolevel_gaussian`: a unique variance that collapses to 0 no longer leaves the fit below the maximum.** The unique variances are optimised on the log scale, where the gradient vanishes as a variance goes to 0, so LBFGS could report convergence with a between- or within-individual unique variance near 1e-16 although the log-likelihood rises for a positive value. The fitter now resets any unique variance below 1e-6 times its trait's mean square to 5% of it, reruns, and keeps the rerun only if the log-likelihood is higher (at most three rounds), so a result is never worse than before and a fit with no collapsed variance is unchanged. Found by the gllvmTMB parity scorecard (row `str_repeatability_twolevel_seed2`): on that 60 x 4 data set the fit moves from logLik -986.999 to -986.895, which is gllvmTMB's value, and the repeatabilities then agree with gllvmTMB. `iterations` counts the last run only. Measured on 80 simulated data sets with small between-individual unique variances (4 traits, 40 individuals, 3 observations each): the default fit ended below the best of 8 starting values on 29 before and 16 after, and was lower than before on none. Not covered: the remaining cases have several Heywood-type solutions (the within factor collapses onto a different single trait), which a restart of the variance alone does not move.
- **`fit_twolevel_gaussian`: the fit is now also run from three fixed starts that are made on traits divided by their root mean square.** A single start could stop below a better optimum and still report `converged = true`, and when traits were in very large, very small or mixed units it often stopped short; many of those fits reported `converged = false`, but many others still reported `converged = true`. The estimates of the extra runs are mapped back to the units of the data. The run from `σ²_B_init` / `σ²_W_init` is returned unchanged unless another run converged with a log-likelihood more than 1e-6 higher (or within 1e-6 of it, when that run had not converged), or, when neither had converged and `iterations` is at least the default 1000, reached one more than 1e-6 higher; a converged fit is therefore never traded for an unconverged one. On 510 simulated data sets (Julia 1.10.12), the number of fits more than 1e-4 below the best log-likelihood found by any run we made fell from 51 to 9 at unit scale, from 212 to 11 with all traits multiplied by 1000, from 474 to 17 with all multiplied by 0.001, and from 504 and 510 to 18 and 15 under two mixed scalings. This is a bounded search, not a proof of a global maximum, and rescaling a trait can still change which optimum is returned (in 8 to 10 of the 510 data sets per rescaling, compared with unit scale). No argument is added. A fit now makes up to four optimiser runs instead of one, so it takes longer.
- **`fit_twolevel_gaussian`: the per-trait mean is profiled out by generalised least squares, so a fit with unequal group sizes is the maximum likelihood fit. Behaviour change on unbalanced data.**
  The fitter subtracted the plain mean of all observations once and held the mean at 0. That is the maximum likelihood mean only when every individual has the same number of observations. With unequal group sizes the plain mean gives large groups too much weight, so the returned point was below the maximum of the likelihood and the variance components were shifted. On a 3-trait data set with 30 singletons, 10 pairs and 6 groups of 12, the fit moves from logLik -419.586 to -419.175, which is gllvmTMB 0.9.0's value (the same model with `0 + trait` fixed effects), and the repeatabilities move by about 0.002 to 0.003 and then agree with gllvmTMB to four digits. The likelihood is now evaluated at the GLS mean for the current covariance parameters (one extra p by p solve per distinct group size). `repeatability_wald_ci` builds its Hessian on the same profiled objective. With equal group sizes the GLS mean is the plain mean, so balanced fits are unchanged up to rounding. `center = false` still means the data are already centred and holds the mean at 0. `twolevel_marginal_loglik` is unchanged. The fitted mean itself is not returned (`TwoLevelFit` has no field for it). Test: `test/auto/test_twolevel_gls_mean_1214.jl`.
- **`fit_twolevel_gaussian`: a design in which every individual is observed once now returns `converged = false` with a warning. Behaviour change for all-singleton data.**
  With no individual observed twice only `Σ_B + Σ_W` enters the likelihood, so the between- and within-individual covariances, and the repeatability, are not separately identified and reflect the starting values. The fit keeps its numbers (`loglik`, `Σ_B`, `Σ_W`) and says what is not identified; it previously reported `converged = true` with no message. Designs with at least one repeated individual are not affected by this check. Test: `test/auto/test_twolevel_singleton_1215.jl`.
- **`twolevel_marginal_loglik`: a grouping vector of the wrong length, loadings or variances of the wrong size, and negative variances are refused. Behaviour change (error instead of a number).**
  The function built its per-individual column index from `individual` without checking its length. With an `individual` shorter than the number of columns of `y` it returned the log-likelihood of the first `length(individual)` columns only, with no message (60 columns and a 30-long grouping vector gave -170.63 instead of -321.22); a longer one raised a raw `BoundsError`. It now throws `DimensionMismatch`, as `fit_twolevel_gaussian` already did. Loadings or variance vectors with another number of traits also throw `DimensionMismatch`. A negative entry in `σ²_B` or `σ²_W` used to return a finite value whenever the summed covariance stayed positive definite; it now throws an `ArgumentError`. Zero is still accepted (a boundary value). Valid calls return the same number as before. Test: `test/auto/test_twolevel_loglik_guard_1214.jl`.
- **`repeatability_wald_ci` (and `repeatability_ci(...; method = :wald)`): `pd_hessian` is now a positive-definiteness test, and a non-positive-definite Hessian gives a failed row. Behaviour change for such fits.**
  The flag was set to `true` whenever inverting the Hessian did not throw. An indefinite Hessian is invertible, so a point that is not a maximum got `pd_hessian = true`, `method = :transformed_wald` and a finite interval (a fit stopped after 2 iterations, smallest Hessian eigenvalue -0.38: intervals such as 0.138 to 0.615 on all three traits). The flag now uses `isposdef` on the symmetrised Hessian, the test the other derived Wald routes use. When it fails, every trait gets the standard failed row (`lower = upper = se_transformed = NaN`, `pd_hessian = false`, `method = :failed`). A fit whose Hessian is positive definite returns the same interval as before. Not changed: the function still does not look at `fit.converged` (refs #780), and gllvmTMB's `extract_repeatability(method = "wald")` warns and still returns an interval when `pdHess` is false, where this returns NaN bounds. Test: `test/auto/test_twolevel_wald_pd_1214.jl`.
- **Two-part marginals refuse NaN and negative responses (Q-F7-1).** `hurdle_poisson_`, `hurdle_nb_`, `zip_`, `zinb_`, `zib_`, `delta_lognormal_`, `delta_gamma_` and `beta_hurdle_marginal_loglik_laplace` (scalar and per-trait forms) scored a NaN or negative entry as an observed zero and returned a finite number. They now stop with an `ArgumentError` naming the function and the cell. Only NaN and negative values are refused, the same loose rule the fitters apply to counts, so out-of-support draws that the bootstrap-verdict tests rely on (0.5, 1e300, N + 1) still fail softly. `test/auto/test_twopartsupport_1215.jl` pins it.
- **Two-part mode search: a Newton step below the rounding error of the site log-posterior is now taken.** Where Fisher scoring did not converge and the occurrence loadings are non-zero (`predictor = :shared` delta fits, ZI fits with occurrence loadings), the Newton stage checked each small step with `q1 >= q0`. Near the mode the step is about 1e-8 and changes `q` by one or two ulps, so the check was decided by rounding; when it failed, the relaxed exit kept the previous iterate, 4e-9 to 4e-8 from the mode. The log-det term of the Laplace value is first order in that error, so the objective turned jagged at about 1e-9 and the central-difference Hessian behind `confint` was biased. The relaxed exit now takes the step when `q` fell by no more than its rounding error. Converged flags are unchanged and site values move by about 1e-9. Found by the gllvmTMB parity scorecard (row `fam_delta_gamma_seed2`): the `beta[2]` Wald SE moves from 0.081034 to 0.081104 (gllvmTMB 0.081104), and every compared value then agrees with gllvmTMB within 5e-5.
- The same relaxed exit also takes a Newton step that shrinks the largest score component, so families whose log-density sums terms far larger than the site log-posterior (Gamma at large shape) are not left at the previous iterate by rounding noise in the log-posterior.
- **Two-part Laplace marginals: a `Y` whose row count differs from the loadings' is a `DimensionMismatch`, not an out-of-bounds read.** `hurdle_poisson_marginal_loglik_laplace`, `hurdle_nb_`, `zip_`, `zinb_`, `zib_`, `delta_lognormal_`, `delta_gamma_`, `beta_hurdle_marginal_loglik_laplace`, `twopart_marginal_loglik_laplace` and `twopart_loglik_site` read `y[t]` for `t in 1:size(Λc, 1)` under `@inbounds`. A `Y` one row short returned a finite log-likelihood built from the next column's first entry; a `Y` one row long read past the linear predictor (`-Inf` or a garbage value). The check sits in the per-site mode search, so `getLV` on a two-part fit is covered too, and a per-species family vector of the wrong length is refused the same way. Values for matching shapes are unchanged.
- **`fit_latent_unique_unit_gaussian`: replicated unit-tier Gaussian latent with unique SDs (refs #1649).**
  Fits `latent(unit, d = K, unique = TRUE)` when units are observed more than once. The marginal log-likelihood is the exact Helmert within–between decomposition, and the fit returns `Sigma_B`, `Psi_B`, `sigma_eps`, and observed-Hessian standard errors. A unique SD estimated at zero gives a warning, `converged = false`, and no standard error for that SD; the other standard errors hold it at zero. The fit does not depend on the units of `Y` or `X`. A rank with `(p - K)^2 < p + K` is refused.
- **EXPERIMENTAL: `fit_dep_gllvm(Y, unit)` and `fit_indep_gllvm(Y, unit)` fit repeated Gaussian observations per unit (refs #1649).**
  They estimate a full (`dep`) or a diagonal (`indep`) trait covariance between units and one observation SD, with standard errors, `confint`, `aic` and `bic`. They match gllvmTMB's `dep(0 + trait | unit)` and `indep(0 + trait | unit)` on a balanced and an unbalanced data set. `fit_dep_gllvm(Y)` without `unit` is unchanged. `unit_tier_gaussian_loglik` evaluates the likelihood at values you supply.
- **`add_utm_columns`: the projection is now the Kruger n-series PROJ uses, so it agrees with R at any distance from the central meridian.** The truncated Snyder series drifted away from the central meridian: at latitude 45, easting errors of 0.065 m at 9 degrees, 2.3 m at 15 and 296 m at 30 degrees, and a northing 0.25 mm off everywhere. Julia now matches R (sf / PROJ 9.4.1) to a few nanometres at 0 to 30 degrees. Values inside a zone move by up to about 1 mm (most near latitude 70). `test/auto/test_utm_kruger_1215.jl` covers it. Data that cross the 180 degree meridian (Fiji, the Aleutians, Chukotka) are now projected correctly too: before, points on the far side came back about 1.5 million km away with no error. `test/auto/test_utm_antimeridian_1214.jl` covers it.
- **`gamma_`, `exponential_` and `delta_gamma_marginal_loglik_va` (and their fitters): an inner search that stops at the iteration cap is run again from a second start.** Each site profiles the variational mean and log-variance with L-BFGS from the prior (mean 0, variance 1) under the `maxiter = 100` cap, and the value was returned without a look at whether the search had converged. With loadings of about 2 or more the prior is a poor start: the exponent `-β_t + ½ Σ_k Λ_tk²` is far above zero there, the ELBO at the start is of order -1e13, and the search needs 110 to 150 iterations. The value returned was then the ELBO at an unconverged iterate. Measured on main (Gamma, shape 3, simulated data, 800 sites per setting): 0 of 800 sites unconverged at loading SD 1, 3 of 800 at SD 2 and 120 of 800 at SD 3 with 5 traits and 2 factors; 33 of 800 at SD 2 and 328 of 800 at SD 3 with 10 traits and 3 factors. One site returned -379.98 where the optimum is -6.91, and whole-data values differed from the `maxiter = 5000` call by up to 7.6e10 (Gamma) and 5.8e11 (Exponential); one Exponential call ended in an `AssertionError: isfinite(c)` from the line search. An unconverged search (or one whose line search throws) is now run once more from a second start: mean 0 and, per factor, the variance that is stationary at mean 0 when the variance term in the exponent is dropped, `v_k = 1 / (1 + α Σ_t Λ_tk² y_t exp(-β_t))` over the observed positive cells. The larger of the two values is returned; each is the ELBO at some variational distribution, so each is a lower bound. In 9600 simulated Gamma sites (loading SD 1 to 5) the second start converged every time, in at most 99 iterations, and the result agreed with a 20000-iteration search on every site. A site whose first search converges is not touched: its value is bit-identical and no second search runs (one benchmark of 20 evaluations: 0.0102 s before, 0.0108 s after). If both searches throw, the first error is rethrown. No signature, default or tolerance changes; with `maxiter = 0` the value is now the larger of the ELBO at the two starts. Not changed: the Binomial, NB2 and Beta variational sites (no unconverged site in 60 data sets per setting up to loading SD 3), the Poisson site (its own solver), and `gamma_marginal_loglik_va` with `K = 0`, which still throws a `BoundsError`.
- **`fit_gamma_gllvm_va` and `fit_delta_gamma_gllvm_va`: a fit whose shape ends at the shape bound is `converged = false`, with a warning.** Both fitters keep the shape inside `[1e-3, 1e3]` by clamping `log α` inside the objective. Beyond the bound the objective does not depend on `log α`, so its derivative there is exactly zero and the gradient test passes however much the ELBO would still gain from a larger shape. Measured on main with data whose relative spread is about half a percent (4 traits, 40 units, 1 factor): `fit_gamma_gllvm_va` returned shape 1000 with `converged = true` and an ELBO of 283.76, where `fit_gamma_gllvm` (Laplace, no bound) on the same data gives shape 71723 and log-likelihood 522.02; `fit_delta_gamma_gllvm_va` returned shape 1000 with `converged = true` likewise. On simulated Gamma data with true shape 5000 the variational fit returned shape 1000 with `converged = true` (Laplace: 6054). A shape that ends at either bound (within 0.001 on the log scale) is now reported with `converged = false` and one warning that names the fitter and the bound and says the Laplace fitter has no such bound. The numbers of the fit (shape, intercepts, loadings, ELBO, iteration count) are not changed, and a fit whose shape ends inside the range is unchanged, with no message. The bound itself is not moved here: the ELBO expression loses digits at a large shape (refs #1175, #1143), so widening it is a separate decision.
- **The variational marginals and fitters accept `K = 0` for every family.** `K = 0` is a fit with no latent variable: the ELBO has no variational parameter and equals the independent-family log-likelihood at the intercepts. The Laplace fitters and the Poisson variational route already accepted it. The Binomial, NB2, Beta, Gamma, Exponential and delta-Gamma variational sites handed a zero-length start to Optim's L-BFGS, which indexes its first element. Measured on main: `binomial_`, `nb_`, `gamma_`, `exponential_`, `beta_` and `delta_gamma_marginal_loglik_va` with a `p x 0` loading matrix threw `BoundsError: attempt to access 0-element Vector{Float64} at index [1]`; `fit_binomial_gllvm_va(Y; K = 0)` and `fit_beta_gllvm_va(Y; K = 0)` threw the same error; `fit_gamma_gllvm_va`, `fit_exponential_gllvm_va` and `fit_delta_gamma_gllvm_va` with `K = 0` (their objective catches errors) returned `loglik = -Inf`, `converged = false` after 0 iterations, with no message. With `K = 0` each site now returns the conditional log-density at the intercepts without a search. The six marginals then equal the independent-family log-likelihood (checked against `Distributions.logpdf`), and the `K = 0` variational fits converge to the same value as the Laplace `K = 0` fits: Binomial -81.8361, NB2 -261.7898, Gamma -103.7602, Exponential -209.5540, Beta 26.3532 on the test data (Poisson, unchanged: -263.0552). Nothing changes for `K >= 1`: the added line returns before the search only when `K == 0`. Not compared with Laplace: `fit_delta_gamma_gllvm_va` with `K = 0` (ELBO -117.70) against `fit_delta_gamma_gllvm` with `K = 0` (-112.31), which is not the same model at its defaults; the variational fit is checked against its own objective instead.
- **`poisson_marginal_loglik_va` / `fit_poisson_gllvm_va`: the per-site solver no longer returns a value far below the ELBO when a loading is large.** The solver profiles the variational mean and variance per site with a Newton step on the mean and a fixed-point update of the variance, and neither was checked against the ELBO. A large count with a large loading sent the mean far past the mode in one step (rate at the `e^30` cap); each later step came back by about one unit of the linear predictor, the 100-iteration cap ended the search, and the value returned was not the ELBO. Measured on main: one cell with `y = 50`, intercept 0 and loading 5 gave -7.67e9 where the ELBO is -6.7467 (an independent optimiser of the same expression, and the same call with `maxiter = 100000`); a zero count with intercept -3 and loading 5 gave -37.11 for any `maxiter` where the ELBO is -0.5328 (the variance update cycled). On simulated data (200 data sets per setting) the default call differed from the `maxiter = 20000` call in 3 of 200 sets at loading SD 1 (5 traits, 1 factor), 80 of 200 at SD 1.5 (5 traits, 2 factors), 50 of 200 at SD 2 (3 traits, 1 factor) and 192 of 200 at SD 3, by up to 3e14. The pair of updates is now kept when it does not lower the ELBO; otherwise the step on the mean is halved until the ELBO does not fall, and the variance is then moved toward its update only as far as the ELBO does not fall. The ELBO is jointly concave in the mean and the variance, so these steps head for its one maximum. With the change the eight settings (1600 data sets) gave no difference between the default and the long call, and 80 of 80 data sets checked agreed with the independent optimiser. A site whose updates never lower the ELBO keeps its iterates: one benchmark objective (8 traits, 200 sites, 2 factors, loading SD 0.4) is bit-identical, and it costs about 60 percent more time per evaluation (0.39 s to 0.63 s per 200 evaluations) for the one extra ELBO value per iteration. No signature, default or tolerance changes. Not changed: the other variational families (they profile with L-BFGS and a line search), and the solver still returns its last iterate without a flag if the iteration cap is reached.
- **`variance_lrt`: finite `Float32` or `Float16` log-likelihoods no longer overflow the reported statistic to `Inf` (Wave 7B audit item W7G-18).** `float(::Float32)` stays `Float32`, so `2 * (ℓ_full - ℓ_reduced)` could exceed `floatmax(Float32)` although both inputs and their difference were finite: `variance_lrt(-1f38, -3f38)` returned `LRT = Inf32`, where gllvmTMB's double arithmetic gives about `4e38`. Both log-likelihoods are now widened to at least `Float64` before the subtraction; wider types such as `BigFloat` are kept. Behaviour change: for `Float32` or `Float16` inputs the `LRT` field is now a `Float64` (it was the input type). `Float64`, integer and `BigFloat` inputs give the same value and type as before, and the p-value in the audit example is 0 on both sides. No signature change.
- **Variational fits (`fit_*_gllvm_va`): the display says that `loglik` is a lower bound, and `aic` and `bic` warn (refs #1193).** These fitters maximise the ELBO, which lies below the log-likelihood by an amount that differs between models. `show` now prints `ELBO (lower bound on logLik)` in place of `logLik`, and `aic` and `bic` warn once per fit that the value is not a safe basis for choosing between models. The new field `fit.variational` tells the two kinds of fit apart. No estimate and no returned value changes, and Laplace fits print as before.
- **`rotate_loadings`: varimax and promax now match `stats::varimax` / `stats::promax` (refs #1649).**
  The internal `_varimax_rotation` default stopping tolerance is now `1e-5`, the same as
  the `eps` default of R's `stats::varimax`, which gllvmTMB's `rotate_loadings()` calls
  (it was `1e-6`). `_promax_rotation` now scales the columns of `U` by
  `sqrt(diag(inv(U'U)))`, as `stats::promax` does (it used `1 ./ diag(U'U)`). On an
  8 x 3 test matrix both now reproduce R to 3e-15; before, varimax differed by 0.039
  and promax by 0.28.
  The promax scaling is computed from the squared row norms of `inv(U)` rather than by
  inverting the Gram matrix `U'U`, which gave negative scales (a `DomainError`) or a
  `SingularException` when `U` was ill-conditioned; results are unchanged otherwise.
- **`fit_poisson_gllvm_va`, `fit_exponential_gllvm_va`, `fit_beta_gllvm_va`: the starting-value keywords are checked at entry (row Q-F09-2).** `Λ_init` must be p x K and `β_init` must have length p (both `DimensionMismatch`), `β_init` must be finite, and the Beta `φ_init` must be one number (both `ArgumentError`; a `φ_init` that is not finite and positive was refused already). Each message names the keyword. A p x 2 `Λ_init` at `K = 1` used to shift the packed vector so that a loading was read as log φ (a silent `converged = false` Beta fit), and a NaN `β_init` reached LAPACK. A p x 2 `Λ_init` could still reach the default optimum in a Poisson fit; it is now refused too. Valid starts are unchanged.
- **The seven `*_marginal_loglik_va` objectives check the response support and the dispersion (rows Q-F09-3, Q-F09-7).** An observed cell outside the support (a non-integer or negative count, a Beta cell outside (0, 1), a non-positive Gamma or Exponential cell, a negative Delta-Gamma cell, a Binomial count above its `N`) is now one `ArgumentError` naming the function and the first cell, as in the VA fitters. Before, the call returned a finite value, `-Inf` or `NaN`, or died in an `InexactError` or `DomainError`. `nb_marginal_loglik_va` and `beta_marginal_loglik_va` also refuse a non-finite `r` or `φ` with the error they already gave for a non-positive one (an infinite value returned `NaN`). The fitters check the same support at entry, so no admitted fit is affected. Cells hidden by `mask` are not read.
- **`vcov` on a covariate fit without `X` names `vcov` and the missing design (refs #1555).** It used to
  stop with a message about `confint`. This covers fits from `fit_gllvm_cov`, the grouped-dispersion
  covariate fits, the per-trait ordinal covariate fit and the zero-inflated covariate fits.
- **`fit_poisson_gllvm` with `weights`: convergence is judged per unit of weight, trait by trait (row Q-F21-3).** The gradient test was absolute, so multiplying every weight by a constant changed the convergence verdict: with small weights the fit stopped early with `converged = true` (on a test set, a gradient per unit weight of 5e-3 at weights of 1e-3 and of 6 at weights of 1e-6). The outer tolerance is now `g_tol` times the smallest of the traits' mean positive weights, and the final check divides each gradient entry by the mean positive weight of its own trait and the objective by the mean positive weight. A constant rescaling of the weights no longer moves the test, and traits with large weights cannot hide a poor fit of traits with small ones: such a fit now reports `converged = false`. Weights that are very uneven within one trait are not covered: there the heavy cells still set the scale. Fits without weights are unchanged. `test/auto/test_wpoisgtol_1215.jl` pins this.
- **A Poisson fit with observation `weights` can be printed (refs #1181).** `show` and `summary` asked for the
  AIC, which is undefined with weights, so displaying the fit stopped with an `ArgumentError`. They now
  print the weighted objective and say that `logLik` and `AIC` are undefined.
- **`fit_gllvm(...; weights, mask)`: a mask whose shape differs from `Y` is now a `DimensionMismatch`.** With `weights` set, the weights were normalised before the mask shape was checked, and the mask was indexed without bounds checking: a raw `BoundsError` under `--check-bounds=yes` and an unchecked read otherwise. The same mask without `weights` already gave a `DimensionMismatch`.
- **`fit_gaussian_pervar_gllvm` accepts observation weights (refs #1649).**
  `weights` multiplies each cell's Gaussian log-density, as gllvmTMB does. It takes a number, one value per unit, or a matrix the shape of `Y`, and needs `fixed_residual_sd > 0`. Without weights, or with weights that are all 1, the fit is the one you already had. A weighted fit has no ordinary log-likelihood, so `loglikelihood`, `aic` and `bic` refuse it, as gllvmTMB's `logLik()` does. `fit_gllvm(...; pervar = true)` does not take weights yet.
- **Poisson phylo `X_lv` fits use the shared stall verdict (decision Q-F13-2).** `_fit_phylo_poisson_xlv` returned the raw optimiser flag, so a fit that stopped on a zero-length line-search step could be reported `converged = true` at a large gradient. It now goes through `_phylo_xlv_verdict`, as the binomial, NB2, Gamma, Beta and ordinal siblings do. Estimates and log-likelihood are unchanged; only `converged` can differ.
- **An all-zero `Λ_init` in `fit_poisson_gllvm`, `fit_binomial_gllvm` and `fit_gp1_gllvm` is no longer reported as converged (refs Q-F26-4).** The gradient with respect to the loadings is exactly zero at zero loadings, so the optimiser stopped at its start with `converged = true` and a much lower log-likelihood than the default start (Poisson -633.40 against -592.07). The numbers are unchanged. When the caller supplies an all-zero `Λ_init` and every fitted loading is exactly zero, the fit now returns `converged = false` and prints one warning that names `Λ_init`. Default starts, non-zero starts and zero starts that the optimiser moves off are unchanged. Other families are not changed. `test/auto/test_lamzero_1215.jl` pins this.
- **`fit_gaussian_gllvm` without `X` warns once per session when a trait mean is more than 3 within-trait standard deviations from zero (refs #1419, #1434, #1444).** Without `X` the model has zero mean: it estimates no trait intercepts, does not centre `Y`, and leaves the `p` intercepts out of `dof`, `aic` and `bic`. Use `fit_gllvm(Y; family = Normal(), K)` for estimated intercepts. A fit with a phylogenetic or animal block is not warned, because there large trait means are part of the signal. The docstring and "Working with a fit" now say this, and that Gaussian Pearson residuals are `NaN` at masked cells (refs #1415). No estimate changes.
- **Poisson fits with 0/1 `weights`: `loglikelihood`, `aic` and `bic` return values (refs #1598, #1535).** When every weight is exactly 0 or 1, the weights only choose which cells enter, so the fit has an ordinary log-likelihood (the same as with those cells masked). `bic(fit, Y)` counts the weight-1 cells only. `nobs` is unchanged: it still counts every observed cell. Any other weight is still refused. `select_lv` still refuses every `weights` argument; supply `K` to `fit_gllvm` instead.
- **`fit_gllvm` and `fit_zi_gllvm` accept `N` as another name for `trials` with `zi_binomial()` (refs #1511, refs #1520).** The other binomial routes already take `N`. Passing both is an `ArgumentError`, and so is `N` with `zi_poisson()` or `zi_nbinom2()`. A keyword given as `nothing` counts as not given.
- **`zi_binomial()`: a malformed `trials` is an `ArgumentError`, not a raw `MethodError` or `InexactError`.** `fit_zi_gllvm(Y; family = zi_binomial(), trials = ...)` with a length-p vector, a float scalar or a string failed inside `Matrix{Int}(...)` or `round` with a `MethodError`; a `NaN` entry failed with `InexactError: Int64(NaN)`. Each now reports that `trials` must be a p×n integer matrix or one integer. A matrix of the wrong size is still a `DimensionMismatch`. Every form accepted before (one integer, an integer matrix, an integer-valued float matrix, a `Union{Missing, Int}` matrix with no missing value) gives the same fit.
- **`fit_zip_gllvm_cov` and `fit_zinb_gllvm_cov`: an optimum stalled at the Laplace breakdown guard is reported `converged = false`.** With `hessian = :observed` (the default) a site whose precision eigenvalue is below `ZI_LAPLACE_EIGMIN_FLOOR` is a failed evaluation, and L-BFGS stalled against that wall takes a zero step that Optim reports as converged. `fit_zip_gllvm` (#739) and `fit_zinb_gllvm` (#932) already flag such a fit; the covariate fitters did not, and returned `converged = true` with the smallest site eigenvalue at exactly 0.1 (24 of 40 simulated ZIP draws, 5 traits, 50 sites, one covariate). They now make the same check, with the structural-zero covariate term included in the weight, and warn. As in `fit_zip_gllvm`, a run that does not end converged and clear of the floor is first restarted from the `hessian = :fisher` optimum, and the end with the higher log-likelihood is kept, so the estimates and `loglik` of such a fit can improve. Other fits are unchanged, and so is `hessian = :fisher`.
- **Zero-inflated Laplace: the observed curvature uses the clamped structural-zero logit, and a site precision that is not positive definite is `-Inf` whatever `eigmin_floor` is.** The density and the mode search clamp the zero-inflation logit at -30, but the log-determinant curvature (`_zi_observed_curvature`, and `_zi_min_site_eigen` for the guard verdict) read it unclamped, so a trait with `logit_zi` below -30 and a zero count at a mean near 30 to 50 could get a negative site precision from a proper maximum. Both now read the clamped value. `zi_marginal_loglik_laplace(...; eigmin_floor = -Inf)` used to hand such a site to `logdet` (a raw `DomainError`); it now returns `-Inf` for any site precision with a non-positive smallest eigenvalue. Covered in `test/test_zi_twin.jl`.
- **`zi_marginal_loglik_laplace` refuses out-of-support input instead of scoring it.** The count kernels branch on `y > 0`, so a direct call with a negative or `NaN` count took the zero branch and returned a finite log-likelihood (a negative count scored as an observed zero). A non-integer count, a non-positive `phi` (`zi_nbinom2()`) and a non-integer `trials` entry (`zi_binomial()`) failed inside the kernel with a raw `InexactError` or `DomainError`. Each is now an `ArgumentError` naming the argument, the same rule `fit_zi_gllvm` applies to its data. Integer-valued float input is still admitted, `y > trials` is still a zero-likelihood `-Inf`, and values for valid input are unchanged.
- **`zi_binomial()`: `trials = 4.0` (a whole-valued real scalar) is accepted and behaves as `trials = 4`.** A whole-valued real matrix was already accepted; the scalar now matches it. A fractional, `NaN` or `Inf` scalar, and a fractional or non-finite matrix entry, are an `ArgumentError`; the matrix message names the offending cell.
- **`confint` / `vcov` on `ZINBFit`, `ZINBCovFit` and `HurdleNBFit`: an NB2 size `r` at the Poisson limit is conditioned out of the Wald Hessian.** These three interval adapters did not set the known-boundary flag that the grouped NB2 and truncated NB2 adapters set (`r > 1e6` or `r < 1e-6`). On counts with no overdispersion the fits stop at an `r` in the millions, the likelihood is flat in `log r`, and the Wald result was `pd_hessian = true` with an interval for `r` such as `[1.8e-42, 2.7e54]` whose width depended on where the optimiser stopped. Now `r` has `NaN` standard error and bounds, `"r"` is listed in `boundary_terms`, `pd_hessian` is `false`, and the other terms keep their intervals from the conditioned Hessian, as for `NBGroupedFit` and `TruncatedNegBin2Fit`. Fits with `r` inside `(1e-6, 1e6)` are unchanged. The bootstrap route is not changed.
- **`confint` on `fit_zinb_gllvm`, `fit_zinb_gllvm_cov` and `fit_zi_gllvm(family = zi_nbinom2())`: standard errors are right when an NB2 size is very large (refs #1725).**
  The likelihood formed `p = r / (r + μ)` and then `p^r`. The rounding of `p` is multiplied by `r`, so at a large size the log-likelihood moved in small steps instead of smoothly. Counts with no overdispersion push the size to such values. The standard errors were then missing (`NaN`), or finite and wrong. In five `zi_nbinom2` fits that we checked they were mostly too small, for example 0.10 where 0.44 is right for one intercept. **If a zero-inflated NB2 fit has a size above about 1e4 for any trait, please compute its intervals again.** The probabilities are now computed from the mean (`log P(0) = -r * log1p(μ / r)`) at every size, and a very large size gives the zero-inflated Poisson likelihood, as it should.
- **Fitted values of some zero-inflated NB2 models change (refs #1725).**
  Of 180 simulated fits, the 31 that had converged with every standard error available kept their log-likelihood to 5e-6. Fits with a very large size often end slightly higher. Fits to sparse or very overdispersed counts can end at a different point, higher or lower by whole log-likelihood units (up to 36 seen), and they can still report `converged = true`. Most of the fits that moved by more than 0.1 had not converged before either, or had no standard errors. Be careful with a zero-inflated NB2 fit when almost all counts are zero, or when `confint` gives no standard errors.
- **Zero-inflated NB2 fits on counts with no overdispersion report a larger size (refs #1725).**
  Such a fit used to stop at a size of about 1e6 to 1e10. It can now run on far beyond, up to a limit of 1e100. The data do not determine a size that large: read it as "no extra variation". `confint` gives it no standard error, as before. The zero-inflation logit of a trait with no excess zeros can also run further along its flat stretch, and then has no standard error. `simulate`, the parametric bootstrap and `residuals` treat a very large size as Poisson counts. The simulated counts of these fits are drawn from the Poisson distribution once the size is at least `1e8 * max(μ, 1)`, because the mean of the earlier draws was slightly off above that.
- **`fit_zinb_gllvm`, `fit_zinb_gllvm_cov`, `fit_hurdle_nb_gllvm`: an NB2 size the data cannot estimate is reported as not converged, and its standard error is `NaN` (refs #2046).**
  On zero-inflated Poisson counts these fits stopped at a size `r` of 200 to 800 with
  `converged = true`, although the Wald standard error of `log r` was 5 to 18 (a 95% interval over
  many orders of magnitude). After the fit the standard error of `log r` is now computed; when it
  is above 5, or `r` is above 1e6, the fit returns `converged = false` and one warning. All
  estimates and the log-likelihood are kept. `confint` gives `NaN` for `r` only and keeps the
  standard errors of the other terms. A bootstrap refit with such an `r` still counts for every
  other term. Most fits to counts without overdispersion are flagged: use the zero-inflated or
  hurdle Poisson fit for them. The check adds one finite-difference Hessian to a converged fit
  (0.3 to 1.5 s on fits of 4 to 25 s).
- **`confint`, `vcov`, `stderror`, `coef_table` on a ZIP fit made with `hessian = :fisher`: intervals of the fit's own objective.** `fit_zip_gllvm` takes `hessian = :observed` (the default) or `:fisher`, which are two different Laplace objectives for ZIP, and its own warning recommends `:fisher` when the observed-curvature surface has no interior maximum. `ZIPFit` does not record the curvature, and the interval code always rebuilt the `:observed` objective. On a `:fisher` fit that objective does not reproduce the fit's log-likelihood, so every interval call was refused with an `ArgumentError` naming an offset, `N`, `X` or a mask as the cause; the bootstrap refits behind `method = :bootstrap` would have been `:observed` fits. The curvature is now read off the fit (the one whose marginal comes closer to `fit.loglik` at the fitted values, among those that reproduce it), and the Wald Hessian, the profile and the bootstrap refits use it. Fits made with the default curvature are unchanged, and a call with the wrong data or a missing offset is refused as before.
- **`fit_zip_gllvm`, `fit_zinb_gllvm`, `fit_zip_gllvm_cov` and `fit_zinb_gllvm_cov`: a fit with an all-zero species is reported as not converged (refs #1464).** A species with no non-zero count has no finite intercept estimate: the intercept, and often the zero-inflation term, stop wherever the optimiser stops. These fits returned `converged = true`. They now keep the same estimates and log-likelihood, set `converged = false` and say so in the warning; only `fit_zip_gllvm` had a warning before. Bootstrap refits are not flagged, so intervals do not lose replicates. Poisson fits still only warn.
- **`simulate(::BinomialFit, n; N)` and `simulate(::GllvmCovFit, X; N)` refuse a trials matrix `N` that is not `p x n` (refs #1198).** The sampling loop reads `N[t, s]` under `@inbounds` and nothing checked the size, so a too-small `N` was read past the array: garbage binomial counts in a default build (or a `DomainError` from a negative garbage trial count), and a `BoundsError` under `--check-bounds=yes`. Both methods now throw `DimensionMismatch("N must be p×n")`, the wording of the fitters. A correctly sized `N` gives identical draws. An `N` larger than `p x n`, which was accepted and silently truncated, now throws as well, as it does in the fitters and the AGHQ route.
- **`confint` and `vcov` on phylogenetic Gaussian `GllvmFit` objects refuse a missing `Σ_phy` keyword with `ArgumentError` (refs #1178).** Without `Σ_phy`, Wald inference used to return all-NaN standard errors with `pd_hessian = false` and no message.
- **Poisson Laplace `weights` with `K ≥ 1` are documented as non–frequency weights (refs #1181).** With a latent term, scaling every weight by a constant does not scale `loglik` by that constant; docstrings and the parity guide say so. `K = 0` duplicate-row behaviour is unchanged.
- **Capability matrix: R `phylo_dep` / `animal_dep` map to `fit_kernel_dep_gllvm`, not the Hadamard dep fitters (refs #1180).** Docs only; no API change.
- **Docs: `gllvmtmb-parity.md` records the `confint` default-method difference (refs #1020).** R `gllvmTMB` defaults to `method = "profile"`; Julia defaults to `method = :wald`. The parity convention table and `confidence-intervals.md` now say to pass `method` explicitly when comparing twins. Documentation only; no API or default changes.
- **`fit_compoisson_gllvm` and `compoisson_marginal_loglik_laplace` refuse a non-log `link`.** A requested logit, probit, identity or other link used to be stored on `COMPoissonFit.link` while the objective always used the log link on the rate. Callers now get `ArgumentError: only LogLink is supported (λ = exp(η))` (refs #1231).

## GLLVModels.jl v0.3.0

- **Gaussian source-model priors:** the prior table accepts Gamma priors for
  named source-specific unique SDs (`Psi`). The density is on the natural SD
  scale, with finite mean greater than zero and finite shape greater than one.
  Explicit Gaussian source fits also accept Normal or Student-t priors on
  named mean coefficients, including with the Gamma unique-SD priors.
  This route requires fixed residual SD and returns a penalized estimate, not
  posterior samples; confidence-interval helpers refuse it because uncertainty
  calibration is not established. Other source-model prior combinations remain
  unsupported.

- **Infrastructure: `test/runtests.jl` now says that a test needing Julia threads must not go in `test/auto/` (refs #1265).** Auto-discovered files bypass `_shard_include`, so the `_THREADED_FILES` thread check does not cover them; such a test is listed in the include list as before. Comment only, no change to which tests run.
- **Seven Gaussian fitters that take no `mask` refuse `missing` in `Y` with an `ArgumentError`, and `em_fa` also refuses NaN and Inf (refs #1147).** `em_fa`, `fit_gaussian_reml`, `fit_twolevel_gaussian`, `fit_gaussian_random_slope`, `em_fit_phylo`, `em_fit_phylo_squarem` and `fit_coevolution_gaussian` already accept any `AbstractMatrix`, so a `Matrix{Union{Missing,T}}` reached the body and failed there with a `MethodError` from a `convert`. A `missing` cell is now an `ArgumentError` naming the fitter, the count and the first cell. `em_fa` returned an all-NaN result (`loglik = NaN`, `converged = false`) for NaN or Inf in `Y`; it now throws. No signature changes and no new methods: the check runs inside the existing methods. A `Union{Missing,T}` matrix with no missing cell still fits on six of the seven (`fit_gaussian_reml` raises a `MethodError` for that element type, as before); `em_fa` and `fit_coevolution_gaussian` convert it to the plain element type once, after the check, so that the result equals the plain-matrix result bit for bit (on Julia 1.10 the Union element type took a slower matrix-product path and differed in the last digits, about 1e-14 relative). Not covered: `fit_gaussian_sources` and `fit_phylo_latent_gllvm` are typed `AbstractMatrix{<:Real}` and still raise a `MethodError` for `missing`, because a typed error there needs a new method that accepts `Union{Missing,T}`; that widening is held for the maintainer. `fit_precision_multivariate`, `fit_joint_phylo_grouped_gaussian`, `fit_grouped_gaussian`, `fit_lognormal_gllvm` and `fit_delta_lognormal_gllvm` refuse `missing` with a typed error through the mask-route refusal (refs #1217), and `fit_gaussian_reml` uses that check with the same message. `fit_gaussian_gllvm` and `fit_gaussian_pervar_gllvm` still derive a mask from `missing` (#1107). Complete data is unchanged. Behaviour change (error type).
- **Binomial covariate fits accept named Normal and Student-t priors on shared coefficients and response-specific intercepts, with an optional loading ridge.** Supply `response_names` in the row order of a wide response matrix; long-format formula fits use their sorted species levels. Prior metadata records the resolved response target and separates the data likelihood, normalized coefficient penalties, loading penalty, and combined objective. The prior-fit `confint` route refuses uncalibrated penalized curvature. Other families and fitting routes remain unsupported. <!-- slop-ok: GLLVModels NEWS fragments require a bold first-line label -->
- **`fit_ordinal_gllvm_pertrait` (and so `fit_gllvm(Ordinal())`, the covariate-free route of `bridge_fit` for `ordinal` and `ordinal_probit`, and the Laplace start of the AGHQ ordinal fit): `converged` now also requires the gradient test scalar NB1 uses (refs #498, #505, #1050). Behaviour change: the flag, and everything that reads it (`select_lv`, `sanity_multi`, bootstrap `confint`).** The fitter took `converged` from `Optim.converged`, which also fires when the line search makes a zero-length step (`NoObjectiveChange`, `NoXChange`) far from a stationary point. It now needs `Optim.converged(res)` and the scale-aware test `_nb1_grouped_g_met` (gradient residual at most `max(g_tol, g_tol * |negative log-likelihood|)`, so about 1e-2 on these data) with the same `g_tol = 1e-5`. No new keyword and no new threshold; estimates, log-likelihood, iterations and the runaway-loading warning are unchanged bit for bit (20 ordinary fits compared with main). On the 22 ordinal cells of the R-versus-Julia grid (19 fits that stopped below gllvmTMB with `converged = true`, 3 controls), 15 change from `converged = true` to `false` (all 15 stopped on a zero-length step with gradient residuals of 0.025 to 10.8, 2 to 880 times the test scale); the other 4 short stops (already on the gradient rule) and the 3 controls stay `true`. A `false` here is a statement about the stopping point, not a promise that this fitter can do better: on 5 of the 15 cells a longer run (3000 iterations) stops at the same point and 3 seeded restarts found a higher log-likelihood on only one (by 0.07), while gllvmTMB's log-likelihood is 1.7 to 35.5 higher on all 15 (its own solutions have runaway loadings). None of the 15 matches gllvmTMB's value. Downstream: `confint(...; method = :bootstrap)` drops non-converged refits, so on such data more bootstrap replicates are dropped (measured: on one pinned short stop, 60 sites x 10 traits, 29 of 50 refits kept instead of 50, and some endpoints move, for example the lower bound of the runaway loading from -15.7 to -8.5; on an ordinary 100 x 10 data set 50 of 50 kept with identical endpoints), `summary` and `show` print NOT CONVERGED, and `sanity_multi` reports the fit as not passing. `select_lv` for ordinal data prefers converged fits, so it can now choose a smaller K or, when no K has a converged fit, stop with an error where it used to return a selection (30 simulated ordinary data sets, `Kmax = 3`, default arguments: 4 differ from before; 2 chose K = 1 where they chose K = 2, 1 stopped with an error, 1 kept the same K but reports a different `converged` column; the error is `select_lv: no accepted K in 1:3 has a finite bic_sites among converged fits; attempts: ...`, an ordinary error message that does not say the flag now includes a gradient test; `require_converged = true` also changes which K are kept). The AGHQ ordinal fit keeps its own flag and estimates when its Laplace start now says `false`; when AGHQ retains the Laplace fit, it reports the Laplace flag. Not changed here: `fit_ordinal_gllvm` (shared cutpoints, including `X_lv`), `fit_ordinal_gllvm_pertrait_cov` and the phylogenetic ordinal `X_lv` route still use `Optim.converged` alone.
- **Infrastructure: news fragments and auto-discovered test files.** A change now adds one file `news/<slug>.md` instead of editing the top of `CHANGELOG.md`, and a new test file goes in `test/auto/` instead of a line in `test/runtests.jl`; neither edit touches a line another PR touches (see `news/README.md`). `tools/fold_news.py` folds the fragments into `## Unreleased` at release time. Files listed in `test/runtests.jl` keep their shard.
- **Post-fit temporal helpers name the marker the user called, not always `temporal_latent()` (refs #1286).** For a `temporal_indep()` or `temporal_dep()` fit, `predict(fit, newdata)`, `confint`, `bootstrap_ci` and `ordination_uncertainty` now say "not available for `temporal_indep()` fits" (or `temporal_dep()`), and the closing action line of the `forecast_temporal`, `bootstrap_temporal` and `profile_temporal` refusals reads "See `temporal_indep()` for the admitted temporal workflow." The `temporal_latent()` texts are unchanged byte for byte. Wording only: no rule, error kind or fit result changes. Not covered: `compare_temporal` (several fits) keeps the default action line, and the parser refusals are in #1288. The R twin (gllvmTMB #1812) is still open, so indep and dep wording differs from R until it lands.
- **`bridge_fit`: `ci_seed` must be an integer.** A fractional, NaN or string seed used to die with `InexactError` or `MethodError` inside `Int(...)`; it now throws `ArgumentError: bridge_fit: ci_seed must be an integer (got ...)`, including when `ci_method` is `"none"`. Integral `Float64` values such as `2.0` are still accepted (refs #1246).
- **`link_residual`, `communality`, `sigma_y_site` and `correlation`: a (family, link) pair with no link-implicit residual variance throws an `ArgumentError` (refs #1161).** A fit that converged with Beta and probit or cloglog, or Poisson and identity, used to stop these extractors with `MethodError: no method matching _link_residual_one(...)`, which names an internal function. They now throw an `ArgumentError` naming the family and the link, as the Binomial path already did. Defined pairs return the same numbers as before; only the error type and message change for pairs that had no value.
- **`temporal_indep()` and `temporal_dep()` refusals name the marker the user called (refs #1286).** The shared parser (`_parse_temporal_term`) and the three marker constructors in `src/temporal.jl` hard-coded `temporal_latent()`, so a two-trait `temporal_indep()` fit was told `` `temporal_latent()` requires at least three traits. `` Now every refusal in the parser and in the constructors names the marker of the term in hand: the four messages that said `temporal_latent()` in their first or action line (complete Gaussian response, the `0 + trait | series` bar form, the one trait-intercept block with its long-form hint, the three-trait rule) and the default closing line `See ...()` of all the others (one temporal term only, missing column, `time` checks, identifiers, three ordered occasions, the `replicate` checks, panel checks, and the constructor argument checks). A `temporal_latent()` call gets the same text as before, byte for byte. It is message only: the same inputs are refused in the same order, the three-trait rule still applies to all three markers (whether `temporal_indep()` / `temporal_dep()` should keep it is a separate design question), and error types are unchanged. Still naming `temporal_latent()`: the rank-one check (`d = 1`), which only `temporal_latent()` can reach; the `predict(fit; newdata)` refusal and the iid-inference refusal in `src/temporal_methods.jl`, which say `temporal_latent()` for any temporal fit. The post-fit helper refusals in `src/temporal_methods.jl` (`forecast_temporal`, `bootstrap_temporal`, `profile_temporal`, `compare_temporal`) also still close with the default `See `temporal_latent()` ...` line for any temporal fit. The unit / unit_obs helper refusals outside the parser carry their own action lines and name no marker. The cross-source refusal keeps its own text, which recommends `temporal_indep() + ...` cells to every marker. The R twin, gllvmTMB issue 1812, is still open, so the indep and dep wording now differs from R until it lands. `test/test_temporal_refusal_marker_name.jl` pins it.
- **AGHQ fitters keep the Laplace fit when the quadrature run never produced an AGHQ estimate (all seven AGHQ fitters; ordinal also on a moved failure stop).** Applies to `fit_poisson_gllvm`, `fit_binomial_gllvm`, `fit_gaussian_gllvm`, `fit_nb_gllvm_grouped_aghq`, `fit_tweedie_gllvm_grouped_aghq`, `fit_delta_gamma_gllvm_aghq` and `fit_ordinal_gllvm_pertrait_aghq` (also reached through `fit_gllvm(...; aghq=...)`). **Rule 1 (all seven):** a usable AGHQ run that never left its start (`parameter_shift == 0`) and did not converge now returns the Laplace fit with `integration.actual = :laplace` and `integration.reason` set to the run's own stop reason (for example `:adaptation_cap`, `:no_merit_descent`, `:warm_start_stagnation`, `:final_stationarity_lost`), and emits one warning. Before, these calls returned an unconverged fit typed as AGHQ. **Rule 2 (ordinal only):** a run that moved but stopped on `:adaptation_failed` or `:optimizer_failed` before converging is also discarded when the Laplace fit converged; the warning prints both log-likelihoods. Poisson, Binomial, NB2, Tweedie and Delta-Gamma still return the moved AGHQ point in that case; the asymmetry rests on one ordinal fixture and the siblings have not been examined (no follow-up issue filed yet). **What changes for callers:** `loglik`, `integration.actual`, `integration.reason`, and which post-fit routes apply (`confint` on the frozen-node AGHQ objective no longer applies to such a fit, and for Gaussian the AGHQ-recorded routes are switched off, though the Gaussian value is label-only because AGHQ is exact there). `fit.converged` is the returned Laplace fit's flag and can be `true` while `integration.result.selected.converged` is `false`. `aghq_control = (n_adapt = 1,)`, which used to give the AGHQ objective at the Laplace estimate with a warning, now returns the Laplace log-likelihood. The rule is a knife-edge: an exact zero move is discarded, a small nonzero move (1e-3 in one Poisson probe) is kept. The ordinal fitter gained an internal keyword `_adapt_hook` (test seam, default `identity`; not part of the public API). Tests: `test_aghq_ordinal_unmoved_fallback.jl`, `test_aghq_unmoved_fallback_siblings.jl`, `test_aghq_ordinal_failure_fallback.jl`. Not verified against R `gllvmTMB` for the rule-2 case.
- **Gaussian profile likelihood: the Woodbury quadratic is computed in its nonnegative form, removing a `DomainError` (src/profile.jl).** `gaussian_profile_nll` and `profile_recover` formed `r'D^-1 r - w'A^-1 w` by subtraction; with no fixed-effect design and a large unabsorbed mean (about 1e6 with scale about 1e-3) the true value fell below rounding error and `log` of a negative number threw, or, short of that, returned a silently wrong value. They now use `(r - L z)'D^-1 (r - L z) + z'z`, the same quantity in exact arithmetic. Values agree with the old form to about 1e-16 where it was accurate; the old form was the wrong one in the cancellation regime. Cancellation is reduced, not removed (`e_r = r - L z` still has absolute error about `eps * |r|`). **Not changed:** the GLS branch (`profile_beta = true`, `quad_y - dot(beta_hat, v)`) has the same subtraction and is internal-only; the public `fit_gaussian_gllvm(Y; K, X = ones(p, n, 1))` was not affected in the probes run. Regression test `test_profile_quad_cancellation.jl` is now wired into `runtests.jl`.
- **`bridge_fit`: `ci_nboot` must be a positive integer when `ci_method = "bootstrap"`. Behaviour change for direct Julia callers.** `ci_nboot = 0` returned all-NaN intervals with an empty `ci_note` on the Laplace one-part routes, and a fractional value died with an `InexactError`; both now throw an `ArgumentError` naming `ci_nboot`. An integral `Float64` (R sends doubles) is accepted. Other CI methods are unchanged. The gllvmTMB wrapper already refuses `ci_nboot < 1` and sends an integer, so R users see no change. Small positive values (1 to 6 on the check data) are still accepted and still give all-NaN intervals with an empty `ci_note`.
- **`fit_poisson_gllvm` / `fit_gllvm(Poisson())` and `fit_zip_gllvm` / `fit_gllvm(ZIPoisson())` warn when a species column is all zero in every observed cell.** Such a column has no finite maximum-likelihood intercept. Measured on main (p = 4, n = 40, one all-zero species): Poisson ended at logLik -170.33 with `converged = true` and an intercept of -25.8, ZIP at -181.10 with `converged = true`, both with no message. The new warning names the species columns and says the intercept is not identified; for ZIP it adds one sentence saying the zero-inflation term of such a species also runs off (measured on 24 ZIP fits with one all-zero species: its zero-inflation logit ended between +13 and +1600 and its count intercept between -12 and -1500), and the Poisson text does not have that sentence. It is a message only: no fitted number, `converged` flag, default or refusal changes, and a column with even one non-zero observed cell (a sparse column) is silent. This is a new warning, not a copy of an existing one. It uses `@warn` with `maxlog = 1` and an id made from the fitter and the column list, so a console shows one message per distinct (fitter, columns) pair per session: Poisson and ZIP warn separately, and a second data set with other all-zero columns warns again. One public call emits one record, also with `n_init > 1` (only the first start checks), `aghq`, and the Fisher restart and nested Poisson fit inside `fit_zip_gllvm`. The warning also appears in `bridge_fit` for the `"poisson"` and `"zip"` families, and in each fit of `select_lv` and `cv_gllvm` (one per latent dimension or fold; the console dedups equal messages). The refits inside `confint(...; method = :bootstrap)` and `confint_lv_effects(...; method = :bootstrap)` are silent: simulated data can grow new all-zero columns, which would print a message per replicate, and the fit being bootstrapped has already warned. A `mask` or zero weight is respected (a column with no observed cell is not flagged). Routes not covered: the covariate, row-effect, mixed, grouped, variational, phylogenetic, spatial, reduced-rank, constrained and `fit_zip_gllvm_cov` / `fit_zi_gllvm` fitters. NB2 and Binomial do not have an all-zero-column warning of their own: their existing warnings (Poisson limit, Laplace saturation) fire on other conditions.
- **An explicit `mask` of another size than `Y` is a `DimensionMismatch` on the Laplace and ordinal fitters.** With a 6 x 40 `Y`, a 7 x 40 mask was accepted and gave `loglik = -Inf`, a 6 x 41 mask was accepted with its extra column ignored, and a 5 x 40, 40 x 6 or length-240 mask gave a raw `BoundsError`. `fit_gllvm` (Poisson, NB2, Binomial, Gamma, Beta and the other Laplace routes), the direct `fit_*_gllvm` fitters and the ordinal fitters now throw `DimensionMismatch: mask is (a, b); Y is (c, d)`, as the Gaussian and variational fitters already did. A mask of the right size, of any element type accepted before, behaves as before (11 masked fits compared bit for bit). `nobs`, `bic`, `predict`, `fitted`, `residuals` and `getLV` with a mask are not covered by this check.
- **Fitters without mask support refuse a mask or `missing` responses with an `ArgumentError` (refs #1217).** A masked call, or a `Y` holding `missing`, to a route whose fitter takes neither used to end in a raw `MethodError` naming an internal signature (`fit_row_random_gllvm`, `fit_rrr_gllvm`, `fit_constrained_gllvm` / `fit_concurrent_gllvm`, `fit_quadratic_gllvm`, `fit_studentt_gllvm`, `fit_lognormal_gllvm` (missing only; it already refused a mask), `fit_zi_gllvm` (mask only; it already refused missing), `fit_zip_gllvm` and `_cov`, `fit_zinb_gllvm` and `_cov`, `fit_zib_gllvm` and `_cov`, `fit_hurdle_poisson_gllvm`, `fit_hurdle_nb_gllvm`, `fit_delta_lognormal_gllvm`, `fit_delta_gamma_gllvm`, `fit_beta_hurdle_gllvm`, `fit_mixed_gllvm` (mask only; it fits `missing` where it did before), `fit_gaussian_reml`, `fit_phylo_glm`, `fit_spde_latent_gllvm`, `fit_grouped_gaussian`, `fit_grouped_nongaussian`, `fit_precision_multivariate` (a dense real `Y`), `fit_joint_phylo_grouped_gaussian`), also through `fit_gllvm` and the `gllvm` formula route (`row_eff = :random`, the zero-inflated, two-part and Student-t families). They now throw one `ArgumentError` that names the route and says that a mask (or missing responses, with the first missing trait and unit) is not supported, in the wording of the existing `fit_lognormal_gllvm` refusal (`fit_gaussian_reml`'s `missing` message names the fitter and points to `fit_gaussian_gllvm`, which derives a mask from `missing`); the check runs before any work. **No mask support is added** on these routes (that is a separate question), and no call that ran before changes (a mixed-family `Y` with `missing` in a Normal row still fits): routes that take a mask are untouched, and a `Union{Missing,Real}` matrix with no missing cell is passed on as a plain real matrix. `NaN` in `Y` with no mask is not changed. `test/test_mask_unsupported_routes_1217.jl` pins it.
- **`augmented_phy` and `edge_phy` refuse duplicate tip names (refs #1165).** A Newick string such as `((t1:1,t1:1):1,(t3:1,t4:1):1);` was accepted by both parsers, so a name-keyed lookup silently merged two tips; `fit_phylo_latent_gllvm` already refused it. Both now throw `tree tip names must be unique; duplicated: t1` (every repeated name is listed). Behaviour change: input that parsed before is now an error. Not changed: unnamed tips (empty label) are not checked, and the error type is the parsers' existing `ErrorException`.
- **`fit_gllvm` and `gllvm` refuse a response matrix with no sites or no species (refs #1188).** A `p x 0` matrix returned `logLik = 0.0` with `converged = true` (Poisson, Binomial, Gamma, NB2) or `converged = false` (Beta, ZIP), and a `0 x n` matrix ended in a raw `BoundsError` (Poisson, Binomial, Beta, ZIP), an empty-reduction error (Ordinal) or `logLik = 0.0` (Gamma, NB2). Both now throw `ArgumentError: fit_gllvm: Y has no sites (0 columns); Y is 5 x 0 and a fit needs at least one species and one site` (or `no species (0 rows)`, or both). Behaviour change: input that returned a fit object, or a different error, is now this `ArgumentError`. Not changed: the direct `fit_<family>_gllvm` functions (no shared entry check), and a Binomial fit whose trial counts are all zero (the matrix is not empty).
- **Ordinal fitters accept integer-valued float codes and refuse non-integers with a clear error (refs #1191).** `fit_gllvm(Y; family = Ordinal())`, `fit_ordinal_gllvm`, `fit_ordinal_gllvm_pertrait`, `fit_ordinal_gllvm_pertrait_cov` and the AGHQ ordinal fitter used to throw a `MethodError` naming an internal function for a `Float64` matrix holding codes such as `1.0, 2.0, 3.0`. They now accept it and give the same fit as the `Int` matrix. A non-integer or non-finite observed cell (`1.5`, `NaN`) is an `ArgumentError` naming the fitter and the first offending cell; an integer-valued code outside `1..C` (`0.0`) keeps the existing out-of-range level error. Cells hidden by `mask` are not checked. `Union{Missing,Int}` input is not changed.
- **The variational objectives and `confint(...; objective = :va)` refuse `missing` and NaN in `Y` with an `ArgumentError` (refs #1144).** `poisson_`, `nb_`, `binomial_`, `gamma_`, `exponential_`, `beta_` and `delta_gamma_marginal_loglik_va` used to throw a `TypeError`, `MethodError` or `InexactError` for `missing` and return a NaN objective for NaN; `confint` and `vcov` with `objective = :va` returned an all-NaN interval table. Each now throws one `ArgumentError` naming the function and the first offending cell, with the count of such cells. NaN is not read as a missing value. Cells hidden by `mask = false` are not read and not checked, so the VA fitters (which validate `Y` themselves) are unchanged; `confint(objective = :va)` still takes no mask. The default Laplace `confint` route with `missing` or NaN in `Y` is not covered here.
- **`fit_mixed_gllvm` / `fit_gllvm(Y; family = [...])`: an unsupported family marker gets the documented `ArgumentError` with the default links too (refs #1224).** The family-layout check, which holds the message "fit_mixed_gllvm v1 supports Normal, Poisson, Binomial, NegativeBinomial, Gamma, Beta per trait", now runs before the default-link step. Before, a Tweedie, NB1, zero-inflated, two-part (delta and hurdle), ordered-beta, Exponential or Bernoulli marker raised `MethodError: no method matching default_link(::X)` unless `links` was passed. (Student-t, log-normal and ordinal markers already gave the documented `ArgumentError` and are unchanged.) Supported mixes are bit-for-bit unchanged and no default, tolerance or public API changes. New `test/test_mixed_unsupported_family.jl`.
- **`NB1`: the expected Fisher weight is no longer (1 + phi) times too large at large counts (refs #65).** `_nb1_fisher_mu` started its sum at P(y = 0) = (1 + phi)^(-mu/phi), which is exactly 0 once (mu/phi) log(1 + phi) is above about 745 (mean counts of a few hundred and up); the sum then returned the tail term, a weight (1 + phi) times the true expected information. In that regime (and where the mass would pass the 10 000-term cap) it now sums over 14 standard deviations of the mean. Effects: the per-site Fisher mode search takes the right Newton step (about 5 steps instead of about 40 at counts near 1e4). The default `hessian = :observed` Laplace objective does not change except for mode-search stopping noise (at most 5e-9 at fixed parameters on the check data). An explicit `hessian = :fisher` objective at large counts does change, because its log-determinant used the wrong weight (by 5 to 14 log-likelihood units on the check data). Weights where neither condition holds are unchanged bit for bit; a window longer than about 2e5 terms (mu (1 + phi) above about 5e7) keeps the old path, so the weight there is still off (measured 1e-3 to 1e-2 relative).
- **`confint`, `profile_ci` and `bootstrap_ci` on a Gaussian fit made without a mask refuse `missing`, NaN or Inf in `y` with an `ArgumentError` (refs #1144).** Wald and profile intervals came back all-NaN, and the bootstrap ignored the cells, when `y` held such a cell. They now throw an `ArgumentError` naming the first cell. A fit made with a mask (including a mask derived from `missing`) keeps its own route and is unchanged, and complete `y` is unchanged. No signature changes and no new methods: `confint(fit, y::AbstractMatrix)`, `profile_ci` and `bootstrap_ci(fit; y)` already accept any matrix type. Not covered: the variational and Laplace-family `confint(fit, Y)` routes (`confint_family.jl`).
- **`getLV` (and so `predict` and `residuals`) refuses a `Y` with the wrong number of rows for `OrdinalFit`, `OrdinalPerTraitFit`, `OrderedBetaFit`, `COMPoissonFit`, `BetaBinomialFit` and `BetaBinomialGroupedFit`.** A `Y` whose row count differs from the fit's trait count used to reach an `@inbounds` per-site mode search that read past the end of the column: the ordinal fits ended in a `BoundsError` with a garbage index, `BetaBinomialFit` in a `DomainError`, `BetaBinomialGroupedFit` in a `BoundsError`, and `OrderedBetaFit` and `COMPoissonFit` silently returned a result. All six now throw a `DimensionMismatch` (`getLV: Y has R rows but the fit has p traits`), as the other families already do. A correctly shaped `Y` is unchanged.
- **`nobs(fit, y)` works for the fits made from a response vector; the `nobs(fit)` error names a call that exists (refs #1164).** `nobs(fit)` on a `PhyloGaussianFit` (`fit_phylo_gaussian`), a `BranchREFit` (`fit_branch_re`, `fit_branch_re_dense`) or a `MultinomialFit` (a length-`n` `Y`) throws an `ArgumentError` telling the user to call `nobs(fit, Y)`, but these fitters take a vector and `nobs(fit, y)` with that vector was a `MethodError`. The vector form now exists for those three types and returns what the matrix method returns for `reshape(y, :, 1)` (`length(y)`, less `missing` cells, or `count(mask)`). The error text now says `nobs(fit, y)` for a fit made from a vector. No other `nobs` method, count rule or fit changes. Not changed: for a one-hot `K x n` multinomial `Y` the existing matrix method counts `K*n`.
- **Three unclear errors on inputs that already failed now say what is wrong (refs #1165).** A Newick string with no branch lengths gave "branch length must be > 0; node 1 has length 0.0" from `augmented_phy` and `edge_phy`, the same text as a real zero-length branch; when every non-root length is 0 the message now says the string has no branch lengths and shows the `:length` form. The "tree is not binary" error from `augmented_phy` and `edge_phy` now adds that `fit_phylo_latent_gllvm(...; tree = ...)` accepts a polytomy (its first sentence is unchanged). `spde_mesh_delaunay` with a NaN or Inf coordinate raised a Bowyer-Watson `ErrorException` blaming duplicate or collinear points; it now throws an `ArgumentError` naming the first row with a non-finite coordinate. Input that was accepted before is still accepted: duplicate tip names in `augmented_phy` / `edge_phy`, the fourth item in #1165, are not touched.
- **`bridge_fit` fills `ci_note` when every interval bound is NaN (refs #1157).** A bootstrap with fewer than 10 usable replicates (for example `ci_nboot = 5`) forms no percentile bound, so every bound was NaN while `ci_note` was `""`; a caller could not tell "not computed" from "computed". When a native CI table has bounds, all of them NaN, and no note was given, `ci_note` now says so and, for `bootstrap`, names the 10-replicate minimum and the number of converged replicates (for `profile` and `wald`, that the interval could not be computed for any parameter). No bound, estimate or `converged` value changes; payloads with any finite bound keep `ci_note == ""`. Partly NaN tables (some finite bound) are unchanged. The R wrapper keeps a non-empty note in the CI data frame and attributes and sets `ci_status = "unavailable"` only when there are no endpoints; it raises no warning for a note.
- **`fit_gllvm` and `gllvm` name `K` when it is negative or not an integer (refs #730, refs #1188).** `fit_gllvm(Y; K = -1)` surfaced as `ArgumentError: invalid Array dimensions` from inside the fitter (Poisson, NB2, ZIP, the row-effect routes and others), and `K = 1.0` as a `TypeError` on the fitter's keyword. Both now throw `ArgumentError: fit_gllvm: K must be a non-negative integer (got K = ...)`; `num_lv` is checked the same way, and `gllvm(@formula(...); K = -1)` throws the same message under `gllvm`. Message only: both inputs already failed. Not changed: `K = 0` (a GLM fit, see #1146), `K > p` (still the packing layer's `K must lie in 0:p`), a negative Gaussian `K` (the Gaussian fitter already says `K must lie in 1:p`), `family = Multinomial()` (it keeps its own message about `K`), the per-column `family = [...]` route (`K = -1` still reads `invalid Array dimensions`), `gllvm(...; K = 1.0)` (still a `TypeError` on the `K` keyword), and the direct `fit_<family>_gllvm` functions and `fit_gllvm_cov`, which have no shared entry check, so `K = -1` there still reads `invalid Array dimensions`.
- **`gllvm(@formula(...))`: a covariate column that holds a `missing` is an `ArgumentError` (refs #1190).** It used to stop with `KeyError: key missing not found` inside `StatsModels.schema`. The wide formula front end now checks the columns the formula uses as bare terms (alone or in an interaction) on every route and throws an `ArgumentError` that names the column, the number of `missing` values and the first site. A column used only inside a function, such as `coalesce(x, 0.0)`, is left to that function, as before; a column the formula does not use may still hold `missing`, and a `Union{Missing,T}` column with no `missing` is read exactly as before. NaN and Inf in a covariate are not covered here.
- **`confint` / `vcov` on a masked zero-truncated Poisson, zero-truncated NB2 or NB1 fit no longer depend on the value held in a masked cell (refs #730).** The fitters drop masked cells, but the truncated `confint` adapters ran `round.(Int, Y)` over the whole matrix, so a `NaN` in a masked cell threw `InexactError` in `confint` (and `vcov`, and the profile route) after a fit that had succeeded; the NB1 adapter passed the `NaN` to its objective and refused with an `ArgumentError`. Masked cells are now replaced by a placeholder before the conversion, so `confint` agrees with the fitter on what a masked cell is. Results for unmasked fits and for masked fits without a `NaN` are unchanged, and a `NaN` in an observed cell is refused as before. Not changed: `missing` in `Y` passed to `confint`, and the grouped, per-trait and beta-binomial adapters, whose fitters still reject a masked `NaN` at fit time.
- **Behaviour change of the `converged` flag only: `fit_spde_gaussian` and `fit_spde_latent_gllvm` report `converged = false` when the optimiser ends at its start (refs #1220).** "Ends at its start" is narrow: Optim accepted no iteration, or returned a parameter vector exactly equal to the start vector (for example a `g_tol` above the gradient scale, so the start is accepted at once). Before, such a fit reported `converged = true`. No start value, tolerance, default or estimate changes, and a fit that moves keeps `converged = true` with identical estimates and `loglik`. A fit that moves a little from a bad start (the 1e-3 coordinate-scale case in #1220) is not caught by this rule.
- **Gamma sibling densities no longer cancel at large shape (refs #1175, #1143).** The stable Gamma log-density added for `_glm_logpdf(::Gamma, ...)` is now also used by the other places that evaluated the same expression: the shared-shape analytic-gradient kernel (`_gamma_logker`, so the derivative in `log(alpha)` no longer cancels `alpha (log alpha - digamma(alpha))`: scaled error at most 4.5e-16 against BigFloat at shapes 1e4 to 1e18 and 1.6e-13 at 1e3, old form up to 1.0 at 1e14), the missing-predictor kernel (`_gamma_logpdf_full`), the delta-Gamma AGHQ cell density (`_delta_gamma_logf`) and the cross-validation cell log-likelihood. From shape 1e3 upward they call `_gamma_logpdf`; below it each keeps its original expression, so ordinary fits are bit-identical. Defaults, tolerances and the public API are unchanged. Not changed: the delta-Gamma positive part in the Laplace fit (`_tp_pieces`, awaiting a ruling because it moves the Laplace stage of one existing AGHQ routing test), the variational Gamma and delta-Gamma ELBOs (`variational_gamma.jl`, `variational_dgamma.jl`), which are expectations of the log-density under the variational distribution rather than this expression, and the hand-written ELBO gradients. This removes the density artefact only; it does not by itself stop a fit from running to a very large shape.
- **Gamma conditional log-density no longer cancels at large shape (refs #864, #1143).** `_glm_logpdf(::Gamma, ...)` called `logpdf(Gamma(a, mu/a), y)`, which subtracts two terms of size `a log a`; at shape near 1e18 Float64 leaves an error of about 1e4 per observation, so a fit that ran to such a shape could report a large positive log-likelihood (per-trait USairpollution gave +1.34e6 when Julia was started without `--check-bounds=yes`; the exact value at that point is about -1297.45). From shape 1e3 upward the density now uses a Stirling series for `a log a - loggamma(a)` and `a (u - log1p(u))` for the kernel; below 1e3 the original call is kept, so ordinary fits are bit-identical. Defaults, tolerances, the #864 warning and the public API are unchanged. Other Gamma and Beta density expressions with the same cancellation are not changed here. On per-trait USairpollution the `manu` shape now ends near 1e10 in both modes with log-likelihood -1297.33487 (gllvmTMB: -1297.334874), instead of 3.7e5 with `--check-bounds=yes`.
- **Beta conditional log-density no longer cancels at large precision (refs #1143).** `_glm_logpdf(::Beta, ...)` called `logpdf(Beta(mu phi, (1 - mu) phi), y)`, which forms `loggamma(phi) - loggamma(mu phi) - loggamma((1 - mu) phi)` from three terms of size `phi log phi`; Float64 leaves an error of about 1e-9 per observation at phi = 1e6, 2e-3 at 1e12, 0.9 at 1e15 and several hundred at 1e18, so a fit that ran to such a precision could report a large positive log-likelihood. When both `mu phi` and `(1 - mu) phi` are at least 1e3 the density now uses a Stirling series for the three `loggamma` terms (the large terms cancel analytically; the remaining bracket is evaluated without cancellation near `y = mu`). The new form agrees with a 512-bit BigFloat evaluation to a few times 1e-15 of the value on the tested grid (phi 1e3 to 1e20), and ForwardDiff derivatives in `mu` and `phi` pass through it. Below the threshold the original call is kept, so a fit whose shape parameters stay below 1e3 throughout optimisation is bit-identical; a fit that passes through the region on the way (one grouped Beta fit with precision up to 2e3 did in testing) can differ in the last digits and in iteration count, and is then more accurate. The same function now serves the Beta-hurdle and ordered-Beta positive parts, the grouped-dispersion fitters (through `_glm_logpdf`), the cross-validation cell log-likelihood, and the density kernels used by the analytic gradient (`_beta_logker`), the missing-predictor fit and the variational Beta fit. Defaults, tolerances and the public API are unchanged. Not changed: the Beta cdf used for randomized residuals and the cross-validation score (`cdf` is not the cancelling expression) and the beta-binomial pmf (a different density). This removes the density artefact only; it does not by itself stop a fit from running to a very large precision.
- **`confint` on grouped Beta fits no longer clamps `Y` at 1e-6, so the rebuilt objective matches the fit (refs #1155).** The Beta grouped kernel clamps y at `[1e-12, 1 - 1e-12]` (gllvmTMB's `y_safe`) and the fitter passes `Y` to it unclamped, but the `confint` adapters for `BetaGroupedFit` and `BetaGroupedCovFit` clamped `Y` to `[1e-6, 1 - 1e-6]` first. A response below 1e-6 (or above `1 - 1e-6`) therefore gave a rebuilt objective below the fit's `loglik` (424.5225 against 425.1139 on the #1155 data, one response at 3.7e-7), and `confint(fit, Y; method = :wald)` and `bridge_fit(...; ci_method = "wald")` refused a converged fit. The adapters now pass `Y` as given, as `BetaFit` already did. Data whose responses all lie inside `[1e-6, 1 - 1e-6]` gives the same objective as before; for the rest the intervals now belong to the fit's own objective (for responses between 1e-12 and 1e-6 the old objective differed, and for small differences the refusal guard did not fire, so those intervals shift slightly). The bootstrap data generator still clamps simulated responses at 1e-6; not changed.
- **`confint` on grouped Gamma fits no longer floors `Y` at 1e-9, so the rebuilt objective matches the fit (refs #1155).** The Gamma grouped kernel and both fitters use `Y` as given (the fitters refuse `y <= 0`), but the `confint` adapters for `GammaGroupedFit` and `GammaGroupedCovFit` floored `Y` at 1e-9 first. A response below 1e-9 therefore gave a rebuilt objective that differs from the fit's `loglik` (-295.605 against -295.464 with one response at 3e-10; above it, not below, on other data): `confint(fit, Y; method = :wald)` refused a converged `GammaGroupedFit`, and on a `GammaGroupedCovFit`, which has no objective guard, it silently returned intervals computed on the wrong objective. The adapters now pass `Y` as given. Data whose responses all exceed 1e-9 gives the same objective and bit-identical intervals as before. The bootstrap data generator is unchanged.
- **`cv_gllvm(split = :species, family = Binomial(), N = N)` scores each held-out cell with its own trial count (refs #769).** The held-out species are not among the training species, so the Binomial cell density was read at `N[1, s]` instead of `N[t, s]`. With row-varying `N`, any held-out cell with `y > N[1, s]` made its fold log-likelihood and `loglik` `-Inf`, and every other cell was scored with the wrong trial count. `predictions` and `mse` already used `N[t, s]` and are unchanged. Only the trial count passed to the Binomial density changes: `:random`, `:site`, constant `N` and the other families give bit-identical results. The per-species dispersion lookup of the other families under `:species` is not changed here.
- **`cv_gllvm` scores each held-out cell with its fitted dispersion for grouped fits (refs #1211).** `split = :random` and `:site` now read the NB2 `r_group`, and the Beta `φ` and Gamma `α` vectors of a grouped fit through `group[t]`, the species-to-group index. Before, a grouped NB2 fit (`disp_group`) had no `r` or `rvec` field, so every cell was scored with `r = 1`, and a Beta or Gamma fit with fewer groups than species indexed the group vector by species number. The reported `loglik`, MSE inputs and Dunn-Smyth residuals change for those fits; shared and per-species layouts are bit-identical. A grouped NB2 fit with a group at the Poisson boundary (`r_group` above 1e6, flagged in `dispersion_boundary`) is still scored with the Float64 `NegativeBinomial` density, which is inexact there (about 1e-7 at `r` of 1e9, and wrong by thousands or more from 1e12 times the mean); the stable `_nb2_logpdf_mean` is not used in `cv_gllvm` yet. `split = :species` is unchanged: a held-out species has no dispersion of its own, which dispersion it should get is still open, and it keeps the earlier lookup (`1` for grouped NB2). What is scored, defaults and the public API are unchanged.
- **`nobs(fit)` for an `SPDELatentFit` counts `p` times the sites, not `p` times the mesh nodes (refs #1164).** `nobs` used the number of mesh nodes as the unit count, so 6 species at 100 sites on an 82-node mesh reported 492 instead of 600, and 4 species at 60 sites on a 16-node mesh reported 64 instead of 240; `bic(fit, nobs(fit))` used that wrong n. `nobs` now uses the stored `p x M` trial matrix `N`, which gllvmTMB's twin also counts as `p` times sites (R `nobs` 600 for the first case). **Behaviour change:** `nobs(fit)` changes for every fit from `fit_spde_latent_gllvm`; the fitted values, `dof` and `aic` are unchanged, and `bic(fit, Y)` was already correct because it counts `length(Y)`. A fit built by hand without `N` keeps the node count. `nobs(::SPDEGaussianFit)` still returns the node count and is not changed here.
- **`fit_rrr_gllvm` and `fit_quadratic_gllvm` return a fit instead of throwing `DomainError` when a line-search step underflows the dispersion.** The family marker was built from `exp(log-dispersion)` outside the objective's `try`, so a step that made the dispersion exactly 0.0 (NB2, Beta, Gamma) escaped the fit as the `DomainError` from `Distributions`. It is now built inside the `try`, and such a point gets the 1e12 failure value, as in the constrained, covariate, fourth-corner, row-effect and species-covariate fitters. On a 10 x 80 NB2 community that the CRAN `gllvm` fits (logLik -1626.207), `fit_rrr_gllvm` now returns the same log-likelihood. Fits that already succeeded are bit-identical. No default, signature or tolerance change.
- **Ordinary and per-species Gaussian fitters derive an observation mask from `missing` in `Y` (#1107).** `fit_gaussian_gllvm`, `fit_gllvm(Normal())`, and `fit_gaussian_pervar_gllvm` used to throw `MethodError` when `Y` contained `missing` and `mask` was omitted. They now derive the same mask as the Poisson fitter (`false` where `Y` is `missing`) and emit one `@info` (`maxlog=1`) that the mask was derived. An explicit `mask` does not emit it. A `missing` cell marked observed is an `ArgumentError`. The shared-residual route uses the existing masked exact marginal. The per-species route drops unobserved cells from the marginal (each site contributes the normal density of its observed subvector) and profiles intercepts or `X` coefficients by GLS on the observed cells; that incomplete-data fit uses L-BFGS even when `method=:em`. Complete data is unchanged. Structured Gaussian routes that already refuse a mask (`lambda_constraint`, phylogenetic and diagonal random effects, `X_lv`) still refuse. The derived mask is not stored on the fit; `predict_missing` still needs it passed again. Variational fitters derive their mask the same way; see the #1108 entry.
- **NaN or Inf at an observed cell of `Y` is an `ArgumentError` on `fit_gaussian_gllvm` (refs #1107, refs #1108). Behaviour change.** `fit_gaussian_gllvm(Y; K = p)`, and so `fit_dep_gllvm` (which forces `K = p`) and `fit_gllvm(Y; family = Normal(), K = p)`, returned `loglik = NaN`, `converged = false` and no message when `Y` held a NaN or Inf; at `K < p` the same data raised an unnamed LinearAlgebra error (`matrix contains Infs or NaNs`). They now throw an `ArgumentError` naming the fitter and the first offending cell, with the same text as the Laplace fitters. NaN is not treated as a missing value; use `missing` or `mask = false`. Cells hidden by `mask` or `missing`, and all finite data, are unchanged.
- **VA fitters derive an observation mask from `missing` in `Y` (#1108).** `fit_poisson_gllvm_va`, `fit_binomial_gllvm_va`, `fit_nb_gllvm_va`, `fit_gamma_gllvm_va`, `fit_beta_gllvm_va`, `fit_exponential_gllvm_va` and `fit_delta_gamma_gllvm_va` used to throw `MethodError` on a `Matrix{Union{Missing,T}}`. They now derive the mask (the same NA rule as the Laplace fitters), drop those cells from the ELBO and the warm start, and emit one `@info` (`maxlog = 1`). A fully observed `Union{Missing,T}` matrix matches the plain fit and stays quiet. Pass `mask` to drop further cells; a `missing` cell marked observed still throws. Complete matrices are unchanged.
- **Covariate arrays with NaN, `missing` or Inf are an `ArgumentError` on the covariate-taking fitters (refs #1107, refs #1108). Behaviour change.** `fit_rrr_gllvm`, `fit_constrained_gllvm` (and `fit_concurrent_gllvm`), `fit_zip_gllvm_cov`, `fit_zinb_gllvm_cov`, `fit_zib_gllvm_cov`, `fit_gllvm_cov`, `fit_gllvm_speciescov`, `fit_fourthcorner_gllvm` (`Xenv`, `TR`), `fit_ordinal_gllvm_pertrait_cov`, `fit_multinomial_gllvm`, the grouped covariate fitters (`fit_nb_gllvm_grouped_cov`, `fit_beta_gllvm_grouped_cov`, `fit_gamma_gllvm_grouped_cov`, `fit_nb1_gllvm_grouped_cov`, `fit_beta_binomial_gllvm_grouped_cov`) and so the `gllvm(@formula(y ~ 1 + x), ...)` routes that reach them used to return `loglik = -Inf`, `converged = false` and no message when `X` held a NaN (a `missing` in `Xenv` gave the same). They now throw an `ArgumentError` naming the fitter, the array and the first offending entry. For the fitters that take `mask`, only covariate entries at observed response cells are checked, so a NaN hidden by `mask = false` or `missing` still fits and gives the same fit as clean covariates there. Clean covariates and every complete-data fit are unchanged.
- **New exports `bootstrap_Sigma_r` and `BootstrapSigmaR`: parametric percentile bootstrap of covariance summaries, following the pinned R `bootstrap_Sigma` (#1054, #1056, #1059, #1069, #1073).** Signature defaults are `n_boot = 999` and `conf = 0.95`; the result is a `BootstrapSigmaR` with point estimates, percentile limits, `n_failed` and `n_effective`. Tiers: `GllvmFit` reports tier B only (`Sigma`, `R`, `communality`; `ICC` is dropped, `cross_corr` is skipped); `TwoLevelFit` reports B and W plus `ICC_site`; `PrecisionMultivariateFit` and `JointPhyloGroupedGaussianFit` report the phy tier only. A `GllvmFit` with `K_W > 0`, pinned loadings or a phylogenetic block is refused. The legacy `bootstrap_Sigma` is unchanged. **Deviation from R:** the built-in `GllvmFit` refit (not a user `_refit`) uses `iterations = 2000, f_tol = 1e-12` when `has_diag` (the source also tests `K_W > 0`, but that fit is refused), because the sigma2_B, sigma2_W and sigma_eps^2 ridge otherwise hits the 500-iteration cap in about 0.4% of replicates; the `TwoLevelFit` and phy-tier refits keep the default controls. **Evidence limits:** the phy tiers have structural tests and Julia descriptive runs only, with no bootstrap-versus-R comparison, so they are not parity evidence. The capability row stays unbound.
- **`bootstrap_Sigma_r` follow-ups (#1076, #1081, #1083).** (#1076) `PrecisionMultivariateFit` refits no longer flood the log with the fitter's per-evaluation redundancy warning (silenced inside the refit loop only; driver warnings and exceptions are unchanged); `level` and `what` accept a `String` or a vector of `String`; the refusal for `what = :ICC` or `:cross_corr` alone names the classes that support `:Sigma`, `:R`, `:communality`; `result.what` echoes the request, and the `point_est` keys are the authoritative list. (#1081) For a `JointPhyloGroupedGaussianFit` the driver now refuses an ordinary group term with fewer than 3 groups, or one whose group indicators add no rank to a trait's fixed-effect design (exact aliasing with fixed group dummies; near-aliasing is not detected), and warns, once per term, when a term's variance is below 1e-8 of the trait's total variance. The thresholds are this driver's choices, not R's, and whether the `:phy` intervals are wrong in these cases was not assessed. (#1083) `n_cores > 1` runs the refits on Julia threads with draws bit-identical to `n_cores = 1` (the batch is simulated first from `seed`); `n_cores < 1` or `n_cores > Threads.nthreads()` throws `ArgumentError`, `InterruptException` stops the workers and is rethrown, and the fitter's once-per-session identification warning is lock-guarded in `src/fit.jl`. The threaded tests were run on Totoro with `-t 4`; default CI does not run threaded legs. Still no bootstrap-versus-R comparison for the phy tiers.
- **`fit_phylo_gaussian`, `fit_spde_gaussian` and `fit_relaxed_clock`: NaN or Inf in `y` is an `ArgumentError` (refs #730). Behaviour change.** These three fitters take no `mask` and no `missing`. A NaN or Inf in the response gave `loglik = -Inf` with `converged = false` (`negll = Inf` for `fit_phylo_gaussian`) or an all-NaN `RelaxedClockFit`, and no message. They now throw an `ArgumentError` naming the fitter and the offending indices (the count and the first cell for `fit_relaxed_clock`). Finite data is unchanged.
- **`fit_nb_gllvm` / `fit_nb_gllvm_grouped` (and `fit_gllvm(NegativeBinomial())`, shared or `disp_group`): opt-in `n_init` best-of-starts (#1022).** Same semantics and seeds as the Poisson `n_init` below. `n_init = 1` (the default) is the unchanged single-start fit. `n_init > 1` returns the converged fit with the highest log-likelihood over the usual start and `n_init - 1` seeded starts. On `vegan::mite` (`K = 2`) a random first start reports `converged = true` at logLik -3792.40, 33.3 below the -3759.09 that `n_init = 3` reaches; on `mvabund::spider` (grouped dispersion, `K = 2`) the default start stops at -706.431 and `n_init = 5` reaches -705.787, gllvmTMB's optimum. Fit time grows roughly with `n_init`. Not available with `aghq` in `fit_gllvm`; other families are not changed.
- **README optimizer example defines the count matrix `Y` (#1007).** The Poisson `optimizer = :bfgs` / `:lbfgs` block used an undefined `Y` and raised `UndefVarError` in a fresh session. It now uses the same responses-by-sites count matrix as the matched-start block below it. The confidence-interval block is also self-contained. No fitter change.
- **`fit_poisson_gllvm` / `fit_gllvm(Poisson())`: opt-in `n_init` best-of-starts (#915).** `n_init = 1` (the default) is the unchanged single-start fit. `n_init > 1` fits from `n_init` starts (start 1 is the usual warm start or your `Λ_init`; the others use seeded lower-triangular `0.3 * randn` loadings, so results are reproducible and the global random stream is untouched) and returns the converged fit with the highest log-likelihood. On `ade4::mafragh` (47 species x 97 sites, `K = 2`) the default start returns `converged = true` at logLik -1840.795, a local optimum 8.45 below the -1832.348 found by `n_init = 5`. Fit time grows roughly with `n_init`. Not available with `aghq` (which has `aghq_control.multistart`); other families are not changed. No warning is added when starts disagree.
- **`spde_fem` refuses a mesh node that belongs to no triangle. Behaviour change.** A mesh from `spde_mesh_delaunay` that included an exact duplicate point (or one closer than about 1e-12) left the duplicate as a vertex in no triangle. Its lumped mass was 0, the SPDE precision was singular, and `fit_spde_gaussian` returned `loglik = -Inf` with `converged = false` and no message, although the `spde_mesh_delaunay` docstring said `spde_fem` throws. `spde_fem` now throws an `ArgumentError` naming the nodes. Meshes in which every node is in a triangle are unchanged. A mesh with unused nodes cannot give a finite SPDE fit, so no input that gave a finite fit is refused. `spde_fem` called on its own with such a mesh used to return a zero in `Cdiag` and now throws.
- **`fit_zinb_gllvm` Laplace log-determinant now uses the observed count curvature (#932).** The ZINB count weight was the expected Fisher information, so `hessian = :observed` (the default) and `:fisher` gave the identical objective. That objective is biased: scored at the true parameters (p = 10, K = 2, r = 2, pi = 0.2) its maximiser over-estimates the zero-inflation logit `betaz` by about +0.16 and the bias does not shrink with n, so `confint(fit, Y; method = :wald)` for `betaz` covered 0.83 at n = 100. `:observed` is now the exact second derivative of the ZINB log-density (`_tp_observed_Wc_z(::ZINB, ...)`), with the same eigenvalue floor as the `zi_nbinom2()` route (`ZI_LAPLACE_EIGMIN_FLOOR`); the objective now equals an independent ForwardDiff Laplace and the `zi_nbinom2()` evaluator at equal dispersions, and the same shift is about 0 (`test/test_zinb_observed_laplace.jl`). `fit_zinb_gllvm` reports `converged = false` for an optimum within 10% of the floor, as `fit_zip_gllvm` does. Fitted ZINB values change in `fit_zinb_gllvm`, `fit_zinb_gllvm_cov` and every route that reaches the ZINB two-part Laplace with the default `hessian`; `hessian = :fisher` is unchanged. ZIB, hurdle-NB and beta-hurdle still use the Fisher weight (`TWOPART_KNOWN_OPEN`). `fit_zinb_gllvm_cov` does not get the not-converged-at-the-floor rule. The two-part eigenvalue floor is skipped at `K = 0` (`eigmin` throws on a 0x0 matrix, which turned every `K = 0` fit that has a floor into the `-Inf` sentinel; this also repairs `fit_zip_gllvm(Y; K = 0)`).
- **Tutorial: a `gllvm_anova` section with the status vocabulary and its limits (part of #108).** `docs/src/tutorial.md` now explains the `test` column (`chisq`, `chibar (q=...)`, `chisq (requested)`, `none`, `refused`), what makes the call throw, and three warnings: same data and nesting are assumed not checked, a `chisq` row is never a boundary test for a variance, dispersion or zero-inflation parameter, and the rank-step p-value is a rough guide because Wilks theorem fails for K versus K+1. `test/test_issue_108_anova_docs.jl` locks the wording and runs every behaviour the section states. Docs and test only: no `src/` change, and the default `test = :chibar` at a rank step is unchanged.
- **`confint(...; parm = "icc[t]", method = :profile)` is refused, as gllvmTMB withdraws the repeatability profile (#827).** The ArgumentError says the profile is withdrawn and points to `:wald` or `:bootstrap`, the same stance as communality, rho and proportion (2026-10-05 rulings) and as the two-level `repeatability_ci` (CI-ROUTE-009). **Behaviour change:** calls that used to return a penalty-based profile interval for `icc` and `repeatability` now throw. `:wald` and `:bootstrap` are unchanged; `profile_ci_derived` stays available as an exploratory internal function. gllvmTMB's reason for icc differs from its reason for the other three (its former profile estimated only a diagonal-companion ratio); the Julia refusal follows R's outcome, not its mechanism.
- **Grouped Gamma fits warn when a shape is above 1e5; new informational `dispersion_upper` field (refs #864).** On per-trait USairpollution (`K = 1`) the `manu` shape stopped at 3.7e5 (with the cancelling Gamma density; near 1e10 with the stable density, #1175) where gllvmTMB reaches 2.8e8; the log-likelihood differs by about 8e-5, so the likelihood is flat there, yet the fit reported `converged = true` with no flag. `fit_gamma_gllvm_grouped` and `fit_gamma_gllvm_grouped_cov` now emit a warning and `GammaGroupedFit` / `GammaGroupedCovFit` carry a per-group `dispersion_upper` (`α > 1e5`), shown in `show`. Warn-only, per the 2026-10-25 decision: `converged`, `dispersion_boundary` (still lower-end only for Gamma, 2026-09-29) and every fitted value are unchanged; positional constructors without the new field derive it from `α`. The threshold is a fixed 1e5, not configurable. The optional stable-density port is not included and stays a separate issue.
- **`bridge_fit` takes an `offset` for the Gaussian family (#912).** A new `offset` argument (scalar, length-`p` vector, `p x n` matrix, or `p x 1` / `1 x n` matrix) is forwarded to `fit_gaussian_gllvm` on the plain no-X route (with or without `mask`) and on the fixed-effect `X` route, so `gllvmTMB` `engine = "julia"` can fit Gaussian models with an offset. On the no-X route `alpha` is the trait mean of the offset-removed response, and `gradient_max` is `NaN` on an offset fit because its reconstruction has no offset term. Any other family, the mixed-family, `sources` and `phylo` routes, `X_lv`, `reml = true` and `ci_method` other than `"none"` raise `ArgumentError` instead of dropping the offset. Completes the offset half of #912; the `gllvmTMB` R side must still pass the new argument.
- **`fit_gllvm(Y; family = [one family per row])` routes to `fit_mixed_gllvm`; per-column family contract tested (part of #98).** A length-`p` family vector now works through `fit_gllvm` (it used to throw "family Array is not implemented") and returns the `MixedFamilyFit`; `num_lv` is accepted for `K`, and `row_eff`, `disp_group`, `pervar`, `grouping`, `phylo`, `weights`, `optimizer` and `link` (use `links`) throw an `ArgumentError`. New `test/test_mixed_contract.jl` pins the contract in the issue: a homogeneous vector matches the single-family fit (loglik within 1e-3), a block-diagonal Poisson plus Binomial problem factorises into its two single-family Laplace marginals (relative 1e-8), and the mixed gradient matches central finite differences to 1e-6 per block. Not done: the per-column kernel inside the other single-family fitters, and the engine-level refactor.
- **`fit_zip_gllvm`: the Laplace-guard warning names the cause and the `hessian = :fisher` remedy (#1006).** Since #913 (observed count curvature, #739) a ZIP fit whose observed-Laplace optimum runs to a singular site precision reports `converged = false`. On the Simulator 2 cell-10 data this happens on reps 2, 3, 4 and 6 of 8, the same reps where gllvmTMB `zi_poisson()` reports `convergence = 1` and `pdHess = FALSE`. The verdict is unchanged; the warning and docstring now say that the surface has no interior maximum there and that `hessian = :fisher` fits the Fisher-weight Laplace (8 of 8 converge on those data). Message and docs only: no fitted value changes.
- **Gaussian `profile_ci`: a constrained refit that did not converge is no longer used (#762).** An iteration-capped refit gave a shifted interval still labelled `:profile`; it now returns `NaN` for that bound, so `method` is `:partial` or `:failed`, as in the family profile since #504. The derived-quantity, confirmatory-loading and `B_lv` profiles are not changed.
- **`bridge_fit` accepts a Gaussian `mask` on the plain no-X route (#912).** `"gaussian"` joins the mask families; trait means are taken over observed cells and `mask` is forwarded to `fit_gaussian_gllvm`, so `logLik` and `converged` match the direct masked fit. Masked Gaussian with CIs, REML, `X` or `X_lv` still raises `ArgumentError`. The offset half of the issue (a new `offset` argument) is not included.
- **`cv_gllvm` Dunn-Smyth cell residuals no longer stop at 7.034 (#767).** `_cv_cell_eval` (Poisson, Binomial, NB2, Beta, Gamma, Exponential) now uses the tail-safe `_ds_z` instead of `clamp(u, 1e-12, 1 - 1e-12)`, so a count of 40 and a count of 100000 give different, finite residuals. Central cells are unchanged. The Tweedie cap in `postfit.jl` is untouched.
- **`confint_spde_latent` takes `α` from the fit and refuses data that is not the fit's (#779).** `SPDELatentFit` now stores `α`, and `confint_spde_latent` defaults to it instead of 2, so an `α = 1` fit no longer gets intervals from the `α = 2` precision. Before the Hessian, the objective at `fit.θ` must reproduce `fit.loglik` (relative 1e-4) or an `ArgumentError` is thrown, which also catches a wrong `locs`; an explicit `α` or `N` that differs from the fit's skips the check. **Behaviour change:** calls that used to return intervals for a mismatched `Y` or `locs` now throw. `getLV` and `predict` still default to `α = 2`.
- **`test/fixtures/comparator_targets.toml`: fixture index (#276).** Six existing fixtures indexed with target and claim boundary; index only, not comparator evidence, flips no covered row. `test/test_comparator_targets.jl` checks keys and paths.
- **An explicit `mask` that marks a `missing` cell as observed now throws an `ArgumentError` (#763).** The Laplace fitters replace `missing` by a placeholder (0 or 1), so `mask = trues(p, n)` on data with `missing` fitted the placeholders as observed values (beta shifted, `converged = true`, no message). `_resolve_obs_mask` now refuses it, naming the first offending cell and the count, and the poisson, NB, NB1, censored Poisson and truncated Poisson / NB2 fitters use it instead of their inline copy. **Behaviour change:** such calls used to return a wrong fit and now throw; masks that agree with `missing`, mark extra cells unobserved, or are absent give identical fits.
- **Test: the #822 DEP (`d = 4`, 120 tips) cell no longer fails on Julia 1.10 (refs #989).** On Julia 1.10 the default-start fit reaches the same optimum (loglik within `1e-9`, Newton decrement about `4e-12`) but stops at `gradient_norm` about `1.76e-5`, just above the default `g_tol = 1e-5`, so `converged = false` with `stopping_reason = :gradient_not_converged`. On `VERSION < v"1.11"` the test now accepts that outcome when `gradient_norm <= 5 * g_tol`; Julia 1.11 and later still require `converged` and `:converged` or `:rounding_floor`. Test-only: no `src/` change, defaults and tolerances unchanged.
- **Delta `predictor = :shared` post-fit uses the shared loadings; `predict` for the other grouped fits (refs #820, #832, #788).**
  `getLV`, `predict(...; type = :occurrence)` and `residuals` on `DeltaLogNormalFit` / `DeltaGammaFit`
  made with `predictor = :shared` now use the shared loadings, so the occurrence probability varies by
  unit (`predictor = :separate` is unchanged). `predict` now exists, with `offset` and `modes`, for the
  Beta, Gamma and NB1 grouped-dispersion fits returned by `fit_gllvm`, and `NBGroupedFit` takes `modes`.
  A masked fit's non-finite stored offset is refused when no `mask` is given.
- **`confint` rebuilds the curvature of a `hessian = :fisher` Delta-Gamma or truncated NB2 fit (#778).** `DeltaGammaFit`, `TruncatedNegBin2Fit` and `TruncatedNegBin2PerTraitFit` now record `hessian`, and their `confint` adapters (Wald, profile, bootstrap refits) default to it instead of `:observed`; the objective at the estimate equals the fit's log-likelihood. `:observed` fits are unchanged.

- **`fit_phylo_latent_gllvm`: rounding-floor tag, without flipping `converged` above `g_tol` (refs #822).**
  After Newton polish, a still-unconverged fit whose finite-difference Hessian is positive definite,
  whose Newton decrement `g' H^-1 g / 2` is at most `1000 * eps() * max(1, |nll|)`, and whose
  `max |gradient|` is at most `100 * max(g_tol, 1e-5)` may be tagged `stopping_reason =
  :rounding_floor` and `converged = true` only when the stored `gradient_norm` is already
  `<= g_tol`. The fitter never reports `converged = true` when `gradient_norm > g_tol`. The 1e-3
  acceptance (`100 * max(g_tol, 1e-5)`) is unchanged. `test/test_phylo_latent_rounding_floor.jl`
  includes the issue's own DEP (`d = 4`, 120 tips) default-start fit.

- **`_fit_phylo_binomial_xlv` default start no longer throws (#943).** The default `beta_init` called an undefined `logit`, so any call without `beta_init` raised `UndefVarError` before the optimiser ran. The start now uses `log(m / (1 - m))` on the clamped pooled proportion.

- **`confint_lv_effects` docstring signatures list every keyword (#751).** The signature lines now include `method`, `n_boot`, `seed`, `bootstrap_iterations` and the `profile_*` keywords (and `N` for the Gaussian method), with their defaults; documentation only, no behaviour change. A test compares each method's keywords with its docstring.

- **`fit_animal_latent_gllvm` docstring names the right twin (#823).** It is a Hadamard row-relatedness model `(Λ_phy Λ_phy') .* A`, not gllvmTMB's `Λ Λ' ⊗ A` `animal_latent`; the docstring no longer claims the same estimand class and points to `fit_kernel_latent_gllvm(Y, A, groups, d)` as the Kronecker twin. Docstring-only; no behaviour change.

- **`fit_gllvm_cov` SVD loadings start is rotated, not truncated, for K >= 2 (#865 item 1).** The default start packed the raw SVD loadings with `pack_lambda`, which keeps only the lower triangle, so `ΛΛ'` of the start was not the SVD's rank-K fit. The loadings are now QR-rotated to lower-triangular form (positive diagonal, same `ΛΛ'`) by `_lower_triangular_loadings` before packing. **Behaviour change:** default starts for K >= 2 differ; converged fits should agree. Sibling fitters with the same `svd(Zc)` start are unchanged. Item 2 (zero-inflated Laplace curvature check) is not addressed.

- **`fit_relaxed_clock` no longer reports `converged = true` on a clamped fit (#876).** `RelaxedClockFit` gains `tau2_boundary` and `sigma_eps_boundary` (appended fields; the old positional constructor still works), set when the free-τ² update ends at `τ²_floor` or the free-σ²_eps update ends at its floor; either leaves `converged = false`. Pinned `fix_τ²` / `fix_σ²_eps` are never boundaries. The σ²_eps floor is now `1e-8 * mean(y.^2)` instead of an absolute `1e-8`, so rescaling `y` cannot flip the flag. **Behaviour change:** constant-rate or weak-replicate data that used to report `converged = true` at `τ² = 1e-4` now reports `converged = false, tau2_boundary = true`. `show` prints the flags.

- **`cv_gllvm` refuses families it cannot score and `offset` (#773, part of #772).** The generic fallback scored every family without its own `_cv_cell_eval` method (NB1, Student-t, delta, Tweedie, beta-binomial, GP1, ...) with a unit-variance Normal and stored it in `CVResult.loglik`, `residual_mean` and `residual_std` as if it were an out-of-sample log-likelihood and Dunn-Smyth residual. It is removed: `cv_gllvm` now throws an `ArgumentError` before any fit unless `family` is `Normal`, `Poisson`, `Binomial`, `NegativeBinomial`, `Beta`, `Gamma` or `Exponential`. `offset` was forwarded to the fold fits but never used in the held-out prediction; it now throws an `ArgumentError` as well. **Behaviour change:** calls that used to return a meaningless `CVResult` now throw.

- **Variational fitters and ordinal marginals reject out-of-support responses (part of #730).** `fit_exponential_gllvm_va`, `fit_gamma_gllvm_va`, `fit_beta_gllvm_va`, `fit_poisson_gllvm_va`, `fit_nb_gllvm_va` and `fit_binomial_gllvm_va` now throw an `ArgumentError` naming the fitter and the first bad cell before fitting; Exponential VA used to return `loglik = 3.7e12, converged = true` for a cell `y = -1` and accepted `y = 0`. `ordinal_marginal_loglik_laplace` and its per-trait form throw an `ArgumentError` for an observed code outside `1:C` (`C = length(τ) + 1`) instead of a `BoundsError`, and the ordinal fitters' level check now names the fitter and cell. Masked cells stay legal and categories with no observations are unchanged. Not covered: a stray high code in a fitter call (a typo `9` on a 4-level scale) still reads as a 9-level scale, because the fitters infer `C` from the data.

- **Test coverage: temporal likelihood internals.** `test/test_temporal_likelihood_internals.jl` checks the low-rank block nll, tier and trait blocks, parameter names, cov pieces and series rows against dense linear algebra (no `src/` change).

- **`fit_animal_dep_gllvm` and `fit_kernel_dep_gllvm` docstrings name the right twin (#823).** `fit_animal_dep_gllvm` is a Hadamard row-relatedness model `(Λ_phy Λ_phy') .* A`, not gllvmTMB's `Σ_trait ⊗ A` `animal_dep`; its docstring now says so and points to `fit_kernel_dep_gllvm(Y, A, groups)` as the Kronecker twin. `fit_kernel_dep_gllvm` is documented as a true Kronecker model, not equivalent to `fit_phylo_dep_gllvm`. Docstring-only; no behaviour change.
- **Scalar Laplace fitters reject out-of-support responses up front (part of #730).** `fit_nb_gllvm`, `fit_nb1_gllvm`, `fit_gp1_gllvm`, `fit_compoisson_gllvm`, `fit_beta_binomial_gllvm`, `fit_tweedie_gllvm`, `fit_exponential_gllvm`, `fit_truncated_poisson_gllvm`, `fit_truncated_nbinom2_gllvm`, `fit_censored_poisson_gllvm`, `fit_studentt_gllvm` and `fit_ordered_beta_gllvm` now throw an `ArgumentError` naming the fitter, the first bad cell, the count of bad cells and the allowed support, as the Poisson, Binomial, Beta and Gamma fitters already do. **Behaviour change:** a negative, non-integer, `NaN` or out-of-range observed cell used to return `loglik = -Inf, converged = false` or fail late with an `InexactError`; `missing`, `mask = false` cells are still not read (a `NaN` there no longer reaches the `Integer` conversion). The grouped, two-part, ordinal and variational fitters are not covered by this change.
- **Mixed and ordinal fitter objectives no longer swallow `InterruptException` (#774).** The bare `catch` in `_penalized_negloglik_fg!` (`families/mixed.jl`) and in the four ordinal objective wrappers (`families/ordinal.jl`) now rethrows Ctrl-C instead of returning the barrier/`1e12` sentinel and carrying on; ordinary objective errors still return the sentinel. The `confint_family.jl` sites are left for a follow-up.
- **Phylo xlv Gamma and NB2 mode searches flag a `maxiter` exit (remainder of #747).** `_phylo_gamma_xlv_mode` and `_phylo_nb_xlv_mode` returned the last Newton iterate when the iteration cap ran out, so the Laplace marginal depended on `maxiter`. They now return `nothing` (marginal `-Inf`), as the Poisson search already does. Binomial, beta and ordinal xlv are not changed here.

- **Phylo xlv NB2 and binomial fitters no longer abort on an overshooting line-search step (#944).** `_fit_phylo_nb_xlv` and `_fit_phylo_binomial_xlv` now pass Optim a guarded objective that returns the 1e12 sentinel on an exception or non-finite value, as `_fit_phylo_gamma_xlv` does; before, a step that overflowed `r = exp(log_r)` threw `ArgumentError` and aborted the NB2 fit. **Behaviour change:** invalid data (negative counts, `Y > N`) now ends at `stop_reason = :objective_failure` instead of throwing, as it already did for Gamma.

- **Direct outer-optimizer selection.** Ordinary Gaussian, Poisson Laplace, shared-r NB2 Laplace,
  and the default per-trait NB2 Laplace formula route accept `optimizer=:lbfgs`, `:bfgs`, or a
  configured `Optim.LBFGS()` / `Optim.BFGS()`. `optimizer=nothing` retains prior defaults and
  continuation behavior. Per-fit `optimizer_info(fit)` receipts report actual stages and raw
  optimizer results. Explicit choices refuse unsupported nested routes and profile/bootstrap
  refits that do not propagate the selected method. Gaussian mask and offset refits use and record
  the selected method alongside the warm-start solve.

- **A `β_init` above the η clamp falls back to the default warm start (#874).** Follow-up to the
  #869 behaviour change below. In the log-link fitters that accept `β_init` (Poisson, NB, NB1, grouped
  NB and NB1, COM-Poisson, GP1, truncated Poisson, truncated NB2 and its per-trait form, censored
  Poisson, Tweedie, Gamma, Exponential), an entry whose intercept plus offset is above the cap (30) is
  replaced by that species' default warm start, bit-identical to `β_init = nothing`, with a warning
  naming the species. Such a start used to end at `loglik = -Inf, converged = false`; it now reaches
  the default-start optimum. Entries are not projected onto the cap, where the count objectives
  already sit at failure-scale values. Data whose default warm start is itself past the cap (counts
  around 1e14) still end at the sentinel: rescale the response or the offset. Non-log links (for
  example identity-link Gamma) are unchanged, and the check uses the offset only, not the `X_lv`
  mean term. The covariate (`fit_gllvm_cov`) and two-part routes take no `β_init` and are unchanged.

- **η-clamp plateau and K = 0 on Julia 1.12 (#869 items 1-3).** Log-link count and positive fitters
  (Poisson, NB, NB1, COM-Poisson, GP1, truncated, censored, Tweedie, Gamma, Exponential, ZIP/ZINB,
  hurdle, delta, `fit_gllvm_cov`, grouped Gamma/NB1/Tweedie) now return the failure sentinel when an
  intercept plus its additive term is above the η clamp (30), and report `converged = false` for a
  fit that ends at the cap. Before, such a fit could report `converged = true` at a clamped, meaningless
  log-likelihood. **Behaviour change:** an explicit `β_init` above the cap, or data on a scale where
  the intercept belongs past it (counts around 1e14), now ends at `loglik = -Inf, converged = false`
  (some fitters used to backtrack off a start at 35). Rescale the response or the offset, or start inside
  the cap. K = 0 fits no longer end at `loglik = -Inf` on Julia 1.12, where `logdet` of a 0×0 matrix
  throws (`_laplace_logdet`), and `fit_truncated_nbinom2_gllvm(K = 0)` and `zi_marginal_loglik_laplace`
  at K = 0 no longer throw on any Julia version.

- **False `converged` on three fitters (refs #754, #753, #781).**
  `fit_branch_re` now requires a small Nelder–Mead simplex in parameter
  space and reports `sigma2_boundary` when a variance sits on the stated
  `1e-8 * var(y)` floor; constant or non-finite `y` raise `ArgumentError` naming
  the data. `em_fit_phylo` and `em_fit_phylo_squarem` record
  `sigma_eps_boundary` when the M-step clamps `σ_eps²` to
  `1e-8 * mean(y.^2)` and do not report `converged = true` on that
  floor. Both floors are fractions of the data scale, so rescaling `y`
  cannot flip the flags. SQUAREM's main path (no fallback) carries the
  clamp flag and vetoes `converged` the same way. `fit_zinb_gllvm_cov(iterations <= 0)` is a start-only
  transport check (`converged = false`) and rejects a non-finite
  `θ_init`. No new absolute gradient or objective tolerance. #752 is
  left as the next sibling PR.

- **Dunn–Smyth residuals are no longer silently capped at ±7.034 (#767).** The randomized
  quantile residual was `quantile(Normal(), clamp(u, 1e-12, 1 - 1e-12))` with `u` built from
  `cdf`, so every cell with a tail probability below 1e-12 returned exactly ±7.034 whatever
  the observation (a Poisson count of 40 and one of 100000 under a mean near 1 got the same
  value). `residuals` now forms the quantile in the nearer tail from `ccdf`
  (`_ds_z` in `src/postfit.jl`), and when the tail probability itself underflows it uses the
  log mass of the observed cell and inverts the normal tail on the log scale, so a gross
  outlier gets a finite residual that increases with the observation. Applies to the
  Binomial (incl. AGHQ), Poisson (incl. AGHQ), NB2, NB1, GP-1, Beta, Gamma, Exponential,
  ordinal (logit/probit, shared and per-trait cutpoints), delta-lognormal, delta-Gamma,
  hurdle-Poisson, hurdle-NB, ZIP/ZINB, ZIB, beta-hurdle and grouped-NB residuals.
  Continuous families have no log-mass fallback and floor the tail at `floatmin`
  (|z| ≈ 37.5). Cells whose tail probability exceeds 1e-12 are unchanged to rounding.
  **Still capped:** the Tweedie residual (its CDF is a 200-point Simpson quadrature with no
  upper tail, so a larger |z| would be noise; the cap is now documented in the source) and
  the `cv_gllvm` residuals in `src/cv.jl`.

- **Phylogenetic xlv point fitters (binomial, NB2, Gamma): `converged` now requires a small
  gradient (refs #505).** `_fit_phylo_binomial_xlv`, `_fit_phylo_nb_xlv` and `_fit_phylo_gamma_xlv`
  took `converged` from `Optim.converged`, which also fires on a zero-length line-search step, and
  reported `converged = true` at finite-difference gradients of order 1-100 (a huge `sigma2_phy`
  start, a species with all-zero counts). A new `_phylo_xlv_verdict` adds the stall test
  `fit_phylo_gaussian` uses (a relative gradient bound, not the optimiser's own `g_tol`), and the
  fits gain a `stop_reason` field (`:converged`, `:not_converged`, `:gradient_not_small`,
  `:gradient_at_failure_value`, `:objective_failure`).

- **Warn when the unit / within-unit tier split is not identified (#792, #702).**
  `fit_gaussian_gllvm` (and so `fit_gllvm(...; family = Normal())`) now warns, once per session,
  on `has_diag = true` (each column of `Y` is one unit observed once, so `σ²_B` and `σ²_W` enter
  only through `σ²_B + σ²_W + σ²_eps` and the Hessian is not positive definite) and on
  `K_W > 0` (tier-scoped summaries depend on the starting values). Warnings only: estimates,
  log-likelihood and `Σ_y` are unchanged. Test: `test/test_unidentified_tier_warning.jl`.

- **`fit_zip_gllvm` Laplace log-determinant now uses the observed count curvature (refs #739).**
  The ZIP count weight was the expected Fisher information, so `hessian = :observed` (the
  default) and `:fisher` gave the identical objective and `fit_zip_gllvm` maximised a different
  surface from gllvmTMB's `zi_poisson()`: logLik below it on simulated ZIP data, with a
  higher mean ZI estimate. `:observed` is now the exact second derivative of the ZIP
  log-density (`_tp_observed_Wc_z(::ZIPoisson, …)`), with the same eigenvalue floor as the
  `zi_poisson()` route (`ZI_LAPLACE_EIGMIN_FLOOR`) and `converged = false` for an optimum at the
  floor. On a p = 6, n = 50 fixture the logLik moves from -663.283 to -659.541, equal to the
  `zi_poisson()` fit (`test/test_zip_observed_laplace.jl`). Fitted ZIP values change, in
  `fit_zip_gllvm`, `fit_zip_gllvm_cov` and every route that reaches the ZIP two-part Laplace with
  the default `hessian`; `hessian = :fisher` is unchanged. ZINB and ZIB still use the Fisher
  weight (`TWOPART_KNOWN_OPEN`).

- **Observation weights on the Poisson Laplace route (DATA-W-* rows).** `fit_gllvm(Y; family =
  Poisson(), K, weights)`, `fit_poisson_gllvm(Y; K, weights)` and `gllvm(@formula(y ~ 1), Y,
  data; family = Poisson(), weights)` take observation weights with gllvmTMB's meaning: a weight
  multiplies its cell's conditional log-density (0 drops the cell, fractional weights are
  allowed). The weights enter the shared Laplace mode code (`src/families/laplace.jl`): score,
  Fisher weight, log-det weight and log-density of each cell are scaled by its weight, and
  `weights = nothing` takes the old statements unchanged; `test/test_weights_byte_identity.jl`
  compares twelve unweighted fits (Poisson, NB2 shared and grouped, binomial, Gaussian,
  delta-Gamma, Poisson AGHQ, the Poisson marginal) bit for bit with origin/main's outputs captured
  in a separate process. Shapes: a scalar, a length-`n` vector (one weight per unit), or a `p×n`
  matrix (`1×n` / `p×1` stretch); values must be finite and non-negative at observed cells, and
  unobserved cells are ignored. Every other route refuses weights with an `ArgumentError` naming
  what blocks it (other families; binomial, whose gllvmTMB weights are trial counts; `row_eff`,
  `disp_group`, `pervar`, grouping, phylo, `X_lv`, AGHQ, an estimated `K`, formula covariates).
  A weighted `PoissonFit` stores its weights; `fit.loglik` holds the maximised weighted
  objective, `getLV` / `predict` use the weighted modes on the training data, and
  `loglikelihood` / `aic` / `bic` / `confint` / `latent_score_sd` refuse a weighted fit, as
  gllvmTMB's `logLik()` aborts for non-unit weights. Fit-level twins against gllvmTMB P1
  (`test/test_weights_twins_p1.jl`, one Poisson data set, p = 6, n = 120) cover all 13 weights
  rows and all 13 bind. For the five mask rows and W-ZERO, whose R batch case is a
  helper-internal vector shape with no Julia counterpart, the twin compares the fit-level
  consequence, accepted by the maintainer ruling of 2026-10-06. Not covered: weights on any
  family other than Poisson.

- **Six covariance rows bound to P1 fit twins (COV-ORD-LATENT-BARE, -DEFAULT, -COMMON;
  COV-PHYLO-DEP, -A-ALIAS, -FOLDED-UNIQUE).** These scoreboard rows carried only R-side
  formula-grammar checks with no fit number. Each is now bound by a fit-level twin: R fits at
  gllvmTMB P1 recorded in a tracked fixture against Julia fits of the same data. The ordinary
  `latent()` rows (`test/test_cov_ord_latent_p1.jl`, receipts by
  `tools/true_parity_cov_ord_latent_receipt.jl`) fit one Gaussian rank-1 data set (60 sites,
  4 traits) with `fit_gaussian_sources` for `unique = FALSE`, the default auto-unique diagonal
  and `common = TRUE`, and match R in logLik, intercepts, the trait covariance, and Julia's
  objective at R's optimum and at an off-optimum probe point. The phylo rows
  (`test/test_cov_phylo_twins_p1.jl`, receipts by section 12f of
  `tools/true_parity_julia_receipts.jl`) fit one 120-tip, 4-trait Gaussian data set with
  `fit_phylo_latent_gllvm` for `phylo_dep` (as `d = 4`), `phylo_latent(A = A)` (identical to the
  `vcv = A` spelling on both sides) and `phylo_latent(unique = TRUE)`, and match R in logLik,
  intercepts, residual SD, the phylogenetic trait covariance and Julia's objective at R's
  optimum. From its default start the `d = 4` fit stops at max |gradient| 4.0e-5, above
  `g_tol = 1e-5`, so it reports `converged = false`; a ForwardDiff gradient of the same likelihood
  agrees, so this is the objective's rounding floor rather than finite-difference noise. The
  twin test therefore adds one warm restart from that fit's parameters shifted by -0.01, which
  reports `converged = true` (max |gradient| 8.6e-7) at an objective within 3e-12 of the default
  stop; no source code changed. `tools/core070_covariance_p1_receipts.py` gains one overlay
  registry (`COV_TWINS`) for all six rows, with `--apply-twins` to re-derive the twin rows of
  `case-map-covariance.json` and `--check` to verify them. Not covered: non-Gaussian families,
  rank > 1 for `latent()`, `rho != 1` for the phylo terms, and the `.dep` and duplicate-companion
  guards.
- **Docstring corrections for two phylogenetic fitters.** `fit_phylo_dep_gllvm` claimed the
  same estimand class as gllvmTMB's `phylo_dep(0 + trait | species)`. It is a row-phylogeny
  model: the rows of `Y` are the tree's tips and the phylogenetic block is
  `(Λ_phy Λ_phy') .* Σ_phy`, whereas R's `phylo_dep` is `Σ_trait ⊗ A`. The docstring now says
  what is fitted and names `fit_phylo_latent_gllvm(...; d = n_traits)` as the twin of R's
  `phylo_dep`. The `fit_phylo_latent_gllvm` docstring no longer calls `unique = true` an extra
  outside the twin; it corresponds to the folded diagonal of gllvmTMB's
  `phylo_latent(..., unique = TRUE)`. No code changed.
- **Mixed-family fits take an offset (DATA-OFF-MIXED).** `fit_mixed_gllvm(Y; families, K,
  offset)` adds a known offset to each trait's linear predictor, η = β + offset + Λz. `offset`
  is a p×n matrix, a scalar or a length-p vector, normalised as in `fit_gllvm`; the usual use is
  an exposure `log(e)` on the count traits with a zero offset on a Normal (or other non-count)
  trait, which is what gllvmTMB's offset gate admits in one mixed-family fit. Admission is
  row-wise per trait, as in gllvmTMB's `gll_prepare_offset` at P1: a nonzero offset is accepted
  only on a count trait (`Poisson()`, gllvmTMB `poisson`; `NegativeBinomial()`, gllvmTMB
  `nbinom2`), and a nonzero finite offset on a `Normal()`, `Binomial()`, `Gamma()` or `Beta()`
  trait raises an `ArgumentError` naming the trait and family. A zero offset is accepted on every
  trait. The fit keeps the training offset in `fit.offset` (`nothing` without one), and `getLV`
  and `predict` on a mixed fit follow #787's rule, extended in #807: a `Y` of the training size
  uses the stored offset, new units take `offset = O`, and new units from an offset fit without
  one raise an `ArgumentError`. `link_residual`, `sigma_y_site`, `correlation` and `communality`
  on an offset fit now use the offset-aware fitted means for a `Y` of the training size only;
  they take no `offset` argument, so on new units from an offset fit they raise the same
  `ArgumentError` as `predict`. Offset-free fits, and their `getLV`, `predict` and `correlation`,
  are unchanged bit for bit (checked with `isequal` against the previous code on a
  Poisson/Normal/NB2 and a Binomial/Gamma/Beta fit), and the old 11-argument `MixedFamilyFit`
  constructor still works (it stores no offset). Mixed fits have no `residuals` method, so there
  is nothing to change there. P1 twin: `test/test_off_mixed_twin_p1.jl` (one p = 6, n = 150
  poisson/gaussian/nbinom2 fit with `offset(log(e))`, zero on the gaussian trait) matches
  gllvmTMB at P1 in logLik (2.6e-8), intercepts (8.5e-6), ΛΛᵀ (2.3e-6) and dispersions, and the
  offset-free refit matches R's offset-free logLik (3.7e-8) and scores lower by 179.5. The same
  fit with a nonzero offset on the gaussian trait is refused by both (R's message is recorded in
  the fixture). This binds the scoreboard row data/DATA-OFF-MIXED.
- **The shared-dispersion fits keep their training offset (#788, second part).** `GammaFit`,
  `BetaFit`, `NB1Fit`, `GP1Fit`, `ExponentialFit`, `HurdleNBFit`, `ZIPFit`, `ZINBFit`, `ZIBFit`,
  `DeltaLogNormalFit` and `DeltaGammaFit` accepted `offset` at fit time but did not keep it, so
  `getLV`, `predict` and `residuals` silently used a zero offset. They now store the p×n training
  offset in `fit.offset` (`nothing` without one) and follow #787's rule: a `Y` of the training
  size uses the stored offset; new units take `offset = O` (a p×n matrix, a scalar or a length-p
  vector); new units from an offset fit without one raise an `ArgumentError`. On the two-part
  fits the offset is on the count / positive-part predictor `η^c`, as at fit time for `predictor = :separate`. Delta fits with
  `predictor = :shared` are not covered: their post-fit mode already ignores the occurrence
  loadings, a separate older bug. On p = 5,
  n = 50, K = 1 fits with a `0.8 * randn` offset, the training-row link predictor missed
  `β + O + Λẑ_O` by 2.0 to 3.2 (by family) before and by at most 4.4e-16 after.
  `link_residual` on Gamma and Beta fits now includes the offset in the fitted trait means, as
  it already did on Poisson, NB2 and binomial fits. Offset-free fits and their `getLV`,
  `predict` and `residuals` are unchanged bit for bit, and the old positional constructors still
  work (they store no offset). The truncated fits have no `getLV`/`predict`/`residuals` and are
  unchanged. Tests: `test/test_predict_offset_shared.jl` (mode = zero of the finite-difference
  score of the offset-aware log posterior, written from the Distributions.jl densities; the
  stored offset reproduces `fit.loglik`; residuals at the offset-aware mean; new-unit rule;
  compat constructors).
- **The direct profile and bootstrap entry points refuse a `lambda_constraint` fit (refs #794).**
  `profile_ci`, `tmbprofile_wrapper`, `bootstrap_ci`, `bootstrap_ci_derived` and
  `profile_ci_derived` refit without the loading pins, so on a pinned fit they answered for a
  different model: the review of #802 found that on a p = 5, n = 200, K = 1 fit with
  `M[2,1] = 0.3`, `profile_ci` on the pinned `Lambda_B[2,1]` returned (0.687, 0.919), an interval
  that excludes the pinned value.
  `confint(...; method = :profile | :bootstrap)` already refused such fits; the direct entry
  points now raise the same kind of `ArgumentError`, naming `loading_profile(fit; y)` (which
  profiles the free loadings with the pins held) and Wald `confint`. The wrappers built on them
  (`profile_curve_targets`, `profile_phylo_signal`, `profile_ci_total_variance`,
  `profile_ci_phylo_signal`, `loading_profile_exploratory`, `bootstrap_Sigma`, and
  `confint_inspect`) refuse a pinned fit too. Unpinned fits are unchanged. Tests:
  `test/test_confint_method_routes.jl`.
- **Masked Gaussian fits no longer throw `PosDefException` (#716).** `fit_gaussian_gllvm(Y; K,
  X, mask)` optimises the masked observed-data likelihood with LBFGS. A line-search trial point
  could drive `log σ` far below the optimum (about −100 in the issue's example); for a unit with
  more observed traits than `K`, `Λ_oΛ_oᵀ + σ²I` was then not positive definite to working
  precision and `cholesky` threw instead of the line search backing off. The objective now
  factors with `check = false` and returns `+Inf` at such points. On a one-off sweep run
  outside the test suite of seven mask
  patterns from the issue (single cell, trait 1 in every 7th unit, traits 2 and 5 in every
  10th unit, random 5% and 20% of cells, two block patterns) × 5 seeds × `K ∈ {1, 2}` × with
  and without a one-hot trait-intercept `X` (p = 6, n = 200), 49 of 140 fits threw before and
  0 of 140 after; all 140 converge, report a log-likelihood within 9.1e-13 of an independent
  dense `MvNormal` observed-data log-likelihood at the returned parameters, and have a
  largest oracle score of 4.4e-5. Unmasked fits (exact and `aghq = 3`) and masked fits that
  fitted before, with their `confint`, are unchanged bit for bit (SHA-256 of the estimates
  checked against main): the new branch is taken only where the old code threw. Not changed, now
  documented in the `fit_gaussian_gllvm` docstring: a masked fit with `X = nothing` is a
  zero-mean model (#577), and `predict_missing` still needs the mask passed again. Tests:
  `test/test_masked_gaussian_posdef.jl` (six of the patterns, one seed, with `X`).

- **The grouped-dispersion fits keep their training offset (#788, first part).** The formula
  front end sends `family = NegativeBinomial()` to `fit_nb_gllvm_grouped` (`disp_group = :species`,
  gllvmTMB's per-trait `r`), which accepted `offset` but returned an `NBGroupedFit` that did not
  keep it, so `getLV`, `predict` and `residuals` on the default NB route silently used a zero
  offset. `NBGroupedFit`, `NB1GroupedFit`, `BetaGroupedFit` and `GammaGroupedFit` now store the
  p×n training offset in `fit.offset` (`nothing` without one), and their post-fit methods follow
  the rule #787 introduced for the Poisson, NB2, binomial and hurdle-Poisson fits: a `Y` of the
  training size uses the stored offset; new units take `offset = O` (a p×n matrix, a scalar or a
  length-p vector); new units from an offset fit without one raise an `ArgumentError`. An
  explicit matrix offset whose size differs from `Y` is still a `DimensionMismatch`. On a p = 5,
  n = 50 NB2 fit through `gllvm(@formula(y ~ 1), Y, data; family = NegativeBinomial(), offset = O)`
  the training-row link predictor missed `β + O + Λẑ_O` by up to 1.83 before and by 4.4e-16
  after. Offset-free fits are unchanged bit for bit, and the old positional constructors still
  work (they store no offset). The covariate fits (`NBGroupedCovFit` and siblings) take no data
  offset and are unchanged. Tests: `test/test_predict_offset_grouped.jl` (mode = zero of the
  finite-difference score of the offset-aware log posterior; the stored offset reproduces
  `fit.loglik`; formula route; new-unit rule).
- **`extract_Gamma` and `extract_coevolution_modules` gain methods on a fitted kernel tier.**
  New methods `extract_Gamma(fit::GaussianSourcesFit; level, row_traits, col_traits,
  trait_names = nothing, scale = :shape)` and `extract_coevolution_modules(fit::GaussianSourcesFit;
  level, row_traits, col_traits, trait_names = nothing, scale = :shape, n_modules = nothing,
  tol = sqrt(eps()))` are gllvmTMB's `extract_Gamma()` and `extract_coevolution_modules()` for a
  `fit_kernel_latent_gllvm` / `fit_gaussian_sources` fit. They use R's orientation: the shared
  trait covariance `Lambda Lambda'` of the source named `level` is sliced by trait (rows
  `row_traits`, columns `col_traits`, in the order given; names need `trait_names`, or pass
  positional indices). `extract_coevolution_modules` returns R's layout (`R`, `modules` with
  `module_1`, ..., `row_axes` and `col_axes` long tables) and R's relative eigenvalue tolerance.
  `scale = :effect` raises an `ArgumentError`, because a `GaussianSourcesFit` does not record the
  cross-kernel `rho`. The existing `extract_Gamma(::GllvmFit)` method (positional over the stacked
  species of the Hadamard fit) and the matrix method of `extract_coevolution_modules` are
  unchanged. Twinned numerically against gllvmTMB 0.7.1 (P1) in `test/test_cross_lineage_p1.jl`
  on a Gaussian cross-lineage `kernel_latent(d = 3)` fit (8 host and 8 partner species,
  complete data): the Gamma block and a reordered call within 2e-6, the module matrix,
  singular values, squared shares and both axis tables within 1e-6 (axes up to one joint sign per
  module), log-likelihoods within 2e-10.
- **`sanity_multi` and the `loading_profile` grid leave `lambda_constraint` pins out (refs #794).**
  On a fit made with `lambda_constraint`, `sanity_multi` took the gradient and Hessian over every
  packed parameter, pinned loadings included, so a fit at its constrained optimum failed the
  gradient check (toy fit with one pin at 0.3: `max_gradient` 27.0, `pass = false`; now 5.3e-7,
  `pass = true`). gllvmTMB maps pinned loadings off, so R's gradient and `pdHess` cover the free
  parameters only; `max_gradient`, `gradient_norm`, `gradient_ok`, `sdreport_ok` and `pd_hessian`
  now do the same. `max_se` was not affected (a `lambda_constraint` fit has no fixed effects).
  `loading_profile` sets its grid width from a Wald SE that now uses the free-block covariance, as
  `confint(...; method = :wald)` does; the profile objective is unchanged, only the grid spacing moves. The starting bracket step of direct `profile_ci` and `tmbprofile_wrapper` calls on a pinned fit also changes, by bisection-tolerance amounts. Unpinned fits
  give byte-identical `sanity_multi` output.
- **Wald intervals on a `lambda_constraint` fit use the free-parameter covariance (#794).**
  On a fit made with `fit_gaussian_gllvm(y; K, lambda_constraint = M)`, `confint`, `vcov`,
  `loading_ci`, `raw_loading_wald_ci` and the derived-quantity Wald intervals inverted the observed
  information of every packed parameter, pinned loadings included; gllvmTMB's `cov.fixed` covers
  the free parameters only. They now drop the pinned rows and columns before inverting, as
  `flag_unreliable_loadings` already did: a pinned loading has `se = 0`, `lower = upper =
  estimate` and zero rows and columns in `vcov`, and `loading_ci` marks it `pinned = true`. On the
  `ns_gauss_p1_data.csv` twin (K = 2, `Λ[1,2] = Λ[2,1] = 0`) the SE of `Λ[3,1]` was 0.0730 against
  R's 0.0552 and the pinned `Λ[2,1]` had SE 0.081; at gllvmTMB's estimates the loading SEs now
  agree with R to 6e-8. The confirmatory refit also now runs under the base fitter's optimiser
  controls (`g_tol = 1e-6`, `x_tol = 1e-8`, `f_tol = 0`, `iterations = 500`) and takes a
  user's `g_tol`, `x_tol`, `f_tol` and `iterations`; it had a hard-coded `g_tol = 1e-4`, ignored the
  user's, and stopped at a free gradient of 0.019 while reporting `converged = true`. Its
  `converged` is now the refit's own Optim verdict. On the twin, logLik moves from 1.5e-6 to
  1.2e-11 of gllvmTMB's and the loadings from 7.0e-5 to 1.0e-7. A constraint whose only numeric
  entry is a structural zero (for example `M[1,2] = 0` alone with K = 2) now marks the fit as
  confirmatory, as gllvmTMB's gate `sum(!is.na(M)) > 0` does, so `flag_unreliable_loadings`
  accepts it instead of refusing it with "Without pins"; the fit is the ordinary one, and
  `confint`'s profile and bootstrap routes stay available on it. `loading_ci(...; method =
  :profile)` is now refused on a fit with pins, whose refits it did not hold. Fits without pins
  are unchanged, bit for bit.
- **`sanity_multi` reports gllvmTMB's flags; `compare_loadings` gains R's matrix form.**
  `sanity_multi(fit; y)` now returns R's flags under R's names and in R's order
  (`converged`, `max_gradient`, `sdreport_ok`, `pd_hessian`, `max_se`, `rr_B_min_loading`,
  `rr_W_min_loading`), ahead of the existing `pass`, `loadings_finite`, `gradient_norm`,
  `gradient_ok` and `messages`, which are unchanged (so `pass` is unchanged). As in R, some fields
  are conditional: `sdreport_error` follows `sdreport_ok` only when `sdreport_ok` is `false`,
  `rr_B_min_loading` only when the fit has a latent term, and `rr_W_min_loading` only on a
  `GllvmFit` with within-unit loadings. New keywords `gradient_thresh = 1e-2` and
  `se_thresh = 100` are R's thresholds, and `io = stdout` writes R's report lines in R's layout;
  nothing is printed by default. The new method
  `compare_loadings(Lambda_a::AbstractMatrix, Lambda_b::AbstractMatrix)` is R's
  `compare_loadings()`: orthogonal Procrustes alignment, returning `R`, `Lambda_a_rot`, `frobenius`
  and `cor_per_factor`. The two-fit method `compare_loadings(fit1, fit2)` is unchanged.
  Twinned numerically against gllvmTMB 0.7.1 (P1) in `test/test_diagnostics_p1.jl`: from
  `sanity_multi`, `max_se` and `rr_B_min_loading` on Gaussian rank-1 and rank-2 fits (each engine
  fitting the same data); `rr_W_min_loading` is unit-tested only, and `max_gradient` is not
  compared (it is each optimiser's stopping gradient). `compare_loadings` is twinned as a function
  on identical inputs (R's fitted `Lambda_B` and the simulating loadings, plus a random pair with
  a reflection, fed to both engines), not as a fit-then-compare twin.
- **`fit_gaussian_mi_fiml` accepts missing responses.** `y` may now contain `missing` or `NaN`
  cells: they contribute nothing, and the rest of each site enters the observed-data likelihood,
  as gllvmTMB's `miss_control(response = "include", predictor = "model")` (before, any missing cell
  in `y` raised a `MethodError`). A site with no observed response contributes only its covariate
  density when `x` is observed there, and nothing otherwise; every trait needs at least one observed
  response (`ArgumentError` otherwise). The conditional modes `eblup_x`, and so `imputed(fit, x)`,
  use only the observed responses of each site. The result has a new field `n_missing_y` (the
  number of missing response cells). With missing responses the fit uses a backtracking line search, and a trial point whose Woodbury factor is not positive definite scores `+Inf` instead of throwing `PosDefException`. A complete `y` gives the same fit as before (bit for bit, element type kept). Binds the
  true-parity rows `data/DATA-MISS-MODEL`, `data/DATA-MISS-BOTH` and the namespace row
  `S3method/imputed,gllvmTMB` with twins against gllvmTMB P1 (`test/test_data_twins_2_p1.jl`:
  logLik within 2e-9, conditional modes within 2e-6; the masked twin includes units with no response). Not covered: R's `imputed()` standard errors
  (Julia reports none), and non-Gaussian responses.
- **New: `flag_unreliable_loadings(fit, y; null_region = (-0.1, 0.1), conf_level = 0.95)`,
  the counterpart of gllvmTMB's `flag_unreliable_loadings()`.** On a confirmatory Gaussian fit
  (`fit_gaussian_gllvm(y; K, lambda_constraint = M)`) it returns one row per loading with the raw
  Wald interval and `unreliable = true` when the interval overlaps `null_region` (`missing` for a
  pinned entry). The intervals come from the observed information of the free parameters, with the
  pinned loadings removed, which is the covariance R uses. A fit without pins is refused, as in R. A
  second method adds the flags to rows that already carry `estimate`, `lower`, `upper` and
  `pinned`. Binds the true-parity namespace row `export/flag_unreliable_loadings` with a twin
  against gllvmTMB P1, together with the rows `export/gllvmTMB_wide` and
  `S3method/ordiplot,gllvmTMB_multi` on the same Gaussian data
  (`test/test_namespace_gaussian_w1_p1.jl`). Not covered: R's `"wald_asym"` and `"profile"` routes
  and the standardized scale.

- **`predict`, `getLV` and `residuals` on a Laplace fit made with an `offset` now use it.** The
  Laplace Poisson, NB2 (shared `r`), binomial and hurdle-Poisson fits did not keep the offset they
  were fitted with, so `getLV(fit, Y)` searched the latent mode of an offset-free model and
  `predict(fit, Y)` returned `β + Λẑ` without the offset (on the data of the P1 exposure twin, the
  training-row link predictor missed gllvmTMB's `predict` by up to 1.886; after the fix, 2.2e-5).
  These Laplace fits now store the training offset as a `p×n` matrix in `fit.offset` (`nothing`
  without one, and on an AGHQ fit, which keeps its offset in `integration.data.offset`), and the
  post-fit calls follow gllvmTMB's `predict`: a `Y`
  of the training size uses the stored offset; new units need their own, passed as
  `offset = O` (a matrix, a scalar or a length-`p` vector, as at fit time), and new units from an
  offset fit without one are refused with an `ArgumentError` rather than predicted at a zero
  offset (R aborts when `newdata` lacks the offset variable). The AGHQ Poisson and binomial routes
  are unchanged and stricter: they decide "training data" by a digest of the observed data, so a
  different `Y` of the training size from an offset fit also needs an explicit offset there. `link_residual` on these fits includes the offset
  in its fitted trait means as well. Binds the true-parity row `data/DATA-OFF-TRAIN-STORED` with a
  twin against gllvmTMB P1 (stored offset and training-row link predictor,
  `test/test_predict_offset_twin_p1.jl`). Not covered: `simulate` on these Laplace fits still
  draws at a zero offset, and the other fit types that accept an offset (Gamma, Beta, NB1, the
  grouped-dispersion, truncated, Delta and zero-inflated fits) still keep none.

- **`fit_gllvm(...; offset = c)` with a scalar `c` now works, and an offset it cannot read
  unambiguously is refused with an `ArgumentError`.** A scalar offset (the analogue of R's
  `offset(log(2))`) was accepted by the count, continuous and two-part routes but returned
  `loglik = -Inf`, `converged = false`; the Normal, Lognormal and AGHQ routes threw a
  `DimensionMismatch`. Cause: the Laplace marginal slices the offset per unit
  (`view(offset, :, i)`), which throws on a scalar, and every fitter runs its objective inside
  `try ... catch` that turns any exception into a sentinel value, so the optimiser saw a flat
  objective and stopped at the warm start (0 iterations). The dispatcher now applies Julia's own
  broadcast rule once, before any fitting (the same rule applies to `gllvm(@formula(...))`): a
  real scalar becomes `fill(c, p, n)`; a `p×n` matrix is passed through untouched (always read as
  traits × units, so for `p == n` an `n×p` matrix is read transposed); a `1×n` matrix (one offset
  per unit), a `p×1` matrix or a length-`p` vector (one offset per trait) is stretched to `p×n`.
  Refused with an `ArgumentError` that says what to pass: a length-`n` vector or an `n×p` matrix
  when `p ≠ n`; a bare vector when `p == n` (it cannot be told from a per-unit vector, and read per
  trait the intercepts absorb it, so a per-unit effort vector silently did nothing; pass
  `reshape(o, 1, n)` or `reshape(o, p, 1)`); a non-finite scalar; and a `NaN`, `Inf` or `missing`
  at an observed cell (the two-part and zero-inflated routes turned it into a `-Inf` fit). A cell
  that is masked out (`mask` is `false` there) or `missing` in `Y` may still carry one, and
  `missing` there is read as `NaN` (Poisson and Gamma used to throw a `MethodError` on it); the
  routes with no `mask` (Lognormal and the two-part and zero-inflated families) have no such cell,
  so a non-finite offset anywhere is refused and the message says so. The routes that take no
  offset at all (the families `StudentTFamily`, `Ordinal`/`OrdinalLogit` also with `aghq`,
  `COMPoisson`, `BetaBinom`, `BetaHurdle`, `OrderedBeta`, `Multinomial`, the gllvmTMB-twin
  zero-inflated markers `ZiPoisson`/`ZiNbinom2`/`ZiBinomial`, and the `pervar`, `row_eff`,
  `grouping` and `phylo` routes) now raise `ArgumentError: offset is not supported for ...` naming
  the route, not a raw `MethodError` or a misleading shape error; `offset = nothing` is "no
  offset" on every route.

  **The named fitters take the same shapes.** The same check now runs first thing in every named
  fitter that takes an `offset` keyword (`fit_gaussian_gllvm`, `fit_poisson_gllvm`,
  `fit_binomial_gllvm`, `fit_nb_gllvm`, `fit_nb1_gllvm`, `fit_beta_gllvm`, `fit_gamma_gllvm`,
  `fit_exponential_gllvm`, `fit_gp1_gllvm`, `fit_censored_poisson_gllvm`,
  `fit_truncated_poisson_gllvm`, `fit_truncated_nbinom2_gllvm` and its `_pertrait` form, the
  `_grouped` and `_aghq` fitters, `fit_lognormal_gllvm`, and the seven two-part and zero-inflated
  fitters `fit_zip_gllvm`, `fit_zinb_gllvm`, `fit_zib_gllvm`, `fit_hurdle_poisson_gllvm`,
  `fit_hurdle_nb_gllvm`, `fit_delta_lognormal_gllvm`, `fit_delta_gamma_gllvm`). A direct call
  therefore broadcasts a scalar, stretches a length-`p` vector or a `1×n` / `p×1` matrix, and
  raises the same `ArgumentError` (naming the fitter you called) for any other shape, instead of
  handing it to the engine unchecked. Fits without an offset are bit-identical to before (checked
  against the commit before this work: 65 two-part fits and 30 fits across the other named
  fitters, same logLik, convergence flag, iteration count and parameters). The two-part warm
  start also checks the shape it indexes, so it cannot read past the end of an offset.

  **Fits made with the old calls.** Measured against the code before this change: a scalar gave
  `-Inf` or threw, as above. A `1×n` matrix was correct on the Laplace routes and threw on Normal,
  Lognormal and AGHQ. A length-`p` vector was correct on the Laplace count and continuous routes
  and on six of the seven two-part fitters (ZIP, ZINB, ZIB, hurdle-Poisson, hurdle-NB,
  delta-lognormal: the engine adds it by broadcast, a per-trait constant is absorbed, and 35 of
  36 fits, six simulated data sets each, reproduced the no-offset logLik; the 36th, a ZINB fit,
  was 0.139 lower, a different local optimum reached from the unshifted start) and threw on
  Normal, Lognormal and AGHQ; **`DeltaGamma` is the exception**, where the warm start indexed
  the vector as a matrix under `@inbounds` (an out-of-bounds read), so a length-`p` offset could
  return a converged but wrong fit (the review measured logLik -411.1 against -213.7 for the
  same offsets as a `p×n` matrix).
  **A `p×1` matrix was wrong on every route that did not throw**: a finite, wrong fit on Poisson,
  Binomial and zero-truncated Poisson, and an unconverged or `-Inf` fit on NB2, NB1, Beta, Gamma,
  Exponential, the delta, hurdle and zero-inflated families and Tweedie. A per-unit effort vector
  passed bare with `p == n` was read per trait and had no effect. These measurements apply to
  direct calls of the named fitters too, which passed the offset to the engine as given. Anyone
  who fitted with those calls should refit with the call that now works. Test:
  `test/test_offset.jl`.

- **`fit_gllvm(Y; family = Lognormal(), offset = ...)` now applies the offset.**
  `fit_lognormal_gllvm` centred `log(Y)` by its offset-free trait means and only then handed the
  offset to a zero-mean Gaussian fit, so the intercepts never absorbed it: a constant offset
  changed the logLik (scalar `log(2)`, p = 6, n = 40: -270.25 against -184.42 without it, both
  reported converged) and the offset was not in `β`. A `p×n` matrix offset was already wrong this
  way before the scalar work; the scalar, `1×n`, `p×1` and length-`p` forms threw a
  `DimensionMismatch`, and without this fix the scalar work would have turned them into the same
  silent wrong fit. The offset is now subtracted from `log(Y)`
  before the trait means are taken, as for the other families (`η = β + offset + Λz`, `β` the
  offset-free intercept): a constant offset leaves the logLik unchanged and shifts `β` by exactly
  its negative, and a non-constant offset gives the Normal fit of `log(Y)` with that offset
  (minus `Σ log y`). Earlier Lognormal fits made with an offset were wrong and should be refitted.
  `LognormalFit` stores no offset, and has no `predict`/`fitted` method that would need it back.
  `fit_lognormal_gllvm` (and `fit_gllvm(...; family = Lognormal(), mask = ...)`) now also refuses a
  `mask` with an `ArgumentError`. It was accepted before but only reached the Gaussian fit of the
  centred log-responses: the trait means and the `-Σ log y` term ran over every cell, so a masked
  fit came back with wrong intercepts and logLik (two masked cells of 180: `β` off by up to 0.009
  and logLik 1.6 lower than the masked Normal fit of `log(Y)` minus `Σ log y` over the observed
  cells). Refit masked data without the mask, or on the observed cells.

- **Zero-inflated, hurdle and delta fits start from the offset-free warm start.** The count-part
  intercept start of `fit_zip_gllvm`, `fit_zinb_gllvm`, `fit_zib_gllvm`, `fit_hurdle_poisson_gllvm`,
  `fit_hurdle_nb_gllvm`, `fit_delta_lognormal_gllvm` and `fit_delta_gamma_gllvm` ignored the offset
  (`fit_delta_gamma_gllvm` removed it from the loadings start only), so with an offset the optimiser
  began a constant away from the optimum and on some data stopped at a different local optimum
  than the same fit without one (a constant offset must leave the logLik unchanged: ZIP differed by
  4.5 and ZINB by 3.4 on two simulated data sets, both reported converged). The start now removes
  each trait's mean offset over its positive cells, so a constant offset runs the no-offset path
  shifted by its negative. Fits without an offset are bit-identical. This is a better start, not
  a search for the global optimum: with a non-constant offset a fit can still stop at a local
  optimum, and on some data it now stops at a different one than before (the review compared 132
  fits with non-constant offsets: 8 differed by more than 1e-4 in logLik, four higher and four
  lower, all reported converged).
- **`confint(fit, Y; method = ...)` on a Gaussian fit runs the method you ask for or refuses it by name.**
  On a fit without a retained data record (the default `fit_gaussian_gllvm(Y; K)` and every
  structured fit with `has_diag`, `K_W`, `K_phy` or `has_phy_unique`), `method = :profile` and
  `method = :bootstrap` returned the Wald interval (route tag `wald_packed`), `method = :bogus` was
  accepted, and every other keyword (`n_boot`, `seed`, `mask`, a misspelling) was dropped. Measured on
  the inference-batch fixtures (structured `sigma_B[1]`, plain `sigma_eps`): `:wald`, `:profile`,
  `:bootstrap` and `:bogus` all gave the same Wald interval. Now `:profile` calls `profile_ci` for each
  selected term (fields `status` and `method`), `:bootstrap` calls `bootstrap_ci` (fields `n_converged`,
  `replicates`, `method`), and an unknown or non-Symbol `method`, an unknown keyword, or a data-less
  profile or bootstrap request is an `ArgumentError` that names what is available, for example
  `method = :bogus is not available for Gaussian GllvmFit / parm sigma_B[1]; available: :wald, :profile, :bootstrap`.
  The keyword-only form `confint(fit; y = Y, method = ...)` takes the same routes, and a fit made with
  `lambda_constraint` pins takes `:wald` only (profile and bootstrap refits would drop the pins). The
  default call is unchanged: 21 outputs (the default and `:wald` calls in both forms, the record
  route's profile and bootstrap, `vcov`, `stderror`, and the non-Gaussian `confint` and `coef_table`)
  compared bit for bit against main. `stderror` on a Gaussian fit refuses a
  non-Wald `method` with an `ArgumentError` (it would otherwise reach the new routes and fail on the
  missing `se` field).
- **`confint` reaches the derived quantities by `parm`.** `parm = "communality[t]"`, `"icc[t]"`
  (`"repeatability"`), `"rho[i,j]"` (`"correlation"`), `"proportion:<component>[t]"` and
  `"phylo_signal[t]"` (leave `[..]` out for every trait or pair; gllvmTMB's tier spellings such as
  `communality:unit:t` are refused, because they name gllvmTMB's aligned estimands, which differ
  from these quantities) take `method = :wald` (the default;
  `communality_wald_ci`, `icc_wald_ci`, `correlation_wald_ci`, `phylo_signal_wald_ci`, with one Hessian
  for all requested quantities), `:profile` (`profile_ci_derived`, or `profile_ci_phylo_signal`,
  clamped to the quantity's natural range) and `:bootstrap` (`bootstrap_ci_derived`). The intervals equal
  the direct functions' value for value (`test/test_confint_method_routes.jl`). `icc` is
  `extract_ICC_site`. gllvmTMB (9539352f6) withdrew the profile interval for icc, communality, rho and
  proportion, and `confint(...; method = :profile)` here still returns the exploratory penalty-based
  profile for them; refusing it is one edit to `_CONFINT_DERIVED_METHODS`. Until PR #696 lands,
  `bootstrap_ci` reports SD terms on the log scale; the new bootstrap route converts them so
  its SD terms are on the raw scale, and the conversion does nothing once #696 is in.
- **NB1 near its Poisson limit (φ → 0): accurate density, and per-species fits converge.**
  Two defects, found while checking the NB1 grouped fitters after #615.
  - Precision: the NB1 density, score and observed and Fisher curvatures differenced
    loggamma, digamma or trigamma of r = μ/φ, which loses the result as r grows. At
    φ = 1e-6 the derivative in log φ was 40 times too large, so the gradient was noise
    near the limit. The density now uses the NB2 routine (`_nb2_logpdf_mean` with
    r = μ/φ), and the digamma and trigamma differences are summed directly
    (`_nb1_rise_diffs`). Against a BigFloat reference over φ from 5 to 1e-12, the
    largest relative error is now 4e-15 for the density and 4e-14 for the curvature.
    This applies to every NB1 fit.
  - Ridge: like NB2 in #615, per-species fits crawled toward φ = 0 until the iteration
    cap. `fit_nb1_gllvm_grouped` and `fit_nb1_gllvm_grouped_cov` now use the NB2
    Poisson-limit polish, mirrored: groups with φ < 1e-3 are fixed at φ = 1e-10, the
    rest is refit with BFGS, and a refit is kept only if it is no worse. The fitter
    already warns at φ < 1e-6.
  - Evidence: on main, 6 of 6 per-species fits in the hardest cells (p = 24) failed to
    converge, while shared φ converged on all 6. On the 72-cell NB1 grid (p = 6, 12, 24;
    n = 60, 120, 300; K = 1, 2; φ = 0.1, 1, 5 or varied on [0.05, 5]; 20 reps) with
    these fixes, 1,432 of 1,440 per-species fits converge, and so do all shared-φ fits.
    The 8 that do not are spread over cells. Shared φ recovers φ better in all 54
    common-φ cells. Per-species φ recovers φ better in 17 of 18 varied-φ cells and gives
    better loadings in 16 of 18, at 7 to 15 times the fitting time.
  - Test: `test/test_nb1_poisson_ridge.jl` (literal fixture
    `test/fixtures/nb1_grouped_poisson_ridge.toml`; it fails on main on macOS and
    Linux).
- **Beta and Gamma fits now optimise the link they are asked for (bug fix).**
  `fit_beta_gllvm` and `fit_gamma_gllvm` accepted `link = ...`, used it for the warm start and
  stored it on the fit, but built their objective without it. Any Beta fit with a non-logit link
  (probit, cloglog, identity) and any Gamma fit with a non-log link (identity) therefore
  optimised the logit / log model, reported `converged = true`, and stored a `loglik` that is
  the logit / log marginal, not the marginal of the requested link. Measured on simulated data
  (p = 8, n = 150): the stored `loglik` differed from the requested-link Laplace marginal at the
  returned parameters by 388 to 510 (Beta probit), 2681 to 2707 (Beta cloglog), 17210 to 17416
  (Beta identity) and 5104 to 5651 (Gamma identity) log-likelihood units. The bug was in the
  first commit of each fitter (2026-05-31, `79a6929b0` and `abee8a2ac`), so it affects every
  release that contains them. Default-link fits (Beta logit, Gamma log) were never affected and
  are bit-identical before and after this change. The fix passes `link` to the objective, the
  predictor-informed (`X_lv`) objective (`beta_lv_nll_packed`, `gamma_lv_nll_packed`) and the
  Gamma warm start, and restricts the hand-coded analytic gradients (logit-only for Beta,
  log-only for Gamma) to their own link; other links use finite differences of the real
  objective. Same pattern, fixed here: the NB2 `X_lv` objective (`nb_lv_nll_packed`) dropped
  `link`, and the Poisson and NB2 analytic gradients (log-link only) were also used for
  identity-link fits, which then stopped at a point where the true gradient is 12.1 (Poisson)
  and 3.9 (NB2) with `converged = true`, 24.7 and 13.2 log-likelihood units below the optimum.
  The variational fitters `fit_beta_gllvm_va`, `fit_binomial_gllvm_va`, `fit_nb_gllvm_va`,
  `fit_gamma_gllvm_va`, `fit_exponential_gllvm_va` and `fit_delta_gamma_gllvm_va` accept a
  `link` keyword but their ELBO is derived for one link only (logit for Beta and Binomial, log
  for the rest); a different link was silently ignored. They now throw `ArgumentError` for any
  other link. Not changed here: the per-trait grouped Beta and Gamma fitters (what `fit_gllvm`
  and the `@formula` front end call for Beta) honour the link in their objective, but their
  default `hessian = :observed` is only supported for the logit / log link, so a non-default
  link returns `loglik = -Inf, converged = false` (loud, not silent). Beta works with
  `hessian = :fisher`; grouped Gamma with the identity link still fails because its warm
  start is on the log scale. Left for a follow-up. The R bridge routes for Beta and Gamma pass
  the default link only, so bridge results were not affected. Test:
  `test/test_link_honoured.jl`.
- **`NBGroupedFit` and `NBGroupedCovFit` gain `predict`, `fitted`, `residuals` and
  `getResidualCor` (#555).** The default per-species NB2 routes (`fit_nb_gllvm_grouped`
  and `fit_nb_gllvm_grouped_cov`) had `getLV` and `confint` but threw a `MethodError` on
  these four post-fit calls. `predict(fit, Y; type = :link / :response)` (and
  `predict(fit, Y, X; ...)` for the covariate fit) returns `η = β + Xγ + Λẑ` or
  `exp(η)` at each site's Laplace latent mode, the same mode `getLV` returns.
  `fitted(fit, Y, X)` is the response-scale form. `residuals(...; type = :dunnsmyth)` gives
  randomized quantile residuals under the NB2 CDF with each species' own size
  `r_group[group[t]]`; `type = :pearson` gives `(Y - μ) / sqrt(μ + μ²/r)`. A group whose
  fitted `r` sits at the Poisson limit (`r >= 1e6 * max(μ, 1)`) uses the Poisson CDF,
  because the `NegativeBinomial(r, r/(r+μ))` CDF loses accuracy from about `r = 1e12` and is
  constant at 1 once `r/(r+μ)` rounds to 1, and fitted groups reach `r` of 1e20 and more.
  `getResidualCor(fit)` is `cov2cor(ΛΛ')`, the same matrix as gllvmTMB's `getResidualCor()`
  (link residual `"none"`, no unique variance in these fits). These are new methods: no
  existing function returns different numbers. Not covered here:
  `getResidualCov` and the `extract_residual_*` spellings for these fits, the other grouped
  families (`NB1GroupedFit`, `BetaGroupedFit`, `GammaGroupedFit`, `TweedieGroupedFit`), and
  `NBGroupedAGHQFit`. Test: `test/test_nb_grouped_postfit.jl`.

- **Ordinal (per-trait) logit no longer stalls with `converged = true` (#574); binomial runaway-loading warning (#498).**
  The per-site Laplace mode search for per-trait ordinal fits was an undamped Newton iteration
  that could overshoot into a far worse site mode, giving the marginal ~50-unit cliffs under
  1e-5 parameter steps; L-BFGS then stopped on a zero-length step (|g| ~ 1e6) and reported
  convergence tens of logLik units below the optimum (simulated 13 x 75, K = 2: -1425.3 from a
  1.7 x probit start vs the true -1348.36). The search now halves a step that lowers the site
  log-posterior; accepted full steps are unchanged. `fit_binomial_gllvm` now warns, without
  changing estimates or `converged`, when loadings run away (gllvmTMB's rule: a trait's max |Λ|
  at least 25 x the typical size, or at least 8). Tests: `test/test_convergence_sweep.jl`.

- **ZIP and ZINB fits no longer stop below the Poisson / NB2 fit they contain (#573).**
  A zero-inflated model contains its count model (zero-inflation probability 0), so its
  best fit can never be worse. On mvabund::spider (12 x 28, K = 2) `fit_zip_gllvm` stopped
  at -888.23 against Poisson -845.69, and `fit_zinb_gllvm` at -744.98 against the
  shared-r NB2 -713.73. The cause was the starting point, not the per-site mode search:
  the ZI surface has a second basin where structural zeros absorb the zeros that the
  latent factors explain, and the excess-zero warm start (zero-inflation up to 0.8) led
  L-BFGS into it. At the -888.23 endpoint every site search converges, the gradient is
  about 0.01 and the Hessian has no material negative curvature. Both fitters now also
  fit the nested model (`fit_poisson_gllvm` / `fit_nb_gllvm`). If the ZI fit ends below
  it, they refit from the nested optimum with zero-inflation near 0 (beta_z = -10) and
  keep the better fit. A fit already at or above the nested fit is returned
  bit-identically; the extra cost is one nested fit, plus a refit only when needed.
  spider now gives ZIP -843.07 and ZINB -713.08 (both `converged = false`; the fits that
  push beta_z toward -Inf leave nearly flat directions). Test:
  `test/test_zip_zinb_stall.jl` (spider subsets; fails on main).

- **Bootstrap CIs: drop non-converged refits (#140) and report SDs on the raw scale (#156).**
  `bootstrap_ci` and `bootstrap_ci_derived` now leave out refits that did not converge when
  they take the percentile bounds. Before, a refit that stopped at the iteration cap far from
  the optimum, with finite but biased estimates, was mixed into the percentiles while
  `n_converged` was reported separately. This is the rule gllvmTMB's `bootstrap_Sigma` uses
  (`opt$convergence != 0` is excluded and counted in `n_failed`). Both functions now return
  `converged` (per refit), `n_used` (refits that entered the percentiles) and `n_dropped`
  (`n_boot - n_used`), and warn once per call when more than half of the refits are dropped.
  The old fields keep their meaning; `replicates` still holds every refit, so non-converged
  rows remain available for inspection. `bootstrap_ci_derived` and `bootstrap_ci` use
  `n_used >= 10` as the floor for finite bounds, as before but counted over used refits.
  Separately, `bootstrap_ci` returned `sigma_eps`, `sigma_B[t]` and `sigma_W[t]` on the log
  scale (the packed value) under the same term names `confint` and `profile_ci` report on the
  raw scale. It now returns them on the raw scale: `estimate` is `exp(log sd)` and the
  bounds are percentiles of `exp(draws)`. The signed `sigma_phy[t]`, `beta` and `Lambda_*`
  terms are not transformed, and `replicates` stays on the packed scale. **Numbers that
  change:** for every fit, the `sigma_eps`/`sigma_B`/`sigma_W` rows of `bootstrap_ci`
  (estimate, lower, upper; also the bridge's bootstrap CI table) are now `exp()` of what was
  returned before, e.g. an estimate of -0.68 becomes 0.51; this also applies to the
  Gaussian-record route (`aghq`, `mask`, `offset` fits). Bounds of any term change only when
  some refits did not converge. Tests: `test/test_bootstrap_decisions.jl`; two older
  assertions that encoded the log-scale output were updated (`test_confint_bootstrap.jl`,
  `test_aghq_public_gaussian.jl`). Not covered: `bootstrap_Sigma` calls `bootstrap_ci_derived`
  once per entry, so it can repeat the dropped-refit warning and its `n_valid` can exceed the
  refits used for its bounds (`confint_derived_wald.jl`, another lane's file).

- **Derived-quantity profile CIs: natural-bounds clamp (#142).** `profile_ci_derived` takes a
  new keyword `bounds = (lo, hi)`, the natural support of the quantity: `(0, 1)` for a
  communality, ICC or phylogenetic signal, `(-1, 1)` for a correlation. A bound outside the
  support is set to the edge. A `NaN` bound is checked at the edge: it becomes the edge when
  the deviance there is at or below the chi-square cutoff (a flat profile), and stays `NaN`
  when the deviance there is above the cutoff or the refit there fails. A new `boundary` field
  is `true` when a bound was set to an edge. `bounds` must contain the estimate, so finite
  bounds always satisfy `lower <= estimate <= upper`. On #670's near-singular fit, the
  communality of trait 1 (estimate 0.99967) had upper bound 1.0435; with `bounds = (0, 1)` it
  is 1.0. Without `bounds` the result is unchanged and has no `boundary` field, and a bound
  inside the support is never changed. The limits are the natural ones, not R's 0.001/0.999,
  so the interval always contains its estimate. `profile_ci_total_variance` and
  `profile_ci_phylo_signal` now pass `bounds` (`(0, Inf)` and `(0, 1)`) instead of
  post-processing with `_profile_ci_bounded`; the clamp and flat-profile rules are the same as
  before. Their numbers can change only when a side of the search was `NaN`, because the check
  at the edge now refits from the search's last accepted point with the caller's
  `penalty_weight` (before: from the MLE with the default weight), and includes the fitted
  intercepts of a `fit_gllvm` Normal fit when `X = nothing` (before they were omitted, so the
  deviance at the edge was wrong and such a side stayed `NaN`). `_profile_ci_bounded` applies
  the same rules, includes those intercepts, and throws `ArgumentError` when the bounds do not
  contain the estimate. Test: `test/test_derived_decisions.jl`.

- **Fewer sites than species (`n_sites < p`), part of #149; the issue stays open.** The
  closed-form Gaussian fitter's `n_sites >= p` check is now an `ArgumentError` that reports
  `n_sites` and `p` and names the routes that use it, in place of an `@assert`
  (`AssertionError: Need n_sites ≥ p for a well-posed Gaussian GLLVM`). The condition is
  unchanged and no returned number changes. Every route built on `fit_gaussian_gllvm`
  inherits the check: `family = Normal()` (also through `@formula`), the masked / offset /
  `aghq` Gaussian route (its warm start is the closed-form fit), `family = Lognormal()`
  (a Gaussian fit to `log(Y)`, so not a Laplace route), and the R bridge's `"gaussian"`
  and `"lognormal"` families. Two visible effects: code that caught `AssertionError` here must
  now catch `ArgumentError`; and with `n_sites < p`, `select_lv(Y; family = Normal())`
  and `fit_gllvm(Y; family = Normal())` with `K` omitted now stop at K = 1 with this
  error, where before every K failed and `select_lv` threw
  `ErrorException: select_lv: no K in 1:Kmax was accepted`.
  The Laplace-fitted families needed no change. On a 12-trait, 8-site grid, Poisson,
  binomial, NB2, NB1, beta, gamma, exponential, ordinal, COM-Poisson, ZIP, hurdle-Poisson,
  both delta families, beta-binomial and Poisson with fixed or random row effects (at
  K = 1 and 2), and Student-t (fixed and estimated degrees of freedom), truncated and
  censored Poisson, truncated NB2, GP1, ZINB, ZIB, hurdle-NB, beta-hurdle, ordered beta,
  Tweedie, ordinal logit and probit, binomial probit, the `ZiPoisson` / `ZiNbinom2`
  markers and the bridge's `"poisson"` family (at K = 1) all run and return a finite
  log-likelihood. Several report `converged = false` (binomial typically runs into the
  Laplace saturation region and warns), which is the flag doing its job; beta at K = 2
  returned an inflated log-likelihood (about 6.7e6) with `converged = false`, a separate
  small-data behaviour that this change does not touch. Poisson also runs down to 2
  sites, through `gllvm(@formula(...))`, with `X_lv`, and with a mask. The Laplace
  objective itself has no n-dependence: at fixed parameters the n = 16 log-likelihood
  equals the sum of its two n = 8 halves, and each equals a hand-written per-site
  Newton/Laplace reference to 1e-9.
  The Gaussian guard is kept because the approved scope relaxed the Laplace routes only.
  It is not a property of the likelihood, which is exact at n < p: a bounded maximum
  needs K below the rank of the (centred) data, not n >= p. In a scratch run with the
  guard removed, K = 1 on 5 traits and 3 sites fitted normally, while K at or above that
  rank drove the residual SD to 0 (unbounded likelihood) and 2 sites crashed with a
  `DomainError`. Whether to replace the guard by a rank rule is an open maintainer
  decision. Documented in the `fit_gaussian_gllvm` and `fit_lognormal_gllvm` docstrings
  and `docs/src/pitfalls.md`. Fits with n >= p are numerically unchanged (pinned from the
  tree before the change). Test: `test/test_n_lt_p.jl`.

- **The W-tier reduced-rank term now carries the full cross-trait covariance, as in
  gllvmTMB (#135).** The W-tier scores are now one vector per unit, shared by all traits,
  so `Λ_W` adds the whole `Λ_W Λ_Wᵀ` block to the per-unit covariance:
  `Σ = Λ_B Λ_Bᵀ + Λ_W Λ_Wᵀ + diag(σ²_B + σ²_W + σ²_eps)`. Before, only the diagonal of
  `Λ_W Λ_Wᵀ` was used, so the W tier acted as extra per-trait variance and the
  off-diagonal pattern of `Λ_W` was never estimated. The C++ engine adds
  `sum_k Lambda_W(t, k) * z_W(k, ss)` with `z_W` shared within a unit; at a fixed
  parameter point the Julia log-likelihood now equals the gllvmTMB objective to 1e-8
  (fixture provenance: `test/fixtures/gen_wtier_crosscov_twin.R`). Changed numbers, for
  models with `K_W > 0` (or `Λ_W` passed) only: `gaussian_marginal_loglik`,
  `gaussian_nll_packed`, `gaussian_profile_nll` / `profile_recover`,
  `gaussian_marginal_loglik_sparse_phy`, `gaussian_marginal_loglik_edge_phy` and
  `gaussian_reml_loglik` return different values; `fit_gaussian_gllvm(...; K_W > 0)`
  returns different estimates and log-likelihoods; `sigma_y_site`, `correlation`,
  `extract_Sigma(fit; level = :site)` and `getLV` now include the off-diagonal
  `Λ_W Λ_Wᵀ` terms (diagonals are unchanged at fixed parameters); parametric-bootstrap
  and derived-CI replicates are drawn from the full covariance. Models without a W tier
  give the same log-likelihoods as before (pinned in the new test). Parameter packing and
  the public API are unchanged. Note: with one unit per column of `y`, only
  `Λ Λᵀ + Λ_W Λ_Wᵀ` is identified, not the split between the two tiers; in our checks a
  `K = 1, K_W = 1` fit reaches the same log-likelihood as a single-tier `K = 2` fit.
  (`σ²_B`, `σ²_W` and `σ²_eps` were already identified only through their sum.) So for a
  `K_W > 0` fit, any output that reports one tier on its own depends on the starting
  values and should not be interpreted: `communality`, `proportions`, `extract_Sigma` at
  `level = :unit` or `:unit_obs`, the default tier-scoped `extract_communality`,
  `extract_correlations`, `extract_proportions` and `extract_ICC_site`, `getLV`, and
  the `diagnose_kernel_separability` angle. In our checks two fits of the same data from
  different starts agreed in log-likelihood (to 2e-12) and `sigma_y_site` (to 3e-9) but
  not in `Λ` or `communality`, and Wald SEs for single `Λ` / `Λ_W` entries were `NaN` or
  in the thousands. Use `sigma_y_site`, `correlation` or `extract_Sigma(fit; level =
  :site)` for the identified total, or `fit_twolevel_gaussian` with repeated observations
  per unit for a between / within split. These caveats are now in the docstrings, the
  Model page (Terms, closed form and Identifiability, which still described the old
  diagonal-only W tier), the post-fit extractor and diagnostics pages, and the gllvmTMB
  parity page, whose "Between / within (multilevel)" row now points to
  `fit_twolevel_gaussian` instead of `K_W`. No returned numbers change from this
  documentation. The
  `test/test_W_and_diag.jl` dense reference and recovery fixture now use the shared-score
  model (recovery moved to p = 8 traits, n = 1000, because the rank-2 model at p = 5 hits
  a zero unique variance on that seed). Test: `test/test_wtier_crosscov.jl`.

- **Docs: `σ_phy` is not gllvmTMB's `phylo_unique` scale (#136).** Maintainer
  decision (2026-10-02 issue sweep): keep Julia's signed row-model `σ_phy` and
  document the difference. The docstrings of `fit_gaussian_gllvm` (and the
  internal exact fitter), `gaussian_marginal_loglik`, `confint`, `profile_ci`,
  `profile_phylo_signal` and the EM fitters, and the gllvmTMB parity page, now
  say which sign flips leave the likelihood unchanged: when `K_phy = 0`, the
  sign of each group of rows that `Σ_phy` links (for a tree-derived `Σ_phy`,
  always at least the root's two daughter clades, since the root edge is
  dropped); when `K_phy ≥ 1`, `σ_phy` is not separately identified from
  `Λ_phy`. The fitter docstrings and the
  parity page add that `X_lv` fits skip the sign-pattern search and sign
  anchor, and that gllvmTMB's `phylo_unique` (`phylo_indep()`) is a different
  model term, with `fit_kernel_indep_gllvm` and
  `fit_phylo_latent_gllvm(...; unique = true)` as the Julia counterparts.
  `docs/src/structured-dependence.md` now calls `σ_phy` per-trait signed
  scales, and stale comments that described the dense fit as `σ_phy > 0` are
  corrected (including a testset name in `test/test_em_phylo.jl`). No code or
  numbers change.

- **`select_lv` result prints the same nine fields as gllvmTMB's `print.gllvmTMB_select_lv`.**
  `LVSelection` gains `aicc` (R's formula `AIC + 2k(k+1)/(n - k - 1)`, `n` the same `p*n`
  as BIC, `NaN` when `n - k - 1 <= 0`), `converged` (the optimiser's flag, R's `conv`),
  `pd_hessian` (R's `pdHess`, `missing` = NA unless `select_lv(...; pd_hessian = true)`)
  and `criterion`. `show` prints `d npar logLik AIC BIC AICc conv pdHess` in R's order and
  layout, with R's rounding and `TRUE`/`FALSE`/`NA`. Which `K` is chosen and the default
  criterion are unchanged; `LVSelection` is now built with 13 positional fields. Julia still
  keeps a rank with `conv = false` or `pdHess = false` eligible, where R drops it.
- **`fit_phylo_gaussian` no longer reports `converged = true` after a zero-length step
  (part of #505, the remaining #485 class).** Optim also counts a zero-length line-search
  step as convergence, so a start the finite-difference gradient cannot leave could be
  reported converged at a gradient of ~1e9 or NaN (reproduced with log-variance starts of
  (30, -30)). The fitter now also requires a finite gradient residual no larger than
  `max(g_tol, 1e-2 * max(1, |nll|))`. The stall residuals are 1e8 to 1e15. Healthy
  fits stopped on f/x criteria sit at 1e-5 to 3e-4, which straddles `g_tol * |nll|`
  differently on macOS and Linux, so that tighter bound wrongly flagged a healthy animal-Ainv
  fit in CI. Estimates and
  log-likelihoods are unchanged; only `converged` can flip to `false`. Not covered here:
  scalar `fit_nb1_gllvm` (no failing reproduction found), `fit_nb1_gllvm_grouped_cov`
  (another lane's file), the other `_fit_verdict(res)` sites, and ordered beta (#501).

- **Input validation sweep (#134 #139 #141 #150 #151 #153 #159 #162).** `gaussian_marginal_loglik`
  now throws `ArgumentError` when `Λ_phy`/`σ_phy` are given without `Σ_phy` (#134) or when
  `size(Λ_B, 1) != p` (#150); `low_rank_chol` rejects non-positive `d` (#151); `augmented_phy`
  rejects unary and multifurcating nodes per node (#153); `size(::LowRankPlusDiagChol, i)` returns 1
  for `i > 2` (#159); the edge wrapper validates loadings before building the dense `Σ_phy` (#162);
  `bridge_fit` accepts integral doubles for `d` and rejects non-integral values (#139);
  `correlation` returns `NaN` (with a warning) for traits with non-positive variance (#141).
  Valid inputs are numerically unchanged. Test: `test/test_input_validation.jl`.

- **Robustness sweep (#138, #143, #145, #146, #147, #158, #161).** The bridge no longer turns
  every `getLV` failure into empty scores (only a missing method does, with a warning).
  Transformed-Wald CIs report non-PD when the Hessian is indefinite. `em_fa` takes an `rng`
  keyword and its default start is now reproducible (fixed-seed). The SQUAREM premature-stop
  fallback returns the best of polished / warm-start plain-EM, not the known-worse point. The
  Beta family clamps y to [1e-12, 1-1e-12] like gllvmTMB (interior unchanged). Docstring and
  comment corrections for the contrasts no-loadings case and the `em_fa` init. Test:
  `test/test_robustness_sweep.jl`.

- **Derived-profile CI: constraint gate on refits (#137).** A constrained refit in
  `profile_ci_derived` whose achieved `g(θ)` misses the target by more than 0.05
  (R's `.fix_and_refit_constraint_tol`) is now a failed refit instead of a silently
  under-enforced one. Valid refits are unchanged. Test: `test/test_derived_ci_sweep.jl`.

- **Tweedie series density is allocation-free and about 390x faster (#575).** `_tweedie_logA`
  rebuilt a doubling window of `loggamma` terms from scratch on every pass and allocated
  a vector each time, which dominated `fit_tweedie_gllvm_grouped`. It now climbs to the
  mode and sums outward in one pass with the same 37-nat truncation. Measured on
  vegan::varespec (species present in >= 12 plots, 8 species x 24 plots, K = 1,
  1 thread): 8,000 density calls 3.11 s to 0.008 s; `fit_tweedie_gllvm_grouped` 141.5 s
  to 4.7 s, log-likelihood identical (-352.3148323214431). Max relative difference in
  `log a(y, phi, p)` vs the old code over a 250-point grid (y 1e-6 to 5000, p 1.01 to
  1.99): 8.9e-16. Test: `test/test_tweedie_speed.jl` (the allocation assertion fails on
  the previous code: 2,496 bytes per call).
- **Breaking: `fit_gllvm(Y; family = NegativeBinomial())` now fits one shared `r` (#615).**
  Maintainer decision 2026-10-01. On the #615 grid (72 cells, 20 reps), shared r
  recovered r better in every common-r cell and per-species r took 110 to 260 times
  longer; per-species r is better when r really varies across species. Bare
  `NegativeBinomial()` on `fit_gllvm` (and so `cv_gllvm` and `select_lv`) now returns
  an `NBFit` from `fit_nb_gllvm`; pass `disp_group = :species` for the previous
  per-species fit (`NBGroupedFit`). Unchanged: `gllvm(@formula(...))` with or without
  covariates and the R bridge keep per-trait r, gllvmTMB's estimand, and Beta, NB1
  and BetaBinom keep their per-species defaults. Because the forced `:species` is
  gone, bare NB with `row_eff = :random` or `:fixed` now fits instead of throwing.
  The gllvmTMB parity tests and the tests of the per-species route now pass
  `disp_group = :species` explicitly.
- **Per-species NB2 polish refits use dense BFGS instead of L-BFGS (#615).** After
  #659, 17 of the 1,440 per-species fits in the #615 grid still reported
  `converged = false`, all with common r = 20 at p = 24. They were close to their
  optimum, with a real gradient left over (finite differences agree from h = 1e-4 to
  1e-6), and each further 500-iteration L-BFGS run gained at most 9e-5. From the same
  points, dense BFGS converged on 17 of 17 within 126 iterations. The polish refits
  now use BFGS (new keyword `alg`); the first fit, the rounds and the rule for keeping
  a refit are unchanged, and the exact-gradient route of `fit_nb_gllvm_grouped_cov`
  (#658) already used the same BFGS. Rerunning the 389 grid fits that reach the
  polish: all 389 converge (1,440 of 1,440 in the grid), total time 68.4 h down to
  45.9 h, log-likelihood within -4.6e-6 to +3.4e-4 of before. Test:
  `test/test_nb_grouped_poisson_ridge.jl`, whose p = 24 fixture is now seed 656001
  (fails on main, macOS and Linux); the file runs in about 2 min, down from about 4.
- **Per-species NB2 fits: up to three more polish rounds when still not converged (#615).**
  After #655, 128 of the 1,440 per-species fits in the #615 grid still reported
  `converged = false`, 90 of them at p = 24 with common r = 20. Tracing 11 of them
  showed two causes. The refit stopped at the 500-iteration cap just short of
  convergence, and a species below r = 1e3 could keep crawling up the ridge. A fit
  that is still not converged now runs up to three more rounds from where it stopped.
  Each round fixes the species then above 1e3 at r = 1e10 and refits the rest, falling
  back to a plain continuation with nothing fixed. A round is kept only if it is no
  worse. Converged fits are unchanged, and a fit can now reach a finite optimum that
  the old polish left behind. Applies to the same three fitters as #655. Test:
  `test/test_nb_grouped_poisson_ridge.jl` (new literal fixture
  `test/fixtures/nb_grouped_poisson_ridge_p24.toml`).
- **Per-species NB2 fits no longer stall on the ridge to the Poisson limit (#615).**
  As a species' r grows, the likelihood in log r flattens but keeps rising, so L-BFGS
  could crawl toward r = ∞ until the 500-iteration cap and report `converged = false`.
  In the #615 grid only 10 to 50% of per-species fits converged at p = 24, and the three
  stalls examined were all on this ridge. Such a fit is now refit with the species at
  r > 1e3 fixed at r = 1e10 (all together, then each alone), and the refit is kept
  only if it is no worse than the stalled point. On two stalled grid fits (p = 12, n = 60) the refit converges, 2.7e-4
  and 3.6e-5 log-likelihood units higher, at a cost of 10 to 20 s per fit. The fixed
  species report `r_group = 1e10`, which already triggers the Poisson-limit warning.
  Converged fits are unchanged. Applies to `fit_nb_gllvm_grouped`,
  `fit_nb_gllvm_grouped_cov` and `fit_truncated_nbinom2_gllvm_pertrait`. Test:
  `test/test_nb_grouped_poisson_ridge.jl` (literal fixture
  `test/fixtures/nb_grouped_poisson_ridge.toml`).
- **Bootstrap intervals no longer lose every parameter when one dispersion sits at its
  limit.** `_family_bootstrap` dropped a refit with any `upper_boundary` flag from all
  parameters' quantiles. Where a per-group dispersion sits at the limit on most draws
  (12 of 12 truncated-NB2 per-trait refits in #645), no replicate was left and the β
  and Λ intervals were NaN as well. A converged flagged refit now contributes to every
  unflagged parameter; the flagged parameters are still left out and still count
  toward the `Inf` upper-bound rule. Test:
  `test/test_confint_bootstrap_boundary_per_param.jl`.
- **Student-t (shared σ) Laplace mode search reaches the higher of two peaks (#626).**
  The Student-t log joint in z is non-concave wherever a residual exceeds σ√ν, and
  there it can have a second, higher peak. The local Newton search from z = 0 reached
  the nearer one: on the #623 fixture two of 120 sites stopped 0.24 and 2.85 below the
  global mode, so their Laplace values were too low by about that much. After the
  search, the trait with the largest residual beyond σ√ν now gives one restart (from
  the point that fits that trait exactly), and the higher peak is kept. Single-peak
  sites keep the same mode, and other families are unchanged (new hook
  `_laplace_mode_alt_starts`, default a no-op). Cost: `test_studentt.jl` takes about
  74 s against 58 s on main on the same machine. Test: `test/test_mode_search_623.jl`
  now requires the global mode at every site.
- **Shared-r NB2 (`fit_nb_gllvm`) now warns at the Poisson limit.** On Poisson
  data the fitted `r` ran to 1e6 or beyond (1.7e7 on the fixture, Julia 1.10; 1.6e7
  on 1.13) with no message. Maintainer decision 2026-09-29 ("NB upper end: warn only
  everywhere"): above 1e6 the fitter warns and keeps the optimizer's `converged`
  (gllvmTMB 0.7.1 itself reaches this end on most ordinary per-trait NB fits); below
  1e-6 it reports `converged = false`. The reported `loglik` is unchanged. Test:
  `test/test_nb_shared_r_boundary.jl` (literal fixture
  `test/fixtures/nb_shared_r_boundary.toml`).
- **Grouped NB fits: the Poisson limit now warns instead of making `converged` false.**
  Maintainer decision 2026-09-29 ("NB upper end: warn only everywhere"): gllvmTMB 0.7.1
  itself puts one trait's NB2 dispersion above 1e6 on 4 of 5 ordinary per-trait fits, so
  flagging the Poisson limit would mark about 80% of normal fits as not converged. In
  `fit_nb_gllvm_grouped` and `fit_nb_gllvm_grouped_cov` that limit is `r > 1e6`: it only
  warns, and `r < 1e-6` (unidentified extreme overdispersion) still gives
  `converged = false`. NB1 (`Var = μ(1+φ)`) has its Poisson limit at the other end, so in
  `fit_nb1_gllvm_grouped` and `fit_nb1_gllvm_grouped_cov` `φ < 1e-6` only warns and
  `φ > 1e6` gives `converged = false`. Each warning says whether `converged` is affected. The `dispersion_boundary` field is unchanged and still flags
  both ends, so the Wald and bootstrap interval code and `_nb_boundary_restart` behave as
  before. Shared-r `fit_nb_gllvm` and the per-trait truncated NB2 route are handled
  separately. Changed assertions: `test_nb_boundary_restart.jl`, `test_known_sentinel_defects.jl`,
  `test_grouped_dispersion.jl`, `test_bridge_x.jl`, `test_gamma_beta_upper_boundary.jl`
  (upper-end fits now expect the optimizer verdict). New `test_nb_grouped_upper_warn.jl` on
  literal data (`test/fixtures/nb_grouped_upper_warn.toml` plus `[nb_upper]`).

- **Grouped Beta fits with a large precision now report converged.** With φ above
  about 1e5 (near-deterministic proportions) the intercept curvature grows like φ
  (about 1e9 at φ = 9.6e7), so a stationary point shows a raw finite-difference
  gradient of 1 to 10 and never met the #480 gradient gate. When that gate fails,
  `fit_beta_gllvm_grouped` and `fit_beta_gllvm_grouped_cov` now take a diagonal
  Newton polish (kept only if it lowers the objective) and judge the gradient in
  standard-error units, |g_i| / sqrt(H_ii), against the same threshold
  `max(g_tol, g_tol * |nll|)`. On the φ = 1e8 fixture this reaches 2.5e-4 against
  0.0152, and the log-likelihood rises by 1.2e-4. Fits that already met the gate are
  unchanged, and a caller's very small `g_tol` still gives `converged = false` (#480
  d01 with `g_tol = 1e-12`). Test: `test/test_gamma_beta_upper_boundary.jl`.
- **Tweedie and Student-t inner mode search reach the mode (#623).** Both families
  used the undamped shared `_laplace_mode`. Tweedie with two latent variables could
  diverge: one fixture site returned z = [-5.2e10, 8.4e8] where the mode is
  [-1.975, 0.389], and the site's Laplace value was off by 1.35e21. Student-t on the
  default shared-σ route overshot because its Fisher weight is (ν+3)/ν below the
  observed curvature, cycling around the mode when ν < 3 and crawling along
  non-concave ridges. Tweedie now backtracks on the μ-dependent kernel of its
  log-density (the series normaliser is constant in μ, so no series is evaluated in
  the line search; the 2026-08-27 opt-in was reverted for that cost). Student-t
  backtracks on small steps too (a change at rounding level is always accepted) and
  doubles an accepted full step while that gains more than rounding level.
  Both take mode-search steps with the weight max(observed, Fisher), as the Beta
  grouped kernel does (#503). Three hooks in `laplace.jl`
  (`_laplace_mode_merit_term`, `_laplace_mode_robust`, `_laplace_mode_step_weight`)
  default to the previous behaviour, so every other family is unchanged. On the
  audit datasets, bad sites fell from up to 41 per dataset to 0. Known remaining
  limitation: where the Student-t joint has two peaks, the search reaches a local
  one (2 of 120 fixture sites); tracked separately. Test:
  `test/test_mode_search_623.jl`.
- **Package renamed to GLLVModels.jl.** Install and load it as
  `GLLVModels`; modelling functions such as `gllvm`, `fit_gllvm`, and `bf`
  retain their existing API. `GLLVModels.GLLVM` is a temporary source-level
  alias, but `using GLLVM` cannot remain available after a Julia package rename.
  The GitHub repository rename and Pages migration remain separate maintainer
  gates; historical development records retain their original spelling.
- **`fit_multinomial_gllvm` reports `converged = false` under complete separation.**
  When a covariate orders every observation into its own category, the softmax MLE
  does not exist: the log-likelihood approaches 0 only as the slopes run to infinity.
  L-BFGS stopped on its gradient test along that ridge and the fit reported
  `converged = true` at loglik -1.19e-5 with slopes of size 66 (12 observations,
  3 categories, one covariate). A per-family verdict (`_multinomial_verdict`) now
  reports `converged = false` when every observation's fitted probability of its
  observed category exceeds 0.9999 (per-observation negative log-likelihood at most
  `_MN_SEPARATION_NLL = 1e-4`, ten times the default `g_tol`). The log-likelihood is
  still reported as computed. Quasi-complete separation is not covered. Six healthy
  fits keep their log-likelihoods exactly. `test/test_multinomial_separation.jl`,
  fixture `test/fixtures/multinomial_separation.toml`.
- **GP-1 fits now reach the true optimum (#611).** The GP-1 inner Laplace mode
  search did not use the damped backtracking that NB1 and censored Poisson use, so
  undamped Fisher steps from z = 0 could stop far from a site's conditional mode.
  Measured on a healthy fixture site: the search stopped at z = 0.705 (log-joint
  gradient -42.8) while the single mode is at -1.624, and the site's Laplace value
  was 36.6 too low. That error switched on and off as the parameters moved by
  1e-6, so `fit_gp1_gllvm` stopped at the edge of the jump and reported
  `converged = true` at different values from different starts (spread up to 20
  log-likelihood units on one dataset). GP-1 now opts into the backtracking. On
  six healthy fixture datasets, five optima move up by 0.23 to 34.9
  log-likelihood units and one is unchanged, and fits from different starts now
  agree. GP-1 logliks, AIC and BIC from earlier versions can therefore differ.
  Test: `test/test_gp1_mode_backtrack.jl`.
- **Ordinal fitters now reject observed levels below 1.** `fit_ordinal_gllvm`,
  `fit_ordinal_gllvm_pertrait` and `fit_ordinal_gllvm_pertrait_cov` indexed a
  per-category count vector by the observed level inside an `@inbounds` loop, and
  nothing checked that levels were at least 1. A level of 0 or a negative level
  therefore wrote out of bounds when bounds checks were off (the per-trait routes
  then returned `converged = false, loglik = -Inf` with no error) and threw a
  `BoundsError` otherwise. Each fitter now throws an `ArgumentError` naming the
  offending value before any level-indexed loop. Masked cells are not checked, so
  a placeholder under `mask = false` is still accepted; valid data is unchanged.
  Test: `test/test_ordinal_level_check.jl`.
- **Ordered-beta `confint(..., method = :bootstrap)` now runs.** The `simulate`
  closure of the `OrderedBetaFit` CI adapter (`src/confint_family.jl`) was a stub
  that threw; `_family_bootstrap` caught the throw in every replicate, so the call
  returned NaN bounds with `n_converged = 0` rather than an error. It now draws
  from the law `ordered_beta_logp` scores: `z ~ N(0, I_K)` per site,
  `η = β + Λz`, `P(y = 0) = σ(c0 - η)`, `P(y = 1) = σ(η - c1)`, otherwise
  `y ~ Beta(μφ, (1 - μ)φ)` with `μ = σ(η)` clamped as in the likelihood. Wald and
  profile intervals are unchanged. Test: `test/test_confint_bootstrap_ordered_beta.jl`
  (analytic moment checks of the draws, and an end-to-end bootstrap on the
  literal fixture `test/fixtures/ordered_beta_boot.toml`).
- **`confint` on a fit made with an `offset` now infers on that offset (silent wrong-answer fix).**
  `confint(fit, Y)` rebuilt the marginal log-likelihood from `Y`, `N`, `X` and `mask` only, so a
  fit made with an `offset` (log-exposure, effort) got the Hessian, profile refits and bootstrap
  draws of an offset-free model, with no warning. Measured on Poisson fits with `p = 5`, `n = 80`,
  `K = 1` and offset `0.5 * randn(p, n)` over 30 seeds: at the fit's own optimum the offset-free
  log-likelihood sat 45 to 130 below the fit's, the standard errors were off by a median of 10%
  (up to a factor of 2), and in one seed the offset-free Hessian was not positive definite
  (smallest eigenvalue -243 against +26.9 for the fit's own objective), so `confint` reported
  `pd_hessian = false` and no interval for 3 of the 10 terms on a regular fit. `confint(fit, Y; offset = O)` (also
  `vcov`, `coef_table`, and `confint_lv_effects` for Wald and profile) now takes the offset given
  to the fitter (a scalar, a `p x n` matrix, `p x 1`, `1 x n`, or a length-`p` vector, the shapes
  `fit_gllvm` stretches to `p x n`) and uses it in the Wald Hessian, the profile refits and the
  bootstrap draws and refits. This holds for every fit type whose fitter takes an offset: Poisson,
  Binomial, NB2, NB1, GP1, Beta, Gamma, Exponential, the NB2 / NB1 / Beta / Gamma / Tweedie
  grouped-dispersion fits without covariates, truncated Poisson and NB2, and the delta, hurdle
  and zero-inflated two-part families (`predictor = :shared` delta fits put the offset on both
  parts, as the fitters do). Fit objects have no field for the offset (adding one would touch
  every fit constructor), so `confint` checks that the objective it rebuilds reproduces
  `fit.loglik` at the fitted values and throws an `ArgumentError` otherwise: a fit made with an
  offset and a call without it, or with a different one, is refused instead of answered with the
  intervals of another model. The same check refuses a wrong `N` or a dropped `mask` on those fit
  types. Also refused: an offset for a fit type whose fitter takes none, an offset with
  `objective = :va` (the variational marginal has no offset route), and an offset with
  `confint_lv_effects(...; method = :bootstrap)`. `confint_lv_effects(...; method = :bootstrap)`
  now runs the same objective check as the Wald and profile routes, so an `X_lv` fit made with an
  offset and bootstrapped without it is refused (it used to return before the check and refit an
  offset-free model). The check compares like with like: a variational fit
  (`fit_{poisson,nb,binomial,beta,gamma,exponential,delta_gamma}_gllvm_va`, whose `loglik` is the
  ELBO) is compared with the variational objective, and a `hessian = :fisher` fit of
  `DeltaGammaFit` (separate or shared predictor), `TruncatedNegBin2Fit` or
  `TruncatedNegBin2PerTraitFit` (whose structs do not record the curvature) with the Fisher
  objective, so offset-free calls on those fits run exactly as before. The Wald, profile and
  bootstrap objective itself is unchanged for them (the adapters of these four types still use
  the `:observed` curvature on a `:fisher` fit, as before). The error text names the possible
  causes (offset, `N`, `X`, `mask`, variational objective, curvature, non-default link). **Behaviour
  change for Beta fits with a link other than logit and Gamma fits with a link other than log:**
  `fit_beta_gllvm` and `fit_gamma_gllvm` optimise the default-link objective (their marginal call
  carries no `link`), so the fit's own objective cannot be rebuilt from its `link`; `confint`
  returned `pd_hessian = false` there and now throws an `ArgumentError` saying the fit's own
  objective could not be reproduced (a known issue with non-default links), rather than computing
  on the wrong objective. The check cannot see a wrong offset at cells that do not enter the
  likelihood (masked cells; the `y = 0` cells of hurdle and separate-predictor delta fits, where
  the offset sits on the positive part only), and an offset error below about `3e-4` per cell
  passes. Unchanged: AGHQ Poisson and binomial fits keep their offset and need no keyword, and the
  Gaussian route already read the offset from the fit. Fits without an offset give the same
  intervals (checked bit for bit on Poisson, NB2, Gamma, ZIP, Delta-Gamma, grouped NB2 and
  Binomial, on the variational fits of all seven families, and on `hessian = :fisher` fits of
  the four types above: Wald, `vcov` and `coef_table` on all of them, and one profile and one
  bootstrap on a variational Poisson fit and a `:fisher` truncated NB2 fit). Test:
  `test/test_confint_offset.jl`.

### Added
- **`zi_poisson()`, `zi_nbinom2()`, `zi_binomial()`: twins of gllvmTMB's
  zero-inflated family exports at the P1 pin (`9539352f6`), with R's semantics.**
  A true zero-inflation mixture with a per-trait, intercept-only structural-zero
  probability, the count process active at every observation, one NB2 dispersion
  per trait, per-observation binomial trials (single-trial-only traits refused),
  and a Laplace log-determinant from the observed curvature, as TMB computes it.
  New `fit_zi_gllvm` / `ZiFit` / `zi_marginal_loglik_laplace`, reachable as
  `fit_gllvm(Y; family = zi_poisson(), K)`. Julia's own `ZIPoisson()` /
  `ZINegBin()` / `ZIB(N)` routes are unchanged and remain a documented extra:
  they use the Fisher count weight in the log-determinant (3.62 log-likelihood
  units off R's logLik at R's optimum on the ZIP fixture), a shared NB2
  dispersion, and a shared trials count. Twin fixtures:
  `test/fixtures/zi_p1.toml`, test `test/test_zi_twin.jl`.
  The route carries a Julia-side Laplace breakdown guard (`ZI_LAPLACE_EIGMIN_FLOOR`):
  at y = 0 the mixture's observed curvature can be negative, the site Laplace
  precision can approach singularity, and the Laplace value then inflates (on one
  NB2 dataset 363 units above the exact marginal; gllvmTMB's objective returns the
  same inflated value). Sites below the floor are refused, an optimum at the floor is
  reported with `converged = false`, the NB2 start was hardened, and a fit that ends
  at the guard is retried once from a shrunk start (35 NB2 draws: 30 converge, the 5
  flagged are draws gllvmTMB also fails on). Recovery is shown for `|lambda| <= 0.6`
  only. Missing responses (`missing` or `NaN`) are refused with an `ArgumentError`.
  Recovery test: `test/test_zi_recovery.jl` (R-pinned breakdown datasets in
  `test/test_zi_twin.jl`); note:
  `docs/dev-log/decisions/2026-09-27-zi-laplace-breakdown-guard.md`.
- **`gllvm_anova(fits...; test = :chibar)` and `GllvmAnovaTable`** (`src/model_comparison.jl`):
  a twin of gllvmTMB's `anova.gllvmTMB_multi()` / `print.anova.gllvmTMB_multi()`
  (R/aghq-report.R, pin `9539352f66f2db2cc26b1c393e67212a359b60c9`, "P1").
  Sequential nested likelihood-ratio comparison of two or more fits, sorted by
  free-parameter count (`dof`); classifies each adjacent step as a rank
  (latent-dimension) boundary step (Self–Liang chi-bar-square via the
  existing `chibar2_pvalue`) or an interior fixed-effect step (plain Wilks
  chi-square), or leaves it unclassified with an explanatory note when
  neither pattern is detected. `AIC.gllvmTMB_multi` / `BIC.gllvmTMB_multi`
  needed no new code: GLLVModels.jl's existing `aic`/`bic`/`dof`/`nobs`
  already reproduce R's `length(opt$par)`/`nobs()` conventions exactly once
  the SAME model is compared (verified against a real gllvmTMB P1 fit to
  ~1e-8; see `src/model_comparison.jl` for the zero-mean-vs-intercept model
  caveat this surfaced). `update.gllvmTMB_multi` has **no twin**: reading its
  R definition shows it does nothing but replay a stored call for
  non-`temporal_latent` fits (an R-only capability), and GLLVModels.jl fit
  structs retain no such call to replay. Twin test:
  `test/test_model_comparison.jl`, fixture generated by
  `test/fixtures/generate_gllvmtmb_anova_fixture.R` (JSON output, converted
  exactly to the committed TOML fixture by
  `test/fixtures/convert_gllvmtmb_anova_fixture_to_toml.jl`, so the test
  loads under `julia --project=.` with stdlibs only).
### Tests
- **`chibar2_pvalue`/`variance_lrt` twinned against gllvmTMB's `R/chibar.R` at pin P1
  (`9539352f66f2db2cc26b1c393e67212a359b60c9`).** The two were classed
  `semantic_divergence` in the P1 case map on name match alone; a line-by-line read
  showed the R functions are, by their own header, "a direct, faithful port" of these
  two GLLVModels.jl functions; identical Self & Liang (1987)/Stram & Lee (1994)
  chi-bar-square mixture weights, identical scope note, identical argument names.
  `test/test_chibar2_variance_lrt_p1_twin.jl` checks both against a literal fixture
  (`test/parity/fixtures/chibar2_p1_fixture.toml`, sha256-guarded, generated by
  `test/parity/fixtures/generate_chibar2_p1_fixture.R` against the real installed
  gllvmTMB package at the P1 pin) to 1e-12, across `LRT ∈ {negative, 0, tiny, textbook,
  large}` and `q ∈ {1, 2, 3}`, plus gllvmTMB's own `chibar2_pvalue()`/`variance_lrt()`
  unit-test inputs and its reachable argument refusals, including a `NaN`
  log-likelihood/LRT (see the paired `Fixed` entry below).
### Added
- **`fit_gllvm` estimates the number of latent dimensions when `K` is
  omitted.** It sweeps `K = 1:Kmax` (default `min(5, p − 1)`) through
  `select_lv` and returns the chosen fit with a one-line message. Previously
  omitting `K` threw, so no working call changes. New keyword `Kmax`, valid only
  when `K` is omitted; `row_eff` and `pervar` still need an explicit `K`.
- **`select_lv(...; criterion = :bic_sites)`**: BIC with `log(n)`, `n` the
  number of sites; `LVSelection` gains `bic_sites` and `attempts`.
- **Loading ridge for binary data.** `fit_binomial_gllvm(...; loading_ridge = τ)`
  (Laplace route) minimises the negative marginal log-likelihood plus
  `½Σλ²/τ²`, the same penalty as gllvmTMB's `aghq_ridge`; the fit's reported
  log-likelihood is the unpenalised one at that optimum, and `fit.loading_ridge`
  records τ (`Inf` = off, the default). `select_lv` sweeps single-trial binomial
  data with `binary_ridge = 2` (set `Inf` to turn it off); most unpenalised
  Bernoulli fits beyond `K = 1` run away at ecological sample sizes. The ridge
  applies only on the Laplace `fit_binomial_gllvm` route; with `aghq`,
  `row_eff`, `grouping`, `phylo`, `disp_group` or `pervar` the sweep runs
  unpenalised and says so in `attempts`. `confint` and `confint_lv_effects`
  refuse a ridge fit, because it is a penalised estimate.

### Changed
- **`select_lv` now defaults to `criterion = :bic_sites`** (was `:bic`, which
  penalises by `log(p·n)` observed cells). In a recovery simulation (17 687
  datasets with known K; Gaussian, Poisson, negative binomial, binomial; 30 to
  300 sites, 10 or 20 species) `:bic_sites` recovered the true K most often for
  Gaussian and Poisson responses; `:bic` picked too few dimensions at small
  sample sizes. Negative-binomial recovery is being re-measured on the
  corrected negative-binomial fitting code, so no rate is claimed for it yet. Existing `select_lv` calls without
  `criterion` may choose a different K; pass `criterion = :bic` for the old rule.
- **`select_lv` no longer chooses a broken fit.** Every attempted K is recorded
  in `attempts` with a status. A K whose fit threw, whose log-likelihood fell
  below a smaller K, or whose loadings ran away (a trait's latent SD above
  `max_latent_sd = 10` on the link scale, or for binomial data one trait's
  loadings `ratio_max = 25` times the median) is never chosen; it is first
  refitted once from the last accepted solution where the family fitter accepts
  `β_init`/`Λ_init`. A fit whose optimiser did not report convergence is kept
  and flagged unless it also fails those checks (`require_converged = true`
  rejects it). Interrupts are no longer swallowed; an `ArgumentError` at `K = 1`
  is raised; `mask` reaches the criteria.
- **`extract_latent_scores(fit, y; level=:unit)`, the Julia twin of gllvmTMB's
  `extract_latent_scores()` (P1 pin `9539352f6`, gllvmTMB 0.7.1).** Twins
  `.default` and `.gllvmTMB_multi`; `level = :unit` is
  `getLV(fit, y; rotate=false)`, passing `component=:innovation` too on the
  seven fit types whose `getLV` accepts that keyword (`GllvmFit`,
  `BinomialFit`, `PoissonFit`, `NBFit`, `BetaFit`, `OrdinalFit`, `GammaFit`;
  every other fit type has no predictor-informed latent-score mean at all, so
  `:total` and `:innovation` are structurally identical for it and passing
  `component` would raise `MethodError`). Fit types whose `getLV` needs an
  extra required positional argument (`GllvmCovFit`, `ZIPCovFit`,
  `ConstrainedOrdinationFit`, `FourthCornerFit`, and others; see
  `src/extract_latent_scores.jl`) raise a named `ArgumentError` pointing at
  the `getLV` call to make directly, rather than silently misrouting it.
  `RRRFit` raises its own, differently-worded `ArgumentError`: its
  `getLV(fit, X; rotate)` is a plain 2-argument call, but `X` there is a
  deterministic, fully predictor-driven reduced-rank-regression projection
  with no latent innovation at all, so "innovation" does not apply.
  `_ComponentAwareGllvmFit`, `_PlainGllvmFit` (the remaining fit types with no
  `X_lv`/`component` support), and `_PositionalArgGllvmFit` are three
  explicit, disjoint `Union`s built by reading every `getLV` method's
  signature; a test asserts every `AnyGllvmFit` member with a `getLV` method
  is in exactly one of them, so a newly added fit type with an unclassified
  `getLV` method turns that test red instead of silently defaulting.
  Verified against a live P1 R fit at each side's own fitted `Λ`/`β`
  (isolating the shared posterior-mean/mode definition from optimiser-path
  differences) for three families: Gaussian (test tolerance `1e-8`, measured
  `5.6e-15`; machine precision), Poisson (test tolerance `1e-6`, measured
  `7.2e-11`; Laplace-mode Newton tolerance), and NB2 per-trait dispersion via
  `NBGroupedFit` (test tolerance `1e-6`, measured `5.7e-11`, on a fit where
  3 of 6 traits' dispersion is boundary-hugging; irrelevant to this
  identity, which holds at whatever parameters R fitted, not at the truth).
  `level = :unit_obs` always returns `nothing`: R's within-unit `z_W` tier
  belongs to gllvmTMB's two-tier `latent(0 + trait | site, d)` trait-table
  formula grammar (unbalanced replication per unit), which this package's
  single-tier wide-format `Y` GLLVM engine does not implement at all; not a
  per-fit "this model happens to lack that tier" check.
  `extract_latent_scores.gllvmTMB_site_trait_sim` and
  `extract_latent_scores.gllvmTMB_va` are excluded from this twin per the P1
  case map (PR #526): Julia has neither a site-trait-simulation class nor a
  variational-approximation fit class. See
  `src/extract_latent_scores.jl` and `test/test_extract_latent_scores.jl`.
- **`ordinal_logit()`: name-twin of gllvmTMB's `ordinal_logit()` (family_id 20,
  gllvmTMB >= 0.7.1).** Fits exactly the model `Ordinal()` already fits with
  `link = LogitLink()` (`fit_ordinal_gllvm_pertrait` /
  `fit_ordinal_gllvm_pertrait_cov`), so it changes no numerics, but returns
  its own `OrdinalLogit` marker rather than `Ordinal()` itself: `Ordinal()`
  carries no link of its own, so a bare alias would let
  `fit_gllvm(Y; family = ordinal_logit(), link = ProbitLink())` silently fit
  a probit model under the logit name. `OrdinalLogit` pins the link and
  refuses any other one, at both the `fit_gllvm` and `@formula` entry points.
  Twin-verified against a real gllvmTMB 0.7.1 install (commit `9539352f6`) on
  a fixed fixture dataset: logLik agrees to 3.1e-9 absolute at each side's own
  optimum (test tolerance `atol = 1e-6`), and Julia's own Laplace marginal
  evaluated at R's fitted coordinates reproduces R's logLik to 2.7e-11.
  Per-trait cutpoints agree to at most 5.4e-6 (test tolerance `atol = 1e-3`)
  and `Lambda * Lambda'` (loadings are only sign-identified) to at most 4.2e-5
  (test tolerance `atol = 1e-3`) (`test/test_ordinal_logit_twin.jl`, tagged
  `gllvm-parity-tag: P1`).

### Fixed
- **Gaussian `profile_ci` returned exponentiated bounds for the signed `sigma_phy[t]`.**
  `sigma_phy` (the per-trait phylogenetic unique effect, `has_phy_unique = true`) is on an
  identity, signed link, as the Wald `confint` already treats it, but `profile_ci` labelled
  it `:log_sd` and applied `exp` to its bounds. `profile_ci`, `tmbprofile_wrapper`,
  `profile_phylo_signal` and the bridge's Gaussian profile route returned intervals on the
  wrong scale, for example [0.082, 12.19] around an estimate of -0.217, which the interval
  did not contain. The bounds are now on the parameter's own scale ([-2.50, 2.50] for that
  fit, which is wide because the parameter is weakly identified there).
  `test/test_profile_sigma_phy_identity.jl`.
- **Zero-truncated NB2 (shared r) Wald intervals now treat r at the Poisson limit as a
  boundary.** The shared-r `_family_ci` adapter now sets the fit-level boundary flag for an
  r above 1e6, as the per-trait adapter already did, so the Wald interval conditions that r
  out of the Hessian instead of giving it a meaningless finite standard error. The bootstrap
  refits still do not report `upper_boundary`: the bootstrap drops a flagged replicate from
  every parameter's quantiles, and on per-trait data with one trait at the limit every
  refit is flagged, so it would leave no intervals. `test/test_truncnb2_ci_boundary.jl`.
- **Family profile intervals report 0 for an open lower end on a log-scale parameter.**
  When a dispersion or SD's profile deviance stays below the chi-square cutoff as the
  parameter goes to 0, no lower crossing exists and `confint(...; method = :profile)`
  returned `lower = NaN` with `status = :partial` (zero-truncated NB2 r on the #581
  fixture draw 104: D levels off at about 2.35 as r goes to 0). A refit at 1e-6 times the
  estimate, run before the lower bracket search, now checks whether the deviance is still
  below the cutoff there; if so the bound is reported as 0 with `status = :profile` and the
  search (583 s on that draw) is skipped. A failed or non-finite refit falls through to the
  search. Other log-scale intervals pay one extra refit. `test/test_family_profile_open_lower.jl`.
- **Gamma and Beta grouped fits no longer treat a large dispersion as a
  boundary.** `fit_gamma_gllvm_grouped`, `fit_gamma_gllvm_grouped_cov`,
  `fit_beta_gllvm_grouped` and `fit_beta_gllvm_grouped_cov` flagged any fitted
  shape α or precision φ above `1e6` in `dispersion_boundary` and forced
  `converged = false`. That rule fits NB r, whose large end is the flat Poisson
  limit, but a large Gamma α or Beta φ is the near-deterministic end, which the
  data identify: on data drawn with α = 1e8 or φ = 1e8 the fits estimate 8.9e7
  to 1.3e8. These routes now flag only the lower end (`1e-6`, via
  `_dispersion_group_lower_boundary`); NB2 and NB1 grouped fits keep both ends,
  and the bootstrap adapters already left the Gamma/Beta upper end unflagged
  (#565, #568). Grouped Gamma fits with a large α now report `converged = true`.
  Grouped Beta fits with a large φ are no longer flagged but still report
  `converged = false`: the #480 gradient test is not met for φ above about 1e5
  (a separate issue, recorded as `@test_broken`). Log-likelihoods are unchanged.
  Test: `test/test_gamma_beta_upper_boundary.jl` (literal fixture
  `test/fixtures/gamma_beta_upper_boundary.toml`).
- **Zero-truncated NB2 fits reported `converged = true` at a degenerate dispersion.**
  With one count of 10^13 in otherwise ordinary data, `fit_truncated_nbinom2_gllvm`
  stopped at r = 3.1e-46 and `fit_truncated_nbinom2_gllvm_pertrait` at r_1 = 1.7e-52,
  both flagged converged. Both fitters now report `converged = false` with a warning
  when any `r` is below 1e-6. Above 1e6 (the Poisson limit) they only warn that `r` is
  not identified: such fits are usually sound (trait 5 of the seed-58 parity data ends at
  r = 9.5e9 with the log-likelihood matching gllvmTMB), so this differs from the NB2
  grouped fitters' `_dispersion_group_boundary`, which flags both ends.
  `test/test_truncnb2_dispersion_boundary.jl`.
- **Per-trait zero-truncated NB2 fits could stop at a worse optimum with the wrong trait at
  the Poisson limit.** On two ordinary draws (p = 4, n = 120, true r_t 2 to 5),
  `fit_truncated_nbinom2_gllvm_pertrait` ended 0.35 and 2.0 log-likelihood units below
  gllvmTMB's fit of the same model, with one trait's r stalled near 1e9 where the
  likelihood is nearly flat. The fitter now restarts any trait whose r ends outside
  `[1e-6, 1e6]` from r = 1, as the NB2 grouped fitters do (`_nb_boundary_restart`, #477),
  and keeps the restart only if it improves the fit. Both draws then match gllvmTMB's
  log-likelihood to four decimal places. `test/test_truncnb2_pertrait_boundary_restart.jl`.
- **Student-t fits with estimated ν no longer stop at the Gaussian limit when an interior
  optimum is higher.** When an estimated ν ran to the ν → ∞ boundary, `fit_studentt_gllvm`
  kept that fit, although the per-trait ν profile can have a higher interior peak that
  L-BFGS passed from its start at ν = 3. On the near-Gaussian parity data the default fit
  ended at ν₁ ≈ 5e9 (logLik −1430.162) while gllvmTMB found ν₁ = 17.7 (−1430.097). Such fits
  now restart the boundary traits from ν = 20 and ν = 50 and keep the best optimum; fits
  whose ν stays finite are unchanged, and boundary fits cost up to two extra optimisations.
- **Gaussian `@formula(y ~ x)` fitted no species intercepts (#520).** The
  default Gaussian formula branch passed a site-only design to
  `fit_gaussian_gllvm`. `y ~ x` and `y ~ 1 + x` now fit one intercept per trait
  plus shared slopes, as the docstring states and as the other formula routes
  and gllvmTMB's `value ~ 0 + trait + x` do; `y ~ 0 + x` is unchanged.
  **Gaussian formula results with covariates change.**
- **Gaussian `fit_gllvm` without `X` fitted no species intercepts (#519).**
  `fit_gllvm(Y; family = Normal(), K)` routed to `fit_gaussian_gllvm`, whose
  `X = nothing` means a zero mean, so shifting `Y` changed the log-likelihood.
  It now estimates one intercept per trait, as every other family, `pervar =
  true` and gllvmTMB do. `@formula(y ~ 1)` and `cv_gllvm` with `Normal()` use the
  same route; `@formula(y ~ 0)`, explicit `X` and `fit_gaussian_gllvm` itself are
  unchanged. Post-fit and interval routines apply the intercepts when `X` is
  omitted. **Gaussian results change for uncentred data.**
- **Two-level Gaussian fits could report `converged = true` at a spurious
  loglik of +1e22 or more, which collapsed the ICC bootstrap lower bound; more
  generally the two-level marginal was inaccurate when a within-individual
  variance was tiny.** `_twolevel_loglik` (`src/twolevel.jl`) evaluated the
  within-individual quadratic form through a subtractive Woodbury solve,
  which cancels terms of size `Λ_W[t,:]² / σ²_W[t]`. Two failure modes
  followed. (1) Sign: at extreme variance ratios (for example `σ²_W`
  spanning 1e-37 to 1e15) the quadratic form came out negative, which is
  impossible for a positive definite `Σ_W`, and L-BFGS ran to those points.
  On the CORE070 CI-ROUTE-011 fixture (`repeatability_ci(...; method =
  :bootstrap, nsim = 200, seed = 11)`), 8 of the 153 retained bootstrap
  refits sat there, with repeatability near 0 or 1. They pulled the lower
  bounds for traits 2 and 4 down to 1.1e-7 and 4.5e-40, against gllvmTMB's
  0.126 and 0.414. (2) Precision: before the sign flips, the value is
  finite but wrong. At the fixture's point fit with one `σ²_W[t]` set to
  1e-15 the log-likelihood was already overstated by about 0.5 to 1.5 nats
  against an exact BigFloat evaluation, and by up to 600 nats at 1e-17 to
  1e-18, with nothing to flag it. `Σ_W` is
  now factored by a dense `p × p` Cholesky and the quadratic form computed as
  `‖L⁻¹ Y_ic‖²`, as `src/families/gaussian_pervar.jl` already does. The error
  against BigFloat is at most 2.5e-14 relative over a sweep of `σ²_W[t]` from
  1e-12 to 1e-30 and 20 random extreme points. A failed factorisation, or a
  negative quadratic form, returns `-Inf` so the optimiser rejects the step.
  On the bootstrap call above the lower bounds become 0.60, 0.15, 0.11 and
  0.40 (gllvmTMB: 0.57, 0.13, 0.13, 0.41); with `nsim = 1000` they are 0.56,
  0.13, 0.13 and 0.41. The point fit moves by about 1e-8 in repeatability.
  Other Woodbury quadratic forms in the package (`likelihood.jl`,
  `profile.jl`, `reml.jl`, the sparse-phylogenetic paths,
  `lowrank_cholesky.jl`) are not changed here and are being audited
  separately.
- **Truncated NB2 (shared r) could report `converged = true` at a Laplace
  breakdown point, including a spurious global maximum.**
  `fit_truncated_nbinom2_gllvm` uses the observed curvature in the Laplace
  log-determinant, which is negative for small r, so a site's Laplace
  precision could approach singularity and inflate the value. On 20 draws
  (Julia 1.10; p = 4, n = 150, K = 1, r = 0.3), 4 fits converged with a smallest site
  eigenvalue of 8e-6 to 1.3e-4 and a Laplace value 40 to 139 units above the
  exact marginal; on one draw that point beat the healthy optimum by 23 units.
  The fitter now walls off sites whose Laplace precision has an eigenvalue
  below 0.1 (the zi_* route's floor, PR #557), reports an optimum within 10% of
  that floor as not converged with a warning, retries once with a moment-based
  start for r when the first fit ends at the guard (if both end there, the
  higher-loglik fit is reported, still flagged), and records
  `min_site_eigen` on `TruncatedNegBin2Fit`. All breakdown draws now reach the
  healthy optimum (4 of 4 on Julia 1.10, 2 of 2 on a 1.13 sweep); 30 of 34
  healthy fits are unchanged to 1e-10, one moves to a higher healthy optimum
  (+2.11), and three end up to 5e-4 lower at a gradient-converged point where
  main's fit had stopped on `f_converged` alone (gradient norm up to 45) on the
  upper lip of a pre-existing discontinuity of about 5.5e-4 in the Laplace
  objective. The public
  marginal functions and the per-trait fitter are unchanged (`eigmin_floor`
  defaults to `-Inf` there). Decision note:
  `docs/dev-log/decisions/2026-09-27-truncnb2-laplace-breakdown-guard.md`;
  test: `test/test_truncnb2_laplace_breakdown.jl`.
- **`getLV` on a plain grouped-dispersion fit had no way to use the fit's `offset`.**
  `fit_nb_gllvm_grouped`, `fit_nb1_gllvm_grouped`, `fit_beta_gllvm_grouped` and
  `fit_gamma_gllvm_grouped` accept `offset`, but their `getLV` methods did not, so the
  scores for an offset fit were the modes of a different linear predictor from the one
  the fit maximised. The four methods now take `offset = nothing` (p×n, the same matrix
  given to the fitter), pass it to the grouped mode search, and throw
  `DimensionMismatch` on a wrong-sized offset. Scores without an offset are unchanged.
  `test/test_grouped_getlv_offset.jl` checks that a per-trait constant offset gives the
  same scores as shifting `β` by that constant, for all four families. The `_cov`
  variants are unaffected: they take no user offset and already pass `Xγ`.
- **Two-part fitters scored an observed NaN or negative value as an observed zero.**
  Every two-part log-density branches on `y > 0`, so NaN and negative values took the
  zero branch and the fit reported `converged = true`; `fit_beta_hurdle_gllvm` also
  clamped values `>= 1` into (0,1). The twelve public fitters (`fit_zip_gllvm`,
  `fit_zip_gllvm_cov`, `fit_zinb_gllvm`, `fit_zinb_gllvm_cov`, `fit_zib_gllvm`,
  `fit_zib_gllvm_cov`, `fit_hurdle_poisson_gllvm`, `fit_hurdle_nb_gllvm`,
  `fit_delta_lognormal_gllvm`, `fit_delta_gamma_gllvm`, `fit_delta_gamma_gllvm_va`,
  `fit_beta_hurdle_gllvm`) now throw `ArgumentError` naming the value, its index and
  the support before fitting: NaN and negatives for the count families; NaN,
  negatives and `Inf` for the delta families; NaN, negatives and values `>= 1` for
  beta-hurdle. NaN is not a missing-value marker in this package. A non-integer count
  (0.5), a huge finite value (1e300) and a ZIB count above `N` are not refused up
  front: they already end on the fitter's failure verdict (`converged = false`), and
  the #504 bootstrap-verdict tests rely on that. Valid data fits exactly as before.
  `test/test_twopart_input_check.jl`.
- **Grouped per-site mode search no longer 2-cycles around the mode (zero-truncated NB2
  objective; NB1, truncated-Poisson and censored-Poisson grouped `getLV`).** In
  `_grouped_laplace_mode`, Fisher scoring overshoots by about 2x where the observed
  curvature is about twice the Fisher weight, and steps below `1e-3(1 + |z|)` skipped
  every check. The loop stopped wherever `maxiter` fell, so the truncated-NB2 Laplace
  objective jumped by 5.5e-4 for a 1e-5 step in log r (seed-103 audit draw, site
  y = [121, 1, 1, 2]). A step is now halved while the gradient along it at the trial point has
  turned past minus one half of its starting value, on large and small steps alike; a full
  step that passes is unchanged. Families without `_laplace_mode_should_backtrack`
  (NB2, Beta, Gamma, ...) are untouched. `test/test_truncnb2_mode_search.jl`.
- **`chibar2_pvalue`/`variance_lrt` silently returned a p-value of 1.0 for a `NaN`
  `LRT` or log-likelihood instead of refusing it.** `LRT > 0` is `false` for `NaN`, so
  a missing or non-finite input fell through to the "no evidence against the reduced
  model" branch unnoticed; a silent p = 1 is exactly the failure class this repo
  exists to catch, and gllvmTMB's `R/chibar.R` already refuses this input (classed
  errors `gllvmTMB_chibar2_bad_LRT` / `gllvmTMB_variance_lrt_bad_loglik`; see the P1
  twin above). `chibar2_pvalue` now throws `ArgumentError` for a `NaN` `LRT`, and
  `variance_lrt` throws `ArgumentError` for a `NaN` `ℓ_full`/`ℓ_reduced`, before either
  could reach that branch. An infinite `LRT` is unaffected and still returns a valid
  p-value (`is.na(Inf)` is `FALSE` in R too, so gllvmTMB does not refuse it either).
  No caller in this package passes a `NaN` to either function.
- **Ordered-beta fits could report `converged = true` at a non-stationary point,
  with a restart reaching a genuinely better optimum (#501).** The per-site
  inner mode search (`_ordered_beta_mode`, `src/families/ordered_beta.jl`) ran
  undamped Newton and returned whatever `z` it held at `maxiter`, converged or
  not, the same defect class as #479/#484/#503. The per-site conditional
  density here is a nonconvex mixture of two point masses (at 0 and 1) and an
  interior Beta piece, so an undamped step can overshoot across a local ridge
  between two competing per-site modes; independent verification measured the
  returned mode's central finite-difference gradient scaling as `1/h` across
  five step sizes spanning four orders of magnitude, the signature of a jump
  discontinuity in the *outer* marginal negative log-likelihood as the outer
  parameters cross a threshold, not a smooth steep slope, tripping the outer
  optimiser's own x/f convergence test (the #485-class failure). The search now
  halves any step that lowers the per-site log-posterior (so small and accepted
  full steps are bit-identical to the old loop), certifies convergence only
  when the full proposed step is below `tol`, retries once with a 20x iteration
  budget for a genuinely slow-but-healthy site (mirrors #509's Student-t /
  #507's NB1 review retry; there is no second, alternate curvature to fall
  back to here, unlike Gamma/NB1's LogLink fallback, since this family's
  per-trait weight is already the single, clamped-positive observed
  curvature), and returns `-Inf` for a site whose search still fails, so the
  fitter's own `1e12` sentinel fires instead of scoring a garbage surface. On a
  seed that reproduced the defect on this platform, the fit moved from
  `loglik = -371.9454` (reported converged, one non-stationary site verified by
  an independent ForwardDiff Newton-decrement check) to `-172.616763`,
  matching an independent restart to 3.7e-5 and reaching 0 non-stationary sites
  across all three of the issue's flagged seeds (120 sites probed). `getLV`/
  `predict` are unaffected in signature (they take the best available mode
  regardless of convergence, as the shared generic core does).
- The `chibar2_pvalue` notes no longer list choosing K (K vs K+1) as a use case:
  that test is non-regular and needs a parametric bootstrap.
- **Conway-Maxwell-Poisson fits no longer report a value from a diverged inner
  search (#503).** `_compoisson_mode` (`src/families/com_poisson.jl`, this
  family's own per-site Laplace mode search; it shares no code with the
  generic `_laplace_mode` core) ran an undamped Newton step every iteration
  and returned whatever `z` it held at `maxiter`, converged or not, the same
  defect class as #479/#480/#484/#500/#507/#509: measured 7/266 non-mode
  stress-probe sites. A step that lowers the per-site log-posterior is now
  halved, and "converged" requires both the proposed step and the
  log-posterior gradient itself to be small (mirrors the Student-t grouped
  fix, #509; a large, well-conditioned curvature can solve for a tiny step
  while the gradient is still far from zero). `_compoisson_loglik_site` now
  returns `-Inf` when a site cannot certify a stationary point, so the
  fitter's `1e12` sentinel fires instead of a garbage finite value; a
  genuinely healthy but ill-conditioned site is retried once at a 20x
  iteration budget before giving up (mirrors #507/#509). Values at sites
  where the old undamped loop already converged are unchanged (to 1e-8).
  **Not covered by this fix:** a separate, unconfirmed anomaly noted by a
  sibling audit (2/10 fits showing an enormous outer finite-difference
  gradient, no better restart) is documented in this PR's body rather than
  fixed; restart evidence does not support a missed optimum, and the
  `compoisson_logz` branch switch this fix's PR re-checked directly is
  continuous in value and derivative across the crossover, so the
  suspected mechanism is this same class of undamped-search sensitivity,
  not a kink in the normalizer.
- **Mixed-family fits (`fit_mixed_gllvm`) no longer report convergence from a
  diverged inner search (#503).** The per-site Laplace mode search inside
  `_mixed_laplace_mode` (a GLLVM where different traits carry different response
  families on one shared latent block) took undamped Fisher-scoring steps and
  had no convergence flag: a site could be left far from its stationary point
  while `_mixed_loglik_site` still returned a finite log-likelihood. A
  re-measure on `main` across three family mixes (Poisson/Binomial/Gamma;
  Normal/NegativeBinomial/Beta; a four-trait Poisson/Gamma/Beta/Binomial mix)
  found 120/1200 finite-non-mode sites using the class audit's own
  gradient-of-the-score probe. The search now halves any step that lowers the
  per-site log-posterior. It declares convergence when both the step `|Δ|` is
  below the caller's `tol` (default `1e-9`) and the Newton decrement `|g'Δ|` is
  below `1e-6`. The decrement replaces an absolute bound on the
  gradient `g` because `Λ'WΛ + I` can be badly scaled (a Normal trait whose
  fitted σ is driven near zero makes `W = 1/σ²` enormous), and there a genuine
  mode leaves a large raw `g` in the stiff direction purely from rounding. At a
  mode reached to rounding the step can stall at the floating-point floor
  (measured 1e-9 to 2e-8) and never fall below `tol`, so a decrement below
  `1e-12` also counts as convergence, but only when the step can no longer
  move: at the floor with the step no longer shrinking, or when the line
  search cannot move `z`. An earlier revision accepted any decrement below
  `1e-12` outright; that ignored a caller's tighter `tol` (the Gamma
  cross-kernel test asks for `tol = 1e-13`) and failed that test in CI, so the
  clause is now restricted to steps that have stopped making progress.
  Once a full-size step has been rejected in a call, later steps skip
  the small-step shortcut and go through the line search, because the undamped
  Fisher map is not always a contraction near the mode (a Gamma trait with
  shape 0.7 far into its tail oscillates otherwise); this latch is off once the
  step is at the floating-point floor, where the line search could only compare
  rounding noise. A site that still cannot certify a stationary point within a
  20x-widened iteration budget returns `-Inf`, so the fitter's own `1e12`
  failure sentinel fires instead of a silently wrong log-likelihood.
  `getLV`/`predict` call `_mixed_laplace_mode` directly and keep their prior
  no-sentinel behaviour. Whole-fit check (20 simulated datasets, 5 family
  mixes, Julia 1.10 only): of the 16 fits that were healthy on `main`
  (converged, every site independently certified stationary), none got worse;
  15 moved by at most 1.8e-8 in log-likelihood and one (Normal/NB2/Beta) rose
  by 0.014. Of the 4 fits that were not healthy on `main`, 3 now reach a higher
  log-likelihood (by 0.24, 14.4 and 1749; `main`'s value in the last case was
  computed at non-mode sites) and one still hits the outer iteration limit, as
  on `main`, at the same value. Total fit time was 47.4 s against 45.0 s on
  `main`; per fit the ratio ranged from 0.08 to 2.1. These figures are specific
  to those datasets, not a general bound.
  An independent review of the earlier revision (15 datasets, its own seeds,
  6 family mixes) found
  none of 10 healthy fits worse beyond outer-optimiser noise (one lower by
  1.2e-6 on a flat Gamma-shape ridge, where the kernel reproduces `main`'s value
  at `main`'s parameters) and a total fit time of 1.5x `main`. It also set the
  limits of the ill-conditioning argument: with one latent variable it holds
  down to a Normal σ of about 1e-13, below which rounding keeps `|g'Δ|` above
  both tolerances and the site returns `-Inf`; with two or more latent
  variables and σ at or below 1e-9, `A` is too ill-conditioned (condition number
  above 1e16) for the step to be trusted and the site returns `-Inf` where
  `main` returned a finite wrong value. A floor on the Normal σ is the remedy
  and is not in this change.
- **`confint(..., method = :profile)` and `method = :bootstrap` could accept a
  silently failed inner refit.** `_family_profile_refit` and `_family_bootstrap`
  (`src/confint_family.jl`) judged a refit's success only by `isfinite` on its
  objective or parameter vector, never checking `Optim.converged` or the refit's
  own convergence flag; so a constrained refit that landed on the package's
  `1e12` failure sentinel (whose finite-difference gradient is exactly flat, so
  `Optim.converged` reports `true` at iteration 0 regardless) was counted as a
  success, and likewise for a bootstrap replicate (#504). `_family_profile_refit`
  now requires `Optim.converged` in addition to a non-sentinel minimum (shared
  `_fit_verdict` helper, the same guard used on the point-fit path). `ad.refit`
  adapters may now report their own verdict as `(θ = ..., converged = ...,
  loglik = ...)`; a `false` `converged` or a sentinel-valued `loglik` is rejected
  even though `θ` is finite, and `n_converged` reflects the stricter count.
  Existing per-family bootstrap adapters still return a bare parameter vector
  (the prior `isfinite`-only path) and are migrated to the richer contract one
  family at a time in follow-up PRs; healthy fits and profile brackets that were
  already at a genuine optimum are unchanged. A caller of
  `confint(...; method = :profile)` may now see a bracket endpoint report
  `:partial` or `:failed` where it previously returned a plain number (e.g. a
  Beta grouped-dispersion `phi` upper bound of `1.09e19` on `main` was never a
  real confidence bound and now correctly reports `:partial` with `NaN`).
- **NB1 grouped kernel (`fit_nb1_gllvm_grouped`): the per-site Laplace mode search
  took undamped Fisher-scoring steps and could report `converged = true` at a
  non-mode point with a finite but incorrect log-likelihood.** The search now
  halves any step that lowers the per-site log-posterior, falls back to a damped
  Newton search on the observed curvature under `LogLink` when Fisher scoring
  stalls, and returns `-Inf` for a site whose search still fails, so the fitter's
  own convergence sentinel fires correctly. A genuinely converging site that
  simply needs more than the default 100 Fisher-scored iterations under
  ill-conditioned curvature now gets a 20x-iteration-budget retry before falling
  back to the observed-curvature search, so it is no longer misreported as
  `-Inf` (2/200 independently-healthy sites in an external reviewer's stress
  probe). On every healthy site the returned log-likelihood is unchanged to
  1.6e-9 under this PR's own probe (Lambda scale up to 3x and a beta/phi
  perturbation varied separately); this figure is specific to that probe's
  conditions, not a general bound; the same reviewer's harsher probe, which
  stacks a 3x Lambda scale together with a ±50% perturbation on every parameter,
  measured up to 8.5e-7 (#503, #507).
- **Beta grouped kernel (`fit_beta_gllvm_grouped`, the default route for
  `fit_gllvm(...; family = Beta())`): the per-site Laplace mode search could
  2-cycle and score a point away from the mode.** Where responses sit near 0 or 1,
  undamped Fisher scoring overshoots; on one measured site it alternated around the
  mode and the site value was off by up to 15 log-likelihood units. The search now
  halves any step that lowers the per-site log-posterior, falls back under
  `LogitLink` to a step weighted by the larger of the observed and Fisher curvature
  (the observed Beta weight alone can be negative), then to a 20x Fisher retry, and
  returns `-Inf` if all fail. On 18,000 simulated sites every site where the old
  loop converged is bit-identical; the 4 sites it got wrong now match an
  independent reference. Four whole fits tested gave identical log-likelihoods. On
  the #480 screen dataset d05 the corrected surface sent L-BFGS to a different
  stationary point (log-likelihood 269.30, one precision drifting to about 1100 on a
  flat plateau), which meets the gradient test. The #480 restart (from every `φ = 1`
  and from the returned point, keeping only a better run) now also fires when a
  group's precision is more than 100 times the median, and d05 again reaches 272.61.
  Part of #503.
- **`getLV` on grouped Beta fits now returns the per-site mode.** `getLV` (and so
  the R bridge `scores` and `ordination`) used the generic mode search, which stops
  off the mode at the same sites the Beta likelihood used to get wrong (off by up to
  about 4e-4 on the measured panel). It now uses the Beta likelihood's own mode search,
  so the scores are the modes the fit's objective was evaluated at. Log-likelihoods
  and estimates do not change.
- **NB2 grouped kernel (`fit_nb_gllvm_grouped`, the default route for
  `fit_gllvm(...; family = NegativeBinomial())`): the per-site Laplace mode search
  could 2-cycle and report `converged = true` at a poor optimum.** Where a count
  sits far above its mean, the Fisher weight understates the observed curvature,
  the undamped step overshoots, and the site returned a value away from its mode.
  The search now halves any step that lowers the per-site log-posterior, falls
  back to exact observed-curvature Newton under `LogLink`, then to a 20x Fisher
  retry, and returns `-Inf` if all fail. Fitted NB2 results change on the default
  route: on a 48-cell panel 18 fits reached higher log-likelihoods (by up to
  5,340), 28 were unchanged, and none got genuinely worse. More fits now report
  `converged = false` through the existing dispersion-boundary warning, and NB2
  grouped fits run about 70% slower. `fit_nb_gllvm_grouped`,
  `fit_nb1_gllvm_grouped` and `fit_beta_gllvm_grouped` now accept `β_init` and
  `Λ_init`, as `fit_nb_gllvm` does (#503, #521).
- **`getLV` on grouped NB2, NB1 and Gamma fits now returns the per-site mode.**
  `getLV` (and so the R bridge `scores` and `ordination`) used a generic mode search
  whose undamped small steps could oscillate where a count or a Gamma response sits
  far above its mean, and it stopped silently at 100 iterations. It now uses the
  same mode search as each family's likelihood. At converged fits about 0.3 to 4.5%
  of site scores move, by up to about 1e-3 on the latent scale; scores that were
  already at the mode are unchanged to 1e-8. Log-likelihoods, estimates and
  intervals do not change. Known limits: `getLV` for the no-covariate grouped fits
  takes no `offset`, so a fit made with an offset gets scores without it; and
  `getLV` always uses the default inner tolerance, not a fit's `newton_tol`. Beta
  grouped scores are unchanged (follow-up).
- **Gamma grouped fits no longer report convergence from a diverged inner search.**
  The per-site mode search inside `fit_gamma_gllvm_grouped` and its covariate and
  shared-shape routes could diverge at the fitter's own start and still return a
  finite value, so a fit could report `converged = true` far below the optimum (43
  log-likelihood units on the case in #479). The search now halves steps that lower
  the site objective and, under the log link, falls back to damped Newton; a site that
  still does not converge returns `-Inf`, so the fitter's failure sentinel fires.
  Values where the old search converged are unchanged (to 1e-8). Healthy fits run
  about 20 to 25 percent slower.
- **Parity tools now refuse a wrong `GLLVM_PARITY_R_LIBS`, dev-only.** Seven `tools/core070_*`
  parity scripts and `test/parity/parity_helpers.jl` called `library(gllvmTMB)` directly, so a
  library named by `GLLVM_PARITY_R_LIBS` with no gllvmTMB was silently ignored in favour of R's
  default library. They now route through the same guard as `tools/core070_second_order`
  (`second_order_r_lib()`) and refuse instead. No effect on `gllvm`/`fit_gllvm`.
- **Beta grouped fits no longer report convergence at a non-stationary point.**
  `fit_beta_gllvm_grouped` (the default route for `fit_gllvm(...; family = Beta())`)
  and `fit_beta_gllvm_grouped_cov` could report `converged = true` after Optim stopped
  on a zero-length line-search step with a large gradient, well below a better point
  (#480). They now report convergence only when the gradient meets a scale-aware test,
  `g_residual <= max(g_tol, g_tol * |nll|)` (the rule the Tweedie fitter uses), and
  otherwise restart once from a neutral start and once from the returned point,
  keeping the best only if it is better. Some fits that used to claim convergence now
  report `converged = false`; the cause there is the inner mode search (#482).
- **NB1 grouped fits no longer report convergence at a non-stationary point.**
  `fit_nb1_gllvm_grouped` (the default route for `fit_gllvm(...; family = NB1())`)
  could report `converged = true` after Optim stopped on a zero-length line-search
  step (`x_converged`/`f_converged`) with a large gradient (#485). It now reports
  convergence only when the gradient also meets the same scale-aware test the Beta
  and Tweedie grouped fitters use, `g_residual <= max(g_tol, g_tol * |nll|)`
  (`_nb1_grouped_g_met`, #480/#483 precedent), applied only inside this one fitter.
  Fits that were already at a genuine stationary point are unchanged.
- **Zero-inflated, hurdle and delta fits no longer score an unfinished inner search.**
  The per-site mode search behind `fit_zip_gllvm`, `fit_zinb_gllvm` and
  `fit_zib_gllvm` (and their `_cov` variants), the hurdle Poisson and NB fitters, the
  delta Gamma and lognormal fitters and `fit_beta_hurdle_gllvm` took full Fisher steps
  and stopped after 100 of them with no signal. The site was then scored wherever the
  search had stopped, and the value was finite, so a fit could report
  `converged = true` well below the optimum: -935.296 on the ZIP case in #484, where a
  restart reaches -920.603. The search now halves steps that lower the site objective
  and, where Fisher scoring does not converge, continues with damped Newton on the
  observed curvature. A site that still does not converge returns `-Inf`, so the
  fitter's failure sentinel fires. Site values where the old search converged are
  unchanged (to 1e-8) for ZIP and hurdle Poisson (checked directly on one dataset
  each) and, per the audit datasets below, for the two ZINB fits that had already
  converged. ZIB and the delta families were not independently re-verified in this
  pass. It is NOT true for HurdleNB (see the next entry).
  On the audit datasets three ZIP and ZINB fits rose by 7.5 to 34.7 log-likelihood
  units and now stop at a stationary point; two clean fits stayed at the same point.
  `getLV` for these families uses the same search. A near-converged site could still
  be walked away from and returned as `-Inf` for zero-inflated families with
  occurrence loadings (`Lambda_z != 0`, only reachable through the exported
  `zip`/`zinb`/`zib`/`twopart_marginal_loglik_laplace` functions' `Lambda_z` keyword,
  never through a fitter or `getLV`, which always use `Lambda_z = 0`): the small-step
  branch of the damped-Newton fallback accepted any small step unconditionally, and
  that stage's step matrix mixes a Fisher occurrence weight with an observed count
  weight and omits their cross-curvature, so a "small" step could still lower the
  site objective. With `Lambda_z = 0` that gap does not exist (the Newton matrix is
  the exact Hessian of the site objective or larger after clipping), so the fix below
  is scoped to `Lambda_z != 0` only; widening it to every small step broke
  `fit_delta_gamma_gllvm(...; disp_group = :species)` (a per-trait shape estimate blew
  up to 4e5 with `Lambda_z = 0`). A step that would lower the objective is now halved
  (falling back to keeping the current iterate only when halving also cannot raise
  the objective and the gradient there already meets a relaxed tolerance) rather than
  being accepted unconditionally or declaring outright failure. The `Lambda_z = 0`
  fast path used by every existing fitter is untouched, so this adds no runtime cost
  there (see the next bullet for the #484 cost that does apply to every fitter, via
  the per-site mode search itself). ZINB and ZIB fits on the audit datasets ran
  within 2 to 23 percent of their pre-#484 (`origin/main`) time. Fixes #484.
- **The `Lambda_z != 0` small-step guard above could itself return a false `-Inf`
  (#500 verify pass).** The first version of that guard, when a small step lowered
  `q(z)` and the gradient there was not already within a relaxed tolerance, declared
  outright failure with no attempt to halve the step, unlike every other step in the
  search; a healthy, near-converged site could hit this if the small step's own
  floating-point noise made it look like a descent step (found: 35 of 11,560 sites
  on a perturbed-start probe, ZIP/ZINB/ZIB, loadings x2/x3/x5). Fixed by trying the
  same step-halving loop a large step uses before declaring failure. This is not
  reachable from any fitter (Lambda_z = 0 everywhere they call in), so no fitted
  result changes. A second, sharper regression showed up while fixing this: trying
  halving before the relaxed-gradient check, rather than after, turned 1637 of 4672
  correct relaxed-converged sites into false failures, because near the mode a
  halving loop can "succeed" on floating-point noise and keep the outer search
  spinning through `maxiter` iterations instead of returning immediately. Checking
  the relaxed exit first, as before, removes that regression.
- **Runtime cost of the #484 damping, measured and partly recovered (#500).** The
  step-halving / damped-Newton fallback needs the site log-posterior `q(z)` at least
  twice per large step; #500 removes one of the two `_twopart_logpost` calls by
  summing `logf` inside the per-iteration pieces loop that already runs (for the
  gradient and step matrix) to get `q0` for free, instead of a second full
  evaluation. Measured on two fits where the fitted value and iteration count match
  the pre-#484 `origin/main` result (to 1e-8, so this isolates cost, not a different
  optimum), minimum of 3 warm runs, macOS aarch64, Julia 1.10.12:
  `fit_hurdle_poisson_gllvm` (p = 6, n = 150, K = 2) 1.06 s on `main` vs 1.27 s on
  this branch (+20%, 25 L-BFGS iterations both); `fit_zip_gllvm` (p = 6, n = 150,
  K = 2) 4.36 s on `main` vs 5.43 s on this branch (+25%, 30 vs 31 iterations). The
  remaining overhead is the per-site mode search itself (an extra pass of Fisher
  scoring plus, where that does not converge, the Newton fallback), which #484
  added and #500 does not remove.
- **HurdleNB estimates, log-likelihood and AIC change (chain-rule fix, #484).**
  The `HurdleNB` positive-part score gained the missing NB2 chain-rule factor
  `a = r/(r + mu)` (`d/d eta log NB = a(y - mu)`), so the per-site mode search now
  climbs the true log-density instead of a score that was not its derivative; the
  Laplace log-det weight changes with it. Both move for essentially every HurdleNB
  fit, not just ones that previously failed to converge. Measured on one simulated
  dataset (p = 6, n = 150, K = 2, true r = 6): `fit_hurdle_nb_gllvm` log-likelihood
  -1766.970 with r = 1.32e7 (pinned at the Poisson boundary, 173 iterations) moves to
  -1746.342 with r = 3.576 (48 iterations); the Laplace marginal at the true
  parameters moves from -2003.994 to -1758.200. Loadings shrink too (one trait's
  `diag(Lambda Lambda')` goes from 1.292 to 0.952). The "unchanged to 1e-8" claim
  above does not hold for HurdleNB.
- **NB2 with per-trait dispersion: fewer fits stuck at the Poisson boundary.**
  `fit_nb_gllvm_grouped`, the default no-covariate route for
  `fit_gllvm(...; family = NegativeBinomial())`, could stop with a trait's `r`
  pushed toward the Poisson limit, well below a better point (#477). When a group
  ends at the boundary, the fit now restarts with the boundary groups at `r = 1`,
  together and each on its own, and keeps the best result only if it raises the
  log-likelihood. On 16 datasets of the NATIVE-06 design this lifted 7 fits by 0.46
  to 2.59 log-likelihood units and lowered none
  (`docs/dev-log/core070/nb2-boundary-screen-20260924/`). Fits that never reach the
  boundary are unchanged. On small data the NB2 likelihood can have several maxima,
  so a fit is not guaranteed to reach the highest one. The covariate route
  (`fit_nb_gllvm_grouped_cov`, used by `gllvm(@formula(...), ...)` with NB2 and site
  covariates) gets the same restart; it had the same stall on 3 of 10 screened datasets.
- **Gamma with fixed-effect covariates no longer throws `DomainError`.**
  `fit_gllvm_cov(Y; family = Gamma(...), X, K)` stopped with
  `DomainError("Gamma: alpha > 0")` on ordinary Gamma data, and so did
  `fit_gllvm_speciescov`, `fit_fourthcorner_gllvm`, `fit_roweffect_gllvm` and
  `fit_constrained_gllvm`, which share its per-site Laplace search. That search took
  undamped steps and could return a finite value from a diverged site (about -7.2e22
  at the fitter's own start), which sent the optimizer to a shape of 0. The search now
  halves steps that lower the site objective, falls back to damped Newton on the
  observed curvature, and returns `-Inf` for a site that still does not converge, so
  the fitter's failure sentinel fires. The dispersion is also built inside the
  objective's guard, so an out-of-range value returns the sentinel instead of an
  error. On the #479 data the Gamma fit now reaches -569.700833, the same optimum as
  `fit_gamma_gllvm`. Values where the old search converged are unchanged (to 1e-8).
  **Behaviour change:** `fit_gllvm_cov` with Binomial went from converged to NOT
  converged on 2 of 8 screened datasets, with loadings running away (largest 42.2 and
  41.2, was 3.5 and 3.1) at a higher log-likelihood (-211.64, was -236.13; -214.44,
  was -241.08). The old fits had stopped where unconverged sites fed the optimizer
  wrong values; the no-covariate `fit_binomial_gllvm` runs away on the same data too.
  Very dispersed Gamma data with responses near 1e-29 (true shape 0.1) now fail with
  log-likelihood `-Inf` and `converged = false` instead of throwing. Healthy fits run
  about 20 percent slower.
- **Student-t grouped fits no longer report convergence from a diverged inner search
  (#503).** `_studentt_grouped_loglik_site` (the per-trait-scale route reached by
  default from `fit_gllvm(...; family = StudentTFamily())` when `nu` is estimated, and
  from `fit_gllvm(...; family = StudentTFamily(), disp_group = :species)`) ran an
  undamped per-site Fisher-scoring search with no convergence flag, so a non-mode
  site could still return a finite log-likelihood: measured at 90/500 stress-probe
  sites (about 18%), the same defect class as #479/#480/#484. The search now halves
  any step that lowers the per-site log-posterior and requires the log-posterior
  gradient itself to be small before declaring convergence (this family's Fisher
  weight is a constant, so a step-size-only test; the rule every other grouped
  kernel uses; is not sufficient here); a site that still cannot certify a
  stationary point within a 20x-widened iteration budget returns `-Inf`, so the
  fitter's failure sentinel fires. Values at sites where the old search's own 100-
  iteration convergence test already fired are unchanged (max 9.1e-9 on a 500-site
  stress probe). **Residual, not covered by this fix:** the per-site Student-t
  log-posterior is not globally concave (a heavy-tailed outlier can create more than
  one local mode), and about 25/500 stress-probe sites converge to a genuine but
  non-global local mode rather than the site a from-scratch restart would find; a
  real but far milder issue than the silent divergence this fix closes (differences
  of a few log-posterior units, not the astronomic finite-garbage values #479
  measured). The nu-boundary honesty guard in `fit_studentt_gllvm` (`nu_boundary`) is
  unrelated and unchanged. The generic Laplace core's own Student-t route
  (`disp_group = :shared`, reached by `fit_gllvm(...; family = StudentTFamily())` with
  a fixed `nu`, or via `fit_studentt_gllvm(...; disp_group = :shared)`) shares no code
  with the grouped kernel fixed here and is NOT covered by this PR (measured 78/500
  stress-probe sites non-mode on the same audit).
- **BetaBinomial fits no longer report convergence from a diverged inner search
  (#503).** `_beta_binomial_mode` (the single per-site Laplace mode search shared by
  every `BetaBinom` route; `fit_beta_binomial_gllvm`, its grouped and grouped+X
  variants, and their `getLV`/`predict`) ran an undamped Newton loop on the clamped
  observed curvature (`_bb_score_weight` floors the weight to keep `Λ'WΛ + I` SPD, but
  does not keep any step a descent step) with no convergence flag, so a non-mode site
  could still return a finite value: the class audit (Λ scaled up to 3x, warm start
  perturbed ±50%) measured 27/500 non-mode sites. The search now halves any step that
  lowers the per-site log-posterior and certifies convergence only when the full
  proposed step is below `tol`; a site that still cannot converge is retried once at a
  20x iteration budget (mirrors #507/#509) before the fitting objective's per-site
  log-marginal returns `-Inf`, so the fitter's failure sentinel fires. Values at sites
  where the old search converged are unchanged: a 220-site stress probe measured 0
  finite non-stationary sites and 0 false `-Inf` at healthy sites, with a maximum
  healthy-site value change of 4.3e-11. `getLV`/`predict` are unaffected in their
  public behaviour (still return `z`) but now run the same damped, retried search.
- **BetaBinomial fits no longer report `converged = true` at an impossible
  log-likelihood (#515).** `betabinomial_logp` (`src/families/beta_binomial.jl`)
  computed the log-pmf as a sum of six `loggamma` terms in `a = μφ`,
  `b = (1-μ)φ`; each term grows like `φ log φ` while the sum stays O(1), so at
  large `φ` the Float64 result is dominated by cancellation error (about 2e-10
  at `φ = 1e6`, 1e-3 at `1e12`, unbounded beyond, against a 256-bit BigFloat
  reference). The outer L-BFGS search read that error as room to improve and ran
  `φ` to 1e21 to 1e85, where `fit_beta_binomial_gllvm` reported
  `converged = true` at loglik up to +1.3e74. Measured on origin/main 1385b0490
  (Julia 1.10.12, 100 simulated datasets per loading scale): 0/100 at loading
  sd 0.9, 2/100 at sd 4.5; a third dataset diverges only on Julia 1.13.0. Near-binomial data is far more exposed: an independent review found 4 of 6
  datasets with true `φ` of 1e3 to 1e5 diverging on main. At
  `φ >= 1e6` the log-pmf now returns the exact Binomial(N, μ) limit, and a
  per-family verdict (`_beta_binomial_verdict`) reports `loglik = -Inf`,
  `converged = false` for a non-finite, sentinel, or positive objective, and
  `converged = false` when `φ` sits at that boundary. All three diverging
  datasets now reach an ordinary optimum (loglik -910 to -1072, `φ` 2.8 to
  11.1) on both Julia versions; 20 healthy fits keep the same loglik (to 12 significant
  digits) and converged flag. The grouped routes
  (`fit_beta_binomial_gllvm_grouped`, `fit_beta_binomial_gllvm_grouped_cov`)
  benefit from the stabilised log-pmf but do not yet have the verdict gate.
- **GP-1 fits no longer report `converged = true` at an impossible
  log-likelihood when a count is huge.** With one cell of healthy GP-1 data
  (p = 4, n = 120, K = 1) set to 10^18, `fit_gp1_gllvm` on origin/main
  863ee0f78 reported `converged = true` at loglik +6795.99 (Julia 1.10.12) and
  +4939.22 (Julia 1.13.0). The GP-1 log-pmf (`src/families/gp1.jl`) subtracts
  terms of size `y log y` (about 4e19 at y = 10^18), so near the per-site mode
  its Float64 value was rounding noise: +9216.0 at the fitted α = 0.0361,
  μ = 8.23e10, against -59.8232 in 256-bit BigFloat. For α > 0 and y >= 10^6
  the log-pmf is now evaluated in a rearranged form (Stirling's series with the
  `y log y` terms cancelled algebraically), which matches the BigFloat
  reference to 1e-12 relative or 1e-6 absolute across α in {0.036, 0.2, 1},
  μ from 1 to e^30 and y from 10^6 to 10^18. Below 10^6 the direct formula is
  unchanged. A per-family verdict (`_gp1_verdict`) now screens each inner
  `(β, Λ)` solve: a non-finite, sentinel, or positive objective reports
  `loglik = -Inf`, `converged = false`, so such a point can never be selected
  as the profile optimum. The same data now fits at loglik -1934.67 (1.10.12)
  and -1814.33 (1.13.0); six healthy fits keep their origin/main loglik
  (to 1e-8) and converged flag on both versions. Test:
  `test/test_gp1_verdict.jl` with the literal fixture
  `test/fixtures/gp1_verdict.toml`.
  benefit from the stabilised log-pmf; their verdict gate is the next entry.
- **Grouped BetaBinomial fits no longer report `converged = true` with a
  group's `φ` past the 1e6 boundary (part of #515).**
  `fit_beta_binomial_gllvm_grouped` and `fit_beta_binomial_gllvm_grouped_cov`
  (`src/families/beta_binomial.jl`) now pass the shared `_fit_verdict` result
  through `_beta_binomial_verdict` at the largest group precision
  (`_beta_binomial_grouped_verdict`): a positive or non-finite objective
  reports `loglik = -Inf`, `converged = false`, and any group at `φ >= 1e6`
  reports `converged = false` with the loglik kept. At that `φ` the log-pmf is
  exactly Binomial, so the objective is flat in `φ` and Optim's zero-gradient
  stop says nothing about an optimum in it. Measured on origin/main 52ed4281b
  (Julia 1.10.12 and 1.13.0; the 13 fixture datasets from #522, per-species
  and one-group, both routes: 52 fits per version): three per-species fits reported
  `converged = true` at `φ` from 8.5e11 to 7.6e15 on both versions, and a
  fourth (seed 9002) crosses 1e6 on 1.13 only. Their logliks are unchanged;
  only the flag changes. The other fits (49 on 1.10, 47 on 1.13) are
  bitwise identical to main in loglik, `φ`, iterations and converged flag.
  Per-species fits that stop just below the boundary (`φ` near 1e5) are not
  caught; this is a boundary tripwire, not an identifiability test.
- **Poisson `confint(..., method = :bootstrap)` now reports the refit's own
  convergence verdict (#504).** The Laplace-route `refit` closure in
  `_family_ci(fit::PoissonFit, ...)` (`src/confint_family.jl`) returned a bare
  parameter vector, so `_bootstrap_refit_ok` (the richer `(θ = ..., converged
  = ..., loglik = ...)` contract added in #508) could only check `isfinite` on
  it: a replicate whose refit did not converge, or landed on the fitter's own
  `1e12` failure sentinel, was still counted as a successful draw. The closure
  now returns the fit's real `converged` and `loglik` alongside `θ`, so such a
  replicate is excluded and `n_converged` reflects the stricter count. Fits
  where every replicate already converged are unchanged (bootstrap interval
  endpoints identical to before, to full precision). This is the first family
  migrated to the richer contract for #504; the AGHQ route (`objective =
  :aghq`) already checked `fb.converged` and is untouched. Other families
  (Binomial, NB, Gamma, ...) still use the bare-vector adapter and are
  migrated one at a time in follow-up PRs.
- **Binomial `confint(..., method = :bootstrap)` now reports the refit's own
  convergence verdict (part of #504).** The Laplace-route refit closure in
  `_family_ci(fit::BinomialFit, ...)` returned a bare parameter vector, so a
  replicate whose refit ended on the fitter's `1e12` failure sentinel (its θ
  is the finite warm start) was counted as a good draw. The closure now
  returns `(θ = ..., converged = ..., loglik = ...)`, as Poisson's has since
  #516; such replicates are excluded and `n_converged` counts only the ones
  kept. When every replicate converges, bootstrap endpoints are identical to
  before. The AGHQ route already checked `fb.converged` and is unchanged.
- **Gamma `confint(..., method = :bootstrap)` now reports the refit's own
  convergence verdict (part of #504).** The refit closures for `GammaFit`,
  `GammaGroupedFit` and `GammaGroupedCovFit` (`src/confint_family.jl`)
- **Beta `confint(..., method = :bootstrap)` now reports the refit's own
  convergence verdict (part of #504).** The refit closures for `BetaFit`,
  `BetaGroupedFit` and `BetaGroupedCovFit` (`src/confint_family.jl`)
- **Zero-inflated `confint(..., method = :bootstrap)` now reports the refit's
  own convergence verdict (part of #504).** The refit closures for `ZIPFit`,
  `ZIPCovFit`, `ZINBFit`, `ZINBCovFit` and `ZIBFit` (`src/confint_family.jl`)
  returned a bare parameter vector, so a replicate whose refit ended on the
  fitter's failure sentinel (its θ is the finite warm start) was counted as a
  good draw. They now return `(θ = ..., converged = ..., loglik = ...)`, as
  Poisson's does since #516; such replicates are excluded and `n_converged`
  counts only the ones kept. When every replicate converges, bootstrap
  endpoints are identical to before. The shape α is deliberately not given
  a boundary flag: a large α is not a flat-likelihood limit (on data with
  true α = 1e8 every route estimates α close to the truth).
  endpoints are identical to before. The precision φ is not given a boundary
  flag: a large φ is the near-deterministic end, which the data identify.
- **NB1 `confint(..., method = :bootstrap)` now reports the refit's own
  convergence verdict (part of #504).** The refit closures for `NB1Fit`,
  `NB1GroupedFit` and `NB1GroupedCovFit` (`src/confint_family.jl`) returned
  a bare parameter vector, so a replicate whose refit ended on the fitter's
  failure sentinel (its θ is the finite warm start) was counted as a good
  draw. They now return `(θ = ..., converged = ..., loglik = ...)`, as
  Poisson's does since #516; such replicates are excluded and `n_converged`
  counts only the ones kept. When every replicate converges, bootstrap
  endpoints are identical to before. No boundary flag: NB1's common boundary
  is the Poisson limit `φ → 0`, a lower boundary.
- **Tweedie `confint(..., method = :bootstrap)` now reports the refit's own
  convergence verdict (part of #504).** The refit closures for `TweedieFit`,
  `TweedieGroupedFit` and `TweediePerTraitPowerFit` (`src/confint_family.jl`)
  returned a bare parameter vector, so a replicate whose refit ended on the
  fitter's failure sentinel (`_tweedie_verdict`'s `:objective_failed`, with the
  finite warm start as θ) was counted as a good draw. They now return
  `(θ = ..., converged = ..., loglik = ...)`, as Poisson's does since #516; such
  replicates are excluded and `n_converged` counts only the ones kept. When
  every replicate converges, bootstrap endpoints are identical to before. No
  boundary flag is added: the power is held fixed in the CI layer, and the
  Tweedie verdict already reports a power at the edge of (1, 2) as not
  converged.
- **Ordinal `confint(..., method = :bootstrap)` now reports the refit's own
  convergence verdict (part of #504).** The refit closures for `OrdinalFit`,
  `OrdinalPerTraitFit` and `OrdinalPerTraitCovFit` (`src/confint_family.jl`)
  returned a bare parameter vector, so a replicate whose refit did not
  converge was counted as a good draw. They now return
  `(θ = ..., converged = ..., loglik = ...)`, as Poisson's does since #516;
  such replicates are excluded and `n_converged` counts only the ones kept.
  A replicate whose category count differs from the original fit is still
  dropped, as before. When every replicate converges, bootstrap endpoints
  are identical to before. No boundary flag is added.
  endpoints are identical to before. No boundary flag is added for the ZINB
  size `r`.
- **Hurdle and delta `confint(..., method = :bootstrap)` now reports the refit's
  own convergence verdict (part of #504).** The refit closures for
  `HurdlePoissonFit`, `HurdleNBFit`, `DeltaLogNormalFit` and `DeltaGammaFit`
  (`src/confint_family.jl`; both the default two-predictor closure and the
  `predictor = :shared` one for each delta family) returned a bare parameter
  vector, so a replicate whose refit ended on the fitter's failure sentinel (its
  θ is the finite warm start) was counted as a good draw. They now return
  `(θ = ..., converged = ..., loglik = ...)`, as Poisson's does since #516; such
  replicates are excluded and `n_converged` counts only the ones kept. When every
  replicate converges, bootstrap endpoints are identical to before. No boundary
  flag is added for the hurdle-NB size `r`.
- **Zero-truncated `confint(..., method = :bootstrap)` now reports the refit's
  own convergence verdict (part of #504).** The refit closures for
  `TruncatedPoissonFit`, `TruncatedNegBin2Fit` and `TruncatedNegBin2PerTraitFit`
  (`src/confint_family.jl`) returned a bare parameter vector, so a replicate
  whose refit ended on the fitter's failure verdict with a finite θ was counted
  as a good draw. They now return `(θ = ..., converged = ..., loglik = ...)`, as
  Poisson's does since #516; such replicates are excluded and `n_converged`
  counts only the ones kept. When every replicate converges, bootstrap endpoints
  are identical to before. No boundary flag is added for the truncated-NB2
  size `r`.
- **Exponential, lognormal, Student-t and GP-1 `confint(..., method =
  :bootstrap)` now report the refit's own convergence verdict (part of
  #504).** The refit closures for `ExponentialFit`, `LognormalFit`,
  `StudentTFit` (shared and per-species σ) and `GP1Fit`
  (`src/confint_family.jl`) returned a bare parameter vector, so a replicate
  whose refit ended on the fitter's failure verdict (its θ is the finite warm
  start) was counted as a good draw. They now return `(θ = ..., converged =
  ..., loglik = ...)`, as Poisson's does since #516; such replicates are
  excluded and `n_converged` counts only the ones kept. When every replicate
  converges, bootstrap endpoints are identical to before. No boundary flag is
  added for the GP-1 dispersion α or the Student-t σ.
- **Beta-hurdle and ordered-beta `confint(..., method = :bootstrap)` refits now
  report their own convergence verdict (part of #504).** The refit closures for
  `BetaHurdleFit` and `OrderedBetaFit` (`src/confint_family.jl`) returned a bare
  parameter vector, so a replicate whose refit ended on the fitter's failure
  verdict (its θ is the finite warm start) was counted as a good draw. They now
  return `(θ = ..., converged = ..., loglik = ...)`, as Poisson's does since
  #516; such replicates are excluded and `n_converged` counts only the ones
  kept. When every replicate converges, bootstrap endpoints are identical to
  before. The ordered-beta adapter's simulator still errors (bootstrap is not
  offered for that family), so only direct callers of its refit see the change.
  No boundary flag is added for the Beta precision φ.
- **Row-random, multinomial and covariate-GLLVM `confint(..., method =
  :bootstrap)` now report the refit's own convergence verdict (part of
  #504).** The refit closures for `RowRandomFit`, `MultinomialFit` and
  `GllvmCovFit` (`src/confint_family.jl`) returned a bare parameter vector, so
  a replicate whose refit ended on the fitter's failure verdict (its θ is the
  finite warm start) was counted as a good draw. They now return `(θ = ...,
  converged = ..., loglik = ...)`, as Poisson's does since #516, for families
  with and without a dispersion parameter; such replicates are excluded and
  `n_converged` counts only the ones kept. When every replicate converges,
  bootstrap endpoints are identical to before. These are the last three
  bare-vector refit closures of #504; the other families are migrated on
  their own branches.
- **BetaBinomial `confint(..., method = :bootstrap)` now reports the refit's own
  convergence verdict (#542, part of #504).** The refit closures in
  `_family_ci` for `BetaBinomialFit`, `BetaBinomialGroupedFit` and
  `BetaBinomialGroupedCovFit` (`src/confint_family.jl`) returned a bare
  parameter vector, so a replicate whose refit reported `converged = false`
  was still counted as a good draw. Since #522 that includes a Beta
  precision at the 1e6 boundary, where the loglik and every parameter
  (`log φ` about 18 to 29) are finite: on two literal Binomial datasets the
  ungrouped refit lands there and the old contract accepted it. The closures
  now return `(θ, converged, loglik)` as Poisson's does since #516, so such
  replicates are excluded and `n_converged` counts only the ones kept. They
  also flag each `φ` at the boundary (`upper_boundary`), and when the flagged
  share of usable replicates for a given `φ` exceeds the upper tail
  `(1 - level)/2`, that `φ`'s bootstrap upper bound is `Inf` rather than a
  quantile of the interior draws (option 3 on #542). Its lower bound still
  comes from the interior draws. On per-species grouped fits of the #522
  fixture, about a quarter of replicates (35 of 150) had some species at the
  boundary. `_family_bootstrap` reads the new field only when an adapter sets
  it, so other families are unchanged, and when every replicate converges the
  bootstrap endpoints are identical to before.
- **NB2 `confint(..., method = :bootstrap)` now reports the refit's own
  convergence verdict (part of #504).** The refit closures for `NBFit`,
  `NBGroupedFit` and `NBGroupedCovFit` return `(θ, converged, loglik,
  upper_boundary)` on the #542 contract. `upper_boundary` flags each `r`
  above 1e6 (the Poisson limit), with the same test `_dispersion_group_boundary`
  applies to the grouped point fit, so a refit there is left out of every
  quantile and, when more than the upper tail of usable replicates are
  flagged for a given `r`, that `r`'s upper bound is `Inf`. This also covers
  the shared-`r` fitter `fit_nb_gllvm`, which has no boundary verdict of its
  own: on literal Poisson data it reports `converged = true` at `r = 7.7e6`,
  and main counted every such replicate with a finite `log r`. When every
  replicate converges, bootstrap endpoints are identical to before.

### Added
- **Temporal covariance source, temporal source alone (gllvmTMB P1 port).**
  `temporal_indep`, `temporal_dep` and `temporal_latent` (rank one, optional
  correlated `psi`) with AR1 or OU time structure fit through the separate door
  `fit_temporal_gllvm(long_data; formula, temporal)`, unreplicated or
  replicated. The likelihood is the exact Gaussian marginal
  `Z (K ⊗ Sigma_T) Z' + sigma_eps^2 I`; parameters follow gllvmTMB's `opt$par`
  order and names. `extract_temporal` returns the fitted time parameter, state
  table, loadings and temporal variances; `TemporalGaussianFit` has its own
  `loglikelihood`, `dof`, `nobs`, `aic` and `bic`, and refusals throw
  `TemporalContractError` with gllvmTMB's message and condition class. Checked
  against gllvmTMB P1 receipts: the objective at R's coordinates agrees to
  1.7e-11 and R's objective at Julia's optimum to 7.5e-11 over 21 fits. Not yet
  available: `unit` / `unit_obs` composition, cross-source cells, the wide
  `traits()` form and the R bridge.
- **Temporal source beside ordinary unit / unit_obs terms (gllvmTMB P1 port,
  slice 2).** `fit_temporal_gllvm` gains `unit` and `unit_obs` keywords, and its
  `structure` argument admits `indep`, `dep` and `latent` terms at either level
  plus the `(1 | g)` random intercept, with gllvmTMB's unit_obs nesting and
  series/unit partition refusals. The marginal covariance gains the unit and
  unit_obs trait blocks; the parameter vector follows gllvmTMB's measured
  `opt$par` order (`theta_rr_B` sits before `theta_temporal_time`). gllvmTMB's
  sigma_eps suppression rule is ported: a per-row diagonal term in a replicated
  workflow fixes `sigma_eps` at `max(1e-3 sd(y), 1e-6)` and drops it from the
  parameter vector. `forecast_temporal`, `profile_temporal`,
  `bootstrap_temporal` and `compare_temporal` refuse composed fits with R's
  classes and tier names; `simulate` redraws every ordinary tier;
  `extract_ordination(fit; level = :unit)` and `update(fit; ...)` are added for
  temporal fits. The temporal optimiser now runs LBFGS with both line searches
  and polishes with Newton steps, which reaches gllvmTMB's optimum on a composed
  panel where one line search stopped at a `sigma_eps -> 0` limit. Checked
  against 25 gllvmTMB P1 fits: objective and gradient at fixed coordinates
  within 3.0e-9 and 3.4e-9, an independent dense oracle within 9.1e-13, and
  R's report `eta` within 1.8e-15. The `gllvm()` formula hook is not included.

### Changed
- **Breaking (default change):** `fit_delta_lognormal_gllvm` / `fit_delta_gamma_gllvm`
  (and `fit_gllvm(...; family = DeltaLogNormal()/DeltaGamma())`) now default to
  `disp_group = :species`; **one dispersion per trait**, matching R gllvmTMB's
  per-trait dispersion, instead of one scalar shared across all traits.
  **Existing delta fits that omitted `disp_group` will see `fit.σ` / `fit.α`
  change from a scalar to a length-`p` vector.** Pass `disp_group = :shared`
  explicitly to keep the previous one-scalar-per-model behaviour. The per-trait
  default can also move an existing fit to a different optimum or change whether
  it converges: one existing offset test did, and now passes `disp_group = :shared`.
  Decision:
  `docs/dev-log/decisions/2026-09-15-delta-dispersion-alignment-pending.md`
  (accepted 2026-09-24).
- **Development (D3 Stage 1):** `fit_gaussian_gllvm(y; K, lambda_constraint = M)`
  fits a confirmatory ordinary J1 Gaussian model with the numeric entries of a
  `p × K` pin matrix `M` (`NaN` = free) held fixed, mirroring R gllvmTMB's
  `lambda_constraint`. `loading_profile(fit; y, ...)` now profiles the free
  entries of such a confirmatory fit on a grid; the confirmatory mirror of
  R's `loading_profile()`, distinct from the existing exploratory
  `loading_profile_exploratory`. Stage 1 scope only (`X = nothing`, no W/diag/
  phylo blocks, no `aghq`); this is a Stage 1 receipt, not full R grid parity.
  The deprecated generic `loading_profile` shim is unchanged and still serves
  the old three-positional-argument calling convention.
- **Development:** fixed Gaussian source fits accept a complete mean design `X`.
  Explicit-source wide/long formulas expose trait intercepts, shared slopes,
  categorical contrasts and interactions. Fits retain the copied design, response
  shape and coefficient labels. No R source-grammar, bridge, random-slope or
  calibrated-uncertainty claim is implied.
- Truncated NB2 exposes its existing per-trait fitter through explicit
  `disp_group=:species` in native and intercept-only wide/long formula calls.
  Shared dispersion remains the default; partial grouping is rejected.
- **Development:** per-trait Gaussian fitting accepts an explicit fixed residual
  SD and estimates unique variances within that constraint. Results retain unique
  and total diagonal variances; existing defaults and parameter counts are unchanged.
  The `pervar=true` Gaussian formula route preserves trait intercepts,
  zero-mean designs, shared slopes and categorical contrasts. Bridge and interval
  parity are not established. AGHQ requests on the fixed-residual unique model
  retain exact Gaussian/Laplace with warning and provenance; `k=1` is quiet.
  Plain heteroscedastic AGHQ remains unimplemented and is labeled separately.
- Fix default exact Gaussian fitting with a zero-column design or all fixed-zero
  coefficients, including ordinary and phylogenetic profiled likelihoods.
- Restore Wald/profile intervals for these models; failed profile refits no
  longer fabricate finite bounds without a finite likelihood crossing.
- Add explicit `sigma_eps_fixed` for Gaussian source fits, retaining the free
  residual default. Starts and parameter counts omit the fixed coordinate;
  diagnostics differentiate only free parameters and retain fixed-noise provenance.
- Development interface: typed fixed Gaussian source covariances, additive
  projected-source fitting, and explicit gradient/Hessian diagnostics. Independent,
  latent and dependent trait modes pass targeted tests. Six retained nonspatial
  models match public R 0.7.0 fits under the declared likelihood/health checks.
  The unique-variance case has nearly singular curvature; intervals are unverified.
  Existing fitters are unchanged. No source-kernel estimation, R source-grammar/bridge,
  non-Gaussian, inference, recovery or performance completion claim.
- Local binomial candidate: opt-in ordinary AGHQ with logit/probit/cloglog,
  retained trials/masks/offsets, estimator metadata and frozen-objective inference.
  Public prediction returns probabilities and simulation returns counts. The
  original k5 paired convergence/likelihood gate remains failed, not waived.
- Local candidate: ordinary log-link Poisson fits accept opt-in `aghq` controls
  and retain integration metadata, final adaptation and every start outcome.
  Predictions preserve offsets; Wald/profile intervals use the fitted frozen
  objective and bootstrap refits retain failures. Other-family/structured AGHQ
  and calibrated coverage are not established. Default Laplace is unchanged.
- Generic family Wald intervals now require a positive-definite Hessian;
  a positive inverse diagonal alone no longer yields apparent valid uncertainty.
- Ordinal fitters now reject unsupported links with an early `ArgumentError`;
  logit and probit models and their likelihoods are unchanged.
- Formula fits validate every supplied site-table column before response access,
  including intercept-only fits. Empty tables remain valid without covariates.
  The original NB2 wide/long formula model matches its native fit; broader
  interface qualification remains incomplete.
- **Local development candidate:** ordinary NB2 evaluates its density directly
  from the mean and uses an overflow-safe observed curvature. The original
  paired fit, scalar derivatives and required NB2/truncated-NB2 runner pass.
  Broader recovery, full package checks and independent review remain pending.
- Student-t fitting rejects infinite fixed degrees of freedom before reading
  responses, for scalar and per-trait inputs. Finite positive fixed values and
  the estimated-df route are unchanged.
- **Local development candidate:** grouped Tweedie distinguishes fixed common,
  shared estimated and per-species estimated power; `TweediePerTraitPowerFit`
  stores the latter. Student fits record whether degrees of freedom were estimated
  so information-criterion parameter counts are correct. These changes do not
  establish full Core070 parity: the original Student-t R health gate remains
  failed, and final candidate requalification is pending.
- Branch-RE uses an equivalent dense marginal fallback when the auxiliary sparse
  precision is numerically unsafe. This preserves valid marginal models without
  a ridge, at a possible O(p²) memory cost reported by a warning.
- **AGHQ Stage-1a site evaluator now threads the Fisher-vs-observed curvature
  selector (unpark Slice 0/1, 2026-08-28)**: `aghq_stage1a_loglik_site`
  (`src/families/aghq_grid.jl`, internal, no public `aghq=` surface) gains a
  `hessian::Symbol = _default_hessian(family, link)` keyword, mirroring the
  role-separation contract in `laplace_loglik_site`/`covariates.jl` exactly,
  the Newton mode search stays Fisher-scored; only the adaptation curvature
  (the log-det AND the per-site Cholesky reused across every quadrature node)
  is selectable. Previously the site evaluator computed an unconditional
  Fisher weight for both roles, which had silently diverged from the same
  family's own default Laplace fitter for every family whose
  `_default_hessian` is `:observed` (Beta, Gamma, NegativeBinomial, NB1,
  StudentT, Exponential, TruncatedNegBin2, and; since the 2026-08-28
  curvature-flip decision batch; TweedieED and Binomial-probit): the AGHQ
  `k=1` template no longer equaled that family's own Laplace golden once its
  default flipped. `hessian = :fisher` pinned reproduces the pre-fix value
  bit-for-bit (verified against an independent copy of the pre-change
  unconditional-Fisher formula); the family-default `k=1` template now
  matches that family's default dense Laplace marginal to 1e-10 for all 9
  affected families (new cross-check in `test/test_aghq_grid.jl`). A PD guard
  keyed on the weight's sign (matching `laplace.jl`) was added so a negative
  observed weight (Beta/Student-t) fails to `-Inf` rather than throwing out of
  `cholesky`. The module remains internal and FENCED; this closes only the
  AGHQ instance of the Fisher-vs-observed fault class, not the class
  generally (`docs/design/capability-status.md`). No ledger row promoted.
- **`confint`/bootstrap now rebuild the fit's own objective** (the
  curvature-consistency class from the 2026-08-27 adversarial audit): every
  one-part fit struct records the `hessian` its objective used, and the CI
  adapters thread `fit.hessian` into both the rebuilt marginal and the
  bootstrap refit. Previously an explicit `hessian = :fisher` fit received
  default-curvature CIs silently; the ":fisher restores previous behaviour"
  claim was true at fit time only; it is now true through `confint`.
  Positional fit-struct construction stays source-compatible (a compat
  constructor defaults the new field to the family default). **Closed
  2026-08-28**: the GROUPED fit structs (NBGroupedFit, NBGroupedCovFit,
  BetaGroupedFit, BetaGroupedCovFit, GammaGroupedFit, GammaGroupedCovFit,
  NB1GroupedFit, NB1GroupedCovFit) now also record `hessian`, and their
  `_family_ci` adapters thread it the same way; TweedieGroupedFit and
  BetaBinomialGroupedFit/BetaBinomialGroupedCovFit have no `hessian`
  selector on their underlying kernel at all (unconditional Fisher weight),
  so their field is fixed at `:fisher` by construction; there is nothing to
  thread. Residual: Student-t has no confint adapter at all (pre-existing
  gap, now recorded).
- **Beta, NB1 and Student-t Laplace log-determinants now use the observed
  conditional curvature, completing decision A (2026-08-27)**; with Gamma,
  NB2 and Exponential, every one-part family except Tweedie and GP-1 now
  matches TMB's log-det. The evidence (900-cell adjudication campaign): the
  observed curvature's *estimates* land closer to the exact-marginal optimum
  in 90–100% of medium/strong cells for all three; its *reported loglik* is
  measurably more biased for them (Beta |err| 0.50→1.22; NB1 0.54→1.09;
  Student-t 1.60→2.08); that cost was accepted explicitly for TMB parity and
  estimator quality. Reported logliks, AIC/BIC and Wald SEs change for these
  families; `hessian = :fisher` restores the previous objective at fit time.
  Beta's analytic gradient log-det weight moved in the same commit; the
  grouped Beta/NB1 marginal evaluators align with their (already-observed)
  fitters. Beta's and Student-t's genuinely-negative observed curvature is
  handled by the assembly-level PD guard (measured, load-bearing).
- **Exponential's `_default_hessian` is now declared `:observed` at the
  registry level** (it was only a fitter-signature default since 2026-08-24),
  so the covariates/quadratic/mixed/SPDE/phylo-GLM/coevolution kernels agree
  with the shipped default. The `:observed` route also re-routed through the
  generic Laplace core, retiring a grouped-kernel detour whose undamped
  per-site Newton loop produced garbage marginals at moderate parameters
  (measured: −5.0e23 against an exact −1717.6); the cause of runaway
  `‖Λ̂‖ ~ 10³` fits that still reported `converged = true`.
- **NB2's Laplace log-determinant now uses the observed conditional curvature
  `μ·r·(r+y)/(r+μ)²`, matching TMB / `gllvmTMB`** (previously the Fisher weight
  `μr/(r+μ)`). This **changes reported `loglik` values for
  `fit_nb_gllvm` / shared-route NB2 fits** and anything Hessian-derived (Wald
  SEs); point estimates move little. Evidence: the 900-cell curvature-
  adjudication campaign (2026-08-27); observed's estimates land closer to the
  exact-marginal optimum in 100% of medium/strong cells *and* its objective
  value approximates the exact marginal better in 87% of cells; NB2 and Gamma
  are the two families where both metrics agree. The analytic gradient's
  log-det weight moved in the same commit (they must move together).
  `hessian = :fisher` restores the previous behaviour. The grouped
  (per-trait dispersion) NB2 route already used the observed weight.
- **Gamma's Laplace log-determinant now uses the observed conditional curvature
  `α·y/μ`, matching TMB / `gllvmTMB`** (previously the Fisher weight, the
  constant `α`). This **changes reported `loglik` values for Gamma fits**, and
  anything derived from the Hessian such as Wald standard errors; point
  estimates move very little, since the conditional mode is score-determined.
  Measured 12/12 closer to numerical quadrature with 20–60× smaller error.
  `hessian = :fisher` restores the previous behaviour. Other families are
  unchanged; this was a per-family decision on per-family evidence, not a
  global switch.
- **TweedieED (shared route) and Binomial/probit Laplace log-determinants now
  use the observed conditional curvature, matching TMB / `gllvmTMB`**
  (maintainer decision batch, 2026-08-28; TMB structurally differentiates the
  joint negative log-likelihood, so its log-det is observed for every family
  it ships). This **changes reported `loglik`, AIC/BIC and Wald SEs** for
  `fit_tweedie_gllvm` and `fit_binomial_gllvm(...; link = ProbitLink())`;
  point estimates are expected to move little (the conditional mode stays
  Fisher-scored). `hessian = :fisher` restores the previous objective for
  both.
  - TweedieED/log: `μ^(1−p)·[(2−p)·μ + (p−1)·y] / φ`. The Tweedie density's
    normalising series is μ-free, so it contributes zero η-curvature and this
    closed form is exact (not an approximation); no analytic-gradient
    coupling was needed (`fit_tweedie_gllvm` is finite-difference only).
    Always non-negative.
  - Binomial/probit: `η·φ(η)·(y−nμ)/(μ(1−μ)) + φ(η)²·[y/μ²+(n−y)/(1−μ)²]`,
    μ = Φ(η). Provably non-negative for every cell (the probit binomial
    log-likelihood is globally concave in η, Pratt 1981 *JASA*); unlike
    Beta/Student-t, the PD guard is not expected to fire here. No
    analytic-gradient coupling was needed either: `binomial_laplace_grad` is
    hardcoded to `LogitLink()` in its mode solve, so a probit fit was already
    routed to finite differences regardless of `hessian`, before and after
    this change.
  - Binomial/**cloglog** now defaults to **observed** as well (2026-09-01),
    matching TMB / `gllvmTMB`; `:fisher` had been a Julia-side defect.
    Extreme-η Laplace saturation remains a separate post-fit health
    diagnostic, not a reason to keep Fisher as the default.
  - **Recorded, not fixed:** the Tweedie **grouped** route
    (`fit_tweedie_gllvm_grouped`) has no `hessian` selector at all
    (unconditional Fisher); with `G = 1` it no longer matches the shared
    route's new default, only `hessian = :fisher` on the shared route. Fenced
    in `docs/src/response-families.md` and `docs/src/gllvmtmb-parity.md`
    rather than aligned; out of scope for this change.

### Fixed
- **`compoisson_logz` no longer truncates silently past its term cap**: for
  large `λ^{1/ν}` the series' dominant terms outran the fixed summation cap and
  the partial sum understated log Z. Past 80% of the cap the function now
  switches to the Shmueli et al. (2005) asymptotic
  (`ν·λ^{1/ν} − ((ν−1)/(2ν))·log λ − ((ν−1)/2)·log 2π − ½·log ν`), exact at
  ν = 1 and validated against the direct series on the crossover band
  (rel. err. ≤ 3e-8); the switch is monotone across the branch boundary
  (tested at ν = 1 and ν = 2), and integer arguments still work (a
  pre-commit review caught the guard computing `T(0.8)` with integer `T`).
- **`fit_gaussian_gllvm` could report `converged = true` while stranded on the
  PosDef penalty plateau**: the catch's ad-hoc `1e10` penalty sat below the
  sentinel screen threshold and both return sites used raw `Optim.converged`.
  The catch now returns `_NLL_SENTINEL` and both return sites screen the
  verdict through `_fit_verdict` (the same sentinel-escape class fixed for
  Tweedie on 2026-08-26). Well-behaved fits are unchanged.
- **`fit_tweedie_gllvm` reported `converged = true` at points that were not
  maxima.** The log warm start `log(max(Y, 1e-6))` sent every structural zero to
  −13.8 regardless of the data scale, wrecking the intercepts and inflating the
  SVD loadings; from there the optimiser stalled, and two independent flaws in
  the convergence verdict advertised the stall as success. `Optim`'s *relative*
  f-change test fired on an objective of size ~1e11 while the gradient residual
  was still ~1e15, and the bare `1e12` failure value formed a perfectly flat
  plateau whose finite-difference gradient is exactly zero, so `Optim` reported
  gradient convergence and `−1e12` was returned as a maximised log-likelihood
  with `p̂ = 1.0`, outside the documented open interval `(1,2)`. On the family's
  own shipped test cell the default start landed ~9 orders of magnitude below a
  neighbouring start. The warm start now offsets by `0.1 · mean(Y[Y > 0])`, and
  `converged` additionally requires a successfully evaluated objective, a
  strictly interior power, and a gradient residual small *relative to the
  objective's scale*; failures return `converged = false` (with `loglik = -Inf`
  rather than the sentinel) and warn. A power-start sweep over
  `p_init ∈ {1.1 … 1.9}` now agrees to 8 significant figures where it previously
  spanned 9 orders of magnitude. Pinned by
  `test/test_tweedie_engine_health.jl`.
- **`fit_tweedie_gllvm_grouped` reported `converged = true` at the same class
  of non-maxima.** It carried the three defects #236 closed on the scalar
  fitter: `log(max(Y, 1e-6))` warm start, a bare `1e12` failure sentinel, and
  a naked `Optim.converged` verdict. It now uses `_tweedie_log_offset` and
  `_tweedie_verdict`. A one-group power-start sweep on the shipped cell agrees
  with `fit_tweedie_gllvm`, and a per-species sweep on the existing grouped
  smoke cell agrees with itself. Pinned by
  `test/test_tweedie_grouped_engine_health.jl`. The `fit_gllvm` bare-marker
  admit stays shut.
- **Every non-Gaussian Wald confidence-interval standard error was silently
  corrupted.** The observed-information finite-difference Hessian (`_fd_hessian`,
  backing `confint(fit, Y; method=:wald)` / `_family_wald` for Poisson / Binomial /
  NB / Beta / Gamma / Tweedie / two-part / SPDE-latent / structural CIs) wrote the
  Float32 literal `2f0` (== `2.0f0`) where `2 * f0` was intended, dropping the
  cached centre term so the diagonal exploded and `inv(H)` collapsed to SEs ~1e-6.
  Off-diagonals, the profile/bootstrap routes, and the Gaussian path were
  unaffected. Pinned by `test/test_fd_hessian.jl`.

### Added
- **`fit_phylo_latent_gllvm`: the Julia twin of gllvmTMB's bare Gaussian
  `phylo_latent(species, d = K)` at P1 (gllvmTMB 0.7.1, gate rows A14/A15).**
  Built on the R-shaped `PrecisionPhy` / `fit_precision_multivariate` path
  with one shared residual. Species are matched by label; `tree` (Newick or
  `AugmentedPhy`, polytomies admitted via R's own precision rule) or a
  labelled dense `vcv` / `A` with R's `1e-8` ridge; R's refusal sentences
  (rank, source, labels, coverage with the `droplevels()` hint,
  non-ultrametric tree). `Ainv` follows R's keyword (`vcv = solve(Ainv)`, then
  the dense ridged route); `rho != 1` is refused by a labelled Julia scope
  fence (`GJL-GATE-PHYLO-LATENT-RHO`). `extract_phylo_signal`
  on a `PrecisionMultivariateFit` now returns R's bare-fit answer
  (`H2 = 1`, `V_eta = diag(Sigma_phy)`) and refuses `ci = true`;
  `extract_Sigma` accepts R's `level = :phy`. `PrecisionMultivariateFit`
  gains `species_labels` and `tip_labels` (filled by the existing
  constructors, so earlier callers are unchanged). Paired P1 receipts:
  `docs/dev-log/core070/phylo-latent-p1/`.
- **Integrated species distribution models (iSDM), the twin of gllvmTMB's public
  door `gllvmTMB(..., family = isdm_sources(...))` at the P1 pin.** New
  `isdm_sources()` / `isdm_source()` declarations (Poisson-log count sources and
  Bernoulli-cloglog detection sources only, with R's constructor refusals),
  `isdm_table()` (long-table assembly with R's contract checks in R's order:
  selector alignment, the every-trait-every-source predicate, the within-trait
  scale rule, source-masked observation formulas with QR rank retention, the
  count-family offset gate with the cloglog exception, and the weights,
  multi-trial and observed-arm refusals), `fit_isdm_gllvm()` returning
  `IsdmFit`, and `predict` / `fitted` (link or response scale per row's law,
  `re_form` zero forms, `newdata` rebuilt from the fitted basis by name, unseen
  units falling back to fixed-only; `se_fit` refused). The per-cell long-row Laplace kernel uses a copy of R's
  `gll_dbinom_cloglog` and its observed curvature; the fitter uses the one-step
  implicit gradient. Zero or one `latent(0 + trait | unit, d = K)` term; `K = 0`
  fits a GLM through the same kernel. R's `latent()` default (`unique = TRUE`) is
  supported (next entry); `unique = FALSE` fits the loadings-only model. Missing
  responses and `weights` are refused in P1. Paired twins against R at P1:
  `test/parity/isdm_cases.jl`. Design: `docs/design/isdm-port-spec.md`.
- **iSDM: the unit-level unique variance of R's default `latent(..., unique = TRUE)`.**
  `fit_isdm_gllvm` now fits gllvmTMB's `theta_diag_B`: each (unit, trait) carries
  `s_B(t, s) ~ N(0, exp(theta_diag_B[t])^2)`, shared by that trait's rows in that
  unit across sources, integrated by Laplace jointly with the latent scores (the
  kernel takes it as the augmented loadings `[Λ Diagonal(exp.(theta_diag_B))]`).
  The packed parameter follows R's `opt$par` order, `[b_fix; theta_rr_B;
  theta_diag_B]`. `IsdmFit` gains `unique`, `theta_diag_B` and `s_B` (the
  conditional modes); `IsdmTable` gains `unique`; `isdm_marginal_loglik_laplace`
  takes `theta_diag_B` for a unique table; `predict` re-adds `s_B` on units seen
  at fit time and not on unseen ones, as R does. `unique = FALSE` fits are
  bit-identical to before. `K = 0` on a `unique = TRUE` table is refused, as R
  refuses `latent(d = 0)`. The unique variances are identified only with
  `p >= 2K + 1` traits; with two traits they run toward zero in R and Julia alike.
  Paired twins on a new four-trait fixture and on R's default-formula fits of the
  two-trait fixtures: `test/parity/isdm_unique_cases.jl`.
- **`predictor::Symbol = :separate | :shared` on `fit_delta_lognormal_gllvm` /
  `fit_delta_gamma_gllvm`** (2026-08-28, maintainer decision "Twin identity
  MODE"; `docs/dev-log/decisions/2026-08-28-arc-decision-batch.md` gate 4):
  `:shared` reproduces gllvmTMB's delta-family design where ONE linear
  predictor drives both the occurrence and positive-value components
  (`gllvmTMB.cpp:2816-2844`); `βz ≡ βc`, `Λz ≡ Λc`, optimised over the
  smaller `[β; vec(Λ); log dispersion]`. Offset threads to both parts
  symmetrically under `:shared`, matching the twin's single shared `eta`
  construction (`gllvmTMB.cpp:1401`). `:separate` (default) is unchanged and
  bit-identical to the pre-existing behaviour; `DeltaLogNormalFit` /
  `DeltaGammaFit` gain a `predictor::Symbol` field (positional-compat
  constructor keeps old 7-arg call sites defaulting to `:separate`). See
  `docs/dev-log/decisions/2026-08-28-delta-shared-predictor-identity.md` and
  `test/test_delta_shared_predictor.jl`.
- **All ten remaining two-part entry points expose the `hessian` curvature
  selector** (`fit_delta_lognormal_gllvm`, `fit_hurdle_poisson_gllvm`,
  `fit_hurdle_nb_gllvm`, `fit_zip_gllvm`, `fit_zinb_gllvm`, `fit_zib_gllvm`,
  `fit_beta_hurdle_gllvm`, and the covariate variants `fit_zip_gllvm_cov`,
  `fit_zinb_gllvm_cov`, `fit_zib_gllvm_cov`; DeltaGamma already had it),
  kwarg validation and threading to the two-part Laplace kernel, default
  `:observed` (bit-identical to the previous behaviour; proven by test for
  an invalid selector and the `:fisher ≡ :observed` identity on all-ten
  coverage in `test_twopart_hessian_kwarg.jl`). Honest scope: the kernel's
  observed count-part weight is currently specialised only for DeltaGamma,
  so for the other families both selectors coincide until their observed
  weights land (the recorded two-part curvature gap); each docstring and the
  response-families page state this. The exposure is the measurement
  prerequisite for closing that gap.
- **`confint_lv_effects(fit, Y, X_lv; method = :wald | :bootstrap)`**; Wald
  (delta-method) and parametric-bootstrap confidence intervals for the
  predictor-informed latent-score trait-effect matrix `B_lv = Λ·α'`, for Gaussian
  and the five GLM families (Poisson / Binomial logit·probit·cloglog / NB2 / Gamma /
  Beta), `K ≥ 1` (`B_lv` is rotation-invariant). The bridge exposes them via
  `bridge_fit(...; X_lv, options = Dict("ci_method" => "wald"))`, which returns
  `lv_effects_lower` / `lv_effects_upper` / `lv_effects_se`. K = 1 interval
  coverage 0.915–0.955 across all eight routes; K = 2 recovery + coverage validated
  for Poisson. R-side reading of these CI fields is not yet wired.
- **`confint(fit, Y; method = :wald)` for `TruncatedNegBin2PerTraitFit`**
  (`fit_truncated_nbinom2_gllvm_pertrait`, gllvmTMB's only `truncated_nbinom2()`
  mode), which previously threw `MethodError`. The per-trait `r` block is reported on
  the log scale (`kinds = :log`, matching every other dispersion family): the
  `se` column for `r[t]` is the SE of `log r_t`, and the bounds are
  `exp(log r_t ± z·se)`. A trait's `r` at the Poisson-limit boundary is
  conditioned out of the joint Wald Hessian, the same T14 F1 handling the
  grouped NB2/NB1/Beta/Gamma adapters already use; without it, a boundary
  trait could report `pd_hessian = true` with a meaningless finite-looking SE
  and an infinite upper bound, flipping with wherever the optimizer stopped.
  The shared-`r` adapter this one was copied from has the same untreated
  boundary gap; tracked separately (#499). This is a new working method on an
  already-exported `confint`/fit type, merged on the maintainer's sign-off.
  Because the type joins the generic `confint(fit::_CIFit, Y; method)` path,
  `method = :profile` and `method = :bootstrap` are also reachable for it; only
  `:wald` is tested. The bootstrap route accepts non-converged replicates (#504),
  and the per-trait fitter can stop at an inferior interior optimum (#499).

### Broad gllvmTMB-targeted capability build-out (2026-06-07)

Expanded toward R `gllvm` / `gllvmTMB` coverage with a broad response-family
surface, per-species dispersion across all five dispersion families plus Gaussian
per-species variance, ordinal logit + probit, fixed **and random** row effects, a
unified `fit_gllvm` dispatch, Wald/profile/bootstrap CI routes + aic/bic, plus
capabilities that are outside the current R bridge surface (Conway–Maxwell–Poisson,
phylogenetic-GLM and SPDE-spatial engines), a JuliaConnectoR R-bridge scaffold,
and strictly bit-exact performance work. Public parity is row-scoped through the
capability/bridge matrix; every promoted numerical addition is gated by
deterministic tests (machine-precision `Λ=0`/limit reductions,
gradient-vs-finite-difference checks), validated on Linux/macOS/Windows.

- **Phylogenetic GLM** (`fit_phylo_glm` / `PhyloGLMFit`); a per-species
  phylogenetic random intercept for the non-Gaussian families (Poisson / NB /
  Binomial, with a dispersion parameter for the dispersion families) via an
  augmented-state joint Laplace over the sparse phylogenetic precision; the
  internal fast phylogenetic-Poisson path (issue #61).
- **Zero-inflated binomial (ZIB)** (`fit_zib_gllvm` / `ZIBFit`); structural-zero
  × Binomial two-part family, with Wald / profile / parametric-bootstrap
  confidence intervals.
- **Negative-binomial type-1 (NB1)** (`fit_nb1_gllvm`); linear variance
  `Var = μ(1+φ)`, alongside the existing NB2 (`Var = μ + μ²/r`).
- **Beta-binomial** (`fit_beta_binomial_gllvm` / `BetaBinomialFit`); overdispersed
  binomial `BetaBinomial(N, μφ, (1−μ)φ)`, matching gllvm family 15 (`φ→∞ ⇒ Binomial`).
- **Conway–Maxwell–Poisson** (`fit_compoisson_gllvm` / `COMPoissonFit`); counts with
  **under- or over-dispersion** (`ν>1`/`ν<1`; `ν=1 ⇒ Poisson`), a family beyond gllvmTMB.
- **Per-species / grouped dispersion** (`disp.group`) for all five dispersion
  families; `fit_{nb,beta,gamma,nb1,tweedie}_gllvm_grouped(Y; K, group)`; reduces
  exactly to the shared-dispersion fit at one group. Matches gllvm's per-species default.
- **Gaussian per-species (heteroscedastic) variance** (`fit_gaussian_pervar_gllvm`)
 ; `Var_j = φ_j²`, gllvm's Gaussian default; reuses the low-rank Woodbury Cholesky.
- **Ordinal cumulative-probit link** (`fit_ordinal_gllvm(...; link=ProbitLink())`)
  alongside logit (gllvm's default ordinal); convention verified `P(y≤c)=F(τ_c−η)`.
- **Random row effects** (`fit_row_random_gllvm` / `RowRandomFit`); per-site
  `ρ_s ~ N(0, σ_row²)` integrated out (gllvm `row.eff="random"`), alongside the
  existing fixed row effects.
- **Unified `fit_gllvm` dispatch**; `row_eff` / `disp_group` / `pervar` / `num_lv`
  keywords route to the right fitter (the call target for the JuliaConnectoR bridge).
- **Confidence intervals** extended to ZIB, beta-binomial, and random-row fits;
  **aic/bic** for all the new fit types.
- **JuliaConnectoR R-bridge scaffold** (`r/gllvmtmb_julia.R`, `r/parity_check.R`)
  mapping gllvmTMB-style calls to GLLVModels.jl with the documented parameterization
  conversions (NB `r=1/φ`, …) + an R-vs-Julia parity harness.
- **Performance**; strictly bit-exact allocation reductions in the Laplace and
  two-part mode-finders and the Poisson/NB fit objective (no result change; the
  suite's machine-precision anchors are the guard); a `bench/` speed harness and
  a literature-backed speed roadmap (`bench/SPEED_NOTES.md`).

## v0.2.0 — Full GLM family, VA, covariates, ordination

A large expansion from the v0.1.0 **Gaussian-only** pilot to a broad,
gllvmTMB-class GLLVM package. Every numerical addition is gated by deterministic
tests (exact `Λ=0`/`B=0`/`D=0` reductions, ELBO lower-bound / quadrature checks,
analytic-vs-finite-difference gradient checks), validated on Linux/macOS/Windows.

### Response families (Laplace-approximated marginal)
- Poisson, Negative binomial (NB2), Binomial/Bernoulli, Beta, Gamma, Exponential,
  Ordinal (cumulative logit).
- Two-part / zero-inflated: Delta-lognormal, Delta-Gamma, Hurdle-Poisson, Hurdle-NB,
  ZIP, ZINB.
- **Ordered-beta** (proportions/cover data with point masses at 0 and 1).
- **Beta-hurdle** (`fit_beta_hurdle_gllvm`; Bernoulli occurrence × positive Beta —
  closes the two-part/zero-inflated family set).
- **Tweedie** (compound Poisson–Gamma, 1<p<2; biomass/abundance with true zeros;
  `fit_tweedie_gllvm`, Dunn–Smyth density series).
- Links: identity, log, logit, probit, cloglog.

### Estimators
- **Variational approximation (VA)** as an opt-in alternative to Laplace
  (`fit_*_gllvm_va`): closed-form ELBO for Poisson/Gamma/Delta-Gamma, Gauss–Hermite
  for Binomial/NB/Beta. Steadier on dispersion/shape (e.g. the Delta-Gamma shape).
- **Analytic gradients throughout VA**: per-site inner gradients for every family,
  plus an **envelope-theorem analytic outer gradient** for the Gauss–Hermite families
  — the NB VA fit went from ~26× slower than Laplace to ~1.3×.

### Covariates, traits, structure
- Environmental covariates: shared-`γ` (`fit_gllvm_cov`) and **species-specific `B`**
  (`fit_gllvm_speciescov`).
- **Fourth-corner** trait–environment interactions (`fit_fourthcorner_gllvm`).
- **Community row effects** (`fit_roweffect_gllvm`).
- **Ordination trio** matching R `gllvm`: unconstrained (`num.lv`), **concurrent**
  (`num.lv.c`, covariate-informed LV mean + residual; `fit_concurrent_gllvm`, a.k.a.
  the as-built `fit_constrained_gllvm`), and **constrained / reduced-rank** (`num.RR`,
  deterministic `z_s = B'x_s`, a reduced-rank GLM with no latent integral;
  `fit_rrr_gllvm`).
- **Quadratic-response GLLVM** (species optima/tolerances; `fit_quadratic_gllvm`).

### Inference, ordination, workflow
- Confidence intervals: Wald, profile-likelihood, parametric bootstrap (incl. derived
  quantities), and a tidy `coef_table`.
- **Faster profile-likelihood CIs** — the LRT-crossing is now located by false position
  on `√D` (near-linear in the parameter, since `D ≈ (c−θ̂)²/SE²`) with a bisection
  safeguard, plus Wald-bound bracket seeding. This cuts the number of constrained refits
  (the dominant cost) per bound from ~15 bisections to a handful, at the same crossing —
  benefiting both the Gaussian and the GLM-family profile CIs.
- **VA-based standard errors** — `confint(fit, Y; method=:wald, objective=:va)` and
  `coef_table(...; objective=:va)` take the Hessian of the ELBO instead of the Laplace
  marginal (Poisson/NB/Binomial/Beta/Gamma), matching gllvm's approximate VA inference.
- **`ordination`** (site scores + species loadings + canonical rotation) and
  **`ordiplot`** (plot-ready biplot data: scores, arrows, labels, per-axis variance),
  paralleling R `gllvm`.
- **`select_lv`** — latent-dimension selection by AIC/BIC.
- `predict`, Dunn–Smyth `residuals`, `getLV`, `getLoadings`, `aic`, `bic`, `simulate` —
  with post-fit support (`getLV`/`predict`/`ordination`) extended to every new model
  type (species covariates, fourth-corner, row effects, concurrent, RRR, quadratic).
- `@formula` / `gllvm(...)` front end; an end-to-end docs tutorial.
- An R interface scaffold (`r/gllvmjl.R`, via `JuliaConnectoR`, mirroring DRM.jl) for
  calling the Julia fitters from R.

### Spatial — SPDE / Matérn-GMRF (Lindgren–Rue–Lindström 2011)
- A self-contained spatial module, shared-ready with DRM.jl: `spde_fem` (P1 finite-element
  mass/stiffness), `spde_precision` (sparse Matérn precision `Q(κ,τ)`, α=1 and α=2),
  `spde_projector` (barycentric `A` mapping mesh nodes → sites), `matern_correlation`
  (analytic reference), and `spde_mesh_grid` (auto-mesher over a bounding box).
- `fit_spde_gaussian` — INLA-style Gaussian spatial-field fit via the Woodbury identity
  and matrix-determinant lemma, gated by an exact dense-vs-sparse log-likelihood equality.
- **SPDE field as a latent variable inside the (non-Gaussian) GLLVM** —
  `spde_latent_marginal_loglik` / `fit_spde_latent_gllvm` make the `K` latent variables
  spatially-smooth Matérn-GMRF fields (`z_·k = A·u_k`, `u_k ~ N(0, Q⁻¹)`) via a **joint
  Laplace over the spatial GMRF** (sparse CHOLMOD Cholesky of the `K·N` field Hessian),
  gated by machine-precision anchors (the `Q=I, A=I` reduction to the independent-site
  Laplace, the conjugate-Gaussian reduction to `spde_gaussian_marginal_loglik`, and the
  `NB(r→∞)→Poisson` marginal reduction). `fit_spde_latent_gllvm` jointly estimates
  `β, Λ, κ, τ` for the no-dispersion families (Poisson/Binomial) and the dispersion
  families (Gaussian `σ²`, negative-binomial `r`).
- **Spatial prediction (kriging)** — `predict_spatial` interpolates the fitted Matérn
  field to new, unobserved locations (with `getLV`/`predict` post-fit for the
  SPDE-latent model); equals `predict` at the training locations (consistency anchor).
- **`spde_mesh_delaunay`** — Bowyer–Watson Delaunay triangulation, so a mesh can be built
  directly from observation points (gated by FEM-validity, convex-hull tiling, and the
  empty-circumcircle property).

### Missing data
- **NA handling in the Laplace core** — `marginal_loglik_laplace(...; mask)` drops
  unobserved cells from the score, Hessian weight, and log-density, so the marginal is
  over the observed entries and invariant to placeholder values in the masked cells.
  Wired into `fit_poisson_gllvm` / `fit_nb_gllvm` (pass a `mask`, or include `missing`
  in `Y`) with a mask-respecting warm start; `observed_mask(Y)` derives the mask.

### Beyond gllvm
- Phylogenetic GLLVM toolkit (sparse-precision, contrasts, edge-incidence, relaxed
  clock, branch random effects).

### Known limitations
- Laplace biases dispersion/shape parameters and the two-part/zero-inflated cells are
  multimodal — use VA there (see `ROADMAP.md`).
- Exponential LV recovery is weakly identified (CV = 1 swamps the SVD warm start); the
  test verifies machinery, not recovery.
- Wald Hessians are finite-difference (analytic per-family Hessians would speed CIs).
- Still open vs gllvm: full VA/EVA inference beyond Wald SEs. (Delaunay-of-points
  meshing, beta-hurdle, missing-data (NA) handling, and the internal fast
  phylogenetic-Poisson path of issue #61 have since landed — see the Unreleased
  section above.)

## v0.1.0

Gaussian + phylogenetic GLLVM pilot: closed-form Gaussian marginal, Woodbury/low-rank
Cholesky, PPCA & EM-FA initialisation, σ_eps profile-out, the phylogenetic
representations, and Wald/profile/bootstrap/derived confidence intervals.


### Local Core070 candidate — public Gaussian AGHQ

- Ordinary shared-SD Gaussian quadrature with explicit integration metadata;
  preserve default exact zero-mean fitting and legacy constructors.
- Carry fixed effects, fixed-zero coefficients, masks and offsets through
  prediction and same-objective inference; retain bootstrap failures.
- Original frozen-reference parity and full programme gates remain separate;
  no calibrated-coverage or performance claim follows from functional tests.
