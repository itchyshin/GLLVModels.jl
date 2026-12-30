# Changelog

Notable changes to GLLVModels.jl. Style mirrors `gllvmTMB`'s NEWS: status labels
**IN** (shipped), **PARTIAL** (limited), **PLANNED** (next), with issue/PR refs.

<!-- slop-ok: release changelog entries retain the package required IN, CHANGED, and PARTIAL status labels, plus evidence based contrasts. -->

## GLLVModels.jl v0.3.1

This section collects the changes after the v0.3.0 tag. The full list is in the
root [`CHANGELOG.md`](https://github.com/itchyshin/GLLVModels.jl/blob/main/CHANGELOG.md),
including the folded `news/` fragments. The owner chose the patch version
`0.3.1`. This page does not claim a tag, a GitHub release, or complete
numerical parity with the R bridge.

### Added
- **IN (refs #2308):** experimental `calibrated_confset` for bootstrap
  likelihood-ratio inversion on a complete Gaussian model with a known kernel.
- **IN (refs #1665):** experimental known-sampling-covariance markers `meta_V`,
  `meta_known_V` and `MetaVTerm`. The marker does not store `V` and does not fit
  a model.
- **IN (refs #2060):** `auto_rank` marks a latent or independent source for
  automatic rank selection in `fit_gllvm`.
- **IN (refs #1670):** experimental generalised-gamma names `gengamma`,
  `GenGamma`, `GenGammaFit`, `gengamma_logpdf`, `gengamma_independent_loglik`
  and `fit_gengamma_independent`. `fit_gllvm` does not fit this family.
- **IN (refs #1679):** experimental `fixed_effect_priors`,
  `FixedEffectPriorTable`, `gllvmTMBcontrol` and `GllvmTMBControl`. This
  control slice stores prior tables only.
- **IN (refs #1676, #2077):** experimental binomial pre-fit screen
  `screen_control`, `screen_gllvmtmb`, `screen_gllvmTMB` and `screen_table`.
- **IN (refs #2083):** `simulate_site_trait` for a multi-trait site-by-species
  Gaussian community.
- **IN (refs #1673):** phylogenetic formula markers and wrappers `phylo_rr`,
  `phylo_indep`, `phylo_latent`, `fit_phylo_latent_keyword`, `fit_gr_keyword`,
  `PhyloLatentKeyword` and `GrKeyword`.
- **IN (refs #1672):** spatial prep helpers `make_mesh`, `get_crs`,
  `GllvmTMBMesh` and `add_utm_columns`.
- **IN:** further exports since v0.3.0, including column-coefficient types
  (`ColumnCoefTerm`, `ColumnCoefTable`, `GaussianColumnCoefFit`), `GllvmRidgePath`,
  `MiDiscreteFit`, `MultinomialLatentFit`, `PerTraitRandomSlopeFit`,
  `SPDEIndepFit`, `TruncatedNegBin1Fit`, `UnitLatentUniqueGaussianFit` and
  `UnitTierGaussianFit`. The root changelog names every new export.

### Changed
- **CHANGED (refs #1633), behaviour change:** `communality(fit)` on a Gaussian
  `GllvmFit` now defaults to `denominator = :tier`, the unit-tier communality
  that R reports. Pass `denominator = :site` for the previous per-site
  denominator.
- **IN (refs #1198):** `simulate` on `BinomialFit` and `GllvmCovFit` refuses a
  trials matrix `N` that is not `p x n`.
- **IN (refs #1178):** `confint` and `vcov` on a phylogenetic Gaussian
  `GllvmFit` refuse a missing `Σ_phy` keyword.
- **IN (refs #1231):** `fit_compoisson_gllvm` refuses a non-log `link`.

## GLLVModels.jl v0.3.0

The first GitHub release includes the entries collected in the root
[`CHANGELOG.md`](https://github.com/itchyshin/GLLVModels.jl/blob/main/CHANGELOG.md),
including the generalized prior table. The supported routes are distinct:
Binomial covariate models accept Normal or Student-t coefficient priors and an
optional ridge penalty for the full loading matrix; Gaussian intercept-only
models accept a Gamma prior for the residual standard deviation; and the
explicit Gaussian source model accepts Normal or Student-t mean-coefficient
priors plus Gamma priors for eligible source-specific unique standard
deviations (`Psi`). These rules do not imply support for every combination.
Unsupported target and model combinations are refused explicitly. This release
does not claim complete numerical parity with the R bridge; see the current
parity ledger and its open items. The [prior-table reference](priors.md#prior-table)
documents the source-specific `Psi` route and its limits.

### Changed
- **IN (refs #1144), behaviour change:** `confint`, `profile_ci` and `bootstrap_ci` on a Gaussian fit made
  without a mask throw an `ArgumentError` for `missing`, NaN or Inf in `y` (they returned all-NaN
  intervals). Masked fits are unchanged. No signature change.
- **IN (#1190):** a formula covariate holding `missing` is an `ArgumentError` naming the column and
  the first site (it was `KeyError: key missing not found`); a column used only inside a function,
  such as `coalesce(x, 0.0)`, is left to that function.
- **IN (#1286):** every refusal in the temporal parser and the three marker
  constructors names the marker the user called (`temporal_indep()`,
  `temporal_dep()` or `temporal_latent()`) instead of `temporal_latent()`:
  the four messages that named it directly (complete Gaussian response,
  `0 + trait | series` form, trait-intercept block, three-trait rule) and the
  default closing "See ..." line of all the others. The `temporal_latent()`
  text is unchanged byte for byte, and the same inputs are refused. Message
  only. Still naming `temporal_latent()`: the rank-one check (only
  `temporal_latent()` reaches it), the `predict(newdata)` and iid-inference
  refusals in `src/temporal_methods.jl`, and the default closing line of the
  post-fit helper refusals there (`forecast_temporal`, `bootstrap_temporal`,
  `profile_temporal`, `compare_temporal`). Differs from gllvmTMB until its
  issue 1812 lands.
- **CHANGED (returned values):** the AGHQ fitters keep the Laplace fit when the quadrature
  run never produced an AGHQ estimate. A usable run that never left its start and did not
  converge (all seven AGHQ fitters), and for `fit_ordinal_gllvm_pertrait_aghq` also a run
  that moved but stopped on `:adaptation_failed` or `:optimizer_failed` while the Laplace
  fit converged, now return the Laplace fit with `integration.actual = :laplace` and
  `integration.reason` set to the run's stop reason, plus one warning. Before, they returned
  an unconverged AGHQ-typed fit. `loglik`, `integration.*` and the applicable post-fit
  routes change for such fits; `fit.converged` is the Laplace fit's flag. The ordinal
  rule is asymmetric (siblings still keep a moved point) and rests on one fixture. See the
  Unreleased entry in `CHANGELOG.md` for the full list.
- **IN (#1107):** `fit_gaussian_gllvm`, `fit_gllvm(Normal())`, and
  `fit_gaussian_pervar_gllvm` derive an observation mask from `missing` in `Y`
  and emit one `@info` (`maxlog=1`). An explicit mask does not. A `missing`
  cell marked observed is an `ArgumentError`. Complete data is unchanged.
  Structured Gaussian routes that already refuse a mask still refuse.
  Variational fitters derive their mask the same way (#1108, in the repository CHANGELOG).
- **IN (refs #1107, #1108), behaviour change:** a NaN, `missing` or Inf in a
  covariate array is an `ArgumentError` naming the fitter, the array and the first
  entry on `fit_rrr_gllvm`, `fit_constrained_gllvm`, the `*_cov` and grouped-covariate
  fitters, `fit_gllvm_speciescov`, `fit_fourthcorner_gllvm`, `fit_multinomial_gllvm`, the per-trait ordinal
  covariate fitter and the formula routes that reach them. They used to return
  `loglik = -Inf` with `converged = false` and no message. Where `mask` is accepted,
  only entries at observed response cells are checked.
- **Development:** ordinary Gaussian, Poisson Laplace, shared-r NB2 Laplace,
  and the default per-trait NB2 formula route accept direct outer-optimizer
  selection with `:lbfgs`, `:bfgs`, or configured Optim methods. The default
  preserves historical behavior; `optimizer_info(fit)` reports executed
  stages. Explicit selection is refused for unsupported nested routes and
  profile/bootstrap refits that do not yet forward the solver.
- **IN (refs #1107, #1108), behaviour change:** NaN or Inf at an observed cell of `Y` is
  an `ArgumentError` naming the fitter and the cell on `fit_gaussian_gllvm`,
  `fit_dep_gllvm` and `fit_gllvm(Normal())`. At `K = p` they returned `loglik = NaN`
  with `converged = false` and no message. Use `missing` or `mask = false` for
  unobserved cells.
- **CHANGED (default, breaking):** `DeltaLogNormal()` / `DeltaGamma()`
  (`fit_delta_lognormal_gllvm` / `fit_delta_gamma_gllvm`, and `fit_gllvm`)
  default to `disp_group = :species`, one dispersion per trait, matching R
  gllvmTMB's per-trait `log_sigma_lognormal_delta` / `log_phi_gamma_delta`;
  these replace one scalar shared across all traits. Existing delta fits that
  omitted `disp_group` will see `fit.σ` / `fit.α` change from a scalar to a
  length-`p` vector; pass `disp_group = :shared` to keep the previous
  behaviour.
- **CHANGED:** the package and module are now named `GLLVModels`; the public
  fitting API remains unchanged. After the rename, `using GLLVM` cannot resolve
  a package. Once `GLLVModels` is loaded, `GLLVModels.GLLVM` is only a temporary
  qualified alias; it does not provide import compatibility and is deprecated.
- **IN, behaviour change:** `spde_fem` throws an `ArgumentError` naming any mesh
  node that belongs to no triangle (what a duplicated input point becomes in
  `spde_mesh_delaunay`). Such a node has zero lumped mass; the fit used to return
  `loglik = -Inf` with `converged = false` and no message. Meshes where every node is in a
  triangle are unchanged.
- **Development:** fixed Gaussian source fits accept a complete mean design `X`.
  Explicit-source wide/long formulas expose trait intercepts, shared slopes,
  categorical contrasts and interactions. Fits retain the copied design, response
  shape and coefficient labels. No R source-grammar, bridge, random-slope or
  calibrated-uncertainty claim is implied.
- **IN (refs #730), behaviour change:** a NaN or Inf in `y` is an `ArgumentError`
  naming the fitter and the offending indices on `fit_phylo_gaussian`,
  `fit_spde_gaussian` and `fit_relaxed_clock`. These fitters take no `mask` or `missing`;
  they used to return `loglik = -Inf` (or an all-NaN fit) with `converged = false` and no
  message. Finite data is unchanged.
- **Development:** per-trait Gaussian fitting accepts an explicit fixed residual
  SD and estimates unique variances within that constraint. Results retain unique
  and total diagonal variances; existing defaults and parameter counts are unchanged.
  The `pervar=true` Gaussian formula route preserves trait intercepts,
  zero-mean designs, shared slopes and categorical contrasts. Bridge and interval
  parity are not established. AGHQ requests on the fixed-residual unique model
  retain exact Gaussian/Laplace with warning and provenance; `k=1` is quiet.
  Plain heteroscedastic AGHQ remains unimplemented and is labeled separately.
- **PARTIAL:** `SourceCovariance` and `fit_gaussian_sources` fit fixed Gaussian
  covariance among source groups. Targeted tests and six retained public-R
  comparisons pass; bridge support and calibrated uncertainty remain
  unverified. The unique-variance comparison has nearly singular curvature.
- Exact Gaussian fits and Wald/profile intervals handle an empty fixed-effect
  design. Failed profile refits cannot supply finite bounds without a finite
  likelihood crossing.
- Formula fits validate every supplied site-table column before response access,
  including intercept-only fits. Empty tables remain valid without covariates.
  The original NB2 wide/long formula model matches its native fit; broader
  interface qualification remains incomplete.
- **EXPERIMENTAL:** ordinary NB2 evaluates its density directly
  from the mean and uses an overflow-safe observed curvature. The original
  paired fit, scalar derivatives and required NB2/truncated-NB2 runner pass.
  Broader recovery, full package checks and independent review remain pending.
- Student-t fitting rejects infinite fixed degrees of freedom before reading
  responses, for scalar and per-trait inputs. Finite positive fixed values and
  the estimated-df route are unchanged.
- **EXPERIMENTAL:** grouped Tweedie distinguishes fixed common,
  shared estimated and per-species estimated power; `TweediePerTraitPowerFit`
  stores the latter. Student fits record whether degrees of freedom were estimated
  so information-criterion parameter counts are correct. These changes do not
  establish full parity: the recorded Student-t R comparison still does not
  converge reliably, and broader qualification remains pending.
- Branch-RE uses an equivalent dense marginal fallback when the auxiliary sparse
  precision is numerically unsafe. This preserves valid marginal models without
  a ridge, at a possible O(p²) memory cost reported by a warning.
- **CHANGED:** Gamma's Laplace **log-determinant now uses the observed
  conditional curvature** `α·y/μ`, matching TMB and therefore `gllvmTMB`.
  It previously used the Fisher (expected) weight, the constant `α`, which is
  exactly the *expectation* of the correct one. **This moves reported `loglik`
  values for Gamma fits**, and anything derived from the Hessian such as Wald
  standard errors; point estimates move very little, because the conditional
  mode is determined by the score, which is unaffected. Measured against
  numerical quadrature the observed curvature is closer **12/12** seeds, with
  20–60× smaller error. `hessian = :fisher` restores the previous behaviour.

  This was **instance 8** of a Fisher-vs-observed fault class and the
  worst-placed one: `fit_gllvm(Y; family = Gamma())` reaches it, because Gamma
  is deliberately excluded from the `disp_group = :species` auto-coercion that
  shields the other dispersion families.

  **Per-family, not a global switch.** `_default_hessian` still falls back to
  `:fisher` for families without a family-specific override; several routes
  override that default to `:observed` (including Binomial/cloglog since
  2026-09-01). See `docs/design/capability-status.md` § *Laplace curvature*
  for the family-by-family table and which rows still differ from `gllvmTMB`
  by decision (e.g. GP-1).

### Fixed
- **FIX:** the Gaussian profile likelihood (`gaussian_profile_nll`, `profile_recover`)
  no longer throws a `DomainError` when a large unabsorbed mean makes the Woodbury
  quadratic cancel; it uses the nonnegative form `(r - Lz)'D^-1(r - Lz) + z'z`. Values
  match the old form to about 1e-16 where that was accurate. The GLS branch
  (`profile_beta = true`) is unchanged.
- **FIX:** the README Poisson optimizer example defines the count matrix `Y`
  (#1007). The `:bfgs` / `:lbfgs` block used an undefined `Y` and raised
  `UndefVarError` in a fresh session. The confidence-interval block is also
  self-contained. No fitter change.
- **FIX:** three fitters no longer report `converged = true` off an optimum
  (refs #754, #753, #781). `fit_branch_re` requires a small Nelder–Mead
  simplex in parameter space and records `sigma2_boundary` when `σ²` or
  `σ²_eps` is at or below `1e-8 * var(y)`; constant or non-finite `y` raise
  `ArgumentError` naming the data.   `em_fit_phylo` and
  `em_fit_phylo_squarem` record `sigma_eps_boundary` when the M-step
  clamps `σ_eps²` to `1e-8 * mean(y.^2)` and then leave `converged` false.
  Both floors are fractions of the data scale; SQUAREM's main path
  carries the clamp flag. `fit_zinb_gllvm_cov(iterations = 0)` evaluates
  the start only, returns `converged = false`, and rejects a non-finite
  `θ_init`. None of these checks use an absolute gradient or objective
  tolerance. #752 (xlv constrained refit) is a sibling, not this change.
- **FIX:** every non-Gaussian **Wald** standard error was wrong. The
  observed-information finite-difference Hessian (`_fd_hessian`, backing
  `confint(fit, Y; method=:wald)` and `_family_wald` for Poisson / Binomial / NB /
  Beta / Gamma / Tweedie / two-part / SPDE-latent / structural CIs) wrote `2f0`. Julia lexes it as the Float32 literal `2.0f0`, not `2 * f0`, so the diagonal
  second difference dropped the centre value and exploded with the objective's
  large constant, collapsing `inv(H)` to standard errors ~1e-6. Off-diagonals and
  the profile/bootstrap routes were unaffected. Added `test/test_fd_hessian.jl`
  pinning the Hessian to a known analytic value (the existing CI tests only
  checked structure / `pd_hessian`, never SE magnitude, so the bug was invisible).

### Engine
- **IN:** profile-likelihood hardening for admitted LV-effect routes:
  `profile_ci`, non-Gaussian `confint(...; method=:profile)`, and
  `confint_lv_effects(...; method=:profile)` now expose bounded refit/profile
  controls. `confint_lv_effects` also accepts `profile_indices` to profile
  selected entries of `vec(B_lv)` without running the whole trait-effect matrix.
- **IN:** phylogenetic GLM (`fit_phylo_glm` / `PhyloGLMFit`), a per-species
  phylogenetic random intercept for the non-Gaussian families (Poisson / NB /
  Binomial) via an augmented-state joint Laplace over the sparse phylogenetic
  precision.
- **IN:** zero-inflated binomial (`fit_zib_gllvm` / `ZIBFit`), with Wald /
  profile / bootstrap confidence intervals.
- **IN:** negative-binomial type-1 (NB1, linear variance `Var = μ(1+φ)`;
  `fit_nb1_gllvm`).

### Documentation
- **IN:** pkgdown-style documentation site (DocumenterVitepress), dropdown
  navbar, full-text search, light/dark mode; homepage mirrors `gllvmTMB`'s with
  a Julia flavour.

### Quality & infrastructure
- **IN:** `Pkg.test()` adopted as the full-suite command; Aqua (package
  hygiene) and JET (type-stability of the O(p) kernels) run in CI.
- **IN:** isolated RCall.jl parity scaffold (`test/parity/`, opt-in) for
  checking agreement against R `gllvmTMB`.

### Broad capability build-out (2026-06-07)

Broad gllvmTMB-targeted capability build-out (2026-06-07). The full entry is in the
[root `CHANGELOG.md`](https://github.com/itchyshin/GLLVModels.jl/blob/main/CHANGELOG.md).

## GLLVModels.jl v0.2.0

A large expansion from the v0.1.0 Gaussian-only pilot to a broad, gllvmTMB-class
package; every numerical addition is gated by deterministic tests.

### Response families
- **IN:** broad one-part GLM family set via a Laplace marginal, Poisson, negative binomial
  (NB2), Binomial / Bernoulli, Beta, Gamma, Exponential, Ordinal, and Tweedie
  (compound Poisson–Gamma, `fit_tweedie_gllvm`).
- **IN:** two-part / mixture families, Delta-lognormal, Delta-Gamma,
  Hurdle-Poisson, Hurdle-NB, beta-hurdle (`fit_beta_hurdle_gllvm`), ordered-beta
  (`fit_ordered_beta_gllvm`), ZIP, and ZINB.
- **IN:** links, identity, log, logit, probit, cloglog.

### Estimators & inference
- **IN:** a variational (VA / ELBO) estimator alongside Laplace
  (`fit_*_gllvm_va`), with analytic inner gradients and envelope-theorem outer
  gradients for the Gauss–Hermite families, and **VA-based standard errors**
  (`confint(...; objective=:va)`).
- **IN:** confidence-interval routes, Wald, profile likelihood, and parametric
  bootstrap, for the GLM and two-part families via `confint(fit, Y; method=…)`,
  plus a tidy `coef_table`; public bridge promotion remains status-tracked by
  family/structure. Faster profile CIs use false-position on `√D`.

### Structure, covariates, ordination
- **PARTIAL:** predictor-informed latent-score means for the ordinary unit-tier
  path, with `fit_gaussian_gllvm(...; X_lv=...)`,
  `fit_poisson_gllvm(...; X_lv=...)`, `fit_nb_gllvm(...; X_lv=...)`,
  `fit_gamma_gllvm(...; X_lv=...)`, `fit_beta_gllvm(...; X_lv=...)`,
  `fit_binomial_gllvm(...; X_lv=...)`, and
  `fit_ordinal_gllvm(...; X_lv=...)` for complete-response Gaussian, Poisson
  (log link), shared-dispersion NB2, shared-shape Gamma, shared-precision Beta,
  binomial logit/probit/cloglog, and shared-cutpoint Ordinal logit point fits.
  `getLV(...;
  component=:mean/:innovation/:total)` reports score decompositions, while
  `extract_lv_effects()` reports the rotation-stable induced trait effect
  `B_lv = Λ * alpha_lv'` by default and the rotation-dependent CLV-style
  `alpha_lv` table with `type=:axis_effect`. `confint_lv_effects()` supplies
  uncertainty for `B_lv`, not for `alpha_lv`. Response masks, simultaneous
  fixed-effect `X`, raw axis-effect SEs, per-trait ordinal bridge parity,
  W-tier, phylogenetic/source-specific extensions, and R-package row promotion
  remain gated.
- **IN:** fixed-zero shared covariate coefficients for Gaussian (`β_fixed`) and
  non-Gaussian (`γ_fixed`) fixed-effect-X fits, plus bridge status fields for
  `gllvmTMB`'s `Xcoef_fixed` contract.
- **IN:** environmental covariates, shared-`γ` (`fit_gllvm_cov`) and
  species-specific `B` (`fit_gllvm_speciescov`); fourth-corner trait–environment
  interactions (`fit_fourthcorner_gllvm`); fixed community row effects
  (`fit_roweffect_gllvm`); quadratic response (`fit_quadratic_gllvm`).
- **IN:** the ordination trio, unconstrained, concurrent (`num.lv.c`,
  `fit_concurrent_gllvm`), and constrained / RRR (`num.RR`, `fit_rrr_gllvm`);
  `ordination` / `ordiplot` / `select_lv` post-fit helpers.

### Spatial & missing data
- **IN:** SPDE / Matérn-GMRF spatial field (Lindgren–Rue–Lindström 2011), including
  `fit_spde_gaussian` and the SPDE field as a latent variable inside the
  non-Gaussian GLLVM (`fit_spde_latent_gllvm`), with kriging prediction
  (`predict_spatial`) and auto-meshing (`spde_mesh_grid` / `spde_mesh_delaunay`).
- **IN:** NA handling in the Laplace core (`marginal_loglik_laplace(...; mask)`),
  with `observed_mask(Y)` and `missing` support in the GLM fitters.

### Interface
- **IN:** the `@formula` / `gllvm(...)` front-end (continuous fixed effects, wide
  + long input) and an R interface scaffold (`r/gllvmjl.R`, via JuliaConnectoR).

## GLLVModels.jl v0.1.0

- **IN:** Gaussian + phylogenetic GLLVM engine, closed-form marginal
  likelihood, PPCA / EM initialisation, multiple phylogenetic representations
  (sparse precision, Felsenstein contrasts, edge-incidence) agreeing to machine
  precision.
- **IN:** Wald / profile-likelihood / parametric-bootstrap confidence
  intervals, including derived quantities (Σ_y entries, communality,
  cross-trait correlation, phylogenetic signal).
- **IN:** ~340× median per-fit speedup over R `gllvmTMB` on the Gaussian
  benchmark grid, reproducing estimates and likelihoods to machine precision.
  *(Correction appended 2026-08-25, the entry is left as originally published
  rather than rewritten. "Machine precision" overstates it: the measured
  worst case across that grid is `|Δ logLik| = 2.343e-07` and `Σ_y` relative
  Frobenius `4.424e-05`, i.e. agreement to at least six significant digits, not
  to ~2.2e-16. The `~340×` figure is also specific to the single-σ² Gaussian
  closed-form path and does NOT generalise: measured non-Gaussian speedups
  include truncated_poisson ≈2.2× and Gamma ≈1.6×.)*
