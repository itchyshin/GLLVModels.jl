# GLLVModels.jl Agent Instructions

`GLLVModels.jl` is a Julia implementation of the Gaussian + phylogenetic
Generalised Linear Latent Variable Model, built as a Julia companion to R's
`gllvmTMB` engine (Core070 ledger accounting ≠ true parity; see
`docs/src/gllvmtmb-parity.md`).

## Project identity

- Status: v0.3.0 development / integration tree — broad Gaussian, non-Gaussian,
  missing-data, structural-dependence, and bridge capability is present, but
  release/tag signoff remains gated by the issue ledger, R bridge parity, docs,
  and Rose audit.
- Headline result: median 265.1× (range 161–698×) on the published Gaussian
  closed-form profile grid over R/`gllvmTMB`, with log-likelihoods and point
  estimates agreeing to at least six significant digits on that grid (worst case
  `|Δ logLik| = 2.343e-07`, not ~2.2e-16 machine precision).
- Phylogenetic representations: sparse (CHOLMOD), contrasts, edge-incidence;
  all return identical log-likelihoods to ≤1e-13 on cross-check cells (internal
  equivalence, not an R↔Julia parity claim).
- Next milestone: finish-gap hardening for the R-Julia twin: reconcile #95/#94,
  keep runtime fixes (#91/#92/#96 and gradient defaults) accuracy-anchored, wire
  verified O(p) sparse-phylo gradients, validate the R bridge, and keep the
  public capability matrix honest.
- Reference design: `~/.claude/plans/users-z3437171-downloads-gllvm-jl-rocke-mighty-sundae.md`
  is the canonical roadmap.

## Design rules

1. Do not add a new response family without an ADEMP simulation-recovery
   test that exercises the new likelihood.
2. Do not add an exported function without a docstring (DocStringExtensions
   conventions).
3. Do not change a user-facing API without updating tutorials, reference
   docs, README, and tests **in the same PR**.
4. Do not change likelihood parameterisation without updating the
   corresponding math doc under `docs/dev-log/decisions/`.
5. Do not silently widen test tolerances. If a test breaks, fix the cause,
   not the tolerance.
6. Keep commits surgical: one concern per commit. Engineering changes,
   cosmetic renames, and chores stay in separate commits.
7. Every meaningful change updates `docs/dev-log/check-log.md`.
8. Every completed task closes with an after-task report under
   `docs/dev-log/after-task/YYYY-MM-DD-*.md` (Definition of Done below).
9. If code is ported from `gllvmTMB`, the comparison bench repo, or any
   external source, document provenance in `docs/dev-log/decisions/` or
   `inst/COPYRIGHTS` before treating the change as complete.

## Convention-change cascade

If a syntax change, argument rename, formula-grammar change, or extractor
rename ships, the same PR must atomically update: (a) docstrings, (b)
Documenter tutorials and reference pages, (c) tests, (d) README.md,
(e) any roadmap or status table referencing the old name. Partial cascades
are blockers at the Rose pre-publish gate.

## Standard commands

```sh
julia --project=. -e 'using Pkg; Pkg.test()' # full suite incl. Aqua/JET (what CI runs)
julia --project=. test/runtests.jl          # quick core suite (skips quality tools)
julia --project=docs docs/make.jl           # local Documenter build
gh run list --limit 3                       # confirm CI state
git status; git rev-parse --short HEAD      # evidence-first state check
```

## Standing review roles

These names are shorthand for recurring review perspectives. They do not run
continuously; the orchestrator launches them only for bounded tasks. Use the
canonical names in status updates; do not rename them.

| Name | Role | Owns / leads |
| --- | --- | --- |
| **Ada** | Orchestrator and maintainer voice | Phase planning, after-task review, final consistency audit |
| **Boole** | Julia formula and macro grammar | `StatsModels.jl` integration, `@formula`, user-facing API syntax |
| **Gauss** | Julia numerical engine | CHOLMOD, SparseArrays, ForwardDiff stability, Takahashi selected-inverse, `src/likelihood*.jl`, `src/sparse_phy*.jl` |
| **Noether** | Symbolic ↔ Julia API ↔ math kernel consistency | Closed-form Gaussian and (Phase 3) Laplace cross-layer correctness |
| **Darwin** | Ecology / evolution audience | Tutorial framing, applied use cases, phylogenetic signal interpretation |
| **Florence** | Scientific figure editor | CairoMakie.jl figures, Confidence Eye contract port |
| **Fisher** | Statistical inference | Profile / Wald / bootstrap CIs, identifiability, validation against R |
| **Pat** | Applied PhD-student tester | Quickstart readability, error messages, tutorial accessibility |
| **Jason** | Julia ecosystem scout | MixedModels.jl, Turing.jl, Phylo.jl, Distributions.jl — idioms and packages to reuse |
| **Curie** | Simulation and recovery testing | ADEMP recovery tests via `Test.jl` + `StableRNGs`, edge and malformed cases |
| **Emmy** | Julia package architecture | Multiple dispatch, types, exports, `Project.toml`, Aqua.jl, JET.jl |
| **Grace** | Julia CI and reproducibility | GitHub Actions matrix, Documenter.jl deploy, Pkg.jl registry hygiene |
| **Rose** ★ | Systems auditor | Pre-publish gate, claim-vs-evidence audit, README/CLAUDE.md drift detection — **the most important guardrail** |
| **Shannon** | Cross-team coordination | Branches, PRs, after-task coverage, file-overlap and lane checks |
| **Karpinski** | Julia-specialist | Type stability, dispatch, performance, sparse linalg, AD backends; `@code_warntype`, JET, Allocs.jl |
| **Hopper** | R↔Julia translator | API equivalence, idiom mapping, `gllvmTMB`↔`GLLVM.jl` parity tests via RCall.jl |

Full responsibility detail lives in §2 of the reference plan.

## Phase state snapshot

- **Local GLLVM API parity closeout (2026-12-30).** The strict inventory has 1,440 scoped records for all 284 pinned keys. The paired guides and figure checks passed, and the local sites rendered 39 Julia and 369 R pages. The package and core suites reproduced the same seven main-baseline failures. See docs/dev-log/after-task/2026-12-30-gllvm-api-parity-local-closeout.md.

- **Nested Poisson quadrature profiles (2026-12-29, local API parity lane).** The saved draft admits ordinary wide and long rank-one nested Poisson formulas and passed 206 focused checks. The strict inventory has evidence on all 284 keys. Mandatory integrated checks use the frozen source pair. See docs/dev-log/after-task/2026-12-29-nested-poisson-aghq-profile.md.
- **Fitted spatial range drawings (2026-12-29, local API parity lane).** Both #2110 plotting calls draw with equal axes. All 74 focused checks passed, and four SVGs match the pinned R geometry within 3.67e-15 after dividing by the fitted range. See docs/dev-log/after-task/2026-12-29-isotropic-spatial-drawing.md.
- **Diagonal Gaussian slope formula and report (2026-12-29, local API parity lane).** The preserved #2310 fitter and the ordinary wide and long formula routes passed 822 focused checks. The SD and variance reports match pinned R, including the uncalibrated display. See docs/dev-log/after-task/2026-12-29-diagonal-gaussian-slope-report.md.
- **Covariance plot rendering (2026-12-29, local API parity lane).** The approved #2190 continuation supports SVG on all three public plot calls. All 887 focused checks passed, and five SVG modes match the pinned R marks. #2110 retains its drawing hold. See docs/dev-log/after-task/2026-12-29-covariance-plot-renderer.md.
- **Ridge-path display integration (2026-12-29, local API parity lane).** Shinichi approved the exact #2185 patch. All 326 Julia display and fit checks passed and the two R printers returned identical text. The strict inventory has eight assigned keys left. See docs/dev-log/after-task/2026-12-29-ridge-display-owner-integration.md.
- **Poisson quadrature guide replay (2026-12-29, local API parity lane).** Published wide and long fitting and simulation examples ran in pinned R, the R naming candidate and Julia without R on its path. Seeded reports match 1,950 counts and 30 masks after matching marginal unit order. See docs/dev-log/after-task/2026-12-29-poisson-aghq-simulation-guide.md.
- **Poisson quadrature simulation (2026-12-29, local API parity lane).** Ordinary simulate matches 1,950 seeded R counts and 30 masked positions for conditional and marginal draws on saved wide and long fits. See docs/dev-log/after-task/2026-12-29-poisson-aghq-seeded-simulation.md.
- **Poisson quadrature covariance (2026-12-29, local API parity lane).** Ordinary vcov reads the marginal fixed-effect block from the saved fit. Both R builds and 38 focused Julia checks passed on named complete and masked fits. See docs/dev-log/after-task/2026-12-29-poisson-aghq-vcov.md.
- **Final Julia test receipt preflight (2026-12-29, local API parity lane).** The final runbook now checks completed package and core test receipts before classifying baseline assertions. Eight controls passed on archived and deliberately altered transcripts. See docs/dev-log/after-task/2026-12-29-final-test-terminal-preflight.md.
- **Wide and long Gaussian shared slope (2026-12-29, local API parity lane).** The guide now shows both data layouts in Julia and R. The exact clean examples agree on 160 measured outcomes, 155 residual degrees of freedom and the common slope. See docs/dev-log/after-task/2026-12-29-gaussian-wide-shared-slope-guide.md.
- **Poisson quadrature fixed profiles (2026-12-29, local API parity lane).** Ordinary profile intervals now use the saved Poisson quadrature mask. Both pinned R builds and a separate dense likelihood check the fixed intercept. See docs/dev-log/after-task/2026-12-29-poisson-aghq-fixed-profile.md.
- **Poisson quadrature Wald inference (2026-12-29, local API parity lane).** Ordinary confint and standard_errors use the stored measured responses and quadrature information. Both pinned R builds match the 33 focused Julia checks, including deferred Wald intervals. See docs/dev-log/after-task/2026-12-29-poisson-aghq-wald.md.
- **Poisson quadrature training predictions (2026-12-29, local API parity lane).** Ordinary fitted and predict use the saved grid on both layouts. Both R builds and 80 focused Julia checks passed, including link and response reports for unmeasured positions. See docs/dev-log/after-task/2026-12-29-poisson-aghq-fitted.md.
- **Poisson quadrature formulas (2026-12-29, local API parity lane).** The ordinary wide responses formula now accepts explicit Poisson quadrature and matches the long formula. Both R builds and the 32 focused Julia checks passed, including masked prediction positions and default Laplace. See docs/dev-log/after-task/2026-12-29-poisson-aghq-formulas.md.
- **Poisson quadrature criteria (2026-12-29, local API parity lane).** Ordinary nobs, dof_residual and bic use the saved measured cells on the checked fits. Both R builds and 23 Julia checks passed. See docs/dev-log/after-task/2026-12-29-poisson-aghq-criteria.md.
- **Poisson quadrature ordination (2026-12-29, local API parity lane).** Ordinary extract_ordination reports fitted unit scores and response loadings. Both R builds and 51 Julia checks passed, including conditional predictor reconstruction. See docs/dev-log/after-task/2026-12-29-poisson-aghq-ordination.md.
- **Poisson quadrature point scores (2026-12-29, local API parity lane).** Ordinary getLV and extract_latent_scores read saved unrotated unit modes. Both R builds and 27 Julia checks passed, including the zero mode for an unmeasured retained unit. See docs/dev-log/after-task/2026-12-29-poisson-aghq-latent-scores.md.
- **Repeated hurdle guide layouts (2026-12-29, local API parity lane).** A checked reshape from long data preserves measurements and fold labels. Both R builds and the paired Julia run match the 198 observed outcomes and fold scores. See docs/dev-log/after-task/2026-12-29-hurdle-repeated-long-layout.md.
- **Poisson quadrature rootograms (2026-12-29, local API parity lane).** Conditional and marginal expected bins match independent probability calculations on complete and masked rank-one fits. Both R builds and 82 Julia checks passed. See docs/dev-log/after-task/2026-12-29-poisson-aghq-rootogram.md.
- **Poisson quadrature diagnostics (2026-12-29, local API parity lane).** Both R builds and 34 Julia checks verify conditional CDF bounds and Q–Q points under complete and retained missing responses. See docs/dev-log/after-task/2026-12-29-poisson-aghq-diagnostics.md.
- **Repeated COM-Poisson guide layouts (2026-12-29, local API parity lane).** The two-kernel example reshapes reversed long data by measurement and response before fitting the wide formula. Both R builds and 29 Julia checks preserve the 70 measured counts and whole-unit folds. See docs/dev-log/after-task/2026-12-29-compoisson-repeated-long-layout.md.
- **Named covariance comparison layouts (2026-12-29, local API parity lane).** Ordinary wide and retained long Gaussian unit-diagonal fits now report and compare covariance and correlation against reordered named references. Both R builds and the paired and package checks passed. See docs/dev-log/after-task/2026-12-29-covariance-comparison-layouts.md.
- **Zero-inflated empty cutpoint reports (2026-12-29, local API parity lane).** The explicit R-format table is verified for all six complete wide and long zero-inflated count examples. Both R builds and 281 Julia assertions passed. See docs/dev-log/after-task/2026-12-29-zi-empty-cutpoints.md.
- **Zero-inflated training frames (2026-12-29, local API parity lane).** Ordinary complete wide and long formulas report the measured counts and count-intercept terms. Long zero-inflated binomial accepts paired counts. Both R builds and 357 focused and neighboring Julia assertions passed. See docs/dev-log/after-task/2026-12-29-zi-training-frame.md.
- **Zero-inflated training designs (2026-12-29, local API parity lane).** Ordinary wide and long zero-inflated fits report their count-intercept designs, fitted cells and residual degrees of freedom. All 40 Julia assertions and both R runs passed. The native zero-trial row count is documented. See docs/dev-log/after-task/2026-12-29-zi-training-design.md.

- **Long Julia-engine Wald reports (2026-12-29, local API parity lane).** Complete retained long Gaussian fits now expose the Julia-engine Wald matrix while the native call retains fixed-effect rows. Both R JuliaCall builds and all 57 focused and neighboring Julia assertions passed. See docs/dev-log/after-task/2026-12-29-bridge-wald-reader-layouts.md.

- **Named Gaussian kernel report layouts (2026-12-29, local API parity lane).** The paired guide shows direct long and wide formulas for rank-two kernel covariance and signal. All 17 Julia assertions and both R runs passed. See docs/dev-log/after-task/2026-12-29-gaussian-kernel-reader-layouts.md.

- **Long Gaussian variance reports (2026-12-29, local API parity lane).** Retained complete long Gaussian unit-diagonal fits now supply their fitted response labels to residual split and communality. The public guide shows both layouts. All 24 focused and 46 neighboring Julia assertions passed. See docs/dev-log/after-task/2026-12-29-gaussian-variance-reader-layouts.md.

- **Local parity review revisions (2026-12-29, local API parity lane).** Separate Julia and R review refs now contain the current work with verified archive inputs and the original pinned R runtime. The final integrated revision still depends on the nine assigned keys. See docs/dev-log/after-task/2026-12-29-review-candidate-refresh.md.

- **Rendered parity examples (2026-12-29, local API parity lane).** The final local runbook now checks that highlighted examples match the frozen guide sources. The checker matched 652 retained code blocks on 19 pages and caught deleted and altered code in both renderers. See docs/dev-log/after-task/2026-12-29-parity-rendered-code-audit.md.

- **Gaussian coefficient profile and standard-error layouts (2026-12-29, local API parity lane).** Both layouts now appear in the guide. The three requested profiles and fixed-effect standard errors agree with the pinned R reference within 2.77e-7. See docs/dev-log/after-task/2026-12-29-gaussian-profile-reader-layouts.md.

- **Gaussian covariance and loading report layouts (2026-12-29, local API parity lane).** The guide shows direct long covariance and the keyed Julia reshaping needed for named rotation and loading constraints. Both R builds and all 11 Julia checks passed. See docs/dev-log/after-task/2026-12-29-gaussian-loadings-reader-layouts.md.

- **Gaussian fitted design and frame layouts (2026-12-29, local API parity lane).** The guide compares both layouts by fitted cell identity. The original 180 observations and 173 residual degrees of freedom agree. See docs/dev-log/after-task/2026-12-29-gaussian-frame-reader-layouts.md.

- **Long zero-inflated post-fit reports (2026-12-29, local API parity lane).** Ordinary long Julia fits retain named training grids for fresh predictions. The grouped example matches 1,080 pinned conditional draws at its original row order and verifies the training and fresh probabilities. See docs/dev-log/after-task/2026-12-29-zero-inflated-long-postfit.md.

- **Zero-inflated reader layouts (2026-12-29, local API parity lane).** The main guide now shows the three ordinary wide and long fits in both languages. The grouped Julia trial matrix is keyed by response and unit. See docs/dev-log/after-task/2026-12-29-zero-inflated-reader-layouts.md.

- **Variational summary and Wald layouts (2026-12-29, local API parity lane).** Paired Gaussian examples verify 700 summary measurements and the ordered masked-fit Wald intervals. The R labels follow each formula, and the Julia estimates and text are identical after reshaping. See docs/dev-log/after-task/2026-12-29-va-report-layouts.md.

- **Binomial variational layouts (2026-12-29, local API parity lane).** The grouped, rank-two binary and link-selection guides now show both layouts. The four fixtures verify original trial totals, missing cells and zero-trial positions. See docs/dev-log/after-task/2026-12-29-va-binomial-layouts.md.

- **NB1, Delta and ordinal variational layouts (2026-12-29, local API parity lane).** Paired long and wide reader examples preserve the fitted values and masks, including Delta absences and ordinal categories. See docs/dev-log/after-task/2026-12-29-va-mixed-layouts.md.

- **Student-t and Tweedie variational layouts (2026-12-29, local API parity lane).** The paired examples verify fixed and estimated family shape, retaining 1,671 and 1,391 measured cells, respectively. See docs/dev-log/after-task/2026-12-29-va-shape-layouts.md.

- **Zero-truncated count variational layouts (2026-12-29, local API parity lane).** Paired R formulas and Julia reshapes preserve the fitted count identities, missing masks and NB2 sizes on the checked rank-two examples. See docs/dev-log/after-task/2026-12-29-va-truncated-count-layouts.md.

- **Beta and beta-binomial variational layouts (2026-12-29, local API parity lane).** The guides pair both layouts and preserve seven precision estimates. The grouped R long example marks a zero-trial row missing under the include policy. The 1,320 measured groups keep their original successes and trial totals. See docs/dev-log/after-task/2026-12-29-va-beta-reader-long.md.

- **Gamma and NB2 variational layouts (2026-12-29, local API parity lane).** Both guides show the native R long formula and a keyed Julia reshape. The checked models preserve seven fitted shapes or sizes and distinguish measured zeros from missing counts. See docs/dev-log/after-task/2026-12-29-va-dispersions-reader-long.md.

- **Lognormal variational layouts (2026-12-29, local API parity lane).** Both R builds keep 1,080 positions and 1,071 measured outcomes in the two layouts. The keyed Julia reshape preserves the original-scale objective and score reports. See docs/dev-log/after-task/2026-12-29-lognormal-va-reader-long.md.

- **Gaussian variational layouts (2026-12-29, local API parity lane).** The rank-two Gaussian guide now pairs the native R long formula and the keyed Julia reshape with the original wide calls. Both R builds retained 1,080 positions and measured 1,071 outcomes. All ten focused Julia checks passed. See docs/dev-log/after-task/2026-12-29-gaussian-va-reader-long.md.

- **Poisson diagnostic layouts (2026-12-29, local API parity lane).** The ordinary diagnostic guide now shows the Q–Q and rootogram calls on both fitted layouts. The 400 keyed R residual CDF bounds agree to 7.05e-11 and all 40 observed bins agree. Julia passed eight focused checks. The guide explains the R draw ordering. See docs/dev-log/after-task/2026-12-29-poisson-diagnostics-layouts.md.

- **Poisson variational reader pair (2026-12-29).** The rank-two tutorial now shows both R layouts and a keyed Julia pivot. The 1,050 retained positions and 1,041 measured cells agree, and the exact Julia blocks pass nine checks. See `docs/dev-log/after-task/2026-12-29-poisson-va-reader-long.md`.

- **Held anisotropy drawing reference (2026-12-29).** The exact #2110 draft passed 26 checks on two Gaussian spatial fits. Both R builds draw identical circles with equal axes. The Julia geometry matches after scaling by the fitted radius. Drawing and default behavior stay with #2110 under D-394. See `docs/dev-log/after-task/2026-12-29-anisotropy-drawing.md`.

- **Covariance plot drawing reference (2026-12-29).** #2190 passes 69 owner row tests and 15 fixture checks. Both R builds produce identical layers and plots. The forest endpoints and the Fisher-scale ribbon endpoints differ as expected. Julia drawing remains with #2190. See `docs/dev-log/after-task/2026-12-29-covariance-plot-drawing.md`.

- **AGHQ profile public admission (2026-12-29).** Both R builds accept ordinary wide and long nested Poisson formulas on the 165-cell fixture. The live Julia long formula reaches ordinary loadings-only AGHQ and the quoted wide formula refuses the AGHQ keyword. The nested formula and fitted boundary behavior remain in the owner draft. See `docs/dev-log/after-task/2026-12-29-aghq-public-admission.md`.

- **Final verification preparation (2026-12-29).** The local runbook specifies the separate package and core commands, both tutorials and site builds, and exact source and environment receipts. The rendered navigation check uses the generated Documenter configuration. See `docs/dev-log/after-task/2026-12-29-final-verification-preflight.md`.

- **Isolated random-slope owner replay (2026-12-29).** #2065 reproduces two recovery failures at its exact head. A dense profiled likelihood reproduces both fits. The pinned R slope intervals agree within 7.35e-6, while the ordinary Julia formula and report stay with the owner. See `docs/dev-log/after-task/2026-12-29-slope-owner-diagnostic.md`.

- **Masked Gaussian formula companion (2026-12-29).** Both R layouts match on 160 measured cells, and the exact Julia long replay passes 12 checks. The local HTML preview verifies the new R formula and reciprocal Gaussian guide links. See `docs/dev-log/after-task/2026-12-29-masked-gaussian-reader-width.md`.

- **NB2 variational fixed-effect Wald (2026-12-29).** All 42 paired checks passed across complete rank one and retained ranks one and two. Shared fitted-state covariance agrees to 3.01e-9. Both installed R builds reproduced the same tables. See `docs/dev-log/after-task/2026-12-29-nb2-va-wald.md`.

- **Current-source Gaussian parity checks (2026-12-29).** The default, profile retention, named covariance and variance-share replay passed 179 Julia assertions. Both installed R builds returned identical reference reports. See `docs/dev-log/after-task/2026-12-29-g8-current-gaussian-sentinels.md`.

- **Exact main replay and response metadata guide (2026-12-29).** Exact main and the current parity source reproduce seven identical known numerical failures. The updated upstream phylo fixture passes 74 checks on main. The paired response-metadata guide passes nine Julia checks and both pinned R builds on 96 cells. See `docs/dev-log/after-task/2026-12-29-current-main-closeout.md`.

- **Gaussian response-coefficient model criteria (2026-12-29, local candidate).** Ordinary AIC, BIC and residual degrees of freedom matched 12 pinned fits. All 84 checks passed. See `docs/dev-log/after-task/2026-12-29-response-coefficient-information.md`.

- **Gaussian response-coefficient fixed Wald (2026-12-29, local candidate).** The ordinary interval method passed 110 pinned and ten native checks. The exact guide agrees within 5.22e-9. See `docs/dev-log/after-task/2026-12-29-response-coefficient-wald.md`.

- **Isolated Binomial mask owner replay (2026-12-29).** Exact #2194 passed 336 owner assertions and 232 existing pinned R comparisons. Nine focused checks on each source identify the current finite residuals and the patch’s positional mask. See `docs/dev-log/after-task/2026-12-29-native-binomial-mask-owner-replay.md`.

- **Isolated ridge display owner replay (2026-12-29).** Exact #2185 plus the candidate rank-zero guard passed 326 checks in a separate package copy. See `docs/dev-log/after-task/2026-12-29-ridge-display-owner-replay.md`.

- **Mixed-family R reader layouts (2026-12-29, local candidate).** Both pinned R builds converge on the revised 900-cell response-family example. Both layouts run in the local article and agree within 2.12e-9 on fitted responses. See `docs/dev-log/after-task/2026-12-29-r-mixed-reader-layouts.md`.

- **Binary reader layout companions (2026-12-29, local candidate).** Both rank-two Bernoulli formulas ran on 2,400 cells. Thirteen exact-source checks and the standalone render passed. See `docs/dev-log/after-task/2026-12-29-binary-reader-layouts.md`.

- **Released forwarding methods (2026-12-29, local candidate).** All 28 Julia migration checks passed and all 502 released exports remain available. Both pinned R builds checked the Gaussian scalar warning and equivalent replacement fit. See `docs/dev-log/after-task/2026-12-29-released-forwarders.md`.

- **Retained grouped-family fresh simulation (2026-12-29, local candidate).** Ordinary NB1, NB2, Gamma and Beta fresh draws passed 256 paired and eight package checks. The paired wide and long Beta guide matches within 2.11e-7. See `docs/dev-log/after-task/2026-12-29-retained-grouped-fresh-simulation.md`.

- **Retained grouped-family exact diagnostics (2026-12-29, local candidate).** Ordinary NB1, NB2, Gamma and Beta residual reports and Q–Q coordinates passed 408 paired checks. See `docs/dev-log/after-task/2026-12-29-retained-grouped-exact-rq.md`.

- **Retained long Poisson likelihood weights (2026-12-29, local candidate).** The ordinary formula aligns named or rowwise weights to the fitted grid. 110 live paired assertions passed. See `docs/dev-log/after-task/2026-12-29-retained-poisson-long-weights.md`.

- **Ordinary Gaussian seeded simulation (2026-12-29, local candidate).** Both layouts support the explicit native R simulation stream and rank reports. Eight matched fits passed 232 focused checks. See `docs/dev-log/after-task/2026-12-29-ordinary-gaussian-seeded.md`.

- **Retained grouped binomial diagnostics (2026-12-29, local candidate).** Ordinary exact residuals and Q–Q use each retained cell’s trial total. Four paired logit fits passed 232 checks. See `docs/dev-log/after-task/2026-12-29-retained-binomial-exact-rq.md`.

- **Retained Poisson exposures (2026-12-29, local candidate).** The ordinary wide and long routes keep exposures on the prediction grid and require fresh exposures on new rows. 84 pinned and 51 native assertions passed. See `docs/dev-log/after-task/2026-12-29-retained-poisson-offset.md`.

- **Post-snapshot revalidation (2026-12-29, local parity lane).** All 908 targeted Julia checks passed together with 3,059 inputs unchanged during the run. The 47 deltas since the frozen package suite have exact targeted receipts. R has one site-source delta with a verified standalone render. The failure classifier separates seven exact main matches from the archived ridge regression. After-task: `docs/dev-log/after-task/2026-12-29-integrated-delta-revalidation.md`.

- **Controlled matrix-to-formula migrations (2026-12-29, local parity lane).** Gaussian explicit BFGS with a designed shared slope and NB2 explicit shared dispersion with offset and mask passed 40 assertions. Four profile alias checks verify the released warning and complete forwarding result. The archived v0.3.0 and current matrix fits returned 434 identical saved values. After-task: `docs/dev-log/after-task/2026-12-29-qualified-matrix-migrations.md`.

- **Paired introductory and positive-response guides (2026-12-29, local parity lane).** The adjacent Gaussian examples and three positive-response pairs ran in both layouts, with 17 copied-guide Julia assertions, byte-identical R references and exact standalone renders. R commit `26b3a502` adds the verified 1,800-cell GBIF wide companion and labels the fitted variance boundary. After-task: `docs/dev-log/after-task/2026-12-29-gaussian-intro-layouts.md`.

- **Zero-mean Gaussian table formulas (2026-12-29, local parity lane).** Ordinary wide and long `gllvm` now fit free loadings at zero fixed means with a shared observation variance. Julia passed 25 focused and 87 neighboring checks. Both R builds matched all 720 keyed measurements, and the 10 exact Julia guide checks passed. After-task: `docs/dev-log/after-task/2026-12-29-working-fit-layouts.md`.

- **Gaussian relationship simulation (2026-12-29, local parity lane).** Paired conditional training and fresh draws and conditional simulation ranks passed 312 focused Julia checks on eight fits. The fitted marginal covariance agrees with pinned R. The marginal seed mapping differs. Both paired guide sessions ran. After-task: `docs/dev-log/after-task/2026-12-29-gaussian-source-simulation.md`.

- **API parity baseline refresh (2026-12-29, local candidate).** Exact Julia main `44c8331c2` and the live candidate reproduce all seven mapped failed expressions and values, with zero errors. The current package input comparison maps 40 changed or added files to prior receipt manifests. The pinned R archive and both ledger deletion controls passed. After-task: `docs/dev-log/after-task/2026-12-29-api-baseline-44c8331.md`.

- **Gaussian relationship residuals and Q–Q (2026-12-29, local candidate).** Eight complete wide and long R fits anchor the ordinary Julia exact Gaussian CDF report and Q–Q points. All 440 paired assertions passed. The copied guide matches 128 selected row positions and renders both figures. After-task: `docs/dev-log/after-task/2026-12-29-gaussian-source-diagnostics.md`.

- **Gaussian relationship training prediction SE (2026-12-29, local candidate).** Ordinary Julia uses the fitted fixed coefficient covariance for complete Gaussian phylogenetic and animal fits. Eight paired fits and 219 assertions passed. Maximum SE gap 1.61e-8. After-task: `docs/dev-log/after-task/2026-12-29-gaussian-source-training-se.md`.

- **R Poisson phylogenetic slope layouts (2026-12-29, local candidate).** Long and sparse wide fit calls match all 300 keyed predictions, likelihood, fixed coefficients and covariance in both R builds. The verified R guide renders both calls. Local R commit `ee567e4d`. After-task: `docs/dev-log/after-task/2026-12-29-r-poisson-slope-layouts.md`.

- **R prior-table layouts (2026-12-29, local candidate).** Three native R models match their wide and long companions on 152 keyed predictions, prior selections, fitted coefficients and decomposed objectives. The article and both no-SE companions are in the local R site with 382 verified inputs. R commit `cf1c596e`. After-task: `docs/dev-log/after-task/2026-12-29-r-prior-table-layouts.md`.

- **Poisson interval guide layouts (2026-12-29, local candidate).** The wide and long examples use ordinary retained formulas. The exact Julia replay passed 11 checks and both layouts completed all 40 bootstrap refits. Pinned R Wald and profile bounds agreed within 4.79e-8 and 6.43e-5. After-task: `docs/dev-log/after-task/2026-12-29-confidence-interval-layouts.md`.


- **Retained non-Gaussian training standard errors (2026-12-29, local candidate).** Ordinary `predict` and `fitted` report fixed-predictor errors on the checked Poisson, Bernoulli, grouped Binomial, NB1, NB2, Beta and Gamma fits. All 674 paired and native checks passed. The paired grouped Binomial guide matches 353 row keys and SEs within 6.88e-9. After-task: `docs/dev-log/after-task/2026-12-29-retained-response-prediction-se.md`.


- **Retained nonordinal cutpoint reports (2026-12-29, local candidate).** The ordinary R-format extractor returns typed empty reports for retained Binomial, NB1, NB2, Beta and Gamma. Fifteen native R fit comparisons passed, including an active Binomial loading ridge and matching residual degrees of freedom. After-task: `docs/dev-log/after-task/2026-12-29-retained-nonordinal-cutpoints.md`.


- **Wide Gaussian training standard errors (2026-12-29, local candidate).** Ordinary wide Gaussian `predict` and `fitted` expose fixed-predictor SEs. The R table follows the included or dropped response positions, with responses varying fastest within each unit. All 108 paired and 879 neighboring checks passed. After-task: `docs/dev-log/after-task/2026-12-29-gaussian-wide-training-standard-errors.md`.


- **Retained Gaussian training standard errors (2026-12-29, local candidate).** Ordinary long Gaussian `predict` and `fitted` use fixed-predictor covariance for training SEs. Rank zero, rank one, include and drop passed 806 paired checks. The copied example's SE gap is at most 5.11e-8. After-task: `docs/dev-log/after-task/2026-12-29-gaussian-training-standard-errors.md`.


- **Retained Gaussian training points (2026-12-29, local candidate).** Ordinary long Gaussian `predict(fit)` and `fitted(fit)` restore input keys and honor include or drop. Both pinned R builds, 36 paired Julia checks, nine package regressions and 66 fresh prediction checks passed. After-task: `docs/dev-log/after-task/2026-12-29-gaussian-retained-training.md`.


- **Fresh Gaussian points (2026-12-29, local candidate).** Ordinary wide intercept and retained long formula fits use training unit modes and fitted contrasts for stacked new data. Both R builds and 90 Julia assertions passed. The standalone paired guide rendered. After-task: `docs/dev-log/after-task/2026-12-29-gaussian-fresh-prediction.md`.

- **Retained NB1 Laplace summary (2026-12-29, local API parity lane).** The ordinary report passed 472 checks across wide and long data against both native R builds. Communality uses fitted response-group dispersion and the conditional mean selected by the missing-response policy. The copied examples and 507 adjacent NB2 checks passed. See docs/dev-log/after-task/2026-12-29-nb1-native-summary.md.

- **Retained Beta and Gamma Laplace summaries (2026-12-29, local API parity lane).** The ordinary report passed 984 paired Julia checks against 40 native R reports in both layouts. Beta communality uses fitted precision and the appropriate conditional mean. Gamma uses explicitly fitted response-specific shapes. Both copied examples ran and 454 Poisson summary regressions passed. See docs/dev-log/after-task/2026-12-29-continuous-native-summary.md.

- **Retained NB2 Laplace summary (2026-12-29, local API parity lane).** Ordinary Julia reports passed 507 checks covering both layouts against native R and a separate shared-size Julia fit. Communality adds the trigamma of the fitted size for each response. All 591 binomial and 454 Poisson regressions passed. See docs/dev-log/after-task/2026-12-29-nb2-native-summary.md.

- **Retained binomial Laplace summary (2026-12-29, local API parity lane).** The ordinary R-style Julia report passed 591 checks against both native R builds, including grouped and Bernoulli data, rank zero, dropped or retained cells and skipped Wald SEs. The grouped fixture scored 353 measured cells with 2,118 trials. All 454 Poisson and 227 binomial training-frame regressions passed. See docs/dev-log/after-task/2026-12-29-binomial-native-summary.md.

- **Retained Poisson Laplace summary (2026-12-29, local API parity lane).** Ordinary Julia `summary(fit; rule = :gllvmtmb)` passed 454 paired checks across wide and long data against both native R builds. The report separates latent covariance from the denominator used in Poisson communality. Julia retains original-grid counts in both layouts. The 484 predictive checks passed with their recorded permuted fixture. See docs/dev-log/after-task/2026-12-29-poisson-native-summary.md.

- **Gaussian summaries in both layouts (2026-12-29, local API parity lane).** The paired guide runs fixed-effect summaries, 90 percent Wald intervals and a two-rank likelihood comparison in wide and long data. All 33 Julia checks and both native R replays passed. The local site renders both exact data downloads. See docs/dev-log/after-task/2026-12-29-gaussian-summary-layouts.md.

- **R spatial tutorial pairs (2026-12-29, local API parity lane).** Wide and long formulas match for independent, rank-two latent plus unique, and full covariance on 300 measured cells and the same fitted mesh projection. The latent pair reports degeneracy and omits AIC. Local R naming commit `870c1414`. See docs/dev-log/after-task/2026-12-29-spatial-reader-layouts.md.

- **Wide ordinal Laplace formulas (2026-12-29, local API parity lane).** Ordinary rank-one probit and rank-two logit match pinned R from wide and long data with complete and masked responses. All 140 paired, 24 native and 122 variational checks passed. Both copied guides ran. See docs/dev-log/after-task/2026-12-29-ordinal-latent-wide.md.

- **Fixed ordinal formulas in both layouts (2026-12-29, local API parity lane).** Wide fixed probit and logit match the existing long-model outputs against pinned R, including measured rows, thresholds and Wald errors. The 128 paired, 18 native and 122 variational regression checks passed. The copied guide ran in both layouts. See docs/dev-log/after-task/2026-12-29-ordinal-fixed-wide.md.

- **Ordinary long Gaussian rank selection (2026-12-29, local API parity lane).** The long intercept formula and quoted wide formula produce the same fits and rank tables on two complete fixtures. The paired test passed 144 checks, and each language's copied guide printed identical long and wide tables. See docs/dev-log/after-task/2026-12-29-gaussian-long-rank.md.

- **Mixed-family and temporal layouts (2026-12-29, local API parity lane).** Six R article models now run in both data layouts. The pinned and naming builds reproduce the checked likelihood, time, covariance and predictor comparisons. The two refreshed pages match 382 inputs and keep the 369 HTML paths. R naming commit `4868b13e`. See docs/dev-log/after-task/2026-12-29-cross-family-temporal-layouts.md.

- **Retained Poisson predictive checks (2026-12-29, local API parity lane).** Exact and simulation-rank Q–Q reports, rootograms, grouped summaries and density overlays passed 484 paired assertions on both layouts and a weighted wide fit. The measured zero-weight counts remain in the diagnostic report. See docs/dev-log/after-task/2026-12-29-retained-poisson-plot-modes.md.

- **Gamma variational fixed-effect inference (2026-12-29, local API parity lane).** Complete rank-one Gamma fixed covariance matches pinned R within 3.52e-9 after profiling five fitted shapes with the unit posteriors. The 12 independent, 23 paired, 119 neighboring and 22 native checks passed. See docs/dev-log/after-task/2026-12-29-gamma-va-wald.md.

- **Ordinal quadrature cutpoints (2026-12-29, local API parity lane).** All 88 focused assertions passed. Complete ordinal probit agrees on five free cutpoints after both five-node fits converged. The two three-node fits did not converge. See docs/dev-log/after-task/2026-12-29-ordinal-aghq-cutpoints.md.

- **Explicit bridge design and empty cutpoint table (2026-12-29, local API parity lane).** Grouped-binomial bridge training refusals passed 37 Julia checks with both genuine R clients. The ordinary nonordinal cutpoint report passed 90 focused checks, including Poisson AGHQ. The 107 neighboring tests and all seven runnable acceptance commands passed. See docs/dev-log/after-task/2026-12-29-bridge-binomial-training-design.md and docs/dev-log/after-task/2026-12-29-nonordinal-cutpoints.md.

- **Frozen API sweep and new reader checks (2026-12-29, local API parity lane).** 335,817 package assertions passed and eight known failures remain. The live rank Q–Q examples and both local sites passed. Downstream alias checks passed on the supported rank, prediction and refit routes. See docs/dev-log/after-task/2026-12-29-integrated-api-suite.md and docs/dev-log/after-task/2026-12-29-retained-rank-qq.md.

- **Retained simulation ranks and fresh count draws (2026-12-29, local API parity lane).** The paired rank report passed 36,573 checks and fresh Poisson and grouped binomial passed 162 checks on both layouts. The two zero-mean Gaussian examples passed 38 checks on wide and long data. Both local sites passed. See docs/dev-log/after-task/2026-12-29-retained-rank.md and docs/dev-log/after-task/2026-12-29-retained-fresh-simulation.md.

- **Retained training simulations (2026-12-29, local API parity lane).** Ordinary retained count and Gamma fits passed 790 paired and 56 native checks. The copied wide and long conditional draws match exactly, and both local sites passed. See docs/dev-log/after-task/2026-12-29-retained-native-simulation.md.

- **Retained fresh predictions (2026-12-29, local API parity lane).** The ordinary retained Poisson, grouped binomial, NB1, NB2 and Gamma predictors passed 11,813 paired checks and 48 native checks. Both local sites and paired wide and long examples passed. See docs/dev-log/after-task/2026-12-29-retained-fresh.md.

- **Retained count Wald inference (2026-12-29, local API parity lane).** The ordinary covariance, SE and interval reports passed 79 paired and 38 native checks on retained Poisson and grouped-binomial fits. Both layouts ran in the copied guides. Both local sites passed. See docs/dev-log/after-task/2026-12-29-retained-wald.md.

- **Retained marginal score SE (2026-12-29, local API parity lane).** The 17 default-curvature fits have paired marginal score errors. Julia also matches the pinned NB2 boundary errors at shared coordinates. Both local sites passed. See docs/dev-log/after-task/2026-12-29-retained-score-se.md.

- **Retained latent point scores and loadings (2026-12-29, local API parity lane).** The retained Poisson, grouped binomial, NB1, NB2 and Gamma routes passed 783 paired and 19 native checks. The paired guides and both local sites passed. Marginal score SE remains open. See docs/dev-log/after-task/2026-12-29-retained-getlv.md.

- **Retained NB1, NB2 and Gamma training data (2026-12-29, local API parity lane).** Ordinary frame, design and terms passed 354 paired and 316 adjacent checks. The two rank-one NB2 cases match training structure under a convergence boundary. Both local sites passed. See docs/dev-log/after-task/2026-12-29-scalar-training-frame.md.

- **Retained binomial training data (2026-12-29, local API parity lane).** Grouped counts and scalar Bernoulli now expose the measured frame, design and terms. The formula with derived failures preserves the supplied totals. The 227 paired checks, 856 adjacent checks, and both local site audits passed. See docs/dev-log/after-task/2026-12-29-binomial-training-frame.md.

- **Retained Poisson training data and paired layouts (2026-12-29, local API parity lane).** The fitted frame, design and terms agree on the shuffled wide and long fixtures. All 89 focused and 206 neighboring Julia checks and both local site audits passed. See docs/dev-log/after-task/2026-12-29-poisson-training-frame.md.

- **Julia Poisson formula examples (2026-12-29, local API parity lane).** Three reader examples use ordinary `gllvm`, with 31 focused Poisson and 12 copied-example checks. The explicit shared NB2 replacement passed 11 separate checks. The Julia site and retained local R site passed. See docs/dev-log/after-task/2026-12-29-poisson-formula-reader-migration.md.

- **Phylogenetic Poisson convergence (2026-12-29, local API parity lane).** The exact #2271 patch passed 44 focused Julia checks, including the previously failing canary with the upstream fixture. See docs/dev-log/after-task/2026-12-29-merged-poisson-verdict.md.

- **AGHQ profile audit (2026-12-29, local API parity lane).** The archived AGHQ draft matched pinned R at common coordinates and profile points. The zero-boundary grid and status and the loadings-only admission rule differ. See docs/dev-log/after-task/2026-12-29-aghq-profile-parity-audit.md.

- **Quoted Gaussian unit and cluster grouping (2026-12-29, local API parity lane).** Complete rank-one Gaussian unit and cluster models fit through ordinary quoted wide and long calls. All 244 live checks and the paired examples passed. The Julia site passed 39 pages and 26 navigation routes. The frozen package sweep has nine known failures. See docs/dev-log/after-task/2026-12-29-quoted-gaussian-grouping.md.

- **Beta proportions in long and wide data (2026-12-28, local API parity lane).** The ordinary Beta fits ran from long and wide data in clean R and Julia sessions. The checked Julia likelihoods differed from the pin by at most 1.72e-9. Both local sites passed and the Julia fixture download was verified. See docs/dev-log/after-task/2026-12-28-beta-proportions-layouts.md.

- **API parity package sweep (2026-12-28, local API parity lane).** The live repair batches passed 5,903 and 100 checks. The strict Julia build passed 39 pages and 25 navigation targets. The R site retained 369 pages and matched 382 current inputs. Eight numerical failures also reproduce on the starting Julia revision. The full package gate remains open. See docs/dev-log/after-task/2026-12-28-api-package-sweep.md.

- **Ordinary response dispersion and temporal component selectors (2026-12-28, local API parity lane).** All 48 dispersion and 873 temporal Julia checks passed. The strict Julia site passed 39 pages and 25 navigation targets, including the explicit selectors in the rendered parity, API and temporal pages. The updated Gamma guide's draws and rank rows agreed with the pinned bridge guide. See docs/dev-log/after-task/2026-12-28-paired-ordinary-selectors.md.

- **Paired count layouts and legacy gr (2026-12-28, local API parity lane).** Twelve example blocks and all 45 focused legacy covariance checks passed. The strict Julia site passed 39 pages and 25 navigation targets. All three updated sections include both layouts in R and Julia, with the prior Poisson and binomial navigation anchors intact. See docs/dev-log/after-task/2026-12-28-paired-count-guide-layouts.md.

- **Gaussian phylogenetic intercept and slope (2026-12-28, local API parity lane).** All 56 focused checks and both clean guides passed. The 720-row likelihood and both fitted covariance matrices match pinned R on the stated tolerances. The strict Julia site passed 39 pages and 25 navigation targets. The slope guide and both downloadable inputs were verified on the rendered site. See docs/dev-log/after-task/2026-12-28-phylo-random-slope.md.

- **Covariance reports, loading constraints and spatial meshes (2026-12-28, local API parity lane).** All 1,027 focused checks and 54 neighboring loading checks passed. All six clean R and Julia guide runs passed. The local Julia site passed 39 pages and 25 navigation targets, and the corresponding local R reference pages were checked. The grouped covariance and correlation regressions retain 13 and 33 baseline failures. See docs/dev-log/after-task/2026-12-28-covariance-mesh-reports.md.

- **Gaussian score-consistency display (2026-12-28, local API parity lane).** All 110 focused checks and 123 neighboring diagnostics passed. The clean R and Julia guide snippets ran in both layouts, and the local Julia site passed 39 pages and 25 navigation targets. The local R help page was checked. See docs/dev-log/after-task/2026-12-28-score-consistency-display.md.

- **Fitted phylogenetic profile plot (2026-12-28, local API parity lane).** All 60 focused and 797 neighboring checks passed. The clean Julia and R guide snippets both rendered their fitted curves, and the local Julia site passed 39 pages and 25 navigation targets. The existing local R reference was verified. See docs/dev-log/after-task/2026-12-28-phylo-signal-profile-plot.md.

- **Ordination uncertainty display (2026-12-28, local API parity lane).** All 202 focused checks and 154 ordination regressions passed. Both tutorial snippets ran, and the Julia site passed 39 pages and 25 navigation targets. The rendered Julia guide and the existing local R reference were checked. See docs/dev-log/after-task/2026-12-28-ordination-uncertainty-display.md.

- **Variational summary display (2026-12-28, local API parity lane).** All 180 focused checks and 72 native regression checks passed. Both tutorial examples ran, and the Julia site passed 39 pages and 25 navigation targets. The rendered reference and existing local R reference were checked. See docs/dev-log/after-task/2026-12-28-variational-summary-display.md.

- **Pre-fit screen and Gaussian rank displays (2026-12-28, local API parity lane).** The 54 focused Julia checks and 15,231 native regressions passed. All nine separate read-only ridge draft checks passed. The paired examples ran. The Julia site passed 39 pages and 25 navigation targets. See docs/dev-log/after-task/2026-12-28-diagnostic-displays.md.

- **Fitted Gaussian variance views (2026-12-28, local API parity lane).** All 233 focused Julia checks passed. The paired R and Julia examples ran. The Julia site passed 39 pages and 25 navigation targets. The three rendered figures and existing local R reference were checked. See docs/dev-log/after-task/2026-12-28-fit-variance-views.md.

- **Fitted Gaussian loadings and ordination (2026-12-28, local API parity lane).** All 314 focused, 366 correlation and 29 native checks passed. Both paired tutorials ran. The local Julia site passed 39 pages and 25 navigation targets. Both rendered SVG diagrams and the R reference were checked. See docs/dev-log/after-task/2026-12-28-fit-loadings-ordination.md.

- **Fitted Gaussian correlation plots (2026-12-28, local API parity lane).** All 366 plot checks, 90 live-bridge checks and 54 native regressions passed. Both paired tutorials ran. The local Julia site passed 39 pages and 25 navigation targets. Both rendered SVG diagrams and the R reference were checked. See docs/dev-log/after-task/2026-12-28-fit-correlation-plots.md.

- **Julia-engine training design (2026-12-28, local API parity lane).** All 70 paired, 12 confirmatory and 31 saved-contrast checks passed. Both guide examples ran. The local Julia site passed 39 pages and 25 navigation targets. The guide, three help entries and native R reference were checked. See docs/dev-log/after-task/2026-12-28-bridge-design-rule.md.

- **Single-fit Gaussian covariance comparisons (2026-12-28, local API parity lane).** All 92 paired checks and 127 existing diagnostics checks passed. Both guide examples ran. The local Julia site passed 39 pages and 25 navigation targets, including both help entries and the data download. See docs/dev-log/after-task/2026-12-28-two-psi-comparisons.md.

- **Gaussian formula ridge path (2026-12-28, local API parity lane).** Ordinary Gaussian formulas now fit the checked wide and long loading-penalty sweeps. All 40 paired checks passed. Both examples ran and the local site rendered. See docs/dev-log/after-task/2026-12-28-ridge-path-public.md.

- **Phylogenetic diagonal signal profile (2026-12-28, local API parity lane).** Ordinary Gaussian formulas now profile the phylogenetic diagonal share with the checked cluster diagonal. All 25 paired and 79 Wald checks passed. Both examples ran and the local site rendered. See docs/dev-log/after-task/2026-12-28-phylo-signal-profile.md.

- **Ordinary covariance bootstrap (2026-12-28, local API parity lane).** The explicit pinned R report covers complete wide rank-one Gaussian fits with numeric units and no unique variance. All 50 paired and 12 native checks passed. Both examples ran and the local site rendered. See docs/dev-log/after-task/2026-12-28-bootstrap-sigma-public.md.

- **Tail-adjusted beta cover (2026-12-28, local API parity lane).** Ordinary `gllvm` fits the fixed-effect logit `tab` and `zi_tab` models on wide and long data. All 79 paired and 36 recovery checks passed. Both examples ran and the local site rendered. See docs/dev-log/after-task/2026-12-28-tab-formulas.md.

- **Constructor-only families (2026-12-28, local API parity lane).** Ten ordinary descriptors and two existing Delta replacements match the checked pinned admission. All 2,006 paired checks and 13 package checks passed and the local Julia site rendered. See docs/dev-log/after-task/2026-12-28-constructor-only-families.md.

- **Loading confidence eyes (2026-12-28, local API parity lane).** The ordinary function draws the checked confirmatory Gaussian and supplied-table intervals. All 126 paired checks, eight package checks and six figure audits passed and the local Julia site rendered. See docs/dev-log/after-task/2026-12-28-loading-confidence-eye.md.

- **Rotated loading heatmap (2026-12-28, local API parity lane).** The ordinary plot draws the checked fitted and table routes. All 429 paired Julia checks, six package checks and seven figure audits passed and the local Julia site rendered. See docs/dev-log/after-task/2026-12-28-rotated-loading-plot.md.

- **Seeded temporal bootstrap (2026-12-28, local API parity lane).** The explicit R seed rule matches the checked Gaussian AR1 and OU bootstrap sequence. All 43 paired and 15 native checks passed and the local Julia site rendered. See docs/dev-log/after-task/2026-12-28-temporal-bootstrap-public.md.

- **Ordinary Gaussian likelihood profiles (2026-12-28, local API parity lane).** The keyword method matches pinned mean, residual-scale and contrast intervals. All 111 paired and 28 native checks passed and the local Julia site rendered. See docs/dev-log/after-task/2026-12-28-profile-wrapper-public.md.

- **Ordinary score consistency (2026-12-28, local API parity lane).** Julia runs the native score diagnostic on the checked ordinary Gaussian fit and offers the pinned template refusal through an explicit rule. All 50 focused and 14 targeted positional checks passed and the local Julia site rendered. See docs/dev-log/after-task/2026-12-28-consistency-public.md.

- **Gaussian phylogenetic signal intervals (2026-12-28, local API parity lane).** The paired wide and long Gaussian formulas expose the pinned numeric Wald fallback through ordinary Julia. All 79 paired and 132 neighboring checks passed and the local Julia site rendered. See docs/dev-log/after-task/2026-12-28-phylo-signal-wald-public.md.

- **Gaussian total unit-variance profiles (2026-12-28, local API parity lane).** The ordinary Julia call matches the checked pinned R reports for wide, retained-long and masked fits at the pinned log-scale root tolerance. All 89 paired and 4,335 neighboring checks passed. Both guides ran and the local Julia site rendered. See docs/dev-log/after-task/2026-12-28-total-variance-public.md.

- **Gaussian phylogenetic missing predictors (2026-12-28, local API parity lane).** Ordinary gllvm fits the checked shared-effect model with predictor values by response tip. All 118 paired and 1,879 neighboring checks passed. The paired guide examples ran and the local Julia site rendered. See docs/dev-log/after-task/2026-12-28-phylo-mi-public.md.

- **WGS84 UTM coordinate helpers (2026-12-28, local API parity lane).** The explicit gllvmTMB rule matches the checked R zone diagnostics, coordinate order and WGS84 UTM values. All 99 paired and 358 existing mesh checks passed. The local Julia site rendered. See docs/dev-log/after-task/2026-12-28-crs-projection.md.

- **Gaussian covariance comparison plots (2026-12-28, local API parity lane).** Ordinary plot_Sigma_comparison draws difference and scatter figures through the verified Gaussian route. All 163 paired and 764 existing plot checks passed. The local Julia site rendered. See docs/dev-log/after-task/2026-12-28-sigma-comparison-plot.md.

- **Gaussian spatial covariance tables (2026-12-28, local API parity lane).** Ordinary extract_Sigma_table, compare_Sigma_table and extract_correlations match the checked Gaussian spatial reports and Fisher-z fallback. All 1,295 combined and 83 native checks passed. Both clean guides and local sites rendered. See docs/dev-log/after-task/2026-12-28-spatial-tables.md.

- **Gaussian spatial covariance reports (2026-12-28, local API parity lane).** Ordinary extract_Sigma and extract_Omega match the verified pinned-R field covariance and tier behavior. All 370 combined and 75 native spatial checks passed. Both paired guides and local sites rendered. After-task docs/dev-log/after-task/2026-12-28-spatial-covariance.md.

- **Gaussian spatial predictive figures (2026-12-28, local API parity lane).** Ordinary predictive checks draw exact and rank Q–Q, grouped intervals, and density overlays. The pinned suite passed 172 assertions. The native spatial and neighboring shared-renderer files passed 66 and 90 checks. Both local sites rendered. After-task docs/dev-log/after-task/2026-12-28-spatial-predictive.md.

- **Gaussian spatial simulation and residuals (2026-12-28, local API parity lane).** Ordinary simulation and residual methods passed 97 focused pinned checks on the tested spatial fits. The native spatial post-fit file passed 59 checks. The two clean guides and local sites passed. After-task docs/dev-log/after-task/2026-12-28-spatial-simulation.md.

- **Gaussian spatial unique fields (2026-12-28, local API parity lane).** Ordinary `gllvm` fits the checked wide and long latent spatial models with `unique=true`. All 124 new paired, 608 prior paired and 62 native checks passed. The clean guides and both sites passed. After-task `docs/dev-log/after-task/2026-12-28-spatial-unique.md`.

- **Unified Gaussian spatial formulas (2026-12-28, local API parity lane).** Ordinary `gllvm` fits the scalar, independent, dependent and latent modes for the checked mesh formulas. All 608 paired and 62 native checks and both clean guides and local sites passed. After-task `docs/dev-log/after-task/2026-12-28-unified-spatial.md`.

- **Gaussian spatial fixed-effect intervals (2026-12-28, local API parity lane).** The three checked complete mesh models now have ordinary profile and Wald intervals. All 499 paired and 62 native assertions and both guides and sites passed. After-task `docs/dev-log/after-task/2026-12-28-spatial-fixed-intervals.md`.

- **Gaussian spatial training uncertainty (2026-12-28, local API parity lane).** Ordinary `predict` training SE and fixed-effect `vcov` passed 354 paired and 62 native checks for the three checked mesh models. Both clean tutorials and rendered sites passed. After-task `docs/dev-log/after-task/2026-12-28-spatial-training-uncertainty.md`.

- **Fresh Gaussian spatial predictions (2026-12-28, local API parity lane).** Three checked fixed-strength spatial modes predict on new coordinates through ordinary Julia `predict`. The paired and large-mean checks passed 232 assertions, with 78 native checks. The clean guides and both local sites passed. After-task `docs/dev-log/after-task/2026-12-28-spatial-fresh-prediction.md`.

- **Standalone Gaussian spatial formulas (2026-12-28, local API parity lane).** The checked independent, dependent and rank-one spatial formulas use a shared labelled mesh in both layouts. All 142 paired and large-mean checks, 76 neighboring checks and both clean tutorials passed. The local sites passed. After-task `docs/dev-log/after-task/2026-12-28-ordinary-spatial.md`.

- **Standalone Gaussian temporal layouts (2026-12-28, local API parity lane).** Ordinary Julia `gllvm` matched pinned R OU dependent and AR1 latent fits in both layouts. All 101 paired and 81 native checks passed. Both clean tutorials and both local sites passed. After-task `docs/dev-log/after-task/2026-12-28-ordinary-temporal.md`.

- **Unified phylogenetic formulas (2026-12-28, local API parity lane).** Ordinary Julia `phylo` modes and legacy bar terms passed 265 paired and 36 native checks. The R naming candidate recognizes the selected response label in both unified wrappers. Eight clean guide checks and both site audits passed. After-task `docs/dev-log/after-task/2026-12-28-unified-phylo.md`.

- **Legacy relationship intercept formulas (2026-12-28, local API parity lane).** Four R scalar and unique relationship spellings now forward through ordinary Julia `gllvm`. 184 paired, 33 native and eight clean tutorial checks passed. Both sites audited the current independent formulas in both layouts. After-task `docs/dev-log/after-task/2026-12-28-relationship-intercept-aliases.md`.

- **Structured Gaussian fitted designs (2026-12-28, local API parity lane).** Ordinary `modelmatrix`, `modelframe`, and `dof_residual` passed 48 paired and 67 native checks. The shuffled long design kept its fitted sum contrasts. Eight guide checks and both site audits passed. After-task `docs/dev-log/after-task/2026-12-28-gaussian-source-design.md`.

- **Structured Gaussian predictions (2026-12-28, local API parity lane).** Ordinary `fitted` and `predict` passed 340 paired and 55 native checks. Fresh long data keep fitted group effects and use fixed means for unmeasured groups. Ten clean tutorial checks and both rendered site audits passed. After-task `docs/dev-log/after-task/2026-12-28-gaussian-source-prediction.md`.

- **Reduced-rank relationship formulas (2026-12-28, local API parity lane).** Ordinary Julia `gllvm` fits checked fixed-rank phylogenetic and animal Gaussian terms in both layouts. All 306 paired, 67 native and 15 clean tutorial checks passed. Both local sites passed. After-task: `docs/dev-log/after-task/2026-12-28-relationship-latent-formula.md`.

- **Tree-based phylogenetic intercepts (2026-12-28, local API parity lane).** Ordinary Julia `gllvm` fits checked tree-based phylogenetic Gaussian intercepts in both layouts. The 400 paired, 54 native and 11 clean tutorial checks passed. Both local sites passed. After-task: `docs/dev-log/after-task/2026-12-28-phylo-tree-formula.md`.

- **Animal intercept covariance and pedigree (2026-12-28, local API parity lane).** Ordinary Julia `gllvm` fits checked Gaussian animal intercepts from a labelled covariance, precision or pedigree in both layouts. All 1,026 paired, 45 native and ten clean tutorial checks passed. Both local sites passed. After-task: `docs/dev-log/after-task/2026-12-28-animal-matrix-formulas.md`.

- **Supplied phylogenetic dependent formulas (2026-12-28, local API parity lane).** Ordinary Julia `gllvm` fits a full response covariance in both layouts from a supplied cluster covariance or precision. The 250 paired, 36 native and ten clean tutorial checks passed. Both local sites passed. After-task: `docs/dev-log/after-task/2026-12-28-phylo-dep-formula.md`.

- **Supplied phylogenetic independence formulas (2026-12-28, local API parity lane).** Ordinary Julia `gllvm` accepts covariance or precision in both layouts. The 300 paired, 80 native and neighboring, and nine clean tutorial checks passed, along with both local site audits. After-task: `docs/dev-log/after-task/2026-12-28-phylo-indep-formula.md`.

- **Count latent predictor diagnostics (2026-12-28, local API parity lane).** The ordinary Poisson and NB2 diagnostics report optimizer success and fitted boundary status separately. The 106 paired, 213 native and neighboring, and eight clean tutorial checks passed. The local Julia site and existing R site audit passed. After-task: `docs/dev-log/after-task/2026-12-28-lv-count-diagnostics.md`.

- **NB2 latent predictor formulas (2026-12-28, local API parity lane).** Ordinary Julia `gllvm` fits the checked complete rank-one NB2 model in both layouts with separate response sizes and default or shared-only unit variance. The 576 paired, 134 native and neighboring, 282 paired Poisson regression and nine clean guide checks passed. The local Julia site and existing R site audit passed. After-task: `docs/dev-log/after-task/2026-12-28-nb2-lv-formula.md`.

- **Poisson latent predictor formulas (2026-12-28, local API parity lane).** Ordinary Julia `gllvm` fits the tested rank-one, complete Poisson model in both layouts with default response-specific unit variances or explicit `unique=false`. All 564 paired, 1490 Gaussian, 114 native and neighboring and 14 clean guide checks passed. The local Julia site and existing R site audit passed. After-task: `docs/dev-log/after-task/2026-12-28-poisson-lv-formula.md`.

- **Default Gaussian latent predictor variance (2026-12-28, local API parity lane).** Both formula layouts now fit the response-specific unit variances and retain fixed observation noise. The 1198 paired, 292 shared-residual, 105 native and neighboring, and 18 clean tutorial checks passed. Both local site audits passed. After-task: `docs/dev-log/after-task/2026-12-28-gaussian-lv-unique.md`.

- **Gaussian latent predictor formulas (2026-12-28, local API parity lane).** Ordinary Gaussian gllvm accepts one unit-level latent predictor term in both layouts. The 292 paired, 83 native and neighboring, and 12 clean tutorial checks passed. Both local site audits passed. After-task: `docs/dev-log/after-task/2026-12-28-gaussian-lv-formula.md`.

- **Replicated Gaussian ordination figures (2026-12-28, local API parity lane).** Ordinary formula-fit ordiplot draws a real SVG with points, loading arrows and optional score covariance ellipses. Two R references passed 862 geometry checks each, and 102 native and neighboring checks passed. Both candidate sites passed locally. After-task: `docs/dev-log/after-task/2026-12-28-twolevel-ordiplot.md`.

- **Replicated Gaussian variance and score covariance (2026-12-28, local API parity lane).** Both data layouts passed 460 paired, 72 native and neighboring, and 54 clean tutorial checks. Both candidate sites passed locally. The inventory remains open. After-task: `docs/dev-log/after-task/2026-12-28-twolevel-reports.md`.

- **Replicated Gaussian ordination (2026-12-28, local API parity lane).** Ordinary latent scores, loadings and available Wald score SEs cover the checked wide and long formulas. All 308 paired, 198 native and neighboring, and 36 clean tutorial checks passed. The local Julia site passed. After-task: `docs/dev-log/after-task/2026-12-28-twolevel-ordination.md`.

- **Replicated Gaussian diagnostics (2026-12-28, local API parity lane).** Ordinary simulation and residuals match the checked R layouts, seeded draws and record keys. All 328 paired, 188 native and neighboring, and 20 clean tutorial checks passed. The Julia site passed. The R naming candidate preserves the fitted family under the fresh response alias and its corrected site passed locally. After-task: `docs/dev-log/after-task/2026-12-28-twolevel-diagnostics.md`.

- **Replicated Gaussian formulas (2026-12-28, local API parity lane).** Ordinary Julia `gllvm` matches the checked complete, replicated wide and long R fits. The explicit known SD supports a binding within-unit variance floor. All 252 paired, 163 native and neighboring, and 12 clean tutorial checks passed. The local Julia site and existing R audit passed. The parity goal remains open. After-task: `docs/dev-log/after-task/2026-12-28-twolevel-formula.md`.

- **Between- and within-unit covariance aliases (2026-12-28, local API parity lane).** The ordinary Julia wrappers preserve merged defaults on `codex/api-ledger-1226`. Both Gaussian layouts share the labeled covariance report, and the grouped Beta legacy report uses the explicit latent option. 146 paired, 73 native, 1005 neighboring, and 14 clean tutorial checks passed. The wider parity goal remains open. After-task: `docs/dev-log/after-task/2026-12-28-sigma-bw.md`.

- **Exact Gaussian paired kernels with retained responses (2026-12-28, local API parity lane).** On `codex/api-ledger-1226`, ordinary Julia `gllvm` matches the checked pinned R long and wide include fits. The likelihood and design use measured rows, while training predictions keep all response positions. 212 paired assertions, 622 exact-kernel regressions, 283 native and neighboring checks, and 46 clean tutorial checks passed. The local Julia site and existing R site audit passed. The wider parity goal remains open. After-task: `docs/dev-log/after-task/2026-12-28-exact-kernel-include.md`.

- **Measured Exponential structured ranks (2026-12-15, local candidate).** The two-source log-link selector uses shape one. All four IC candidates and 16 folds qualified in both complete and measured Julia grids. After-task: `docs/dev-log/after-task/2026-12-15-structured-exponential-rank.md`.
- **Measured ZIP structured ranks (2026-12-15, local candidate).** The intercept-only selector supports measured counts for information criteria and whole-group CV. Julia passed 388 ZIP assertions and 802 complete ZINB2 and zero-inflated binomial assertions. The fitted R and Julia comparison remains open. After-task: `docs/dev-log/after-task/2026-12-15-masked-zip-rank.md`.
- **PR #1673 Documenter repair (2026-12-13).** Ready branch `cursor/parity-1205-miss-vp-gr-7c4a`. Documenter failed on missing `@docs` entries and an unresolved `PhyloLatentKeyword` cross-reference. The API reference now lists those docstrings. `warnonly` stays false. Local `docs/make.jl` exit 0 and reader-surface landing plus rendered checks passed (37 HTML pages). No `src/` change. `Project.toml` stays **`0.3.0`**. After-task: `docs/dev-log/after-task/2026-12-13-documenter-miss-vp-gr.md`.
- **miss_screen Documenter repair (2026-12-13).** Unexported
  `ScreenControl`, `GllvmTMBScreen`, and `screen_gllvmTMB` are now in the
  diagnostics `@docs` block under `GLLVModels.*`. Local Documenter exit 0
  and reader-surface 0 findings. `Project.toml` stays **`0.3.0`**. After-task:
  `docs/dev-log/after-task/2026-12-13-miss-screen-documenter.md`.
- **Documenter miss_control missing docs (2026-12-13).** On `cursor/parity-1205-miss-miss-control-f838`, `makedocs` stopped on `:missing_docs` for `MissControl`, `ImputeModel`, `_check_mi_front_end`, and `_standardize_impute`. The types are in `docs/src/api.md`; the two internal helpers are comments. Local `docs/make.jl` exited 0. Reader-surface landing contract and rendered `docs/build/1` both passed with 0 findings. `Project.toml` stays **`0.3.0`**. After-task: `docs/dev-log/after-task/2026-12-13-documenter-miss-control.md`.
- **PR #1665 Documenter repair (2026-12-13).** The four unexported known-V
  docstrings (`_fit_gaussian_known_v`, `_fit_poisson_known_v`,
  `_exact_pair_marginal_nll`, `_fit_gaussian_exact_pair`) are listed in
  `docs/src/api.md`. Local `docs/make.jl` exit 0 and reader-surface
  landing plus rendered checks passed. `Project.toml` stays **`0.3.0`**.
  After-task: `docs/dev-log/after-task/2026-12-13-documenter-miss-meta-v.md`.
- **column_coef Documenter repair (2026-12-13).** The API reference lists `ColumnCoefTerm`, `ColumnCoefTable`, and `GaussianColumnCoefFit`. `extract_Sigma` stays on the post-fit extractors page only. Local `docs/make.jl` exited 0. Reader surface passed the landing contract (23 source files) and the rendered site (37 pages). `Project.toml` stays **`0.3.0`**. After-task: `docs/dev-log/after-task/2026-12-13-miss-column-coef-documenter.md`.
- **Parity miss_screen slice (2026-12-06, draft).** `screen_gllvmtmb` /
  `screen_gllvmTMB`, `screen_control`, and `screen_table` pin the binomial
  pre-fit tables against gllvmTMB `79f276a` (max abs diff 0 on 4676 numeric
  cells). The formula parser, `known_groups`, and `separation="fixed"` are
  outside this slice. The scorecard row stays `MISSING_IN_JULIA` until it is
  rescored. `Project.toml` stays **`0.3.0`**. After-task:
  `docs/dev-log/after-task/2026-12-06-parity-miss-screen.md`.
- **column_coef IID slice (2026-12-06, draft).** `column_coef` and `fit_gaussian_column_coef` fit the Gaussian IID response-column coefficient model. Estimate, Std.Err, Sigma, sigma_eps, and logLik are pinned to gllvmTMB 0.9.1 (`1763c294`) on one deterministic design. `phylo_coef`, `animal_coef`, `kernel_coef`, and `spatial_coef` parse and are not routed onto the existing dependence fitters. `Project.toml` stays **`0.3.0`**. After-task: `docs/dev-log/after-task/2026-12-06-miss-column-coef.md`.
- **Main Documenter deployment correction (2026-12-02, in progress).** Main
  commit `5af3cdf` built the v0.3.0 documentation successfully, but the
  `Documenter deploy` job was skipped after the PR-only `changes` job skipped.
  A focused workflow correction is under review; do not claim the current main
  site was refreshed until its merge-triggered deployment succeeds. This does
  not clear the independent issue-ledger, R-bridge-parity, and Rose release
  gates below.
- **Draft CI load (Plan A, Shinichi approved 18 Nov 2026).** Draft pull requests run one Julia smoke shard. Ready PRs and pushes to `main` keep the full matrix, coverage input, and Documenter build. Documenter uses a job-level file check, not a workflow `paths` filter, so the check reports skipped rather than missing. Wrong-close guard was not edited. `Project.toml` stays **`0.3.0`**. After-task: `docs/dev-log/after-task/2026-11-18-ci-light-drafts.md`.
- **Gaussian missing-mask derivation (#1107), 2026-11-11.** Shinichi's decision (10 Nov 2026): derive the observation mask from `missing` in `Y` rather than refusing, and emit one `@info` (`maxlog=1`). `fit_gaussian_gllvm`, `fit_gllvm(Normal())`, and `fit_gaussian_pervar_gllvm` do that. `_resolve_obs_mask` / `observed_mask` in `src/families/laplace.jl` are called and not modified (shared with the parallel #1108 lane). `Project.toml` stays **`0.3.0`**. After-task: `docs/dev-log/after-task/2026-11-11-fix-1107-gaussian-missing-mask.md`.
- **VA missing mask (#1108), 2026-11-11.** The seven VA fitters derive an observation mask from `missing` in `Y`, drop those cells from the ELBO, and emit one `@info` (`maxlog = 1`). Complete matrices are unchanged. `Project.toml` stays **`0.3.0`**.
- **bootstrap_Sigma_r lane handed to Codex (2026-11-03).** `bootstrap_Sigma_r` merged for GllvmFit, TwoLevelFit and the two phy tiers (#1054 to #1093); N1b paired R-vs-Julia run: Inconclusive (3 of 4 Agree, no Disagree). #1046 blocked by a Julia-less `negative-controls` job. No row status moved. Other lanes: see the coordination board's Active-Lane-Split. **START HERE:** `docs/dev-log/handover/2026-11-03-codex-handover.md`.
- **P1 first-seven local checkpoint (2026-10-19, not landed).** Candidate
  `7670e106b` passes the exact frozen-baseline checkpoint: X2 304/317,
  C2 290/297 and unchanged other baseline row contracts. Four deliberate evidence
  corruptions are rejected. C6 standalone `295f22ec9` has all eight local gates
  met after retained timeout recovery; inventory of 381 records includes the exact signed
  17 extras/11 scoped/nine held names and three existing-rule optimizer exports.
  Focused Julia classifier assertions: 2,133 passed. Residual candidate
  `a444181ae` measures 299/317; five iSDM rows bring the combined candidate to 304.
  Full Julia validation is running on 7670e106b with bounded sequential core/docs
  follow-ups; no full-suite pass is claimed. Fresh main `8ca3eb76e` measures
  298/317. Its oracle-version and phylogenetic convergence changes need landing
  validation. Thirteen scoreboard rows and five F gaps remain open. Preserve
  diagnostic/extractor owner holds; final panel, per-merge consent and main
  handover remain pending. Contract and remaining-row packet are under
  `docs/dev-log/plans/2026-10-19-p1-*.md`; reports under
  `docs/dev-log/after-task/2026-10-19-p1-*.md`.

- **PR #905 reviewer unblock (2026-10-18).** Branch `claude/sharp-gates-3ud4k2`, rebased onto current `main`. Never report `converged = true` when `gradient_norm > g_tol`; 1e-3 eligibility unchanged; DEP `d = 4`, 120-tip repro passed locally (`gradient_norm=6.2e-6`). Body keeps `Closes #822`. After-task: `docs/dev-log/after-task/2026-10-18-pr905-rounding-floor-ci.md`. `Project.toml` stays **`0.3.0`**.
- **False `converged` on three fitters (2026-10-11 review).** Draft PR #868
  (`cursor/false-converged-754-753-781-78dc`): floors are now fractions of
  the data scale (`1e-8 * var(y)` for branch-RE, `1e-8 * mean(y.^2)` for
  phylo EM, including the clamp); SQUAREM's main path latches `hit_floor`
  and vetoes `converged`. `fit_relaxed_clock` increment+τ²-floor is a
  follow-up (issue create 403; body in
  `docs/dev-log/owed/2026-10-11-relaxed-clock-false-converged-issue.md`).
  `Project.toml` stays **`0.3.0`**. After-task:
  `docs/dev-log/after-task/2026-10-11-false-converged-review-floors.md`.
- **False `converged` on three fitters (2026-10-10).** Draft PR #868
  (`cursor/false-converged-754-753-781-78dc`) from `origin/main` `e6cfcd4ee`:
  `fit_branch_re` x-spread + `sigma2_boundary` + named `y` errors (#754);
  `em_fit_phylo` records the `σ_eps²` clamp and leaves `converged`
  false (#753); `fit_zinb_gllvm_cov(iterations <= 0)` is a start-only check
  with `converged = false` and a finite `θ_init` guard (#781). #752 left as
  the next PR. `Project.toml` stays **`0.3.0`**. After-task:
  `docs/dev-log/after-task/2026-10-10-false-converged-754-753-781.md`.
- **True-parity rulings wired, lane handed to Codex (2026-10-06).** `origin/main` @ `9269f4622`: maintainer rulings of 2026-10-05 (#838) and observation weights on the Poisson route (#839) merged; X2 297 of 317; C0, C1, C5, C7, C8 MET; C2, C3 (6/8), C4 (4/8), C6 (37 held) open. Other lanes: see the coordination board's Active-Lane-Split. `Project.toml` stays **`0.3.0`**. **START HERE:** `docs/dev-log/handover/2026-10-06-codex-handover.md`.
- **Beta grouped convergence gate (#480), 2026-09-24.** `converged` now requires a scale-aware gradient test, with a restart when Optim stops without it; inner-search follow-up is #482.
- **Gamma grouped mode search fixed (#479), 2026-09-24.** A diverged per-site search now returns `-Inf` instead of a finite value, so the fit cannot report convergence far below the optimum.

- **NB2 boundary restart (#477) and B-lite parity check (#476), 2026-09-24, PR #478.** `fit_nb_gllvm_grouped` restarts boundary groups (together and singly) and keeps only a better fit; the NB2 likelihood on small data has several maxima, so this is a better local search, not a global optimum. Developer check `test/parity/test_nb2_finite_dispersion_parity.jl`. NATIVE-06 stays frozen as a boundary case; B-full waits for the next contract revision.

- **Closeout OWED 2 and 4 decided (2026-09-24).** Julia 1.10 LTS is the #323 reference; NB2 data stored in `test/parity/fixtures/nb2_original_data.toml`; Student Cell 9 records `r_gradient_max`; Stage 0 L11 sign kept. On Totoro 1.10.12 NATIVE-06 fails only Julia's `converged` flag (R side passes) and NATIVE-10 only the near-Gaussian Julia flag; receipts in `docs/dev-log/core070/totoro-owed24-20260924/`. Decision: `docs/dev-log/decisions/2026-09-24-parity-reference-julia-and-fixture-pins.md`.

- **Closeout OWED 3 done (2026-09-24).** `tools/core070_second_order` now loads gllvmTMB from `GLLVM_PARITY_R_LIBS` when set, or stops. OWED 1 still waits on gllvmTMB#1283; OWED 2 and 4 need Shinichi. After-task: `docs/dev-log/after-task/2026-09-24-second-order-r-libs-guard.md`.

- **True-parity closeout (2026-09-24).** All four paste gates executed; #409/#410/#399/#411 and the Stage 1 slice #471 merged. S4 waits on a recorder fix (gllvmTMB#1283); Track A and D1 receipts on main. `Project.toml` stays **`0.3.0`**. **START HERE:** `docs/dev-log/handover/2026-09-24-claude-handover-closeout.md`.

- **True-parity execution (2026-09-24, later).** `origin/main` @ **`6ba1770ab`** (#463 reverted #453; latte default OFF). Shinichi pasted all four gate strings; DRAFT **#399/#409/#410/#411** are being rebased onto the renamed package and executed in order #409, #410, #399, #411 harness, Stage 1 slice. Lane kit: `LOOP/lanes/true-parity-20260924/`. Receipts land on the board as each gate closes. `Project.toml` stays **`0.3.0`**. **START HERE:** `LOOP/lanes/true-parity-20260924/checkpoint.md`, then `docs/dev-log/2026-09-14-true-parity-pending-board.md`.

- **True-parity continuation (2026-09-24).** `origin/main` @ **`1703c54b4`**
  (post-rename **GLLVModels** #423/#425; speed/latte #453 on main; programme goal
  **not** complete). Paste-gated DRAFT harnesses **#399/#409/#410/#411** still
  **DRAFT until Shinichi paste**; **#409/#410/#411** were **CONFLICTING** with
  `main` at handoff (rebase after paste). **#357** bridge receipts **MERGED**
  (`5ee6dc596`; do not revert). `Project.toml` stays **`0.3.0`**. Multi-lane:
  see `docs/dev-log/coordination-board.md`; do not orphan reader (**#444**) or
  latte (**#463**) lanes. Board:
  `docs/dev-log/2026-09-14-true-parity-pending-board.md`. Paste packet:
  `docs/dev-log/owed/2026-09-16-post-402-paste-packet.md`. **START HERE:**
  `docs/dev-log/handover/2026-09-24-claude-handover.md`.

- **True-parity continuation (2026-09-17).** `origin/main` @ `e590eb9ec` after
  docs tip chain through **#418** (paste-ready status for four DRAFT harness
  heads). **#357** bridge logLik receipts **MERGED** (#357, `5ee6dc596`; do not
  revert). DRAFT **#399/#409/#410/#411** remain **DRAFT until paste** (do not
  merge without Shinichi paste). Still paste-gated: S4, D3 Stage 1, Totoro T4,
  Delta dispersion A; `Project.toml` stays `0.3.0`. Goal **not** complete.
  Board: `docs/dev-log/2026-09-14-true-parity-pending-board.md`. Paste packet:
  `docs/dev-log/owed/2026-09-16-post-402-paste-packet.md`. Handover:
  `docs/dev-log/handover/2026-09-15-mac-studio-true-parity-handover.md`.

- **HANDED OVER to a single Cursor lane holding BOTH repos (2026-09-04).** GLLVM.jl `main`
  `4d57cb29` (CI 8/8 shards + Documenter green, 0 open PRs); gllvmTMB `main` `72ed68b5`
  (R-CMD-check green). Both lanes reported ready, nothing in flight. The move follows the
  H² twin pattern (one orchestrator chat, multi-root workspace). Two invariants get WEAKER
  under one lane and need a mechanical guard, not prose: the gllvmTMB read-only-reference
  boundary, and the frozen oracle `b4d5fee6` — see the handover §3/§4 and the verified
  `parity_ledger.R` ref asymmetry (vault `D-220` caveat 1). Confirmed directly by Shinichi
  to both lanes as **`D-220`**, which also rules that campaigns move with the lane but keep
  running on Totoro (ControlMaster socket, 150-core cap, D-139 estimates). Six maintainer
  decisions still open.
  **START HERE: docs/dev-log/handover/2026-09-04-cursor-handover.md**
  (sibling lane's own handover: gllvmTMB `docs/dev-log/handover/2026-09-03-claude-handover.md`)

- **Core 0.7.0 + AGHQ: MERGED to `main` (2026-09-03) as `2524b787`.**
  PR #277 merged with a merge commit (history preserved); lane branch
  `codex/core070-aghq-20260830` deleted — resume commands naming it in older
  handovers and slice notes are historical, and everything they point at is in
  `main`. CI green on `main`: 8/8 Julia shards (1.10 + 1.x) and Documenter; the
  frozen-R family smoke stays advisory (`continue-on-error`, rebuilt-oracle
  finding). gllvmTMB DRAFT PR #1236 (R bridge, green) is unchanged. Ledger 505
  required = **292 bound + 213 dispositioned**, 0 free (Rose-audited over 3 rounds; required set honestly
  resized from 533 by maintainer-approved bulk triage). ~100 new surfaces
  across 8 receipted conversion waves; all 12 maintainer decisions executed —
  incl. the CLOGLOG parity defect resolved as OURS (Fisher-vs-observed
  curvature; identity 2.099 -> 7.4e-12) and Student-t paired green at pinned
  df. Suite green at the merge: 13327 pass / 0 fail / 0 error. Compute: 10,000-fit
  DRAC recovery campaign; Julia-only Wald interval *coverage* in the arcG
  diagnostic grid ran 0.932–0.958 across 20 cells — undercoverage evidence, not
  a calibrated-coverage or R-parity certificate (gllvmTMB 0.7.1 withdrew its
  old total-variance “0.94 floor” claim; see `gllvmtmb-071-gap-sheet.md`).
  CARRIED-OVER: six maintainer decisions in
  docs/dev-log/core070/maintainer-decision-set-2026-09-03.md (only D3,
  `loading_profile` estimand scope, blocks a ledger row); 2 invalid
  realistic-size pairs needing an R-driver re-run with the seed in the
  filename; the Julia-vs-R wall-time gap on the largest realistic cell
  (2h36m vs 498s — a performance track, not parity); phylo S3/S4 pending the
  Q1-Q4 confirmation; 8 prior-cycle acceptance ledgers unmet.
  START HERE: docs/dev-log/core070/maintainer-decision-set-2026-09-03.md

- **Full-parity campaign day (2026-08-28).** PR #273 (12 commits,
  branch `claude/lane-beyond-20260824`): the Fisher-vs-observed curvature
  fault class CLOSED (census `KNOWN_OPEN` empty; Tweedie+probit flipped,
  GP-1 Fisher by decision, cloglog intrinsic); AGHQ unparked, Slice 0 done;
  delta `predictor = :shared` twin-identity mode; grouped structs record
  `hessian`; JuliaCall/Totoro embedding segfault root-caused + fixed
  (libunwind LD_PRELOAD). Maintainer decision batch re-scoped fences:
  `docs/dev-log/decisions/2026-08-28-arc-decision-batch.md`. Suites 6955 and
  6997 pass / 0 fail / 4 broken (Totoro). Session handed to Cursor.
  **START HERE:** `docs/dev-log/handover/2026-08-28-cursor-handover.md`.
- **Multinomial name-clash vs Distributions (2026-08-18).** PR #257
  after `origin/main` @ `13ccb7d5` (#259). Bare `Multinomial` in
  `test/test_multinomial.jl` was `UndefVarError` once `runtests.jl`
  had `using Distributions`. Public API stays `Multinomial`; tests
  qualify `GLLVM.Multinomial`. Mac-light **41/41**. After-task:
  `docs/dev-log/after-task/2026-08-18-multinomial-name-clash.md`.
- **Multinomial P1 engine (2026-08-18).** Branch
  `cursor/lane-parity-beyond-20260818` (PR #257). Identity ACCEPTED
  `docs/dev-log/decisions/2026-08-18-multinomial-identity.md`. v1 FE
  softmax only: marker `Multinomial`, `η₁≡0`, pack `(K−1)(1+p)`, one
  softmax per observation, no TMB pseudo-rows, no LV. Focused
  `test/test_multinomial.jl` **41/41** after the name-clash qualify.
  Ledger stays `missing`. No Δ.
  After-task: `docs/dev-log/after-task/2026-08-18-multinomial-engine.md`.
  Rose: Julia focused claim only ≠ twin Δ ≠ ledger promote ≠ LV.
- **ZINB+X confint under X (2026-08-14).** Branch
  `feat/zinb-x-confint-20260814` from `origin/main` @ `d589bd40` (#203).
  `confint(ZINBCovFit)` packs `[βz; γz_free; βc; γc_free; pack(Λc); log r]`;
  `_bridge_ci_guard_zinb_x` gone; `_BRIDGE_NO_CI_X_FAMILIES` empty;
  `ci_x_*` true for `zinb`. After-task:
  `docs/dev-log/after-task/2026-08-14-zinb-x-confint.md`. Rose: Julia CI
  claim only ≠ twin Δ ≠ ADEMP.
- **ZINB+X engine Arc 0 MERGED #203 (2026-08-14).** `main` @ `d589bd40`.
  `fit_zinb_gllvm_cov` / `ZINBCovFit` packing
  `[βz; γz; βc; γc; pack(Λc); log r]`, `Λ_z=0`, **shared scalar `r`**.
  After-task: `docs/dev-log/after-task/2026-08-14-zinb-x-engine.md`.
  Identity lock: `docs/dev-log/decisions/2026-08-13-zinb-x-identity.md`.
- **ZINB+X Identity Arc 0 ACCEPTED (2026-08-13, docs-only).** MERGED #202
  @ `daf95da6`. Decision:
  `docs/dev-log/decisions/2026-08-13-zinb-x-identity.md`.
- **ZIP+X confint under X MERGED #201 (2026-08-13).** `main` @ `8abdd751`.
  `confint(ZIPCovFit)` + bridge CI lift (FD Hessian). After-task:
  `docs/dev-log/after-task/2026-08-13-zip-x-confint.md`. Rose: Julia CI
  claim only ≠ twin Δ ≠ ADEMP ≠ ZINB+X engine.
- **ZIP+X engine Arc 0 MERGED #200 (2026-08-09).** `main` @ `5d570b11`.
  `fit_zip_gllvm_cov` / `ZIPCovFit` + identity/FD + bridge/`@formula`.
  After-task: `docs/dev-log/after-task/2026-08-09-zip-x-engine.md`.
- **Capacity S3 ZIP+X Identity MERGED #198 (2026-08-09).** `main` @
  `6f9050e5`. Decision ACCEPTED:
  `docs/dev-log/decisions/2026-08-09-zip-x-identity.md`.
- **Capacity S2 BetaBinomial grouped CI MERGED #197 (2026-08-09).** `main` @
  `9c2b18d6`. After-task:
  `docs/dev-log/after-task/2026-08-09-betabinomial-grouped-ci.md`.
- **Capacity S1 Species-XB Binomial MERGED #196 (2026-08-08).** `main` @
  `6aa8e0cb`. Live Δ abs ≈ **1.322e-9** (seed=49, rtol 1e-6). Gaussian
  skipped. After-task:
  `docs/dev-log/after-task/2026-08-08-species-xb-binomial.md`.
- **Post-#192 capacity programme ultra-plan MERGED #194 (2026-08-07).**
  `main` @ `49056186` — G0 LOCKED (Binomial required / Gaussian optional;
  ZIP+X Identity docs-only; packaging A; merge-on-green). Plan:
  `docs/dev-log/plans/2026-08-07-post-bb-x-capacity-programme.md`.
- **Post-#192 board/handover hygiene MERGED #193 (2026-08-07).** `main` @
  `2f07ad37`. Handover:
  `docs/dev-log/handover/2026-08-07-cursor-handover-post-bb-x.md`.
- **BetaBinomial+X engine Arc 1+2 MERGED #192 (2026-08-07).** `main` @
  `f56befc1` — `fit_beta_binomial_gllvm_grouped(_cov)` + bridge/`@formula`;
  light RCall Δ abs ≈1.50e-8 (seed=49). After-task:
  `docs/dev-log/after-task/2026-08-05-betabinomial-x-engine-arc12.md`. Rose
  fence: ≠ full family parity ≠ ADEMP ≠ CI for BB grouped.
- **Post-NB1 closeout programme DONE (2026-08-05).** Packaging A: #187
  hygiene + #190 Species-XB + BetaBinomial+X Identity (this PR). After-task:
  `docs/dev-log/after-task/2026-08-05-post-nb1-closeout-programme.md`.
- **Species-XB Arc 0 MERGED #190 (2026-08-05).** `main` @ `a8d19579` —
  Poisson `(0+trait):x` Δ≈4.20e-9. After-task:
  `docs/dev-log/after-task/2026-08-04-species-xb-light-rcall.md`.
- **Post-NB1 hygiene MERGED #187 (2026-08-05).** `main` @ `f230b372` —
  live Δ paste + Distributions + capabilities golden (#189 superseded).
- **NB1+X Arc 1+2 MERGED #186 (2026-08-05).** `main` @ `a100cc63` —
  `fit_nb1_gllvm_grouped_cov` + bridge/`@formula`; live Δ abs ≈1.53e-9
  (seed=48). After-task:
  `docs/dev-log/after-task/2026-08-05-nb1-x-engine-arc12.md`. Rose fence:
  ≠ full family parity.
- **NB1+X identity Arc 0 MERGED #185 (2026-08-05).** `main` @ `210de76d` —
  ACCEPTED decision
  `docs/dev-log/decisions/2026-08-05-nb1-x-dispersion-identity.md`.
- **Board / snapshot hygiene Arc 0 MERGED #183/#184 (2026-08-05).** Docs-only
  post-#181 pointer truth + merged remote-head GC. `main` @ `13d97b13`.
  After-task: `docs/dev-log/after-task/2026-08-05-board-hygiene.md`.
- **Ordinal+X light RCall Arc 2 MERGED #181 (2026-08-04).** `main` @
  `a92c5040` — `:ordinal` in X helper + light cell Δ≈5.38e-9. After-task:
  `docs/dev-log/after-task/2026-08-03-ordinal-x-arc2-parity.md`. Rose fence:
  ≠ full family parity.
- **Ordinal+X engine Arc 1 MERGED #180 (2026-08-04).** `main` @ `e4c20195` —
  `fit_ordinal_gllvm_pertrait_cov` + bridge/`@formula`. After-task:
  `docs/dev-log/after-task/2026-08-03-ordinal-x-engine.md`.
- **Ordinal+X identity Arc 0 MERGED #179 (2026-08-03).** ACCEPTED decision
  `docs/dev-log/decisions/2026-08-03-ordinal-x-cutpoint-identity.md` on `main`
  @ `0630f8e4`.
- **Gamma+X Arc 1–2 MERGED #178 (2026-08-03).** Identity + grouped_cov engine +
  OH default + Gamma+X light RCall cell on `main` @ `5f027f19`.
- **NB2/Beta+X Arc 2 MERGED #177; Windows NA #176 MERGED.**
- **Windows row-effect NA budget MERGED (2026-08-03).** PR #176 → `main`
  @ `0e241215`.
- **NB2/Beta+X engine Arc 1 MERGED (2026-08-02).** PR #175 → `main`.
- **NB2/Beta+X identity design Arc 0 MERGED (2026-08-02).** PR #174 → `main`.
  Decision: `docs/dev-log/decisions/2026-08-02-nb2-beta-x-dispersion-identity.md`.
- **Grouped dispersion one-group bug MERGED (2026-08-02).** PR #172 → `main`.
- **MC Julia capability-status MERGED (2026-08-02).** PR #173 → `main`.
- **X/covariate light logLik cohort 1 MERGED (2026-08-02).** PR #170 → `main`.
  Rose fence: not full family parity.
- **Default-route NB2/Beta per-trait φ MERGED (2026-08-02).** PR #169 → `main`.
- **Catch-up light gllvmTMB logLik oracles DONE (2026-08-01).** Named-route
  **63/63**. Rose fence: **not** full family parity.
- **Codex restart handoff for Phylo Model A redesign (2026-06-30).** PR #127
  closed/parked. Do not orphan.
  `docs/dev-log/handover/2026-06-30-codex-handover.md`.
- **Phase 0 — Team and memory scaffolding (complete, 2026-05-30).** PR #1.
- **Phase 1.1 — O(p) node-frame gradient (complete, 2026-05-30).** PR #2.
- **Phase 1.0 — RCall.jl parity suite (live on catch-up branch, 2026-08-01).**
  Light logLik oracles green on named routes; still not “full family parity.”

- **Core 0.7.0 + AGHQ M2 ledger — COMPLETE (2026-09-01, lane codex/core070-aghq-20260830).**
  533/533 required manifest rows accounted: 222 bound on verified Totoro batch
  receipts + 311 receipted dispositions (142 needs-Julia-surface, 44 spec-defect,
  125 pending maintainer decision incl. the confirmed nobs and binomial-cloglog
  cross-engine defects). Rose audit round-1 blockers fixed. Unpushed; see
  docs/dev-log/after-task/2026-09-01-m2-ledger-complete.md.

- **Core 0.7.0 + AGHQ lane (2026-09-02, Claude).** First uncancelled CI run on
  `codex/core070-aghq-20260830` (33622687447): both Julia jobs red for test-side
  reasons (deprecation-shim wording vs `@test_deprecated`; a 1e8-offset fixture at
  rtol 1e-9) plus one open NB2 Wald NaN on 1.12.7 — fixes applied, one push approved.
  ZI-trio ADEMP campaign done on Totoro (6000 fits). True-parity decision map at
  `docs/dev-log/core070/true-parity-decision-map.md`; maintainer: one-directional
  claim, oracle stays 0.7.0, second-order scope SE + vcov block + Wald endpoints.

Update this snapshot after every after-task report.

## Pre-publish gate

Before any user-facing change reaches `main`, Rose runs a narrow audit:
README, CLAUDE.md, AGENTS.md, docs, and CHANGELOG are scanned against the
engine for stale claims, broken refs, and unsupported assertions. The
`rose-pre-publish-audit` skill drives this. It is mandatory before any
release/tag, registry action, or public capability promotion.

## Merge authority

- **Self-merge (low risk):** documentation, after-task reports, audits,
  test additions that don't widen tolerances, recovery checkpoints.
- **Maintainer approval required (high risk):** any API change, formula
  grammar change, likelihood parameterisation change, version bumps,
  `.codex/agents/*` or `.agents/skills/*` edits, AGENTS.md or CLAUDE.md
  edits beyond Phase-state snapshot updates.

### Open PR cap (Shinichi, 2026-12-22)

- Small fixes share one PR. Do not open one PR per small fix.
- A session with three open PRs in this repository lands or closes one of them before it opens another.
- Age or draft status alone is never a reason to close a PR.

## Definition of Done

A task is done only when **all** of these are present:

1. Implementation in `src/`.
2. Tests in `test/` exercising the change, passing under `Pkg.test()` (full,
   incl. quality tools) and `julia --project=. test/runtests.jl` (core).
3. Docstrings on every new exported symbol.
4. Worked example or reference entry in `docs/` if the change is
   user-facing.
5. Updated `docs/dev-log/check-log.md` entry.
6. After-task report at `docs/dev-log/after-task/YYYY-MM-DD-*.md`.
7. Rose audit verdict — explicit OK or list of remaining blockers.

## Routines and robustness

| Routine | Form |
| --- | --- |
| Evidence-first rehydration | `git status` + `git rev-parse --short HEAD` + `gh run list --limit 3` before assuming repo state |
| Pre-edit lane check | `gh pr list` + `git log --all --oneline --since="6 hours ago"` before editing AGENTS.md, CLAUDE.md, or shared design docs |
| Named-perspective reporting | Status reports speak as Ada and name which perspectives reviewed |
| Recovery checkpoint | `julia --project=. tools/julia-checkpoint.jl --goal "..." --next "..."` writes a snapshot under `docs/dev-log/recovery-checkpoints/` |
| Local checks before push | `Pkg.test()` clean (full, incl. Aqua/JET); local Documenter build clean if docs touched |
| Verify CI green | `gh run view` after every push, before claiming green |
| Confidence Eye contract | Pale CI region + darker outline + darker center mark + hollow point-estimate circle; Florence owns the CairoMakie.jl port |
| Cross-project learning | Routinely scan the sister/twin projects — **gllvmTMB** (our R twin; pkgdown + repo), **drmTMB** + **DRM.jl** (the DRM family) — at session start, before docs/API slices, and at phase boundaries. Port good ideas *and improve them*; share ours back. Log in the cross-pollination tracking issue (#13). |

## Hard boundaries

- **No engine surgery on R's `gllvmTMB`** from this repo. That R package
  is a read-only reference.
- **No push without an explicit instruction** from the maintainer. Always
  commit locally first; ask before pushing.
- **Never `git add -A`** or `git add .`. Stage by name only — disjoint
  agents may be editing in parallel.
- **Test commands:** `Pkg.test()` is the full suite (incl. Aqua/JET; what CI
  runs); `julia --project=. test/runtests.jl` is the quick core run. The old
  `can not merge projects` breakage is resolved — verified macOS + CI.
- The benchmark / comparison repo (`gllvmTMB-julia-bench/`) stays local
  and is intentionally separate from this repo.
- **Private-provenance rule.** One collaborator's name (recorded only in
  the maintainer's private notes) must never appear in any public artifact:
  READMEs, docstrings, tutorials, commit messages, CHANGELOG, Documenter
  pages, or this file. The edge-incidence representation cites Bolker's
  `phylog.rmd` only. `.gitignore` carries the guard patterns; consult the
  private notes for the specific name and patterns — do not transcribe
  them here.

## Engine Quality Battery

Every algorithm shipped in Phase 1 (and every family in Phase 3) passes
**Workflow Q** — seven parallel checks before merge:

1. **FD verification** — numerical-gradient check ≤ 1e-6.
2. **Cross-check** — vs reference implementation in repo ≤ 1e-8.
3. **R-parity** — vs `gllvmTMB` via RCall.jl ≤ 1e-6, gated by
   `ENV["GLLVM_PARITY_TESTS"] == "1"` (off by default in CI).
4. **JET.jl pass** — zero type instability in the hot path.
5. **Allocs.jl pass** — zero allocation in the inner loop.
6. **Aqua.jl pass** — project hygiene clean.
7. **Multi-shape** — balanced + caterpillar trees; p ∈ {100, 1000, 10000}.

Failure on any check kicks the algorithm back to draft. After the battery
passes, Florence renders a speedup plot vs `gllvmTMB`, an after-task audit
is written, and Rose signs off. Workflow Q is the keystone routine —
defined in §7 of the reference plan.

## Cursor Cloud specific instructions

This is a pure Julia library — there is **no service, server, or UI to run**.
"Running the app" means loading the package and fitting a model, e.g.
`using GLLVModels; fit_gaussian_gllvm(y; K = 2)` (see the README Quick start).

- **Julia toolchain.** Julia (1.10 LTS, the CI primary) is installed via
  `juliaup` at `~/.juliaup/bin`. It is on `PATH` only through `~/.bashrc` /
  `~/.profile`, so non-login shells may not see `julia`; use the explicit
  `~/.juliaup/bin/julia` (or `source ~/.bashrc`) if `julia` is not found. The
  package depot and instantiated deps live in `~/.julia` and persist in the VM
  snapshot; the startup update script only refreshes them.
- **Do NOT run two Julia processes at once.** The ForwardDiff-based family
  fitters allocate several GB per fit; two concurrent `Pkg.test()` /
  `runtests.jl` / fit processes GC-thrash the 16 GB VM and *look* hung (minutes
  with no output at 100% CPU) when they are really just starved. Run tests and
  heavy fits **single-process** and be patient. If a run appears stuck, first
  check `ps -eo pid,pcpu,etimes,comm | grep julia` for a second Julia before
  assuming a real hang.
- **The full suite is slow (~50 min, single core).** Standard commands are in
  the "Standard commands" section above. `Pkg.test()` (canonical, incl.
  Aqua/JET) resolves a temp env and takes ~50 min here — first-run
  ForwardDiff/Optim compilation dominates. Long-pole files:
  `test_zero_inflated.jl`, `test_confint_family.jl`, `test_lv_ci.jl`,
  `test_missing_response_extra.jl`. Expect little interim stdout (the outer
  `Test Summary` prints at the end); this is normal, not a hang.
- **Core vs full run.** `julia --project=. test/runtests.jl` is the quick core
  run and **skips Aqua/JET** — `test_quality.jl` detects their absence and
  `@test_skip`s gracefully. Only `Pkg.test()` (which merges the parent package
  with `test/Project.toml`) exercises the Aqua hygiene + JET type-stability
  gate. Running `julia --project=test …` directly will fail because the test
  project does not list `GLLVM` as a dependency — that merge is Pkg.test-only.

<!-- graft:start -->
## Graft — repo context graph

This repo is indexed in `graft/`: small linked markdown nodes that explain each
system and carry exact file:line spans, kept in sync with the code through git.

For ANY task here — understanding how something works, finding where code lives,
or scoping a change — get context from the graph before grepping or opening
source files. Re-ask freely (it's cheap) and reuse literal identifiers you
already have (symbol, error string, file name) as the query. New to this repo?
Run `graft map` first — a token-budgeted orientation (dir clusters, hubs,
hotspots), no LLM, no key.

- Run `graft ask "<your question>" --source` → ranked nodes with the relevant
  code spans inlined (each hit's ≤8-line crux by default; `--full` for whole
  definitions when the crux isn't enough). Match the tool to the task shape:
  for understanding or editing, the top node IS the answer — cite its
  `covers:` file:line spans and edit straight from `--source`. For
  exhaustive tasks ("every occurrence / every caller of this pattern"), ranked
  results are top-N, not complete — run `graft grep "<literal>"` instead
  (exhaustive over indexed files, grouped by enclosing symbol), falling back
  to raw `grep -rn` only for unindexed files.
- `graft skeleton <file>` → every definition's signature + span, ~10× cheaper
  than reading the file; use it to skim an API surface.
- `graft callers <symbol>` gives precomputed, exact edges — who calls this.
  Add `--direction out` for what it calls, or `--depth N` to walk
  transitively for the full blast radius. For structural questions, skip
  ranking and use this directly.
- Or browse: `graft/INDEX.md` lists every node; follow the links.
- Monorepos and folders of multiple repos rank fairly across sub-projects —
  hits carry `[scope/]` labels naming which one they're from. Narrow with
  `graft ask "<task>" --in <scope>/` once you know where you're working.

If a returned span is truncated ("+N more lines"), open the file at that exact
range before finalizing. Only open source files when a node genuinely lacks a
needed detail, and then at the exact file:line the node points to — never
re-read whole files.

After big code changes, refresh the graph with `graft build` (deterministic,
no API key, $0).
<!-- graft:end -->
