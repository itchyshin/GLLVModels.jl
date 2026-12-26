# After-task — lane 81 wave 2: `fit_gllvm_mi` dispersion-family inventory (#1695)

Date: 2026-12-08. Branch `cursor/parity-1207n-disp-group-bb3c` (stacked draft #1695,
parent #1671). Refs #1649.

## Goal

Lane 77 found gllvmTMB fits `mi(x)` missing-predictor models with per-trait
dispersion (`disp_group`) for NB1, tweedie, lognormal, student and betabinom, but
`fit_gllvm_mi` does not accept them. For each family, in order NB1, lognormal,
student, tweedie, betabinom: check whether GLLVModels.jl already implements the
family elsewhere and whether `fit_gllvm_mi` can route to the existing likelihood
with the **smallest src hunk** (no new keyword, no new export, no default change;
existing family objects only). Pin the ones that route cleanly against VM
gllvmTMB fixtures at the scorecard tolerance; list the rest under DECISIONS.

## Outcome

**No family could be routed with a contained smallest hunk. No `src/` change, no
new fixture, no new pin.** Existing pins are untouched and bit-identical.

All five families *are* implemented elsewhere (each has a family marker and a
`fit_gllvm` route with per-trait dispersion), but each is blocked from the
`fit_gllvm_mi` augmented-`(z, x)` Laplace by one of: a concrete-`Float64`
dispersion field that cannot carry the ForwardDiff `Dual` the mi optimiser builds
(`_mi_with_disp(family, exp(θ...))`, `autodiff = :forward`); a second estimated
dispersion parameter that the mi θ-packing (one `log`-dispersion) has no slot for;
or no GLM `_glm_*` interface at all. Each fix is a change to a *different*,
shared, exported family type or an API/packing decision — not a smallest hunk in
the function this row names, and not a bug in `fit_gllvm_mi`.

### Evidence (Julia 1.10.14, this branch head `7306ae5e5`)

Dual-carrier probe — can `_mi_with_disp` build the family marker with a `Dual`?

```
NB2 (Distributions.NegativeBinomial) => OK
NB1                                   => FAIL  MethodError: Float64(::Dual)
BetaBinom                             => FAIL  MethodError: Float64(::Dual)
TweedieED                             => FAIL  MethodError: Float64(::Dual)
StudentTFamily(ν = 4 fixed, σ = Dual) => OK
```

`_nb1_fisher_mu` *does* survive ForwardDiff (`d/dφ` finite), so NB1's only blocker
is the non-parametric struct, not its Fisher-information sum.

From the gllvmTMB source (read-only reference, commit `79f276a56`): the student
family "fits one log-sigma **and** one log(df-1) per trait (df > 1; pass `df = 3`
to fix df)", and tweedie's variance function `Var = φ·μ^p` estimates `φ` **and**
`p`. Both are genuinely two-parameter per trait.

### Per-family blocker

| Family | Implemented elsewhere | Blocker for `fit_gllvm_mi` | Verdict |
| --- | --- | --- | --- |
| NB1 | `NB1`, `fit_nb1_gllvm(_grouped)` | `struct NB1; φ::Float64; end` can't carry a `Dual`; routing needs `NB1{T}` (change to an exported family type) | DECISIONS |
| lognormal | `Lognormal`, closed-form Gaussian-on-`log(y)` | no GLM `_glm_score`/`_glm_weight`/`_glm_logpdf`; the mi path is GLM-Laplace structured | DECISIONS |
| student | `StudentTFamily{N,T}`, `fit_gllvm` | two params per trait (σ scale + df) and IdentityLink; mi packs one log-dispersion | DECISIONS |
| tweedie | `TweedieED`, `fit_gllvm` | concrete `Float64` fields + two params (φ, power p); mi packs one | DECISIONS |
| betabinom | `BetaBinom`, `betabinomial_*_marginal_loglik_laplace` | `struct BetaBinom; φ::Float64; end` can't carry a `Dual`; also needs trial counts | DECISIONS |

## LOCAL-CI (this Linux VM, Julia 1.10.14, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4`)

- `test/auto/test_parity_miss_miss_control_disp_group.jl` — 174 passed, 0 failed.
  The exact `==` shared-baseline pins (lines ~88–93) pass on Linux; Antigravity
  reports they miss by ~1e-10–1e-8 on Apple arm64 (D-1695-pins, known Mac-only).

## DECISIONS proposal

1. NB1 / betabinom / tweedie `fit_gllvm_mi` support each needs the family marker
   parametrised (`NB1{T}`, `BetaBinom{T}`, `TweedieED{T}`) so it can carry a
   ForwardDiff `Dual`, plus the per-family mi glue (`_xs_glm`, `_xs_logker_sum`,
   `_mi_canonical_link`, `_mi_has_dispersion`, `_mi_logdisp0`, `_mi_with_disp`,
   `_xs_supported`, init). Tweedie additionally needs a slot for the power `p`.
   These are engine/ADEMP slices on shared family types, out of scope for a
   tests+fixtures lane. Rec: one engine slice per family, parametrise-first.
2. student needs two per-trait dispersion params (σ + df) or a fixed-df API, plus
   IdentityLink routing in the mi path. API decision. Rec: defer.
3. lognormal has no GLM score/weight (closed-form Gaussian-on-`log(y)`). Routing
   it needs either a Gaussian-on-`log(y)` GLM adapter for the mi `_xs_glm` or a
   separate closed-form FIML mi path. Engine decision. Rec: defer.
4. D-1695-pins (Mac-only shared-baseline mismatch): pins stay exact; routed to
   Shinichi's 3 PM card. See the #1695 comment.
