## Design note: convergence status at a Heywood boundary (P182 / #1284)

**As landed (25 December 2026, decision D-388 item 5).** The 0.999 cut and the three public names below were approved. The code is in `src/gaussian_fit_verdict.jl`, not `src/fit.jl`. The verdict and the names of the parameters at a limit are now also stored in `fit.convergence`; the accessors read it for the phylogenetic block and compute the Heywood traits from the estimates. The text below is the proposal as first written, except its last section.

### Rule being implemented
`converged = true` only at an interior optimum. Bound, Heywood and active-clamp each get their own status plus a warning naming the parameter (SHINICHI-0545 / BRIAN-1430-1117). This PR covers the Heywood case on the Normal path only.

### How gllvmTMB reports status today (read-only check)
- `gllvmTMB` has no status enum. It returns a boolean `converged` (optimiser code 0, finite objective, gradient below tolerance, no premature stop) plus separate flags: `pd_hessian`, `max_gradient`, and `boundary_flags` strings (`variance_near_zero...`, `correlation_near_boundary...`) in `gllvmTMB_diagnose` / `sanity_multi` (R/diagnose.R).
- GLLVModels.jl already mirrors that: `fit.converged::Bool`, and `fit_diagnostic_table` rows `converged`, `variance_boundary`, `correlation_boundary` (`:pass`/`:fail`/`:unavailable`). Precedent for boundaries (Student-t `nu_boundary`, Tweedie `:power_at_boundary`): the boundary forces `converged = false` and a separate field carries the reason.

### Proposal (identical on both sides)
| Item | Julia | R (`gllvmTMB`, for later alignment) |
|---|---|---|
| Boolean | `fit.converged` (false at a boundary) | `converged` (FALSE at a boundary) |
| Status field | `convergence_status(fit)::Symbol` | `convergence_status` (character), same values |
| Values | `:converged`, `:boundary`, `:not_converged` (`:degenerate` arrives with the full rule) | `"converged"`, `"boundary"`, `"not_converged"`, `"degenerate"` |
| Parameter list | `boundary_params(fit)` of `(name, kind)`; Heywood is `kind = :heywood` (`heywood_traits(fit)::Vector{Int}` kept) | `boundary_params` (name, kind) |
| Warning | `@warn` naming the trait index and the remedy | same text |

Why a derived accessor rather than a new `GllvmFit` field: `GllvmFit` is rebuilt at five call sites (intercept wrapper, AGHQ wrapper, loading profile, bridge); a stored field would need all of them changed and could go stale. `convergence_status` is computed from `converged`, `Λ` and `σ_eps`, so it stays correct on every rebuilt copy. If the answer is a stored field, the accessor becomes a field read.

### Heywood definition used
Communality `(ΛΛ')_tt / ((ΛΛ')_tt + σ_eps²) > 0.999` for any trait t (the cut quoted in #1284). Screened only on the plain shared-`σ_eps` model; fits with per-trait B/W variances or a phylogenetic block return no Heywood trait for now (their uniqueness has more parts). The `pervar = true` path (#736) is unchanged.

### Not covered
- Per-trait variance fits (`has_diag`), fits with a phylogenetic block, and REML fits are not screened for a Heywood trait.
- The R side is unchanged.
- Bootstrap refits are not screened and do not warn, so no draw is lost.
- The ordinal methods report coinciding cutpoints, but `fit.converged` of an ordinal fit does not look at them.
