# Fitted covariance tables, loading constraints and spatial meshes

## 1. Goal

Verify ordinary reader workflows for covariance reports, confirmatory
loading constraints and spatial model setup.

## 2. Implemented

Covariance extractors accept `format=:report`. The displayed table
hides the internal validation column. Indexing and Tables.jl still
expose the complete rows. The retained long Gaussian route supplies
the named report and preserves its compact native table.
Confirmatory loading constraints accept R's positional arguments and
keep the established keyword calls. The ordinary mesh plot shows
equal scales, visible boundary edges, observations and optional centres.

## 3a. Decisions and Rejected Alternatives

Choose the report format explicitly to preserve Julia's established
return values. In the loading builder, `anchors=nothing` retains the
pinned R automatic-anchor refusal when the first configured group
is absent. Explicit `:auto` can skip that group. The modern ordinary
spatial formula covers the checked legacy R scalar and independent
effects.

## 4. Files Touched

Report methods live in `src/r_api_sigma_table.jl` and
`src/r_api_correlations.jl`. Constructor changes are in
`src/confirmatory_lambda.jl`. Mesh rendering is in
`src/r_api_mesh_plot.jl`. Paired oracle scripts exercise each
workflow. The site links the new runnable examples.

## 5. Checks Run

All 1,027 focused checks and 54 neighboring loading checks passed. All six clean R and Julia guide runs passed. The local Julia site passed 39 pages and 25 navigation targets, and the corresponding local R reference pages were checked. The grouped covariance and correlation regressions retain 13 and 33 baseline failures.

R pin 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia branch codex/api-ledger-1226 at
f2655ddc089f1619e3d5a03acbbef1c1f2571f16 plus local edits.

## 6. Tests of the Tests

Compare the printed columns with the complete indexed table.
Exact pins and implied response covariance are checked independently.
The mesh test compares the edge pairs, boundary and observation
points at equal coordinate scales. The scalar spatial test estimates
the range in both engines and checks its direct likelihood.

## 7a. Issue Ledger

There are 1,214 scoped cases on 268 of 284 pinned keys.
Both inventory deletion controls passed. The legacy R mesh plot
and spatial spelling are covered through their ordinary successors.

## 8. Consistency Audit

The clean paired guides ran in both engines. The confirmatory R fit
can emit a legacy B warning even when supplied the canonical unit
constraint. Both fitted layouts still retain the exact pins.
The R setup helper restored JULIA_PROJECT and reused its initialized
JuliaCall session on a repeated call. Its API disposition is separate.

## 9. What Did Not Go Smoothly

The existing grouped Beta covariance oracle failed 13 tolerance
checks. Replaying the original accessor reproduced those failures,
with a maximum difference about 3.43e-10 against a 1e-10 threshold.
The older two-tier correlation oracle reproduced 33 grouped
failures with the original accessor and a likelihood difference
already present before reporting. Test tolerances are unchanged.

## 10. Known Residuals

The confirmatory matrices retain row and axis order. R also returns
dimnames. The broader inventory, grouped numerical baselines and
package suites remain open.

## 11. Team Learning

Check the fitted likelihood before diagnosing a post-fit table
mismatch. Inspect the visible edges and points independently of the
source triangulation.

Memory receipt: D-392, D-394 and the local GLLVM AGENT_LOG entry.
Golden Set: visible columns, hidden provenance, retained long data,
explicit anchors, two mesh classes, and the estimated spatial range.

## 12. Cross-Product Coverage

The gate label `does NOT cover` applies to other fit families,
held plotting routes, and DRM.
