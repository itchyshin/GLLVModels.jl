# Rank selection: what Julia and R accept, and what the restart does

The rank-selection guide now holds one table of the response families, source
layouts and scores that named-source selection accepts in Julia and in the R
package gllvmTMB. Each cell reads Both, R, Julia or Neither. The S02, S15 and
S54 sections state that the optional restart is off by default, that the
default can withhold a winner or pick a different rank from R, and give the paired
numbers from the shared fixtures. The S54 paragraph reports the inner-fold
agreement and the outer predictive score separately, limited to its one fixture.

## Checks

Two test files pin the table. `test/auto/test_rank_selection_boundary_table.jl`
checks six listed limits. `test/auto/test_rank_selection_boundary_cells.jl` (new)
re-runs the 47 shared small datasets in `test/fixtures/rank-boundary-table/`: for
one representative family of each table row it checks every column and both kinds
of score (refused with the stated message, or routed), it adds one case for each
distinct refusal message, and it runs a very small COM-Poisson example. It checks
the route, not whether a winner comes back. The file header lists the 17
accepted-route cells left out because each took more than 2.5 seconds; those rest
on the one-time comparison. Runtime is about three minutes with
`--check-bounds=yes`. The other families in a row are not tested.

Pinning the table found one wrong cell: the one-time comparison called R's
`select_lv()` with a `control` argument that `COMPoisson()` refuses, so R looked
unable to run COM-Poisson blocked CV. With default controls R accepts it for two
fixed kernels at one grouping. The COM-Poisson row now reads Neither / R in the
two-source column; Julia needs a kernel plus an identity group source.

The branch now includes the current origin/main (including the change that makes
`select_lv()` refuse the R names `d_max`, `K_max` and `method`). The guide's
sentence about the unnamed sweep was rechecked against it and now mentions that.

Totoro runs on Julia 1.10.14 and 1.13.5 covered the focused rank tests, the paired
fixtures and the table tests at the tested head. `verdict.txt` in
`docs/dev-log/rank-selection/receipts/parity-finish/P4/final2/` of the evidence
worktree names the exact heads and gives pass, fail, error and skip counts; this
report carries none so that it does not move the tested head.

## Limits

No selector code or default changed. The table rests on one small dataset per
family and layout, so it records the route a call takes, not whether your data
will give a winner. Items left for decision: R returns no winner, where Julia
fits, for several two-source layouts; Julia needs `site_groups` for blocked CV
where R refuses it; making the restarts the default.
