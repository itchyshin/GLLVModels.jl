# Rank selection: what Julia and R accept, and what the restart does

The rank-selection guide now holds one table of the response families, source
layouts and scores that named-source selection accepts in Julia and in the R
package gllvmTMB. Each cell reads Both, R, Julia or Neither. The S02, S15 and
S54 sections state that the optional restart is off by default, that the
default can withhold a winner or pick a different rank from R, and give the paired
numbers from the shared fixtures. The S54 paragraph reports the inner-fold
agreement and the outer predictive score separately, limited to its one fixture.

## Checks

`test/auto/test_rank_selection_boundary_table.jl` pins six of the listed limits
(13 assertions). Totoro runs on Julia 1.10.14 and 1.13.5 covered the focused
rank tests, the paired fixtures, and the guide sections run as written. Julia
1.13.5 differs from 1.10.14 in one fold of the NB1 restart on the original mask
(1.07 against R, 0.00018 on 1.10.14); the winner is the same.

## Limits

No selector code or default changed. The table rests on one small dataset per
family and layout, so it records the route a call takes, not whether your data
will give a winner. Items left for decision: R returns no winner, where Julia
fits, for several two-source layouts; Julia needs `site_groups` for blocked CV
where R refuses it; making the restarts the default.
