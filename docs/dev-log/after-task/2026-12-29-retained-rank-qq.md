# Q–Q plots from retained simulation ranks

## 1. Goal

Draw ordinary response-wise Q–Q plots from the retained count
and Gamma simulation-rank reports.

## 2. Implemented

Use `predictive_check(fit; residual_type = :simulation_rank)`.
The plot orders panels by response label and family.
`diagnostic_table(plot)` returns the original report, including
unmeasured rows retained by the fitted model.

## 3a. Decisions and Rejected Alternatives

Require the requested simulation-rank mode on this Julia route.
Pinned R's omitted mode selects its exact randomized-quantile
diagnostic. Julia's plot uses the same quartile reference line
and keeps its own viewport.

## 4. Files Touched

The method is in `src/r_api_count_missing.jl`. Paired plot oracles
are `tools/r_oracle/retained_rank_qq.{R,jl}`. The parity guide and
Julia help show the explicit public call. The visual report is in
`docs/dev-log/figure-audits/2026-12-29-retained-rank-qq.md`.

## 5. Checks Run

Pinned R and the naming candidate produced six identical plot
tables. They cover 69 reports, 145 panels, 16,472 points, and
290 reference-line endpoints. The rank tables retained 124
unmeasured rows outside the figures. The numerical checks also
cover the plotting-position change between 10 and 11 points.

All 2,853 Julia assertions passed on the live candidate.
The public wide and long examples match all 710 plotted
points within 1.07e-14. Both Julia guide plots were inspected.
The strict local render passed 39 pages, 26 navigation paths
and 679 source inputs. The Q–Q help is on the diagnostics page.
Both subsequent Julia and R local site checks passed.
Receipts are in `../gllvm-runtime/retained-rank-qq-1229/`.

## 6. Tests of the Tests

The wide fit stores the response order c, b, a, while each drawn
plot orders panels a, b, c. The tests preserve the fitted order
in the diagnostic table and independently check panel order.
Parsed SVG circles match the projected quantiles. Back-transformed
SVG endpoints lie on the pinned R quartile line.

## 7a. Issue Ledger

The explicit retained simulation-rank Q–Q route has a tested
case under predictive diagnostics. The complete plotting gate
keeps its wider admission scope.

## 8. Consistency Audit

The two inspected plots show the same point patterns. Julia's
title identifies the requested simulation-rank diagnostic. Pinned
R labels the chart randomized quantile even when given the
simulation-rank report. The two methods use their own viewports.

## 9. What Did Not Go Smoothly

The default mode and figure label differ between the checked
entry points. The tutorial names the desired residual type in
each call. Julia retains its own axis ranges.

## 10. Known Residuals

The scope is a Q–Q plot of retained simulation ranks. Exact
randomized-quantile routing and other plot types have separate
evidence requirements. The package sweep runs on the snapshot
before this bounded Q–Q addition.

## 11. Team Learning

Check the plotted marks and their axis coordinates separately
from the returned diagnostic table. A correct report can still
appear in the wrong panel.

## 12. Cross-Product Coverage

The scope label `does NOT cover` applies to all other retained
plot modes, new-data diagnostics, and DRM.
