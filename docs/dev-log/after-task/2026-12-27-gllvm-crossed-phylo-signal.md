# Crossed Gaussian phylogenetic signal report

## 1. Goal

Expose the crossed Gaussian signal report in ordinary Julia and compare
it with pinned R on the same measured responses and source covariance.

## 2. Implemented

Ordinary `extract_phylo_signal` accepts the fitted `phylo_level` and
`cluster_level` on a complete Gaussian fit made with explicit sources.
The cluster selector must identify an independent diagonal on the
phylogenetic grouping. The response table gives the phylogenetic and
ordinary cluster shares of the latent cluster variance.

## 3a. Decisions and Rejected Alternatives

Both engines calculate the denominator from the phylogenetic variance
and the non-phylogenetic diagonal at the same cluster. The independently
fitted unit source and the observation residual stay outside the sum.
Julia compares the grouping of measured rows so equivalent source
projections can use different node indices. It refuses a second
ordinary source on that same grouping and a phylogenetic provider
proportional to the cluster identity.

## 4. Files Touched

The report is in `src/phylo_latent_postfit.jl`. The paired fixture is
in `tools/r_oracle/phylo_signal_crossed.R` and `.jl`. The parity
guide shows ordinary `gllvm` with explicit sources and the pinned R
formula using `indep(...)` for the cluster term.

## 5. Checks Run

The pinned and naming R packages generated five identical files.
30 Julia checks passed on the crossed fixture. The neighboring
bare, single-kernel and native tests passed 222 assertions.
Both tutorial blocks ran and rendered, with 12 values matched on
three response rows. The maximum gap was 1.54e-6. The local Julia
site verified 51 source hashes, 39 pages, 25 navigation targets,
the new examples and the existing R reference.

The R pin is `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia branch base is `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main is `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The Julia fixture reverses the index numbers of the ordinary cluster
nodes while preserving the measured-row partition. It checks that
a positive fitted unit variance cannot enter the denominator.
Deliberate source changes exercise a mismatched partition,
a proportional provider and a second source on the same grouping.

## 7a. Issue Ledger

One new crossed case brings the ledger to 823 scoped cases across
136 of 284 entries. Another 148 have no scoped case. Both inventory
deletion controls passed.

## 8. Consistency Audit

The guide distinguishes the measurement-unit ID used to build the
Julia response matrix from the unit grouping used for random effects.
It supplies response labels in fitted order. Existing single-source
and joint native Julia methods retain their established calls.

## 9. What Did Not Go Smoothly

The earlier positional comparison misaligned R's nonalphabetical
response order and Julia's sorted long-format order. The paired test
now joins rows by label before comparing values. Pinned R produced the
same fixture with the preferred `indep(...)` and the legacy `unique(...)`
spelling for the cluster diagonal.

## 10. Known Residuals

This report covers the checked complete Gaussian model with a single
independent non-phylogenetic cluster diagonal. Multiple sources on
the phylogenetic grouping, non-Gaussian fits and intervals remain open.

## 11. Team Learning

Check grouping partitions rather than the numeric indices used to
encode them. Compare fitted denominators before interpreting variance
ratios.

Memory receipt: D-392 and the pinned crossed Gaussian signal evidence.
Golden Set: different source node orders, nonzero unit variance,
and an explicitly refused wrong grouping.

## 12. Cross-Product Coverage

Named Gaussian crossed signal points with the default and auto link
columns and the checked source selection refusals.

`does NOT cover`

Non-Gaussian or augmented source fits, multiple ordinary cluster
sources or confidence intervals.
