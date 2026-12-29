# Gaussian phylogenetic signal report

## 1. Goal

Compare the named phylogenetic signal point report with pinned R on
a bare Gaussian phylogenetic fit and an ordinary Gaussian kernel fit.
Measure which fitted terms enter the crossed model's denominator.

## 2. Implemented

Julia's ordinary `extract_phylo_signal` can return the R-shaped
point table for the verified Gaussian fits. It accepts response labels
in fitted order. The auto option adds the link share column, which
is zero for a positive Gaussian denominator. The bare phylogenetic
fit retains its native Julia call.

## 3a. Decisions and Rejected Alternatives

In these single-kernel fits, the phylogenetic covariance supplies the
whole latent denominator. A separate R fit with crossed unit and
cluster effects confirms that (V_eta) includes phylogenetic variance
and the non-phylogenetic cluster diagonal. It excludes a separately
fitted unit latent effect. The crossed fit has a separate shared-residual
Julia branch, so its public wrapper was left with that lane.

## 4. Files Touched

The report lives in `src/phylo_latent_postfit.jl`. Paired checks
are in `tools/r_oracle/phylo_signal.R` and `.jl`. The parity
guide adds a signal example after the single-kernel fit.

## 5. Checks Run

The R pin and naming candidate produced six byte-identical files.
91 Julia assertions passed for the named signal tables, fitted
likelihoods, estimator option spellings and input refusals.
The native phylogenetic and joint signal tests passed 131 assertions.
Both examples ran and rendered, with 20 values on four matched rows.
The largest difference was 1.43e-6 in the fitted denominator.

A crossed pilot through ordinary `gllvm` with explicit sources
matched the R likelihood within 3.77e-9. After aligning responses
by label, the largest signal and denominator gaps were 1.26e-6 and
1.54e-6. This pilot compared fitted components directly. The public
Julia signal extractor still requires source selection for this fit.

The local Julia site verified the 51 source hashes, 39 pages,
25 navigation targets, the paired examples and the existing R reference.

R pin `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The nonalphabetical labels on the bare fit check that response order
survives extraction. The test separately checks `V_eta` and the
derived ratio because a ratio of one alone can hide a wrong denominator.
The crossed R pilot directly checks its denominator against the sum
of two independently extracted fitted variances.

## 7a. Issue Ledger

Two cases bring the ledger to 822 scoped cases across 136 of 284
entries. Another 148 have no scoped case. Both deletion controls passed.

## 8. Consistency Audit

The guide builds on the same ordinary Julia and R fitting workflow.
The native Julia point report keeps its default columns and its
existing interval refusal.

## 9. What Did Not Go Smoothly

The crossed R formula names the response grouping on its right-hand
side. Julia's explicit-source long workflow uses `value ~ 1` to
supply one intercept per response. Julia sorts the response labels.
Comparing by label removes the apparent covariance and signal gaps
from the first positional comparison.

## 10. Known Residuals

The named Julia report covers the checked single-source Gaussian
point fits. The crossed model's public report and confidence intervals
are open. The R oracle refuses intervals with the auto link denominator.

## 11. Team Learning

Compare fitted variance components before ratios. Test that a unit
effect cannot enter the cluster denominator even when both are positive.

Memory receipt: D-392 and the pinned Gaussian phylogenetic signal evidence.
Golden Set: ordered labels, one shared kernel, an absent link variance,
and a crossed model with positive cluster and unit components.

## 12. Cross-Product Coverage

Bare and dense-kernel Gaussian point reports on the fitted latent scale.

`does NOT cover`

Crossed public reports, non-Gaussian signal estimates or interval parity.
