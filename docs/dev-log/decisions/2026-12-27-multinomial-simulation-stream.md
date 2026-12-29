# Seeded multinomial training draws

The ordinary Julia formula fit exposes training draws as a contrast-row
matrix. A column is one replicate. The baseline is a block of zeros.
Each remaining category sets one position in the corresponding block.
The order is the one used by the fitted link report, including retained
unmeasured observations. Simulation draws the missing observation's
category before masking its block. This preserves the seed-to-row
mapping used by R. Likelihood weights do not mask a measured row.

The pinned gllvmTMB implementation is in `R/methods-gllvmTMB.R` at
`217a2e6b3408e050da44018af4387ef4a8a3dc96`. It makes one
probability-weighted `sample.int` call per category group. R's single
draw without replacement normalizes the weights, then uses the descending probability permutation
before comparing the uniform with its cumulative probabilities.
The Julia method uses the existing fit-local R uniform stream and an
index heapsort to reproduce the tie order. It computes the permutation
and cumulative probabilities once per fitted observation.

The R behavior references are [weighted sampling in R 4.5](https://raw.githubusercontent.com/wch/r-source/R-4-5-branch/src/main/random.c)
and [descending heapsort in R 4.5](https://raw.githubusercontent.com/wch/r-source/R-4-5-branch/src/main/sort.c).
The focused oracle separately compares the sampler at supplied
probabilities and the public simulation on independently fitted models.

## Contrast residuals

The residual reference is pinned gllvmTMB's `R/predictive-diagnostics.R`.
Each observed outcome is encoded as zero or one in each nonbaseline
contrast. A missing outcome's zero sentinel is retained with the
`missing_response` status. The exact report has no CDF for this
unordered outcome and reports `unsupported_family` on measured rows.

For simulation ranks, let `L` be simulated contrasts below the observed
indicator and `T` the ties among `S` simulated responses. The rank
probability is `(L + U * (T + 1)) / (S + 1)` for a unit uniform `U`.
Normal-scale residuals apply the standard normal quantile to the
clipped rank probability. The simulation uses the requested seed.
The tie stream starts at one greater than that seed and allocates
uniforms to the measured rows in the filtered report. Contrasts
within one observation share its categorical simulation draw.

## Predictive figures

The pinned reference for the three figures is `R/predictive-diagnostics.R`
in gllvmTMB. Q–Q points use the simulation-rank report. The plotted line
uses the sample and theoretical quartiles. Grouped checks compare the
observed indicator statistic with the simulated median and central
95% interval, with missing outcomes excluded. Density overlays retain
the fitted row and replicate identities in their data and omit missing
indicator values from the density estimate.

The existing Julia renderers draw all three figures. Julia reports the
unsupported exact Q–Q request when called. Pinned R first creates a
figure object with residual metadata and then raises an error when
ggplot2 builds its point layer. Count rootograms refuse the checked
categorical fit in both packages.
