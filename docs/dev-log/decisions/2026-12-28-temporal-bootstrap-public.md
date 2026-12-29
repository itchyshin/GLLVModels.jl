# Explicit R seed sequence for temporal bootstrap

Pinned source is gllvmTMB 217a2e6b3408e050da44018af4387ef4a8a3dc96,
`R/temporal-bootstrap.R` and `R/methods-gllvmTMB.R`. Its bootstrap
selects distinct replicate seeds and uses R's default normal inversion
for each simulated response panel.

Julia keeps the native bootstrap stream as the default.
`rule = :gllvmtmb` uses R's integer rejection sampling for replicate
seeds and the shared R normal inversion routine. The Julia fit and
refit own the model parameters, objective and convergence report. A
supplied integer seed makes the cross-engine sequence reproducible.
An omitted seed uses the chosen Julia RNG to obtain a private base seed.

The matched AR1 and OU tests check seeds, simulated responses and refit
results. An independent run sends the same R-simulated responses to
Julia and checks the refit objectives separately. The paired scope is
standalone independent Gaussian temporal models without replicates.
