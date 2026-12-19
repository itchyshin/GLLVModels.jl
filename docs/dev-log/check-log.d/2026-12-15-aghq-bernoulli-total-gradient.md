# Check log for rank-two Bernoulli AGHQ total gradients

Goal #1952. Check the new gradient, fit route and fallback before opening the draft.

- Julia 1.13.4. Set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=1`.
- `julia --startup-file=no --project=. -e 'using GLLVModels, Test; include("test/test_aghq_binomial.jl"); include("test/test_aghq_outer.jl"); include("test/test_aghq_public_binomial.jl")'` passed 251 assertions. The final gradient test set, including an added one-in-thirty response, subsequently passed all ten assertions when run independently.
- `julia --startup-file=no --project=. julia-fit-gradient-benchmark.jl` ran the local synthetic fixture. Six direct fits passed the re-adapted finite-difference stationarity check and had lower negative log likelihood than the matched frozen-node fits. Timing and LRT results are in the after-task note.
- `julia --startup-file=no --project=. -e 'using Pkg; Pkg.test()'` started for the full suite. Its result was pending at draft creation.
- `rg -n 'gradient_kind|frozen_gradient_max' src test` reviewed the estimator and inference metadata. The new optimizer explicitly identifies its convergence gradient. Existing frozen-node confidence interval metadata remains appropriate.
- `git diff --check` passed.

The synthetic benchmark covers one configuration. There is no change to likelihood parameterization, inference, or support for grouped trials, masks or other links.
