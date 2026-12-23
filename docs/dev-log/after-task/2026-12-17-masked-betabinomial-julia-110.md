# Fixed counts for the masked beta-binomial rank test

The Julia 1.10.14 main job failed the masked beta-binomial blocked-CV
test twice on merge commit `3b72f62b`. A training fold reached the
binomial limit for traits 1 and 3. The selector withheld its winner,
and assertions that expected a fitted winner then errored.
[First hosted attempt](https://github.com/itchyshin/GLLVModels.jl/actions/runs/49940366919/job/153926515104) ·
[Hosted rerun](https://github.com/itchyshin/GLLVModels.jl/actions/runs/49940366919/job/153957379201).

The fixture generated different counts under Julia 1.10.14 and
1.13.5 with the same Distributions 0.25.136, Optim 1.13.3,
ForwardDiff 0.10.39, and SpecialFunctions 2.9.2. On Linux, both
versions rejected the 1.10 draw in the same fold and for the same
traits. Both scored the 1.13 draw in both folds, with scores agreeing
within `2.3e-13` log units. The three fitted precisions in the first
fold were approximately 6.28, 108.50, and 26.37 on both versions.

The test embeds the previously passing seed 48291 count matrix.
The trial counts, group layout, masks, test assertions, likelihood and
diagnostic threshold are unchanged. All 50 masked-fixture assertions
passed on each Julia version with bounds checks enabled. The
complete-data beta-binomial tests exercise the diagnostic at its
precision threshold. [Julia's guidance on reproducible fixtures](https://docs.julialang.org/en/v1/stdlib/Random/#Reproducibility).

The final Julia 1.13.5 Linux replay passed 113 assertions across the
complete and masked beta-binomial tests. Rose verified all 120 frozen
counts, the original assertions, and the cross-version results.

The full Julia 1.10.14 shard 3 replay on Totoro used the exact test blob
`62402b972f308b3fe1fe8ba14629b675367d8d7a`. It reached the one-hour
limit while executing `test_structured_zib_rank.jl` and exited 124.
The run produced no assertion failures before the timeout and no
full-shard result.
