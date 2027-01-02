# Wave 66 generalized-gamma checks

[#2173](https://github.com/itchyshin/GLLVModels.jl/issues/2173) adds deterministic starts to the independent generalized-gamma fitter. The eight-iteration panel gains 0.74919 log-likelihood units with three starts. A separate fit agrees with base R within 1e-14.

Julia 1.13.5 on the Mac passed 3,697 focused assertions, including test-file assignment. Package and direct core entry points each passed 852 assertions on shard 214/479. The Aqua, JET and README shard passed 39. Julia 1.10.14 on Totoro passed all 50 new assertions with bounds checking.

See [the after-task report](../after-task/2026-12-29-w66-gengamma-multistart.md) for the R density, the failing baseline and the fitting scope.
