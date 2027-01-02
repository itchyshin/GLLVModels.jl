# Wave 76 P1 fixture provenance (29 December 2026)

The focused Julia checks passed 66 Wave 76 assertions, 301 existing fixture-guard assertions, 2,888 test-file assignment assertions, and 3,997 news fragment assertions. The Wave 76 inventory found 56 P1 runners across both fixture roots and `tools/`.

On R 4.6.2, the old guard accepted the version of one installation and the marker of another. The new test reproduces that failure and verifies that the patched guard uses the same installation for both. With the exact P1 source blob and a same-version R test package, the old coefficient diagnostic reached the fit without a build marker. The patched diagnostic stopped for missing and wrong-commit markers and reached the fit with the matching marker.

R code sourced from P1 commit `9539352f66f2db2cc26b1c393e67212a359b60c9` and the Julia boundary test functions agreed on 53 chi-bar-square and variance-LRT cases. The largest absolute difference was 8.33e-17.

Core shard 25/64 on Julia 1.13.5 stopped before the auto tests with one NB2 log-likelihood assertion failure and one missing `JSON3` error after 81 passes. The two affected files and the fitting code are outside this patch.

Package-test shard 1/64 reached `test/test_bridge_x.jl` and was stopped at the six-minute estimate without a result.
