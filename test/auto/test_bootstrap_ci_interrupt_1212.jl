# bootstrap_ci keeps a failed replicate as NaN, but an InterruptException
# (Ctrl-C) raised by a refit must stop the bootstrap, not be logged and skipped.
using Test
using GLLVModels
using StableRNGs

@testset "bootstrap_ci rethrows InterruptException from a refit" begin
    p, K, n = 4, 1, 60
    Λ = reshape([1.0, 0.8, -0.6, 0.5], p, K)
    y = Λ * randn(StableRNG(20261212), K, n) + 0.5 * randn(StableRNG(1212), p, n)
    fit = fit_gaussian_gllvm(y; K = K)
    @test !GLLVModels._has_gaussian_record(fit)   # the per-replicate refit route
    calls = Ref(0)
    interrupting(yb; kw...) = (calls[] += 1; throw(InterruptException()))
    @test_throws InterruptException bootstrap_ci(fit; y = y, n_boot = 5, seed = 1,
                                                 _refit = interrupting)
    @test calls[] == 1                             # stopped at the first replicate
end
