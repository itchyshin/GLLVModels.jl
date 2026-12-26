# Issue #1116: ZIP on mvabund::spider — default warm start can hit the iteration cap; `n_init`
# and the single budget continuation reach higher log-likelihood / proper g_tol convergence.
# Full 12×28 (K = 2) is the reported case; this file uses the same 6-species subset as
# #573's ZIP stall fixture so the regression stays CI-friendly (~4 min).
using Test, GLLVModels

const _SPIDER1116 = Float64[
    25 0 15 2 1 0 2 0 1 3 15 16 3 0 0 0 0 0 0 0 0 7 17 11 9 3 29 15;
    10 2 20 6 20 6 7 11 1 0 1 13 43 2 0 3 0 1 1 2 1 0 0 0 1 0 0 0;
    0 0 2 0 0 0 0 0 0 1 2 0 1 0 0 0 0 0 0 0 0 16 15 20 9 6 11 14;
    4 30 9 24 9 6 16 7 0 0 1 0 18 4 0 0 0 0 0 0 0 0 0 0 2 0 0 0;
    60 1 29 7 2 11 30 2 26 22 95 96 24 14 0 0 0 0 0 0 1 2 6 3 11 0 1 6;
    4 9 1 25 17 34 16 3 0 0 0 0 22 32 3 4 2 0 3 2 2 0 0 0 6 0 0 0]

@testset "ZIP n_init spider subset (#1116)" begin
    Y = _SPIDER1116
    pf = fit_poisson_gllvm(Y; K = 2)
    f1 = fit_zip_gllvm(Y; K = 2)
    @test f1.loglik >= pf.loglik - 1e-6

    f2 = fit_zip_gllvm(Y; K = 2, n_init = 2)
    @test f2.loglik >= f1.loglik - 1e-9
    @test f2.converged
    @test f2.loglik > f1.loglik + 1.0
    @test fit_gllvm(Y; family = ZIPoisson(), K = 2, n_init = 2).loglik == f2.loglik
end