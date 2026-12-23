# Q-F6-2: fit_nb_gllvm_grouped defaults to group = 1:p (one dispersion per species),
# as the other grouped fitters do. Was a raw UndefKeywordError.
using Test, GLLVModels, Distributions, Random

@testset "fit_nb_gllvm_grouped default group = 1:p" begin
    rng = Random.Xoshiro(15)
    p, n, K = 5, 40, 1
    Λt = 0.7 .* randn(rng, p, K); z = randn(rng, K, n)
    Y = [rand(rng, NegativeBinomial(3.0, 3.0 / (3.0 + exp(1.0 + (Λt * z)[i, j])))) for i in 1:p, j in 1:n]
    kw = (iterations = 60, g_tol = 1e-4)
    f0 = fit_nb_gllvm_grouped(Y; K = K, kw...)
    @test f0 isa NBGroupedFit
    @test f0.group == collect(1:p)
    @test length(f0.r_group) == p
    f1 = fit_nb_gllvm_grouped(Y; K = K, group = collect(1:p), kw...)
    @test f0.loglik == f1.loglik && f0.β == f1.β && f0.Λ == f1.Λ
    # n_init route takes the default too
    @test fit_nb_gllvm_grouped(Y; K = K, n_init = 2, kw...).group == collect(1:p)
    # an explicit group still wins
    f2 = fit_nb_gllvm_grouped(Y; K = K, group = [1, 1, 2, 2, 2], kw...)
    @test length(f2.r_group) == 2
end
