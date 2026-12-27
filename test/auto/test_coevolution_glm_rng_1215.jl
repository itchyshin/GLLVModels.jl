# Q-F18-3: fit_coevolution_glm draws its starting loadings from `rng`
# (default: the global RNG, as before), so a call can be made reproducible
# without Random.seed!.
using GLLVModels, Test, Random, LinearAlgebra, Distributions

@testset "fit_coevolution_glm rng keyword" begin
    n_H, n_P = 6, 6
    A = [exp(-0.4 * abs(i - j)) for i in 1:n_H, j in 1:n_H]
    W = [exp(-abs(i - j) / 3) for i in 1:n_H, j in 1:n_P]
    K = Matrix(make_cross_kernel(A, A, W; rho = 0.5))
    n = size(K, 1); T = 3
    Y = Float64.(rand(MersenneTwister(5), 0:6, T, n))
    kw = (family = Poisson(), d = 1, iterations = 3)

    a = fit_coevolution_glm(Y, K; kw..., rng = Random.Xoshiro(1))
    b = fit_coevolution_glm(Y, K; kw..., rng = Random.Xoshiro(1))
    c = fit_coevolution_glm(Y, K; kw..., rng = Random.Xoshiro(2))
    @test a.Λ == b.Λ && a.β == b.β && a.loglik == b.loglik   # same rng, same fit
    @test a.Λ != c.Λ                                          # different rng, different start

    # an explicit rng leaves the global stream alone
    Random.seed!(7); expected = rand()
    Random.seed!(7)
    fit_coevolution_glm(Y, K; kw..., rng = Random.Xoshiro(3))
    @test rand() == expected

    # default: the global RNG, so Random.seed! still reproduces a fit
    Random.seed!(9); d1 = fit_coevolution_glm(Y, K; kw...)
    Random.seed!(9); d2 = fit_coevolution_glm(Y, K; kw...)
    @test d1.Λ == d2.Λ && d1.loglik == d2.loglik
end
