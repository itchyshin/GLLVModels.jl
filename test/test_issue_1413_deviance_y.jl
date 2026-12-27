# Issue #1413: deviance(fit, Y) requires training response shape.
using Test, GLLVModels, Random, Distributions

@testset "deviance(fit, Y) matches training shape (#1413)" begin
    Random.seed!(2)
    p, K, n = 3, 1, 5
    y = randn(p, n)
    fit = fit_gaussian_gllvm(y; K = K, iterations = 80)
    @test deviance(fit, y) ≈ deviance(fit) atol = 0.0
    @test_throws ArgumentError deviance(fit, randn(p + 1, n))

    p2, n2 = 4, 8
    Y = rand(0:3, p2, n2)
    O = zeros(p2, n2)
    fit_p = fit_gllvm(Y; family = Poisson(), K = 1, offset = O, iterations = 60)
    @test deviance(fit_p, Y) ≈ deviance(fit_p) atol = 0.0
    @test_throws ArgumentError deviance(fit_p, Y[:, 1:(n2 - 1)])

    # An ordinary Gaussian fit records its site count, so the column mismatch is an error too.
    @test_throws ArgumentError deviance(fit, y[:, 1:3])
    ridge = fit_gaussian_gllvm(y; K = K, loading_ridge = 1.0)
    @test deviance(ridge, y) == deviance(ridge)
    @test_throws ArgumentError deviance(ridge, y[:, 1:3])
end

@testset "deviance(fit, Y) when the fit records less than its training shape (#1413)" begin
    G = GLLVModels
    # Poisson without offset, weights or AGHQ: the site count is not on the fit, and the
    # caller is told that it was not checked.
    Random.seed!(2)
    Y = rand(0:3, 4, 8)
    fit_p = fit_gllvm(Y; family = Poisson(), K = 1, iterations = 60)
    d = @test_logs (:warn, r"number of sites \(columns\)") match_mode = :any deviance(fit_p, Y)
    @test d == deviance(fit_p)
    @test_throws ArgumentError deviance(fit_p, Y[1:3, :])

    # Fit types without a Λ matrix used to throw "_loadings not supported" on the correct Y.
    pg = G.PhyloGLMFit(zeros(4), 1.0, NaN, G.LogLink(), Poisson(), -5.0, true, 1)
    @test (@test_logs (:warn, r"number of sites") deviance(pg, Y)) == 10.0
    @test_throws ArgumentError deviance(pg, Y[1:3, :])
    tl = G.TwoLevelFit(ones(4, 1), ones(4), ones(4, 1), ones(4), ones(4, 4), ones(4, 4),
                       2, -5.0, true, 1)
    @test (@test_logs (:warn, r"number of sites") deviance(tl, Y)) == 10.0
    @test_throws ArgumentError deviance(tl, Y[1:3, :])
    ph = G.PhyloGaussianFit(0.0, 1.0, 1.0, 5.0, true, 1)
    sp = G.SPDEGaussianFit(1.0, 1.0, 1.0, 0.0, -5.0, true, 1, zeros(5, 2), zeros(Int, 0, 3))
    mn = G.MultinomialFit(zeros(2), zeros(0, 2), 3, G.LogitLink(), -5.0, true, 1, zeros(2))
    for f in (ph, sp, mn)
        @test (@test_logs (:warn, r"does not record the size") deviance(f, randn(6))) == 10.0
        @test (@test_logs (:warn, r"does not record the size") deviance(f, randn(6, 1))) == 10.0
    end
end
