# refs #1181: documented Poisson Laplace weights behaviour (K = 0 vs K ≥ 1).
using GLLVModels, Random, Test
using Distributions: Poisson as DPoisson

function _issue1181_poisson_panel(rng::AbstractRNG)
    p, n = 6, 40
    η = 0.8 .+ 0.3 .* randn(rng, p) .+ 0.6 .* randn(rng, p, 1) * randn(rng, 1, n)
    Y = [rand(rng, DPoisson(exp(η[i, j]))) for i in 1:p, j in 1:n]
    w = Float64.(rand(rng, 1:3, n))
    Ydup = Y[:, vcat([fill(s, Int(w[s])) for s in 1:n]...)]
    return Y, w, Ydup
end

@testset "Poisson weights docs (#1181)" begin
    Y, w, Ydup = _issue1181_poisson_panel(MersenneTwister(101))

    @testset "K = 0: integer weights match duplicated columns" begin
        f0 = fit_gllvm(Y; family = GLLVModels.Poisson(), K = 0)
        fw = fit_gllvm(Y; family = GLLVModels.Poisson(), K = 0, weights = w)
        fd = fit_gllvm(Ydup; family = GLLVModels.Poisson(), K = 0)
        @test f0.converged
        @test abs(fw.loglik - fd.loglik) < 1e-4
        l1 = fit_gllvm(Y; family = GLLVModels.Poisson(), K = 0, weights = 1.0).loglik
        l2 = fit_gllvm(Y; family = GLLVModels.Poisson(), K = 0, weights = 2.0).loglik
        @test abs(l2 - 2 * l1) < 1e-4
    end

    @testset "K ≥ 1: not frequency weights; constant c does not scale loglik" begin
        f1 = fit_gllvm(Y; family = GLLVModels.Poisson(), K = 1)
        fw = fit_gllvm(Y; family = GLLVModels.Poisson(), K = 1, weights = w)
        fd = fit_gllvm(Ydup; family = GLLVModels.Poisson(), K = 1)
        f2 = fit_gllvm(Y; family = GLLVModels.Poisson(), K = 1, weights = 2.0)
        @test f1.converged
        @test isfinite(fw.loglik)
        @test abs(fw.loglik - fd.loglik) > 1e-3
        @test abs(f2.loglik - f1.loglik) > 1e-3
        @test abs(2 * f1.loglik - f2.loglik) > 1e-3
    end
end