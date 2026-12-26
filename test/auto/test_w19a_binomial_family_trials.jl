module TestW19ABinomialFamilyTrials

using Test, GLLVModels, Random, StatsModels
using Distributions: Binomial

@testset "Binomial(n) trial counts (#1523)" begin
    rng = Random.Xoshiro(2702)
    n = 120
    data = (x = randn(rng, n),)
    η = [0.9, -0.8, 0.7] * randn(rng, n)' .+ 0.3 .* data.x'
    prob = 1 ./ (1 .+ exp.(-η))
    Y = [rand(rng, Binomial(10, p)) for p in prob]
    N = fill(10, size(Y))
    @test maximum(Y) > 1

    direct(y; kw...) = fit_gllvm(y; K = 1, kw...)
    intercept(y; kw...) = gllvm(@formula(y ~ 1), y, data; K = 1, kw...)
    covariate(y; kw...) = gllvm(@formula(y ~ 1 + x), y, data; K = 1, kw...)
    # With K omitted, selection calls fit_gllvm again for each candidate.
    selected = fit_gllvm(Y; family = Binomial(10), Kmax = 1)
    @test selected.loglik ≈ direct(Y; family = Binomial(), N = N).loglik
    @test isinf(selected.loading_ridge)

    binary = Int.(rand(rng, size(Y)...) .< prob)
    @test extrema(binary) == (0, 1)

    @testset "$route" for route in (direct, intercept, covariate)
        explicit = route(Y; family = Binomial(), N = N)
        inferred = route(Y; family = Binomial(10))
        @test isfinite(inferred.loglik)
        @test inferred.loglik ≈ explicit.loglik
        @test inferred.β ≈ explicit.β
        @test inferred.Λ ≈ explicit.Λ
        if route === covariate
            @test inferred.γ ≈ explicit.γ
            @test inferred.N == N
        end
        @test route(Y; family = Binomial(10), N = nothing).loglik ≈ explicit.loglik
        @test_throws ArgumentError route(Y; family = Binomial(10), N = fill(9, size(Y)))
        @test_throws "Binomial(10)" route(Y; family = Binomial(10), N = N)
        default = route(binary; family = Binomial())
        ones_fit = route(binary; family = Binomial(), N = ones(Int, size(binary)))
        @test default.loglik ≈ ones_fit.loglik
        @test default.β ≈ ones_fit.β
        @test default.Λ ≈ ones_fit.Λ
        @test_throws ArgumentError route(Y; family = Binomial())
    end
end

end
