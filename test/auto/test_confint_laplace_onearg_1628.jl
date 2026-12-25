# #1628: `confint(fit)` on a Laplace / family GLLVM fit (e.g. `PoissonFit`) raised a raw
# `UndefKeywordError` (the guidance method required keyword `y`). It now throws an
# ArgumentError telling the user to pass the response matrix positionally.
using Test
using GLLVModels
using Random
using Distributions: Poisson

@testset "confint(::PoissonFit) one-arg call gives positional-Y guidance (#1628)" begin
    rng = MersenneTwister(1628)
    p, n, K = 3, 40, 1
    lam = [0.7, 0.5, -0.6]; b = [0.9, 0.5, 1.1]
    Y = zeros(p, n)
    for s in 1:n
        z = randn(rng)
        for t in 1:p
            Y[t, s] = rand(rng, Poisson(exp(b[t] + lam[t] * z)))
        end
    end
    fit = fit_poisson_gllvm(Y; K = K)

    for call in (() -> confint(fit),
                 () -> confint(fit; level = 0.9),
                 () -> confint(fit; method = :wald),
                 () -> confint(fit; y = Y))
        err = try call(); nothing catch e; e end
        @test err isa ArgumentError
        @test !(err isa UndefKeywordError)
        @test err isa ArgumentError && occursin("confint(fit, Y", err.msg)
    end

    # the positional-Y route is unchanged
    ci = confint(fit, Y)
    @test ci.term[1] == "beta[1]"
    @test length(ci.term) == length(ci.lower) == length(ci.upper)
    @test all(ci.lower .<= ci.upper)
end
