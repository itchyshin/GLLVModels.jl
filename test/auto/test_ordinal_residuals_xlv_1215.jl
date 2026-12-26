using Test
using Random
using Distributions: Normal, cdf
using GLLVModels

# residuals(::OrdinalFit, Y; X_lv) (Dec-B 1215, Q-F4-3 / Q-F28-1): a fit made with
# X_lv must have residuals, computed from the same linear predictor as
# predict(fit, Y; X_lv).
@testset "ordinal residuals accept X_lv (1215)" begin
    Random.seed!(1215)
    p, n, K, C = 5, 80, 1, 4
    X = reshape(collect(range(-1.5, 1.5; length = n)), n, 1)
    Λ = reshape([0.9, -0.7, 0.6, 0.8, -0.5], p, K)
    τ = [-1.0, 0.2, 1.2]
    z = vec(X * [1.2]) .+ randn(n)
    Y = Matrix{Int}(undef, p, n)
    for s in 1:n, t in 1:p
        η = Λ[t, 1] * z[s]
        cum = [1 / (1 + exp(-(τ[c] - η))) for c in 1:C-1]
        u = rand()
        Y[t, s] = something(findfirst(>(u), cum), C)
    end
    fit = fit_ordinal_gllvm(Y; K = K, X_lv = X, iterations = 80)
    @test fit.alpha_lv !== nothing

    @test_throws ArgumentError residuals(fit, Y)
    err = try residuals(fit, Y); nothing catch e; e end
    @test err isa ArgumentError && occursin("X_lv", err.msg)

    R = residuals(fit, Y; X_lv = X, rng = MersenneTwister(7))
    @test size(R) == size(Y)
    @test all(isfinite, R)
    @test R == residuals(fit, Y; X_lv = X, rng = MersenneTwister(7))

    # consistency with predict: each residual lies inside Φ⁻¹ of the cumulative
    # probabilities implied by predict(...; type = :prob).
    P = predict(fit, Y; X_lv = X, type = :prob)
    ηp = predict(fit, Y; X_lv = X, type = :link)
    @test all(isapprox.(dropdims(sum(P; dims = 3); dims = 3), 1.0; atol = 1e-10))
    for s in (1, 17, 40, 80), t in 1:p
        c = Y[t, s]
        lo = sum(P[t, s, 1:c-1]); hi = lo + P[t, s, c]
        @test lo - 1e-8 <= cdf(Normal(), R[t, s]) <= hi + 1e-8
    end
    @test ηp isa Matrix{Float64}

    # a fit without X_lv: no keyword needed, and the keyword is not required
    fit0 = fit_ordinal_gllvm(Y; K = K, iterations = 80)
    @test fit0.alpha_lv === nothing
    R0 = residuals(fit0, Y; rng = MersenneTwister(3))
    @test size(R0) == size(Y) && all(isfinite, R0)
    @test R0 == residuals(fit0, Y; X_lv = nothing, rng = MersenneTwister(3))
end
