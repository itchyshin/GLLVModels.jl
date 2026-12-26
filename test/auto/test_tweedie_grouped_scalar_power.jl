using GLLVModels, Test, Random
import Distributions

# `tweedie_grouped_marginal_loglik_laplace` with a scalar `power` did not check its range,
# while the vector-`power` method does. `power = 1` returned NaN, a NaN or infinite `power`
# returned -Inf, `power = 2` was a raw InexactError and a power outside [1, 2] a raw
# DomainError. The scalar method now gives the ArgumentError of the vector method.
@testset "tweedie_grouped_marginal_loglik_laplace: scalar power range" begin
    rng = MersenneTwister(20261215)
    p, n = 4, 30
    Λ = reshape([0.8, -0.5, 0.4, 0.3], p, 1)
    β = [1.5, 0.5, 1.5, 0.2]
    μ = exp.(β .+ Λ * randn(rng, n)')
    Y = [rand(rng) < 0.25 ? 0.0 : rand(rng, Distributions.Gamma(2.0, μ[t, i] / 2.0)) for t in 1:p, i in 1:n]
    φ = fill(1.0, p)
    kern = GLLVModels.tweedie_grouped_marginal_loglik_laplace
    for bad in (1.0, 2.0, 0.5, 2.5, NaN, Inf, -Inf)
        err = try
            kern(Y, Λ, β, φ, bad)
        catch e
            e
        end
        @test err isa ArgumentError
        err isa ArgumentError && @test occursin("Tweedie power must be finite and strictly between 1 and 2", err.msg)
        # the vector method already refused these
        @test_throws ArgumentError kern(Y, Λ, β, φ, fill(bad, p))
    end
    # interior powers: unchanged, and equal to the vector method
    for pw in (1.01, 1.5, 1.99)
        v = kern(Y, Λ, β, φ, pw)
        @test isfinite(v)
        @test v == kern(Y, Λ, β, φ, fill(pw, p))
    end
end
