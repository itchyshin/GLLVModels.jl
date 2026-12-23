using GLLVModels, Test, Random
import Distributions

# The grouped kernels did not check the dispersion vector: an `Inf` entry gave NaN (NB2) or
# -Inf (Gamma, Beta), a negative NB1 entry gave -Inf, and a zero, negative or NaN entry was a
# raw DomainError. Each kernel now refuses a dispersion entry that is not finite and positive,
# with an ArgumentError naming the argument and the trait, next to the shape check.
@testset "grouped kernels refuse a non-finite or non-positive dispersion entry" begin
    rng = MersenneTwister(20261215)
    p, n, K = 4, 24, 1
    Λ = 0.4 .* randn(rng, p, K); β = fill(1.0, p)
    η = β .+ Λ * randn(rng, K, n)
    Yc = [rand(rng, Distributions.Poisson(exp(η[t, i]))) for t in 1:p, i in 1:n]
    Yg = [rand(rng, Distributions.Gamma(3.0, exp(η[t, i]) / 3.0)) for t in 1:p, i in 1:n]
    Yb = [clamp(rand(rng, Distributions.Beta(4.0, 6.0)), 1e-3, 1 - 1e-3) for t in 1:p, i in 1:n]
    G = GLLVModels
    kernels = (
        ("nb", "rvec", d -> G.nb_grouped_marginal_loglik_laplace(Yc, Λ, β, d)),
        ("nb1", "φvec", d -> G.nb1_grouped_marginal_loglik_laplace(Yc, Λ, β, d)),
        ("gamma", "αvec", d -> G.gamma_grouped_marginal_loglik_laplace(Yg, Λ, β, d)),
        ("beta", "φvec", d -> G.beta_grouped_marginal_loglik_laplace(Yb, Λ, β .- 1.5, d)),
        ("tweedie (shared power)", "φvec", d -> G.tweedie_grouped_marginal_loglik_laplace(Yg, Λ, β, d, 1.5)),
        ("tweedie (power per trait)", "φvec", d -> G.tweedie_grouped_marginal_loglik_laplace(Yg, Λ, β, d, fill(1.5, p))),
    )
    for (name, arg, f) in kernels
        @testset "$name" begin
            @test isfinite(f(fill(3.0, p)))
            for bad in (Inf, -Inf, NaN, 0.0, -1.0)
                d = fill(3.0, p); d[3] = bad
                err = try
                    f(d)
                catch e
                    e
                end
                @test err isa ArgumentError
                err isa ArgumentError && @test occursin("$arg[3] = $bad", err.msg)
            end
        end
    end
end
