using GLLVModels, Test, Random, LinearAlgebra
import ForwardDiff

# #1750: when no halved Newton step improved the site log-posterior, the per-trait ordinal mode
# search took the last, untested step anyway. It now keeps the last accepted point, and a fit
# in which this happens is not reported as converged.

const _G1750 = GLLVModels

@testset "per-trait ordinal mode search keeps the last accepted point (#1750)" begin
    # The linear predictor is far above the limit of 30 at which the likelihood holds it, so
    # the log-density is flat where its score is not, and no halved step is better.
    y = [1.0]; Λ = reshape([1e4], 1, 1); β = [1e12]; τ = reshape([0.0, 1.0], 1, 2); C = [3]
    link = LogitLink()
    q(z) = _G1750._ordinal_site_logpost_pertrait(y, Λ, β, τ, C, link, z, nothing, nothing)
    for maxiter in (1, 100)
        failed = Ref(false)
        z = _G1750._ordinal_laplace_mode_pertrait(y, Λ, β, τ, C, link;
                                                  maxiter = maxiter, failed = failed)
        @test q(z) >= q([0.0])
        @test failed[]
    end
    @test _G1750._ordinal_laplace_mode_pertrait(y, Λ, β, τ, C, link; maxiter = 1) == [0.0]

    # The fit-level check: numbers kept elsewhere, flag down, one warning.
    Y = reshape([1], 1, 1)
    @test_logs (:warn, r"f: the search for the latent scores failed at 1 of 1 sites") begin
        @test !_G1750._ordinal_mode_verdict(true, "f", Y, Λ, β, τ, C, link)
    end
    @test_logs @test !_G1750._ordinal_mode_verdict(false, "f", Y, Λ, β, τ, C, link)
end

@testset "a very large loading and a very unlikely category: the search succeeds (#1719, #1750)" begin
    # The category has probability 6e-16 at the start. While such a probability was held at
    # 1e-12 (before #1719) no step looked better and the site was flagged; now the gain shows.
    y = [1.0]; Λ = reshape([1e14], 1, 1); β = [8.0]; τ = reshape([0.0, 1.0], 1, 2); C = [3]
    link = ProbitLink()
    q(z) = _G1750._ordinal_site_logpost_pertrait(y, Λ, β, τ, C, link, z, nothing, nothing)
    failed = Ref(false)
    z = _G1750._ordinal_laplace_mode_pertrait(y, Λ, β, τ, C, link; failed = failed)
    @test !failed[]
    @test q(z) > q([0.0])
    @test_logs @test _G1750._ordinal_mode_verdict(true, "f", reshape([1], 1, 1), Λ, β, τ, C, link)
end

@testset "ordinary sites: the point is a mode and nothing is flagged (#1750)" begin
    rng = MersenneTwister(1750)
    p, K = 6, 2
    τ = repeat([0.0 0.9 1.7], p, 1)
    C = fill(4, p)
    for link in (LogitLink(), ProbitLink()), _ in 1:100
        Λ = 1.5 .* randn(rng, p, K)
        β = randn(rng, p)
        y = rand(rng, 1:4, p)
        failed = Ref(false)
        z = _G1750._ordinal_laplace_mode_pertrait(y, Λ, β, τ, C, link; failed = failed)
        @test !failed[]
        g = ForwardDiff.gradient(z) do v
            η = β .+ Λ * v
            sum(log(_G1750._ord_prob(y[t], η[t], view(τ, t, 1:3), link)) for t in 1:p) - dot(v, v) / 2
        end
        @test maximum(abs, g) < 1e-4
    end

    n = 120
    Z = randn(rng, K, n)
    η = [0.9, 0.7, -0.8, 0.6, 0.5, 0.9] .* Z[1:1, :]
    Y = [1 + sum(η[t, s] + randn(rng) .> (-0.8, 0.0, 0.9)) for t in 1:p, s in 1:n]
    fit = @test_logs min_level = Base.CoreLogging.Warn fit_ordinal_gllvm_pertrait(Y; K = 1)
    @test fit.converged
    X = randn(rng, p, n, 1)
    fitx = @test_logs min_level = Base.CoreLogging.Warn fit_ordinal_gllvm_pertrait_cov(Y; X = X, K = 1)
    @test fitx.converged
end
