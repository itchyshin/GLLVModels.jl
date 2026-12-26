# profile_ci_derived must reject invalid search controls instead of returning
# swapped bounds (negative initial_step) or a silent :failed.
using Test, GLLVModels, Random
const G = GLLVModels

@testset "profile_ci_derived search-control validation" begin
    rng = MersenneTwister(1)
    p, n = 5, 200
    Λ = reshape([1.0, 0.8, 0.6, -0.5, 0.4], p, 1)
    y = Λ * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n)
    fit = fit_gaussian_gllvm(y; K = 1)
    spec = G._derived_spec(fit)
    fc = θ -> G._communality_packed(θ, spec, 1; denominator = :site)   # :tier is constant 1 here (#131)

    for s in (-0.02, 0, NaN, Inf)
        @test_throws ArgumentError G.profile_ci_derived(fit, fc; y = y, initial_step = s)
    end
    for w in (0, -1, NaN, Inf)
        @test_throws ArgumentError G.profile_ci_derived(fit, fc; y = y, penalty_weight = w)
    end
    @test_throws ArgumentError G.profile_ci_derived(fit, fc; y = y, max_expand = 0)
    @test_throws ArgumentError G.profile_ci_derived(fit, fc; y = y, max_bisect = -1)
    # keyword forwarding through a thin wrapper
    @test_throws ArgumentError G.profile_ci_total_variance(fit, 1; y = y, initial_step = -0.02)

    ci = G.profile_ci_derived(fit, fc; y = y, initial_step = 0.02)
    @test ci.method === :profile
    @test ci.lower < ci.estimate < ci.upper
end
