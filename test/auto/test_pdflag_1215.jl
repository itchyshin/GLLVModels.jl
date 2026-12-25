using GLLVModels, Test, Random, LinearAlgebra
const G = GLLVModels

# Q-F16B-3: `hessian_positive_definite` was `min_eigenvalue > 0` with no tolerance, so a flat
# direction (a variance on its boundary) gave `true` on rounding noise of either sign. It now
# needs the smallest eigenvalue to exceed 1e-8 times the largest.
@testset "grouped fits: positive-definite flag uses a relative tolerance (Q-F16B-3)" begin
    unit = repeat(["g$k" for k in 1:8], 5)
    boundary_fit(seed) = G.fit_grouped_gaussian(randn(MersenneTwister(seed), 1, 40);
        terms = [GroupingTerm(:unit; mode = :indep)], unit = unit, iterations = 500, g_tol = 1e-6)

    # seeds where the unit variance sits on the boundary and main reported PD = true with a
    # smallest eigenvalue of 1e-9 to 1e-15 (noise on a flat direction)
    for seed in (4, 10, 16, 21, 29, 32, 38)
        f = boundary_fit(seed)
        @test f.term_covariances[1][1, 1] < 1e-6
        @test !f.hessian_positive_definite
    end

    # an interior fit (strong group effect) keeps PD = true
    rng = MersenneTwister(1)
    eff = randn(rng, 1, 8)
    Y = reduce(hcat, [eff[:, parse(Int, u[2:end])] .+ 0.3 .* randn(rng, 1) for u in unit])
    f = G.fit_grouped_gaussian(Y; terms = [GroupingTerm(:unit; mode = :indep)], unit = unit)
    @test f.term_covariances[1][1, 1] > 0.1
    @test f.hessian_positive_definite

    # the helper itself
    @test G._grouped_hessian_pd([1.0 0.0; 0.0 1e-9]) == (1e-9, false)
    @test G._grouped_hessian_pd([1.0 0.0; 0.0 1e-3]) == (1e-3, true)
    @test G._grouped_hessian_pd([1.0 0.0; 0.0 -1e-12])[2] === false
    @test G._grouped_hessian_pd([1.0 NaN; NaN 1.0]) |> x -> isnan(x[1]) && !x[2]

    # non-Gaussian grouped fit with no between-group variation in the data (every group has the
    # same counts, so the variance is on its boundary); deterministic, no random draws
    p, ng, per = 2, 20, 3
    n = ng * per
    ids = repeat(1:ng, inner = per)
    Yp = Float64[1 + mod(i, 3) + mod(j, 2) for j in 1:p, i in 1:n]
    fp = G.fit_grouped_nongaussian(Yp; family = G.Poisson(),
        terms = [GroupingTerm(:unit; mode = :indep)], unit = ids)
    @test fp.term_covariances[1][1, 1] < 1e-6
    @test !fp.hessian_positive_definite
end
