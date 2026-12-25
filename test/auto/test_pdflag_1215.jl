using GLLVModels, Test, Random, LinearAlgebra, StableRNGs
const G = GLLVModels

# Q-F16B-3: `hessian_positive_definite` was `min_eigenvalue > 0` with no tolerance, so a flat
# direction (a variance on its boundary) gave `true` on rounding noise of either sign. It now
# needs the smallest eigenvalue to exceed 1e-8 times the largest.
@testset "grouped fits: positive-definite flag uses a relative tolerance (Q-F16B-3)" begin
    unit = repeat(["g$k" for k in 1:8], 5)
    group = parse.(Int, chop.(unit; head = 1, tail = 0))
    # The unit variance is on its boundary when the group means vary less than the noise implies:
    # its maximum-likelihood estimate is 0 if SSB / 8 <= SSW / 32. Data sets well inside that
    # region, whatever the random stream gives; the flag was `true` or `false` there on noise.
    function on_boundary(y)
        m = [sum(y[group .== g]) / 5 for g in 1:8]
        5 * sum(abs2, m .- sum(m) / 8) / 8 < 0.7 * sum(abs2, y .- m[group]) / 32
    end
    draws = [randn(StableRNG(seed), 40) for seed in 1:60]
    flat = filter(on_boundary, draws)
    @test length(flat) >= 7
    for y in flat
        f = G.fit_grouped_gaussian(reshape(y, 1, 40); terms = [GroupingTerm(:unit; mode = :indep)],
                                   unit = unit, iterations = 500, g_tol = 1e-6)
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

# The ratio must not depend on the units of the response (refs #2023): a healthy fit keeps the
# flag with Y times 1e-2, 1e2 and 1e4, and the flag of a fit with traits in different units is
# the same at every common rescaling.
@testset "grouped fits: the positive-definite flag does not depend on the units of Y" begin
    rng = MersenneTwister(2023)
    p, ng, per = 3, 20, 6
    ids = repeat(1:ng, inner = per)
    eff = 0.8 .* randn(rng, p, ng) .+ [0.7, 0.5, -0.6] * randn(rng, 1, ng)
    Y = [1.0, -0.5, 0.3] .+ eff[:, ids] .+ 0.6 .* randn(rng, p, ng * per)
    for term in (GroupingTerm(:unit; mode = :indep), GroupingTerm(:unit; mode = :dep)),
        units in (1.0, 1e-2, 1e2, 1e4)
        f = G.fit_grouped_gaussian(units .* Y; terms = [term], unit = ids, iterations = 1000)
        @test f.converged
        @test f.hessian_positive_definite
    end
    # traits of different size: the dep fit is positive definite at any common rescaling
    for c in (1.0, 1e-2, 1e2)
        f = G.fit_grouped_gaussian(c .* [10.0, 1.0, 0.1] .* Y;
            terms = [GroupingTerm(:unit; mode = :dep)], unit = ids, iterations = 1000)
        @test f.hessian_positive_definite
    end
    @test G._grouped_hessian_pd([1e-9 0.0; 0.0 1.0]; units = [1e4, 1.0]) == (1e-9, true)
    @test G._grouped_hessian_pd([1.0 0.0; 0.0 -1e-12]; units = [1.0, 1e4])[2] === false
end
