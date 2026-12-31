using GLLVModels, Test, Random, LinearAlgebra, ForwardDiff, StableRNGs

# `repeatability_wald_ci` (lane f8-16-1214, 14 Dec 2026). The function set
# `pd_hessian = true` whenever `inv` of the Hessian did not throw. An indefinite
# Hessian is invertible, so a point that is not a maximum (here a fit stopped
# after two iterations) got `pd_hessian = true`, `method = :transformed_wald`
# and a finite interval. The flag is now the positive-definiteness test the
# other derived Wald routes use (src/confint_derived_wald.jl), and a non-PD
# Hessian gives the standard failed row.
@testset "repeatability_wald_ci: pd_hessian is a positive-definiteness test" begin
    rng = MersenneTwister(1)
    p = 3; ind = repeat(1:20, inner = 3); n = length(ind)
    Y = randn(rng, p, n) .+ repeat(randn(rng, p, 20), inner = (1, 3))

    # The Hessian of the objective the interval is built on, at the fit's point.
    function hessian_at(fit)
        θ = GLLVModels._twolevel_theta_at_mle(fit)
        yc = Y .- sum(Y, dims = 2) ./ n
        idx = [findall(==(g), ind) for g in 1:20]
        nll = t -> begin
            a, b, c, d = GLLVModels._twolevel_unpack(t, p, 1, 1)
            -GLLVModels._twolevel_loglik(yc, idx, a, b, c, d)
        end
        return Symmetric(ForwardDiff.hessian(nll, θ))
    end

    early = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1, iterations = 2)
    @test !early.converged
    H = hessian_at(early)
    @test all(isfinite, H)
    @test minimum(eigvals(H)) < -1e-3          # indefinite, and invertible
    @test isfinite(cond(Matrix(H)))
    # The fit as it is gets no interval (refs #780). The flag is then set by hand, to reach
    # the positive-definiteness test at this point.
    @test_throws "did not converge" repeatability_wald_ci(early, Y, ind)
    early = typeof(early)((k === :converged ? true : getfield(early, k)
                           for k in fieldnames(typeof(early)))...)
    ci = repeatability_wald_ci(early, Y, ind)
    @test length(ci) == p
    for t in 1:p
        @test ci[t].pd_hessian == false
        @test ci[t].method === :failed
        @test isnan(ci[t].lower) && isnan(ci[t].upper) && isnan(ci[t].se_transformed)
        @test ci[t].estimate == repeatability(early)[t]
    end
    # The dispatcher gives the same rows.
    @test all(r -> r.method === :failed, repeatability_ci(early, Y, ind; method = :wald))

    # A converged fit with a positive-definite Hessian is unchanged.
    good = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1)
    @test good.converged
    Hg = hessian_at(good)
    @test isposdef(Hg)
    cig = repeatability_wald_ci(good, Y, ind)
    Σ = inv(Hg)
    θg = GLLVModels._twolevel_theta_at_mle(good)
    for t in 1:p
        @test cig[t].pd_hessian
        @test cig[t].method === :transformed_wald
        g = ForwardDiff.gradient(θ -> GLLVModels._repeatability_log_odds_packed(θ, p, 1, 1, t), θg)
        @test isapprox(cig[t].se_transformed, sqrt(dot(g, Σ * g)); rtol = 1e-8)
        @test 0 < cig[t].lower < cig[t].estimate < cig[t].upper < 1
    end
end

# Pinned loadings are not parameters: the test is on the Hessian of the free ones. In these three
# fits the full Hessian, pinned row included, is indefinite at a proper constrained maximum
# (smallest eigenvalue -1.3 to -1.6, against 0.5 to 1.1 in the free block); that must not cost
# the fit its intervals.
@testset "repeatability_wald_ci: positive definiteness is judged without the pinned loadings" begin
    G = GLLVModels
    rng = StableRNG(1792)
    p, L = 4, 40
    ind = repeat(1:L, inner = 4); n = length(ind)
    Y = ([0.9, 0.7, -0.6, 0.8] * randn(rng, 1, L) .+ 0.5 .* randn(rng, p, L))[:, ind] .+
        [0.6, -0.5, 0.7, 0.4] * randn(rng, 1, n) .+ 0.6 .* randn(rng, p, n)
    yc = Y .- sum(Y, dims = 2) ./ n
    idx = [findall(==(g), ind) for g in 1:L]
    nll = t -> (q = G._twolevel_unpack(t, p, 1, 1); -G._twolevel_loglik(yc, idx, q...))
    for (trait, pin) in ((1, 2.5), (3, 2.5), (3, 0.0))
        M = fill(NaN, p, 1); M[trait, 1] = pin
        fit = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1, lambda_constraint = M)
        @test fit.converged
        θ = G._twolevel_theta_at_mle(fit)
        H = ForwardDiff.hessian(nll, θ)
        free = setdiff(1:length(θ), G._twolevel_pinned_indices(fit))
        Hf = Symmetric(H[free, free])
        @test length(free) == length(θ) - 1
        @test eigmin(Symmetric(H)) < -0.1 && eigmin(Hf) > 0.1
        ci = repeatability_wald_ci(fit, Y, ind)
        for t in 1:p
            g = ForwardDiff.gradient(x -> G._repeatability_log_odds_packed(x, p, 1, 1, t), θ)[free]
            @test ci[t].pd_hessian && ci[t].method === :transformed_wald
            @test isapprox(ci[t].se_transformed, sqrt(dot(g, inv(Hf) * g)); rtol = 1e-8)
        end
    end
end
