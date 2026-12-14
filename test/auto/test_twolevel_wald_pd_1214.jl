using GLLVModels, Test, Random, LinearAlgebra, ForwardDiff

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
