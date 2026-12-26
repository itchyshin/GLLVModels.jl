module TestW24AOrdinationUncertaintyParity

using Test
import Random
import GLLVModels as G

# Fixed parameters keep the checks independent of optimizer convergence.
const Λ = reshape([0.5, -0.25, 0.125], 3, 1)
const Y = [0 1 0 1; 1 0 1 1; 0 0 1 0]

function gaussian(β = nothing; mean_design = nothing)
    pars = (; β, Λ, σ_eps = 1.0, σ²_B = nothing, σ²_W = nothing,
            Λ_W = nothing, σ_phy = nothing, Λ_phy = nothing, mean_design)
    G.GllvmFit(G.GllvmModel(3, 1), pars, -1.0, 1, true, nothing, 0.0)
end

conditional(fit, y; kw...) =
    G.ordination_uncertainty(fit, y; parm_uncertainty = false, kw...)
bootstrap(fit, y; kw...) =
    G.ordination_uncertainty(fit, y; rng = Random.Xoshiro(2401), n_boot = 4,
                            rotate = false, kw...)

@testset "Gaussian between-unit tier and conditional covariance" begin
    fit = gaussian()
    y = Float64.(Y)
    u = conditional(fit, y)
    @test keys(u) == (:scores, :se, :cov, :level, :parm_uncertainty)
    @test u.level === :unit
    @test u.parm_uncertainty === false
    @test size(u.scores) == size(u.se) == (4, 1)
    @test size(u.cov) == (1, 1, 4)
    v = inv(1 + sum(abs2, Λ))
    @test u.scores ≈ (y' * Λ) .* v
    @test u.cov ≈ fill(v, 1, 1, 4)
    @test u.se ≈ fill(sqrt(v), 4, 1)
    for level in (:unit, "unit", :B, "B")
        @test conditional(fit, y; level) == u
    end
    for level in (:W, "W", :unit_obs, "unit_obs", :b, "bogus", 0.95, nothing, missing)
        @test_throws ArgumentError conditional(fit, y; level)
    end
    @test_throws r"level = :unit" conditional(fit, y; level = "W")
end

@testset "Gaussian design matches sites, traits and coefficients" begin
    fit = gaussian([0.25])
    X = ones(3, 4, 1)
    y = Float64.(Y)
    u = conditional(fit, y; X)
    @test u.scores ≈ conditional(gaussian(), y .- 0.25).scores
    @test conditional(gaussian([0.25]; mean_design = :common_intercept), y) == u
    @test_throws ArgumentError conditional(fit, y)
    @test_throws ArgumentError conditional(gaussian(), y; X)
    for bad in (ones(3, 4), ones(2, 4, 1), ones(3, 3, 1), ones(3, 4, 2),
                ones(3, 4, 0), fill(missing, 3, 4, 1))
        @test_throws ArgumentError conditional(fit, y; X = bad)
    end
    for v in (NaN, Inf, -Inf)
        bad = copy(X)
        bad[end] = v
        @test_throws r"X.*finite" G.ordination_uncertainty(fit, y; X = bad)
    end
end

@testset "Response validation precedes scoring" begin
    poisson = G.PoissonFit(zeros(3), Λ, G.LogLink(), -1.0, true, 1)
    binomial = G.BinomialFit(zeros(3), Λ, G.LogitLink(), -1.0, true, 1)
    for bad in (vec(Y), Y[1:2, :], Y[:, 1:0], fill(missing, size(Y)),
                fill(NaN, size(Y)), fill(Inf, size(Y)), fill(-Inf, size(Y)))
        @test_throws ArgumentError conditional(gaussian(), bad)
        @test_throws ArgumentError bootstrap(poisson, bad)
        @test_throws ArgumentError bootstrap(binomial, bad)
    end
    @test_throws r"y.*finite" conditional(gaussian(), fill(NaN, size(Y)))
    @test_throws r"Y.*traits" bootstrap(poisson, Y')
end

@testset "Bootstrap coverage, trials and output" begin
    poisson = G.PoissonFit(zeros(3), Λ, G.LogLink(), -1.0, true, 1)
    binomial = G.BinomialFit(zeros(3), Λ, G.LogitLink(), -1.0, true, 1)
    for fit in (poisson, binomial)
        for level in (NaN, Inf, -Inf, 0, 1, -0.1, 1.1, :B, "unit", missing)
            @test_throws ArgumentError bootstrap(fit, Y; level)
        end
        @test_throws ArgumentError G.ordination_uncertainty(fit, Y; n_boot = 1,
                                                            rng = Random.Xoshiro(2))
        u = bootstrap(fit, Y; level = 0.9)
        @test keys(u) == (:scores, :se, :lower, :upper, :level, :n_boot)
        @test u.level == 0.9
        @test u.n_boot == 4
        @test u.scores ≈ G.getLV(fit, Y; rotate = false)
        for a in (u.scores, u.se, u.lower, u.upper)
            @test size(a) == (4, 1)
            @test all(isfinite, a)
        end
        @test all(u.se .>= 0)
        @test all(u.lower .<= u.upper)
    end

    N = fill(2, size(Y))
    @test bootstrap(binomial, Y) == bootstrap(binomial, Y; N = ones(Int, size(Y)))
    @test bootstrap(binomial, Y; N) == bootstrap(binomial, Y; N = Float64.(N))
    @test_throws ArgumentError bootstrap(poisson, Y; N)
    for bad in (2, vec(N), N[1:2, :], N[:, 1:3], fill(missing, size(Y)),
                fill(-1, size(Y)), fill(1.5, size(Y)), fill(Inf, size(Y)),
                fill(NaN, size(Y)), fill(1e30, size(Y)), zeros(Int, size(Y)))
        @test_throws ArgumentError bootstrap(binomial, Y; N = bad)
    end
    for bad in (-1, 0.5, 3)
        y = Float64.(Y)
        y[end] = bad
        @test_throws ArgumentError bootstrap(binomial, y; N)
    end
    @test_throws ArgumentError bootstrap(binomial, 2Y)
end

end
