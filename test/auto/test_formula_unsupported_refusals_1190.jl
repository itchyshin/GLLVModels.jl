using GLLVModels, Test, Random, Distributions, StatsModels
import Statistics: scale

# Caller-local names so `@formula` can parse R-style terms; `gllvm` refuses them in
# `_check_unsupported_formula_terms` (they are not exported from GLLVModels).
offset(x...) = x
poly(x...) = x

# Unsupported formula terms, family markers and a misspelled keyword on the
# covariate formula route used to stop with a raw UndefVarError or MethodError
# naming an internal function (#1190). Each is now an ArgumentError.
@testset "formula covariate route: named ArgumentError instead of a raw MethodError (#1190)" begin
    rng = MersenneTwister(1)
    p, n = 4, 60
    x1 = randn(rng, n)
    eta = [0.3 * j + 0.5 * x1[s] for j in 1:p, s in 1:n]
    Yp = [Float64(rand(rng, Poisson(exp(0.5 * e)))) for e in eta]
    Yg = eta .+ 0.5 .* randn(rng, p, n)
    Ypos = abs.(Yg) .+ 0.1
    site = (x1 = x1,)
    thrown(thunk) = try thunk(); nothing catch e; e end

    @testset "offset(), scale() and poly() formula terms" begin
        err = thrown(() -> gllvm(@formula(y ~ 1 + offset(x1)), Yp, site; family = Poisson(), K = 1))
        @test err isa ArgumentError
        @test occursin("`offset()`", err.msg) && occursin("keyword", err.msg)

        err = thrown(() -> gllvm(@formula(y ~ 1 + scale(x1)), Yg, site; K = 1))
        @test err isa ArgumentError
        @test occursin("`scale()`", err.msg) && occursin("formula term", err.msg)

        err = thrown(() -> gllvm(@formula(y ~ 1 + poly(x1, 2)), Yg, site; K = 1))
        @test err isa ArgumentError
        @test occursin("`poly()`", err.msg) && occursin("polynomial", err.msg)
    end

    @testset "family marker without a covariate route: $(nameof(typeof(fam)))" for fam in
            (TruncatedPoisson(), Lognormal(), COMPoisson(), HurdlePoisson(), OrderedBeta(), BetaHurdle())
        err = thrown(() -> gllvm(@formula(y ~ 1 + x1), Ypos, site; family = fam, K = 1))
        @test err isa ArgumentError
        @test occursin(string(nameof(typeof(fam))), err.msg)
        @test occursin("covariate", err.msg)
        @test !occursin("_cov_default_link", err.msg)
    end

    @testset "family = \"poisson\" on the covariate route" begin
        err = thrown(() -> gllvm(@formula(y ~ 1 + x1), Yp, site; family = "poisson", K = 1))
        @test err isa ArgumentError
        @test occursin("family String", err.msg) && occursin("not implemented yet", err.msg)
        @test occursin("Poisson", err.msg)
        @test !occursin("_cov_default_link", err.msg)
    end

    @testset "misspelled keyword numlv is named, never swallowed" begin
        err = thrown(() -> gllvm(@formula(y ~ 1 + x1), Yp, site; family = Poisson(), K = 1, numlv = 1))
        @test err isa ArgumentError
        @test occursin("`numlv`", err.msg) && occursin("`K`", err.msg)
        @test !occursin("fit_gllvm_cov", err.msg)
        err0 = thrown(() -> gllvm(@formula(y ~ 1), Yp, site; family = Poisson(), K = 1, numlv = 1))
        @test err0 isa ArgumentError && occursin("`numlv`", err0.msg)
        @test gllvm(@formula(y ~ 1 + x1), Yp, site; family = Poisson(), K = 1, iterations = 5) isa GLLVModels.AnyGllvmFit
    end
end
