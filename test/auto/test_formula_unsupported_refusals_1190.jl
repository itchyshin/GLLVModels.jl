using GLLVModels, Test, Random, Distributions, StatsModels

# Caller-local names so `@formula` can parse R-style terms; `gllvm` refuses them in
# `_check_unsupported_formula_terms` (they are not exported from GLLVModels).
offset(x...) = x
scale(x...) = x
poly(x...) = x

# Remaining #1190 gaps not covered by `test/test_formula_unsupported_refusals.jl`:
# caller-local `offset`/`scale`/`poly` stubs used to reach a raw MethodError inside
# StatsModels, and `numlv` on `@formula(y ~ 1)` used to reach a raw MethodError on the
# no-covariate fitter. Bare `offset()`/`poly()` without a binding still stop at macro
# expansion with `UndefVarError`; with these stubs each route returns a named `ArgumentError`.
@testset "formula route #1190 refusals still missing on main" begin
    rng = MersenneTwister(1)
    p, n = 4, 60
    x1 = randn(rng, n)
    eta = [0.3 * j + 0.5 * x1[s] for j in 1:p, s in 1:n]
    Yp = [Float64(rand(rng, Poisson(exp(0.5 * e)))) for e in eta]
    Yg = eta .+ 0.5 .* randn(rng, p, n)
    site = (x1 = x1,)
    thrown(thunk) = try thunk(); nothing catch e; e end

    @testset "offset(), scale() and poly() with caller-local stubs" begin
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

    @testset "numlv on the no-covariate formula route (y ~ 1)" begin
        err = thrown(() -> gllvm(@formula(y ~ 1), Yp, site; family = Poisson(), K = 1, numlv = 1))
        @test err isa ArgumentError
        @test occursin("`numlv`", err.msg) && occursin("`K`", err.msg)
        @test !occursin("fit_gllvm_cov", err.msg)
    end
end