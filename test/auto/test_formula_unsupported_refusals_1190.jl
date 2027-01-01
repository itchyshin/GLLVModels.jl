# An `offset()` formula term and a misspelled `numlv` keyword are a named `ArgumentError`
# (refs #1190). The other refusals on the formula route are tested in
# `test_formula_unsupported_refusals.jl`.
#
# A module keeps the stubs out of `Main`: `Distributions` exports `scale`.
module TestFormulaUnsupportedRefusals1190

using GLLVModels, Test, Random, Distributions, StatsModels

# Names the caller must define for `@formula` to resolve them.
offset(x) = x
scale(x) = x / 2

@testset "formula: `offset()` term and `numlv` are a named ArgumentError (#1190)" begin
    rng = MersenneTwister(1)
    p, n = 4, 60
    x1 = randn(rng, n)
    eta = [0.3 * j + 0.5 * x1[s] for j in 1:p, s in 1:n]
    Yp = [rand(rng, Poisson(exp(0.5 * e))) for e in eta]
    Yg = eta .+ 0.5 .* randn(rng, p, n)
    site = (x1 = x1,)
    thrown(f) = try f(); nothing catch e; e end

    for (f, Y, kw) in ((@formula(y ~ 1 + offset(x1)), Yp, (family = Poisson(),)),
                       (@formula(y ~ 1 + offset(x1)), Yg, NamedTuple()),
                       (@formula(y ~ 1 + offset(x1)), Yg, (pervar = true,)),
                       (@formula(y ~ 1 + (x1 & offset(x1))), Yg, NamedTuple()))
        err = thrown(() -> gllvm(f, Y, site; K = 1, kw...))
        @test err isa ArgumentError
        @test occursin("`offset()`", err.msg) && occursin("keyword", err.msg)
    end

    for f in (@formula(y ~ 1), @formula(y ~ 1 + x1)), (fam, Y) in ((Poisson(), Yp), (Normal(), Yg))
        err = thrown(() -> gllvm(f, Y, site; family = fam, K = 1, numlv = 1))
        @test err isa ArgumentError
        @test occursin("`numlv`", err.msg) && occursin("`K`", err.msg)
    end

    # The caller's own working function is not refused for its name.
    fit = gllvm(@formula(y ~ 1 + scale(x1)), Yg, site; K = 1)
    ref = gllvm(@formula(y ~ 1 + h), Yg, (h = x1 ./ 2,); K = 1)
    @test fit.logLik ≈ ref.logLik rtol = 1e-8
end

end # module
