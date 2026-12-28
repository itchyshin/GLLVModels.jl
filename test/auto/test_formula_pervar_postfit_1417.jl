# refs #1417: `predict` and `getLV` on the training data after `gllvm(formula, ...; pervar = true)`.
# The formula builds the design itself, so the fit keeps the training design and reuses it for a
# `Y` of the training size. A fit made with a matrix `X` does the same
# (test/auto/test_postfit_1417.jl).
using GLLVModels, Test, Random, Distributions, StatsModels

# The design of `y ~ 1 + x` written out: one intercept per trait, then the shared slope.
function _f1417_design(p, x)
    n = length(x)
    X = zeros(p, n, p + 1)
    for s in 1:n, t in 1:p
        X[t, s, t] = 1
        X[t, s, p + 1] = x[s]
    end
    return X
end

@testset "formula pervar fit: predict and getLV on training data (#1417)" begin
    @testset "the call of the issue" begin
        Random.seed!(2002)
        p, K, n = 3, 1, 40
        x = randn(n)
        Y = randn(p, n)
        fit = gllvm(@formula(y ~ 1 + x), Y, (x = x,);
                    family = Normal(), K = K, pervar = true, iterations = 80)
        P = predict(fit, Y)
        @test size(P) == (p, n) && all(isfinite, P)
    end

    rng = MersenneTwister(1417)
    p, K, n = 5, 1, 60
    x = randn(rng, n)
    Λ = reshape([0.9, -0.7, 0.6, 0.8, -0.5], p, K)
    Y = [1.0, -2.0, 0.5, 3.0, 0.0] .+ 0.7 .* x' .+ Λ * randn(rng, K, n) .+ 0.6 .* randn(rng, p, n)
    X = _f1417_design(p, x)
    fit = gllvm(@formula(y ~ 1 + x), Y, (x = x,); family = Normal(), K = K, pervar = true)

    @testset "same answer as with the design passed by hand" begin
        for rotate in (true, false)
            @test getLV(fit, Y) ≈ getLV(fit, Y; X = X) atol = 1e-10
            @test getLV(fit, Y; rotate = rotate) ≈ getLV(fit, Y; X = X, rotate = rotate) atol = 1e-10
        end
        for type in (:response, :link)
            @test predict(fit, Y; type = type) ≈ predict(fit, Y; X = X, type = type) atol = 1e-10
        end
        # The slope is used: without it the prediction would be off by up to 0.7 |x|.
        μ = fit.β[1:p] .+ fit.β[p + 1] .* x'
        @test predict(fit, Y) ≈ μ .+ fit.Λ * getLV(fit, Y; rotate = false)' atol = 1e-10
        @test abs(fit.β[p + 1]) > 0.3
        @test extract_latent_scores(fit, Y) ≈ getLV(fit, Y; rotate = false) atol = 1e-12
    end

    @testset "other right-hand sides" begin
        site = [isodd(s) ? "A" : "B" for s in 1:n]
        for f in (@formula(y ~ 1), @formula(y ~ 0), @formula(y ~ 0 + x), @formula(y ~ x + site))
            g = gllvm(f, Y, (x = x, site = site); family = Normal(), K = K, pervar = true)
            D = GLLVModels._pervar_formula_design(f.rhs, (x = x, site = site), p, n;
                                                  contrasts = Dict{Symbol, Any}())
            @test predict(g, Y) ≈ predict(g, Y; X = D) atol = 1e-10
            @test getLV(g, Y) ≈ getLV(g, Y; X = D) atol = 1e-10
        end
        # An intercept-only formula is the intercept-only fit.
        g1 = gllvm(@formula(y ~ 1), Y, NamedTuple(); family = Normal(), K = K, pervar = true)
        @test predict(g1, Y) ≈ g1.β .+ g1.Λ * getLV(g1, Y; rotate = false)' atol = 1e-10
    end

    @testset "missing cells, long data and an AGHQ request" begin
        Ym = Matrix{Union{Missing, Float64}}(Y)
        Ym[2, 3] = missing
        Ym[4, 10] = missing
        gm = gllvm(@formula(y ~ 1 + x), Ym, (x = x,); family = Normal(), K = K, pervar = true)
        @test predict(gm, Ym) ≈ predict(gm, Ym; X = X) atol = 1e-10
        @test all(isfinite, predict(gm, Ym))
        @test getLV(gm, Ym) ≈ getLV(gm, Ym; X = X) atol = 1e-10
        long = (y = vec(Y), species = repeat(1:p, n), site = repeat(1:n; inner = p),
                x = repeat(x; inner = p))
        gl = gllvm(@formula(y ~ 1 + x), long; family = Normal(), K = K, pervar = true)
        @test predict(gl, Y) ≈ predict(gl, Y; X = X) atol = 1e-10
        ga = gllvm(@formula(y ~ 1 + x), Y, (x = x,); family = Normal(), K = K, pervar = true,
                   aghq = 1)
        @test ga.integration !== nothing
        @test predict(ga, Y) ≈ predict(ga, Y; X = X) atol = 1e-10
    end

    @testset "other sites still need X" begin
        # Another number of sites: the training covariates do not belong to them.
        for f in (predict, getLV)
            err = try f(fit, Y[:, 1:10]); nothing catch e; e end
            @test err isa ArgumentError
            @test occursin("training design has $n", sprint(showerror, err))
            @test occursin("pass the same X", sprint(showerror, err))
        end
        @test predict(fit, Y[:, 1:10]; X = X[:, 1:10, :]) ≈ predict(fit, Y)[:, 1:10] atol = 1e-10
        # An X of the wrong size is refused; it used to be read outside its bounds.
        @test_throws DimensionMismatch predict(fit, Y; X = X[:, 1:10, :])
        # An explicit X wins over the kept design.
        @test predict(fit, Y; X = _f1417_design(p, x .+ 1)) != predict(fit, Y)
        # The matrix route keeps its design too.
        fm = fit_gllvm(Y; family = Normal(), K = K, pervar = true, X = X)
        @test predict(fm, Y) ≈ predict(fit, Y) atol = 1e-10
        @test getLV(fm, Y) ≈ getLV(fit, Y) atol = 1e-10
        @test fm.β ≈ fit.β && fm.Λ ≈ fit.Λ && fm.loglik ≈ fit.loglik
    end
end
