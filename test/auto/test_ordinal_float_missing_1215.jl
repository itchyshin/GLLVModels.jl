using Test
using GLLVModels
using Random

# Q-F10-5: a Union{Missing, Float64} ordinal matrix gives the same fit as the
# Union{Missing, Int} one; ordinal fitters send `mask` through the shared resolver.
@testset "ordinal: Float matrix with missing (Q-F10-5)" begin
    rng = MersenneTwister(1215)
    p, n = 5, 80
    z = randn(rng, n)
    Yi = [clamp(1 + (z[i] * (0.5 + 0.2t) + 0.7 * randn(rng) > 0.5) + (z[i] * (0.5 + 0.2t) + 0.7 * randn(rng) > 1.5), 1, 3)
          for t in 1:p, i in 1:n]
    for t in 1:p; Yi[t, 1] = 1; Yi[t, 2] = 2; Yi[t, 3] = 3; end
    hole = rand(rng, p, n) .< 0.1
    hole[:, 1:3] .= false
    Ym = Matrix{Union{Missing, Int}}(Yi); Ym[hole] .= missing
    Yf = Matrix{Union{Missing, Float64}}(Ym)
    X = randn(rng, p, n, 1)
    kw = (; K = 1, iterations = 60)

    fits = (
        ("fit_ordinal_gllvm", (Y; kw...) -> fit_ordinal_gllvm(Y; kw...)),
        ("fit_ordinal_gllvm_pertrait", (Y; kw...) -> fit_ordinal_gllvm_pertrait(Y; kw...)),
        ("fit_ordinal_gllvm_pertrait_cov", (Y; kw...) -> fit_ordinal_gllvm_pertrait_cov(Y; X = X, kw...)),
    )
    for (nm, f) in fits
        @testset "$nm" begin
            fi = f(Ym; kw...)
            ff = f(Yf; kw...)
            @test fi.loglik == ff.loglik
            bad = copy(Yf); bad[2, 1] = 1.5   # column 1 is always observed
            err = try; f(bad; kw...); nothing; catch e; e; end
            @test err isa ArgumentError
            nan = copy(Yf); nan[2, 1] = NaN
            @test_throws ArgumentError f(nan; kw...)
        end
    end

    @testset "mask goes through the shared resolver" begin
        Yc = Matrix{Int}(coalesce.(Ym, 1))
        msk = .!hole
        kw2 = (; K = 1, iterations = 30)
        a = fit_ordinal_gllvm_pertrait(Yc; mask = msk, kw2...)
        b = fit_ordinal_gllvm_pertrait(Yc; mask = BitMatrix(msk), kw2...)
        c = fit_ordinal_gllvm_pertrait(Yc; mask = Matrix{Bool}(msk), kw2...)
        @test b.loglik == c.loglik == a.loglik
        # Not a MethodError from the internal function, whatever the shared resolver does.
        e = try; fit_ordinal_gllvm_pertrait(Yc; mask = Int.(msk), kw2...); nothing; catch e; e; end
        @test !(e isa MethodError && occursin("_check_ordinal_trait_observed", sprint(showerror, e)))
        @test_throws DimensionMismatch fit_ordinal_gllvm(Yc; mask = msk[1:4, :], kw2...)
    end
end

@testset "ordinal fitters: every cell missing is a named error, not a method ambiguity" begin
    Y = fill(missing, 2, 6)
    X = zeros(2, 6, 1)
    for f in (() -> fit_ordinal_gllvm(Y; K = 1), () -> fit_ordinal_gllvm_pertrait(Y; K = 1),
              () -> GLLVModels.fit_ordinal_gllvm_pertrait_cov(Y; X = X, K = 1))
        err = try f(); nothing catch e; e end
        @test err isa ArgumentError
        @test occursin("has no observed cell", err.msg)
    end
end
