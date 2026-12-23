using Test
using Random
using GLLVModels

# Issue #1432: ordinal fit accepts Float64 and Union{Missing,Int} Y, but post-fit used to
# require Matrix{Int}.
@testset "ordinal post-fit accepts the same Y eltypes as fit (#1432)" begin
    Random.seed!(2601)
    p, n = 4, 45
    Y = rand(1:3, p, n)
    Yf = float(Y)
    Ym = Matrix{Union{Missing, Int}}(Y)
    Ym[2, 3] = missing

    fit = fit_gllvm(Yf; family = Ordinal(), K = 1, iterations = 200)
    @test fit.converged
    @test isfinite(fit.loglik)
    predict(fit, Yf; type = :response)
    fitted(fit, Yf)
    residuals(fit, Yf)
    getLV(fit, Yf)
    predict_ref = predict(fit, Y; type = :class)
    @test predict(fit, Yf; type = :class) == predict_ref

    fitm = fit_gllvm(Ym; family = Ordinal(), K = 1, iterations = 200)
    predict(fitm, Ym; type = :class)
    fitted(fitm, Ym)
    residuals(fitm, Ym)
    getLV(fitm, Ym)

    Yh = copy(Yf)
    Yh[1, 2] = 1.7
    @test_throws ArgumentError predict(fit, Yh; type = :response)
    err = try
        predict(fit, Yh; type = :response)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("Y[1, 2] = 1.7", err.msg)
    @test occursin("integer ordinal level", err.msg)
end

@testset "ordinal post-fit: unobserved cells and Union{Missing, Float64} (#1432)" begin
    Random.seed!(2601)
    p, n = 4, 45
    Y = rand(1:3, p, n)
    Ym = Matrix{Union{Missing, Int}}(Y)
    Ym[2, 3] = missing
    Yfm = Matrix{Union{Missing, Float64}}(Ym)
    M = trues(p, n); M[2, 3] = false
    fits = (fit_ordinal_gllvm(Ym; K = 1, iterations = 200),
            fit_ordinal_gllvm_pertrait(Ym; K = 1, iterations = 200))
    for fit in fits
        R = residuals(fit, Ym; rng = MersenneTwister(1))
        @test isnan(R[2, 3])
        @test count(isnan, R) == 1
        # the placeholder under an explicit mask is not read either
        Yp = copy(Y); Yp[2, 3] = 3
        @test isequal(residuals(fit, Yp; mask = M, rng = MersenneTwister(1)), R)
        # no draw at the missing cell: one draw per observed cell
        r1 = MersenneTwister(1); residuals(fit, Ym; rng = r1)
        r2 = MersenneTwister(1); foreach(_ -> rand(r2), 1:(p * n - 1))
        @test rand(r1) == rand(r2)

        # the fitters accept Union{Missing, Float64}, so the post-fit methods must too
        @test isequal(residuals(fit, Yfm; rng = MersenneTwister(1)), R)
        @test predict(fit, Yfm; type = :class) == predict(fit, Ym; type = :class)
        @test fitted(fit, Yfm) == fitted(fit, Ym)
        @test getLV(fit, Yfm) == getLV(fit, Ym)
        Yh = copy(Yfm); Yh[1, 2] = 1.7
        @test_throws ArgumentError predict(fit, Yh)

        # a new unit with one trait not measured, with an explicit mask
        for Y1 in (Ym[:, 3:3], Yfm[:, 3:3])
            @test getLV(fit, Y1; mask = M[:, 3:3], rotate = false) ≈
                  getLV(fit, Ym; rotate = false)[3:3, :]
        end
        @test_throws DimensionMismatch residuals(fit, Y; mask = trues(p, n - 1))
    end
end

@testset "ordinal covariate fit: predict and fitted take the fitter's Y eltypes (#1432)" begin
    Random.seed!(2602)
    p, n = 4, 45
    Y = rand(1:3, p, n)
    X = randn(p, n, 1)
    Yf = float(Y)
    fit = fit_ordinal_gllvm_pertrait_cov(Yf; X = X, K = 1, iterations = 200)
    @test fit isa OrdinalPerTraitCovFit
    for type in (:link, :prob, :class, :response)
        @test predict(fit, Yf, X; type = type) == predict(fit, Y, X; type = type)
    end
    @test fitted(fit, Yf, X) == fitted(fit, Y, X)
    Yh = copy(Yf); Yh[1, 2] = 1.7
    @test_throws ArgumentError predict(fit, Yh, X)

    # A missing cell is the same as a cell masked out by hand: 0, not a category.
    Ym = Matrix{Union{Missing, Int}}(Y); Ym[2, 3] = missing
    M = trues(p, n); M[2, 3] = false
    for Ymiss in (Ym, Matrix{Union{Missing, Float64}}(Ym))
        for type in (:link, :prob, :class)
            @test predict(fit, Ymiss, X; type = type) == predict(fit, Y, X; type = type, mask = M)
        end
        cls = fitted(fit, Ymiss, X)
        @test cls == fitted(fit, Y, X; mask = M)
        @test cls[2, 3] == 0
        @test count(iszero, cls) == 1
        @test getLV(fit, Ymiss, X) == getLV(fit, Y, X; mask = M)
    end
end

@testset "ordinal post-fit: new units with every cell missing (#1432)" begin
    Random.seed!(2603)
    p, n = 4, 45
    Y = rand(1:3, p, n)
    X = randn(p, n, 1)
    Xnew = randn(p, 2, 1)
    Ynew = fill(missing, p, 2)
    Yref = Matrix{Union{Missing, Int}}(Ynew)
    for fit in (fit_ordinal_gllvm(Y; K = 1, iterations = 200),
                fit_ordinal_gllvm_pertrait(Y; K = 1, iterations = 200))
        @test all(isfinite, getLV(fit, Ynew))
        @test getLV(fit, Ynew) == getLV(fit, Yref)
        @test predict(fit, Ynew; type = :link) == predict(fit, Yref; type = :link)
        @test isequal(residuals(fit, Ynew), residuals(fit, Yref))
    end
    fitx = fit_ordinal_gllvm_pertrait_cov(Y; X = X, K = 1, iterations = 200)
    @test getLV(fitx, Ynew, Xnew) == getLV(fitx, Yref, Xnew)
    @test predict(fitx, Ynew, Xnew; type = :link) == predict(fitx, Yref, Xnew; type = :link)
end
