using GLLVModels, Test, Random, Distributions
using GLLVModels: predict, fitted, residuals

# predict / fitted / residuals of a Laplace Binomial or Poisson fit apply the fitters' own
# response-support rule (#730) to the observed cells. Gamma has no such check: its predict took
# no mask when the check was added (it does now, refs #1483 and #1971).
@testset "post-fit response support matches fitters (#1503)" begin
    Random.seed!(27001)
    errof(f) = try
        f()
        nothing
    catch e
        e
    end

    @testset "Binomial" begin
        Y = rand(0:1, 4, 20)
        fit = fit_binomial_gllvm(Y; K = 1, iterations = 120)
        Ybad = Y .+ 1
        @test_throws ArgumentError fit_binomial_gllvm(Ybad; K = 1)
        for f in (predict, fitted, residuals)
            err = errof(() -> f(fit, Ybad))
            @test err isa ArgumentError
            @test startswith(err.msg, "predict: Y[")
            @test all(isfinite, f(fit, Y))
        end

        # A mask lifts the check at the unobserved cells only.
        M = trues(4, 20); M[2, 3] = false
        Yh = copy(Y); Yh[2, 3] = -1
        @test errof(() -> predict(fit, Yh)) isa ArgumentError
        @test predict(fit, Yh; mask = M) == predict(fit, Y; mask = M)
        # A trait with no observed cell can still be predicted.
        M0 = trues(4, 20); M0[2, :] .= false
        @test all(isfinite, predict(fit, Y; mask = M0))

        # Trials: N must have the size of Y.
        N = fill(5, 4, 20)
        Y5 = rand(0:5, 4, 20)
        fit5 = fit_binomial_gllvm(Y5; K = 1, N = N, iterations = 120)
        @test all(isfinite, predict(fit5, Y5; N = N))
        # The fit remembers its trials (#1475), so the training N need not be given again.
        @test predict(fit5, Y5) == predict(fit5, Y5; N = N)
        # A fit that holds no trials still asks for them.
        bare = GLLVModels.BinomialFit(
            (k === :trials ? nothing : getfield(fit5, k) for k in fieldnames(typeof(fit5)))...)
        err = errof(() -> predict(bare, Y5))
        @test err isa ArgumentError && occursin("pass them to `predict` as `N`", err.msg)
        @test !occursin("as `N`", errof(() -> predict(fit5, Y5 .+ 9; N = N)).msg)
        for Nbad in (N[:, 1:19], N[1:3, :])
            err = errof(() -> predict(fit5, Y5; N = Nbad))
            @test err isa DimensionMismatch
            @test occursin("N is $(size(Nbad)); Y is (4, 20)", err.msg)
        end
    end

    @testset "Poisson" begin
        Yp = rand.(Poisson(2), 4, 18)
        fitp = fit_poisson_gllvm(Yp; K = 1, iterations = 100)
        Ypbad = Yp .- 3
        @test_throws ArgumentError fit_poisson_gllvm(Ypbad; K = 1)
        for f in (predict, fitted, residuals)
            err = errof(() -> f(fitp, Ypbad))
            @test err isa ArgumentError
            @test startswith(err.msg, "predict: Y[")
            @test all(isfinite, f(fitp, Yp))
        end

        M = trues(4, 18); M[2, 3] = false
        Yh = copy(Yp); Yh[2, 3] = -1
        @test errof(() -> predict(fitp, Yh)) isa ArgumentError
        @test predict(fitp, Yh; mask = M) == predict(fitp, Yp; mask = M)

        # A cell with weight zero is not observed, for predict as for the fitter.
        W = ones(4, 18); W[2, 3] = 0
        fitw = fit_poisson_gllvm(Yh; K = 1, weights = W, iterations = 100)
        @test all(isfinite, predict(fitw, Yh))
        Yh[1, 1] = -1
        @test errof(() -> predict(fitw, Yh)) isa ArgumentError
    end
end
