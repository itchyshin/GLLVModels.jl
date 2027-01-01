using Test, GLLVModels, Distributions, Random

const _POP_SUPPORTED_SUBSTR = (
    "GllvmCovFit",
    "RRRFit",
    "GroupedGaussianFit",
    "predict_spatial",
)

function _expect_population_unsupported(fit, Xn)
    err = nothing
    try
        predict(fit, Xn; type = :link)
    catch e
        err = e
    end
    @test err isa ArgumentError
    msg = sprint(showerror, err)
    @test occursin("population-level predict", msg)
    for needle in _POP_SUPPORTED_SUBSTR
        @test occursin(needle, msg)
    end
    @test !occursin("MethodError", msg)
    return msg
end

@testset "population predict unsupported gate (#1192)" begin
    Random.seed!(1)
    p, n = 5, 60
    x = randn(n)
    X = zeros(p, n, 1)
    for s in 1:n, t in 1:p
        X[t, s, 1] = x[s]
    end
    Yint = [rand(Poisson(exp(0.3 + 0.4 * x[s]))) for t in 1:p, s in 1:n]
    Y = Float64.(Yint)
    Xn = zeros(p, 2, 1)
    Xn[:, 1, 1] .= -0.5
    Xn[:, 2, 1] .= 1.0

    @test size(predict(fit_gllvm_cov(Yint; family = Poisson(), X = X, K = 1), Xn; type = :link)) == (p, 2)

    @testset "NBGroupedCovFit" begin
        fit = fit_nb_gllvm_grouped_cov(Yint; X = X, K = 1)
        msg = _expect_population_unsupported(fit, Xn)
        @test occursin("use predict(fit, Y, design)", msg)
        @test size(predict(fit, Yint, X)) == (p, n)          # the call it names works
    end

    # no `predict` method exists for these, so the message must not name one
    @testset "$name" for (name, f) in (
            ("ZIPCovFit", () -> fit_zip_gllvm_cov(Y; X = X, K = 1)),
            ("NB1GroupedCovFit", () -> fit_nb1_gllvm_grouped_cov(Yint; X = X, K = 1)))
        fit = f()
        msg = _expect_population_unsupported(fit, Xn)
        @test occursin("no conditional predict method", msg)
        @test !occursin("predict(fit, Y", msg)
        @test_throws MethodError predict(fit, Yint, X)
    end

    @testset "GllvmFit with a Gaussian design" begin
        fit = fit_gaussian_gllvm(Y; K = 1, X = X)
        msg = _expect_population_unsupported(fit, Xn)
        @test occursin("predict(fit, Y; X = design)", msg)
        @test !occursin("predict(fit, Y, design)", msg)
        @test size(predict(fit, Y; X = X)) == (p, n)         # the call it names works
    end

    @testset "ConstrainedOrdinationFit, matrix design" begin
        Xs = reshape(x, n, 1)
        fit = fit_constrained_gllvm(Yint; family = Poisson(), X = Xs, K = 1, iterations = 40)
        msg = _expect_population_unsupported(fit, Xs[1:2, :])
        @test occursin("use predict(fit, Y, design)", msg)
        @test size(predict(fit, Yint, Xs)) == (p, n)         # the call it names works
    end

    @testset "FourthCornerFit" begin
        Xs = reshape(x, n, 1)
        TR = reshape(collect(range(-1.0, 1.0; length = p)), p, 1)
        fit = fit_fourthcorner_gllvm(Yint; family = Poisson(), Xenv = Xs, TR = TR, K = 1,
                                     iterations = 40)
        for design in (Xn, Xs[1:2, :])
            msg = _expect_population_unsupported(fit, design)
            @test occursin("use predict(fit, Y, Xenv, TR)", msg)
            @test !occursin("predict(fit, Y, design)", msg)
        end
        @test size(predict(fit, Yint, Xs, TR)) == (p, n)     # the call it names works
    end

    @testset "GaussianPerVarFit with a design" begin
        fit = fit_gaussian_pervar_gllvm(Y; K = 1, X = X)
        msg = _expect_population_unsupported(fit, Xn)
        @test occursin("predict(fit, Y; X = design)", msg)
        @test size(predict(fit, Y; X = X)) == (p, n)         # the call it names works
        # a matrix second argument is still the response, not a design
        @test size(predict(fit_gaussian_pervar_gllvm(Y; K = 1), Y)) == (p, n)
    end
end
