using Test, GLLVModels, Random

@testset "confint: refuses omitted X on Gaussian fits with a design (refs #1293)" begin
    rng = MersenneTwister(29)
    p, n, K = 4, 15, 1
    Y = randn(rng, p, n)
    X = ones(Float64, p, n, 1) .* reshape(collect(1.0:p), p, 1, 1)
    fit = fit_gaussian_gllvm(Y; K = K, X = X, g_tol = 1e-3)
    err = try
        confint(fit, Y)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("X", err.msg)
    ci = confint(fit, Y; X = X)
    @test ci.pd_hessian
    @test all(isfinite, ci.se)
    err2 = try
        profile_ci(fit, 1; y = Y)
        nothing
    catch e
        e
    end
    @test err2 isa ArgumentError
    @test occursin("X", sprint(showerror, err2))
end