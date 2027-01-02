# Regression test for #1638: fit_gaussian_gllvm must reject non-finite
# (NaN, Inf, -Inf, missing) entries in X_lv (and alpha_lv_init) up front
# with an ArgumentError naming the argument, first offending coordinate, and
# value, rather than letting non-finite values propagate into optimisation.
using Test, GLLVModels, Random

@testset "fit_gaussian_gllvm rejects non-finite X_lv and alpha_lv_init (#1638)" begin
    rng = MersenneTwister(1638)
    p, K, n, q_lv = 5, 1, 140, 2
    X_lv = hcat(collect(range(-1.5, 1.5; length = n)), randn(rng, n))
    Λ_true = reshape([0.9, 0.6, -0.4, 0.3, 0.2], p, K)
    alpha_true = reshape([1.1, -0.5], q_lv, K)
    Z_mean = X_lv * alpha_true
    Z_innov = 0.2 .* randn(rng, K, n)
    y = Λ_true * (Z_mean' .+ Z_innov) .+ 0.15 .* randn(rng, p, n)

    thrown(f) = try
        f()
        nothing
    catch e
        e
    end

    @testset "NaN in X_lv throws ArgumentError naming coordinate and value" begin
        X_bad = copy(X_lv)
        X_bad[3, 2] = NaN
        err = thrown(() -> fit_gaussian_gllvm(y; K = K, X_lv = X_bad, iterations = 20))
        @test err isa ArgumentError
        @test occursin("fit_gaussian_gllvm", err.msg)
        @test occursin("X_lv[3, 2]", err.msg)
        @test occursin("NaN", err.msg)
        @test occursin("finite", err.msg)
    end

    @testset "Inf and -Inf in X_lv throw ArgumentError naming coordinate and value" begin
        for (coord, val, label) in (((7, 1), Inf, "Inf"), ((12, 2), -Inf, "-Inf"))
            X_bad = copy(X_lv)
            X_bad[coord...] = val
            err = thrown(() -> fit_gaussian_gllvm(y; K = K, X_lv = X_bad, iterations = 20))
            @test err isa ArgumentError
            @test occursin("fit_gaussian_gllvm", err.msg)
            @test occursin("X_lv[$(coord[1]), $(coord[2])]", err.msg)
            @test occursin(label, err.msg)
            @test occursin("finite", err.msg)
        end
    end

    @testset "missing in X_lv throws ArgumentError naming coordinate and value" begin
        X_miss = Matrix{Union{Missing, Float64}}(X_lv)
        X_miss[4, 1] = missing
        err = thrown(() -> fit_gaussian_gllvm(y; K = K, X_lv = X_miss, iterations = 20))
        @test err isa ArgumentError
        @test occursin("fit_gaussian_gllvm", err.msg)
        @test occursin("X_lv[4, 1]", err.msg)
        @test occursin("missing", err.msg)
    end

    @testset "non-finite alpha_lv_init throws ArgumentError naming coordinate and value" begin
        for (val, label) in ((NaN, "NaN"), (Inf, "Inf"), (-Inf, "-Inf"))
            alpha_bad = reshape([0.1, val], q_lv, K)
            err = thrown(() -> fit_gaussian_gllvm(y; K = K, X_lv = X_lv,
                                                  alpha_lv_init = alpha_bad, iterations = 20))
            @test err isa ArgumentError
            @test occursin("fit_gaussian_gllvm", err.msg)
            @test occursin("alpha_lv_init[2, 1]", err.msg)
            @test occursin(label, err.msg)
            @test occursin("finite", err.msg)
        end
    end

    @testset "valid finite X_lv fits cleanly and converges" begin
        fit = fit_gaussian_gllvm(y; K = K, X_lv = X_lv, iterations = 300)
        @test fit.converged
        @test isfinite(fit.logLik)
        @test fit.pars.alpha_lv !== nothing
        @test size(fit.pars.alpha_lv) == (q_lv, K)
        @test all(isfinite, fit.pars.alpha_lv)

        fit_init = fit_gaussian_gllvm(y; K = K, X_lv = X_lv,
                                      alpha_lv_init = zeros(q_lv, K), iterations = 300)
        @test fit_init.converged
        @test isfinite(fit_init.logLik)
        @test all(isfinite, fit_init.pars.alpha_lv)
    end
end
