# Two argument checks on the family interval routes (`confint(fit, Y)`, `vcov(fit, Y)`,
# `confint_lv_effects`):
#   * `parm` given as a position (`parm = 1`, `parm = 1:2`) reached `String(::Int)` and
#     surfaced as a raw MethodError; it is now an ArgumentError that says names are needed.
#   * `n_boot = 0` returned all-NaN bounds with `n_converged = 0` and no message, where the
#     Gaussian route (`confint_bootstrap.jl`) throws "n_boot must be ≥ 1".
using Test
using GLLVModels
using Random
using Distributions: Poisson

@testset "confint family routes: parm must be names, n_boot must be at least 1" begin
    rng = MersenneTwister(1214)
    p, n, K = 3, 40, 1
    lam = [0.7, 0.5, -0.6]; b = [0.9, 0.5, 1.1]
    X_lv = randn(rng, n, 1)
    Y = zeros(p, n)
    for s in 1:n
        z = 0.6 * X_lv[s, 1] + randn(rng)
        for t in 1:p
            Y[t, s] = rand(rng, Poisson(exp(b[t] + lam[t] * z)))
        end
    end
    fit = fit_poisson_gllvm(Y; K = K)

    @testset "parm" begin
        for bad in (1, [1, 2], 1:2, 2.0, 'b', ["beta[1]", 2])
            @test_throws ArgumentError confint(fit, Y; parm = bad)        # MethodError on main
            @test_throws ArgumentError vcov(fit, Y; parm = bad)
        end
        err = try confint(fit, Y; parm = 1); nothing catch e; e end
        @test err isa ArgumentError && occursin("term", err.msg)
        # names, groups and symbols are selected as before
        all_ci = confint(fit, Y)
        @test confint(fit, Y; parm = "beta[2]").term == ["beta[2]"]
        @test confint(fit, Y; parm = :beta).term == ["beta[$t]" for t in 1:p]
        @test confint(fit, Y; parm = ["Lambda", "beta[1]"]).term == vcat(all_ci.term[(p + 1):end], "beta[1]")
        @test isequal(confint(fit, Y; parm = nothing), all_ci)
        @test_throws ArgumentError confint(fit, Y; parm = "nosuchterm")
    end

    @testset "n_boot" begin
        for nb in (0, -3)
            @test_throws ArgumentError confint(fit, Y; method = :bootstrap, n_boot = nb)   # 0: all-NaN on main
        end
        err = try confint(fit, Y; method = :bootstrap, n_boot = 0); nothing catch e; e end
        @test err isa ArgumentError && occursin("n_boot must be ≥ 1", err.msg)
        r = confint(fit, Y; method = :bootstrap, n_boot = 12, seed = 3, parm = "beta")
        @test r.method === :bootstrap && r.n_converged <= 12 && length(r.term) == p
        fx = fit_poisson_gllvm(Y; K = K, X_lv = X_lv)
        for nb in (0, -3)
            @test_throws ArgumentError confint_lv_effects(fx, Y, X_lv; method = :bootstrap, n_boot = nb)  # all-NaN on main
        end
        rb = confint_lv_effects(fx, Y, X_lv; method = :bootstrap, n_boot = 12, seed = 3)
        @test rb.method === :bootstrap && rb.n_converged <= 12
    end
end
