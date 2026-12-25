# Regression test for itchyshin/GLLVModels.jl#1555:
# `StatsAPI.vcov(fit::GllvmCovFit, Y)` and `StatsAPI.stderror(fit::GllvmCovFit, Y)`
# without `X` must name the actual caller (`vcov` / `stderror`) in their
# `ArgumentError`, not `confint`, while `confint(fit, Y)` keeps naming `confint`.
using GLLVModels, Test, Random, Distributions, LinearAlgebra
using GLLVModels: StatsAPI, vcov, stderror, confint

@testset "GllvmCovFit missing-X error names caller (#1555)" begin
    rng = MersenneTwister(1555)
    p, K, n = 4, 1, 120
    β = [1.0, 0.8, 1.1, 0.9]
    Λ = reshape([0.6, -0.5, 0.4, -0.4], p, K)
    γ = [0.5]
    x = randn(rng, n)
    X = zeros(Float64, p, n, 1)
    for s in 1:n, t in 1:p
        X[t, s, 1] = x[s]
    end
    Z = randn(rng, K, n)
    η = β .+ γ[1] .* x' .+ Λ * Z
    Y = [rand(rng, Poisson(exp(η[t, s]))) for t in 1:p, s in 1:n]

    fit = fit_gllvm_cov(Y; family = Poisson(), X = X, K = K)
    @test fit isa GllvmCovFit

    @testset "vcov without X names vcov, not confint" begin
        err = try
            vcov(fit, Y)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        msg = sprint(showerror, err)
        @test occursin("vcov", msg)
        @test occursin("vcov(fit, Y; X = X)", msg)
        @test !occursin("confint", msg)
    end

    @testset "stderror without X names stderror, not confint" begin
        err = try
            stderror(fit, Y)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        msg = sprint(showerror, err)
        @test occursin("stderror", msg)
        @test occursin("stderror(fit, Y; X = X)", msg)
        @test !occursin("confint", msg)

        err_parm = try
            stderror(fit, Y; parm = "beta")
            nothing
        catch e
            e
        end
        @test err_parm isa ArgumentError
        msg_parm = sprint(showerror, err_parm)
        @test occursin("stderror", msg_parm)
        @test !occursin("confint", msg_parm)
    end

    @testset "confint without X still names confint" begin
        err = try
            confint(fit, Y)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        msg = sprint(showerror, err)
        @test occursin("confint", msg)
        @test !occursin("vcov", msg)
    end

    @testset "vcov and stderror with X still work" begin
        V = vcov(fit, Y; X = X)
        n_par = p + length(fit.γ) + p * K
        @test V isa Matrix{Float64}
        @test size(V) == (n_par, n_par)
        @test all(isfinite, V)
        @test issymmetric(V)

        se = stderror(fit, Y; X = X)
        @test length(se) == length(fit.γ)
        @test all(isfinite, se)
        @test all(>(0), se)
    end
end
