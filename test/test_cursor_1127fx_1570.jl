using Test
using GLLVModels
using Distributions
using Random

# #1570: fit_gllvm(Poisson(); X=...) used to forward X into the Laplace fitter and raise a
# confusing internal MethodError; refuse site covariates up front with a clear ArgumentError.

@testset "fit_gllvm Poisson site covariates refused (#1570)" begin
    Random.seed!(1127)
    Y = abs.(round.(Int, rand(5, 12) .+ 1))
    X = randn(2, 12, 5)
    err = nothing
    try
        fit_gllvm(Y; family = Poisson(), K = 1, X = X, iterations = 20)
    catch e
        err = e
    end
    @test err isa ArgumentError
    msg = sprint(showerror, err)
    @test occursin("fit_gllvm", msg)
    @test occursin("X", msg)
    @test occursin("fit_gllvm_cov", msg)
end

# Explicit `X = nothing` is absence, the same as omitting the keyword. The Laplace
# fitter has no `X` keyword, so leaving `X = nothing` in the forwarded kwargs is
# the internal MethodError this guard was added to stop.
@testset "fit_gllvm Poisson X = nothing matches omitted X (#1570)" begin
    Random.seed!(1128)
    Y = abs.(round.(Int, rand(5, 12) .+ 1))
    X = randn(2, 12, 5)
    fit_omit = fit_gllvm(Y; family = Poisson(), K = 1, iterations = 20)
    got = try
        fit_gllvm(Y; family = Poisson(), K = 1, X = nothing, iterations = 20)
    catch e
        e
    end
    @test !(got isa Exception)
    if !(got isa Exception)
        @test got.β == fit_omit.β
        @test got.Λ == fit_omit.Λ
        @test got.link == fit_omit.link
        @test got.loglik == fit_omit.loglik
        @test got.converged == fit_omit.converged
        @test got.iterations == fit_omit.iterations
        @test got.theta_packed == fit_omit.theta_packed
    end
    err = nothing
    try
        fit_gllvm(Y; family = Poisson(), K = 1, X = X, iterations = 20)
    catch e
        err = e
    end
    @test err isa ArgumentError
    @test occursin("site covariates", sprint(showerror, err))
end
