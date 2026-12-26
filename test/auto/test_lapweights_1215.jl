using Test
using GLLVModels
using Distributions: Binomial
using Random

# marginal_loglik_laplace refuses a negative or non-finite weight at an observed cell (before,
# weights = -ones(p, n) on binary data returned a positive "log-likelihood" and NaN weights gave
# NaN). The wording is the fitters' `weights` rule. A bad weight at a masked cell is still ignored.
@testset "marginal_loglik_laplace checks the weight values" begin
    Random.seed!(3)
    p, n = 3, 6
    Y = rand(0:1, p, n)
    N = ones(Int, p, n)
    Λ = fill(0.3, p, 1)
    β = zeros(p)
    f(; kw...) = GLLVModels.marginal_loglik_laplace(Binomial(), Y, N, Λ, β, GLLVModels.LogitLink(); kw...)
    base = f()
    @test isfinite(base)
    @test f(weights = ones(p, n)) ≈ base
    for bad in (-1.0, NaN, Inf, -Inf)
        W = ones(p, n); W[2, 4] = bad
        err = try; f(weights = W); nothing; catch e; e; end
        @test err isa ArgumentError
        @test occursin("marginal_loglik_laplace", err.msg)
        @test occursin("trait 2, unit 4", err.msg)
    end
    @test_throws ArgumentError f(weights = -ones(p, n))
    @test_throws ArgumentError f(weights = fill(NaN, p, n))
    @testset "bad weight at a masked cell is ignored" begin
        W = ones(p, n); W[2, 4] = NaN
        M = trues(p, n); M[2, 4] = false
        @test f(weights = W, mask = M) ≈ f(mask = M)
        W[1, 1] = -2.0; M[1, 1] = false
        @test f(weights = W, mask = M) ≈ f(mask = M)
    end
    @testset "zero weights are allowed" begin
        W = ones(p, n); W[1, 1] = 0.0
        @test isfinite(f(weights = W))
    end
end
