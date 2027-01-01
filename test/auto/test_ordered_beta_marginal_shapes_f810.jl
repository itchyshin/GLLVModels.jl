# ordered_beta_marginal_loglik_laplace: shapes were not checked and the site loop runs
# under @inbounds with the trait count taken from Λ, so fewer Λ rows than Y rows dropped
# traits with no message. c0 ≥ c1 and φ ≤ 0 surfaced as a raw DomainError.
using Test, GLLVModels, Random
const _GOB810 = GLLVModels

@testset "ordered-beta marginal checks its shapes and parameters (f8-10-1214)" begin
    Y = rand(MersenneTwister(1), 4, 10); Y[1, 1] = 0.0; Y[2, 2] = 1.0
    Λ = reshape([0.5, 0.4, -0.3, 0.6], 4, 1); β = zeros(4)
    M = _GOB810.ordered_beta_marginal_loglik_laplace
    base = M(Y, Λ, β, -1.0, 1.0, 5.0)
    @test isfinite(base)
    @test M(Y, Λ, β, -1.0, 1.0, 5.0; mask = trues(4, 10)) == base
    # at Λ = 0 the marginal is the sum of the independent log-densities
    @test M(Y, zeros(4, 1), β, -1.0, 1.0, 5.0) ≈
          sum(_GOB810.ordered_beta_logp(y, 0.0, -1.0, 1.0, 5.0) for y in Y) rtol = 1e-12
    @test_throws DimensionMismatch M(Y, Λ[1:3, :], zeros(3), -1.0, 1.0, 5.0)   # used to drop trait 4
    @test_throws DimensionMismatch M(Y, vcat(Λ, [0.1;;]), zeros(5), -1.0, 1.0, 5.0)
    @test_throws DimensionMismatch M(Y, Λ, zeros(3), -1.0, 1.0, 5.0)
    @test_throws DimensionMismatch M(Y, Λ, β, -1.0, 1.0, 5.0; mask = trues(4, 5))
    # These returned the correct value before and are refused now: a mask with extra rows or
    # columns, and a length-1 β standing for equal intercepts.
    @test_throws DimensionMismatch M(Y, Λ, β, -1.0, 1.0, 5.0; mask = trues(4, 12))
    @test_throws DimensionMismatch M(Y, Λ, β, -1.0, 1.0, 5.0; mask = trues(5, 10))
    @test_throws DimensionMismatch M(Y, Λ, [0.0], -1.0, 1.0, 5.0)
    @test_throws ArgumentError M(Y, Λ, β, 1.0, -1.0, 5.0)
    @test_throws ArgumentError M(Y, Λ, β, 1.0, 1.0, 5.0)
    @test_throws ArgumentError M(Y, Λ, β, -1.0, 1.0, -5.0)
    @test_throws ArgumentError M(Y, Λ, β, -1.0, 1.0, 0.0)
end
