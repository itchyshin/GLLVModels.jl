# ordinal_marginal_loglik_laplace / _pertrait: shapes were not checked and the site loop
# runs under @inbounds with the trait count taken from Λ. Fewer Λ rows than Y rows dropped
# traits with no message; a short offset was read out of bounds (NaN or garbage).
using Test, GLLVModels, Random
const _GS810 = GLLVModels

@testset "ordinal marginals check their shapes (f8-10-1214)" begin
    Random.seed!(5)
    Y = rand(1:3, 4, 30); Λ = reshape([0.5, 0.4, -0.3, 0.6], 4, 1); τ = [-0.5, 0.7]
    base = _GS810.ordinal_marginal_loglik_laplace(Y, Λ, τ)
    @test base ≈ -133.72011861740438 rtol = 1e-12
    @test _GS810.ordinal_marginal_loglik_laplace(Y, Λ, τ; offset = zeros(4, 30)) == base
    @test_throws DimensionMismatch _GS810.ordinal_marginal_loglik_laplace(Y, Λ[1:3, :], τ)
    @test_throws DimensionMismatch _GS810.ordinal_marginal_loglik_laplace(Y, vcat(Λ, [0.2;;]), τ)
    @test_throws DimensionMismatch _GS810.ordinal_marginal_loglik_laplace(Y, Λ, τ; offset = zeros(4, 10))
    @test_throws DimensionMismatch _GS810.ordinal_marginal_loglik_laplace(Y, Λ, τ; offset = zeros(2, 30))
    @test_throws ArgumentError _GS810.ordinal_marginal_loglik_laplace(Y, Λ, [0.7, -0.5])
    @test_throws ArgumentError _GS810.ordinal_marginal_loglik_laplace(Y, Λ, [NaN, 0.5])

    C = fill(3, 4); τm = repeat([0.0 1.2], 4); β = zeros(4)
    basep = _GS810.ordinal_marginal_loglik_laplace_pertrait(Y, Λ, β, τm, C)
    @test basep ≈ -134.26009958445263 rtol = 1e-12
    @test _GS810.ordinal_marginal_loglik_laplace_pertrait(Y, Λ, β, τm, C; offset = zeros(4, 30)) == basep
    # NaN-padded τ (the OrdinalPerTraitFit shape) with a 2-category trait still works
    Y2 = copy(Y); Y2[4, :] .= min.(Y2[4, :], 2)
    τpad = [0.0 1.2; 0.0 1.2; 0.0 1.2; 0.0 NaN]
    @test isfinite(_GS810.ordinal_marginal_loglik_laplace_pertrait(Y2, Λ, β, τpad, [3, 3, 3, 2]))
    P = _GS810.ordinal_marginal_loglik_laplace_pertrait
    @test_throws DimensionMismatch P(Y, Λ[1:3, :], zeros(3), τm, C)
    @test_throws DimensionMismatch P(Y, Λ, zeros(3), τm, C)
    @test_throws DimensionMismatch P(Y, Λ, β, τm, C[1:3])
    @test_throws DimensionMismatch P(Y, Λ, β, τm[1:3, :], C)
    @test_throws DimensionMismatch P(Y, Λ, β, τm, C; offset = zeros(4, 10))
    @test_throws ArgumentError P(Y, Λ, β, τm[:, 1:1], C)                  # C − 1 > stored columns
    @test_throws ArgumentError P(Y2, Λ, β, τpad, fill(3, 4))              # NaN padding read as a cutpoint
    @test_throws ArgumentError P(Y, Λ, β, repeat([1.2 0.0], 4), C)        # decreasing cutpoints
end
