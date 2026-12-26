using GLLVModels, Test, Random, LinearAlgebra

# `twolevel_marginal_loglik` (lane f8-16-1214, 14 Dec 2026). The public
# evaluator built its per-individual column index from `individual` without
# checking its length, so an `individual` shorter than the number of columns of
# `y` returned the log-likelihood of the first `length(individual)` columns
# only, with no message (a longer one raised a raw BoundsError). A negative
# "variance" was also accepted whenever the summed covariance stayed positive
# definite. `fit_twolevel_gaussian` already checked the length.
@testset "twolevel_marginal_loglik checks its inputs" begin
    rng = MersenneTwister(1)
    p = 3; ind = repeat(1:20, inner = 3); n = length(ind)
    Y = randn(rng, p, n) .+ repeat(randn(rng, p, 20), inner = (1, 3))
    ΛB = reshape([0.8, 0.5, 0.3], p, 1); ΛW = reshape([0.4, 0.2, 0.1], p, 1)
    s = fill(0.5, p)

    full = twolevel_marginal_loglik(Y, ind, ΛB, s, ΛW, s)
    @test isfinite(full)
    # Dense oracle for the valid call.
    ΣB = ΛB * ΛB' + Diagonal(s); ΣW = ΛW * ΛW' + Diagonal(s)
    V = zeros(p * n, p * n)
    for a in 1:n, b in 1:n
        ind[a] == ind[b] || continue
        V[((a - 1) * p + 1):(a * p), ((b - 1) * p + 1):(b * p)] .= a == b ? ΣB .+ ΣW : ΣB
    end
    C = cholesky(Symmetric(V))
    @test isapprox(full, -0.5 * (p * n * log(2π) + logdet(C) + dot(vec(Y), C \ vec(Y))); rtol = 1e-10)

    # Wrong-length grouping vector: refused both ways, never a partial sum.
    @test_throws DimensionMismatch twolevel_marginal_loglik(Y, ind[1:30], ΛB, s, ΛW, s)
    @test_throws DimensionMismatch twolevel_marginal_loglik(Y, vcat(ind, ind), ΛB, s, ΛW, s)
    # Wrong trait dimension.
    @test_throws DimensionMismatch twolevel_marginal_loglik(Y, ind, ΛB[1:2, :], s, ΛW, s)
    @test_throws DimensionMismatch twolevel_marginal_loglik(Y, ind, ΛB, s[1:2], ΛW, s)
    @test_throws DimensionMismatch twolevel_marginal_loglik(Y, ind, ΛB, s, ΛW, vcat(s, 0.5))
    # Negative variances.
    @test_throws ArgumentError twolevel_marginal_loglik(Y, ind, ΛB, [-0.1, 0.5, 0.5], ΛW, s)
    @test_throws ArgumentError twolevel_marginal_loglik(Y, ind, ΛB, s, ΛW, [0.5, -0.1, 0.5])
    # A zero between-individual unique variance is a valid boundary value.
    @test isfinite(twolevel_marginal_loglik(Y, ind, ΛB, zeros(p), ΛW, s))
end
