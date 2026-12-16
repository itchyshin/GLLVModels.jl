# spde_latent_marginal_loglik and fit_spde_latent_gllvm took the shapes of N, β, Λ, A and Q
# on trust. The kernel reads N[t, s] under @inbounds and broadcasts β, Λ and the weights
# against Y, so on main:
#   * a p × 1 trial-count matrix was read past its end (garbage trials without bounds
#     checks, a raw BoundsError with them);
#   * a length-1 β, or a one-row projector A, broadcast to a different model and returned a
#     finite log-likelihood (or a DomainError from the family) with no shape error;
#   * fit_spde_latent_gllvm(N = scalar / vector / p × 1) stopped with a raw BoundsError.
# Each is now a DimensionMismatch (ArgumentError for an N that is not a matrix) naming the
# argument. Correct shapes give the same value as before.
using GLLVModels, Test, Random, Distributions, SparseArrays, LinearAlgebra

@testset "SPDE latent: shapes of N, β, Λ, A, Q are checked (f8-15-1214)" begin
    rng = Xoshiro(20261214)
    p, M = 3, 24
    locs = rand(rng, M, 2)
    nodes, tris = spde_mesh_grid(locs; nx = 5, ny = 5)
    Cdiag, G = spde_fem(nodes, tris)
    A = spde_projector(nodes, tris, locs)
    Q = spde_precision(Cdiag, G, 2.0, 0.5)
    Nn = size(nodes, 1)
    Λ = reshape([1.0, -0.7, 0.5], p, 1)
    β = [0.2, -0.3, 0.5]
    ntr = 5.0
    Y = Float64[rand(rng, Binomial(5, 0.5)) for _ in 1:p, _ in 1:M]
    Ntr = fill(ntr, p, M)
    link = GLLVModels.LogitLink()
    ll(; Y = Y, N = Ntr, Λ = Λ, β = β, A = A, Q = Q) =
        spde_latent_marginal_loglik(Binomial(), Y, N, Λ, β, link, A, Q)

    good = ll()
    @test isfinite(good)

    @testset "spde_latent_marginal_loglik" begin
        # p × 1 trials: read out of bounds on main.
        @test_throws DimensionMismatch ll(N = fill(ntr, p, 1))
        @test_throws DimensionMismatch ll(N = fill(ntr, 1, M))
        @test_throws DimensionMismatch ll(N = fill(ntr, 1, 1))
        @test_throws DimensionMismatch ll(N = fill(ntr, p, M + 1))
        # short β and a one-row Λ broadcast on main.
        @test_throws DimensionMismatch ll(β = β[1:1])
        @test_throws DimensionMismatch ll(β = vcat(β, 0.0))
        @test_throws DimensionMismatch ll(Λ = ones(1, 1))
        @test_throws DimensionMismatch ll(Λ = ones(p + 1, 1))
        # one-row projector broadcast one site score to every site on main.
        @test_throws DimensionMismatch ll(A = A[1:1, :])
        @test_throws DimensionMismatch ll(A = A[1:(M - 1), :])
        @test_throws DimensionMismatch ll(Q = Q[1:(Nn - 1), 1:(Nn - 1)])
        @test_throws DimensionMismatch ll(Y = Y[:, 1:(M - 1)])
        err = try ll(N = fill(ntr, p, 1)); nothing catch e; e end
        @test err isa DimensionMismatch && occursin("trial-count matrix N", sprint(showerror, err))
        err = try ll(β = β[1:1]); nothing catch e; e end
        @test err isa DimensionMismatch && occursin("intercept β", sprint(showerror, err))
        # Correct shapes: unchanged value, and an integer trial matrix is still accepted.
        @test ll() == good
        @test ll(N = fill(5, p, M)) ≈ good
    end

    @testset "fit_spde_latent_gllvm(N = ...)" begin
        fitN(N; kw...) = fit_spde_latent_gllvm(Y, nodes, tris, locs; family = Binomial(),
                                               N = N, iterations = 2, kw...)
        @test_throws ArgumentError fitN(5)
        @test_throws ArgumentError fitN(fill(ntr, p))
        @test_throws DimensionMismatch fitN(fill(ntr, p, 1))
        @test_throws DimensionMismatch fitN(fill(ntr, 1, M))
        @test_throws DimensionMismatch fitN(fill(ntr, p, M + 1))
        @test_throws DimensionMismatch fit_spde_latent_gllvm(Y, nodes, tris, locs[1:(M - 1), :];
            family = Binomial(), N = Ntr, iterations = 2)
        err = try fitN(fill(ntr, p, 1)); nothing catch e; e end
        @test err isa DimensionMismatch && occursin("size of Y", sprint(showerror, err))
        f = fitN(Ntr)
        @test f isa SPDELatentFit && size(f.N) == (p, M)
        f0 = fit_spde_latent_gllvm(Float64.(Y .> 2), nodes, tris, locs; family = Binomial(),
                                   iterations = 2)
        @test f0 isa SPDELatentFit && all(==(1.0), f0.N)
    end
end
