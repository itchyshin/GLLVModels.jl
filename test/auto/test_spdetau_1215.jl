# Q-F15-3: the default start of tau follows the units of the response. Before this change
# tau started at 1 in absolute units, so a fit of y * s with a large s ran along the
# kappa -> infinity ridge or never left the start, and still reported converged = true.
using Test, Random, Statistics, LinearAlgebra, SparseArrays
using GLLVModels

function _spdetau_data()
    rng = Xoshiro(3)
    M = 60
    locs = rand(rng, M, 2)
    nodes, tris = spde_mesh_grid(locs; nx = 10, ny = 10)
    Cd, G = spde_fem(nodes, tris)
    A = spde_projector(nodes, tris, locs)
    Q = spde_precision(Cd, G, 4.0, 0.3; α = 2)
    u = cholesky(Symmetric(Matrix(Q))).U \ randn(rng, size(nodes, 1))
    y0 = A * u .+ 0.05 .* randn(rng, M)
    y0 = y0 ./ std(y0) .* 0.41
    return y0, nodes, tris, locs, rng
end

@testset "SPDE fits are equivariant to the units of the response (Q-F15-3)" begin
    y0, nodes, tris, locs, rng = _spdetau_data()
    M = length(y0)

    base = fit_spde_gaussian(y0, nodes, tris, locs)
    @test base.converged
    for s in (1e3, 1e4)
        f = fit_spde_gaussian(s .* y0, nodes, tris, locs)
        @test f.converged
        @test f.loglik + M * log(s) ≈ base.loglik atol = 1e-3
        @test f.κ ≈ base.κ rtol = 1e-2
        @test f.τ * s ≈ base.τ rtol = 1e-2
    end

    # An explicit tau_init is still taken as an absolute value.
    fa = fit_spde_gaussian(y0, nodes, tris, locs; τ_init = 1.0)
    @test fa.converged
    @test fa.loglik ≈ base.loglik atol = 1e-3

    Y = vcat(y0', (0.5 .* y0 .+ 0.1 .* randn(rng, M))')
    b = spatial_indep(Y, nodes, tris, locs)
    @test b.converged
    s = 1e4
    fs = spatial_indep(s .* Y, nodes, tris, locs)
    @test fs.converged
    @test fs.loglik + size(Y, 1) * M * log(s) ≈ b.loglik atol = 1e-3
    @test fs.κ ≈ b.κ rtol = 1e-2
    @test_throws ArgumentError spatial_indep(Y, nodes, tris, locs; τ_init = -1.0)
end

@testset "SPDE start of tau helper (Q-F15-3)" begin
    # The start value itself: field variance 1 / (4 pi kappa^2 tau^2) = var(y) / 2.
    τ0 = GLLVModels._spde_tau_start(nothing, 1.0, 0.3)
    @test 1 / (4π * 1.0^2 * τ0^2) ≈ 0.3 / 2
    @test GLLVModels._spde_tau_start(2.5, 1.0, 0.3) == 2.5      # explicit value stays absolute
    @test GLLVModels._spde_tau_start(nothing, 1.0, 0.0) == 1.0  # no variance: old start
end
