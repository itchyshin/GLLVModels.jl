# Q-F15-5: an SPDE fit that runs to the kappa -> infinity ridge is not converged.
# On weak-signal data the optimiser follows the ridge (tau * kappa^2 fixed) until the
# finite-difference gradient is zero and the fit used to be returned as converged.
using Test, Random, Statistics, LinearAlgebra, SparseArrays, Distributions
using GLLVModels

function _spdekappa_data()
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
    return y0, nodes, tris, locs
end

# Shortest mesh edge, written out here so the test does not lean on the package helper.
function _spdekappa_min_edge(nodes, tris)
    h = Inf
    for k in axes(tris, 1), (a, b) in ((1, 2), (2, 3), (3, 1))
        d = norm(nodes[tris[k, a], :] .- nodes[tris[k, b], :])
        d > 0 && (h = min(h, d))
    end
    return h
end

@testset "SPDE kappa on the likelihood ridge is not converged (Q-F15-5)" begin
    y0, nodes, tris, locs = _spdekappa_data()
    h = _spdekappa_min_edge(nodes, tris)
    thr = 1e3 / h
    @test 0 < h < 1

    # A fit with a proper range is untouched and prints nothing.
    ok = @test_logs fit_spde_gaussian(y0, nodes, tris, locs)
    @test ok.converged
    @test ok.κ < thr

    # The same data in units where an absolute start of kappa and tau is far off (1 was the
    # default before #1220 gave a start scaled to the map) ends on the ridge: numbers kept,
    # converged = false, exactly one warning that names kappa.
    f = @test_logs (:warn, r"κ̂ = .*beyond the mesh resolution.*κ and τ are not estimated") fit_spde_gaussian(
        1e3 .* y0, nodes, tris, locs; κ_init = 1.0, τ_init = 1.0)
    @test f.κ > thr
    @test isfinite(f.loglik)
    @test isfinite(f.τ) && f.τ > 0
    @test !f.converged
    @test occursin("NOT CONVERGED", sprint(show, f))

    # Latent fitter, weak-signal counts on a small mesh.
    r = Xoshiro(1)
    YN = rand(r, 0:4, 3, 40)
    l2 = rand(r, 40, 2)
    n2, t2 = spde_mesh_grid(l2; nx = 6, ny = 6)
    fl = @test_logs (:warn, r"fit_spde_latent_gllvm: κ̂ = ") fit_spde_latent_gllvm(
        YN, n2, t2, l2; family = NegativeBinomial(1.0, 0.5), K = 1,
        iterations = 100, newton_maxiter = 30)
    @test fl.κ > 1e3 / _spdekappa_min_edge(n2, t2)
    @test isfinite(fl.loglik)
    @test !fl.converged

    # spatial_indep / spatial_scalar share the verdict: converged is false exactly when
    # kappa is beyond the threshold.
    Y = vcat(y0', (0.5 .* y0 .+ 0.1 .* randn(Xoshiro(2), length(y0)))')
    for fit in (spatial_indep(Y, nodes, tris, locs), spatial_scalar(Y, nodes, tris, locs))
        @test fit.converged == (fit.κ <= thr)
    end
end

@testset "SPDE ridge threshold helper (Q-F15-5)" begin
    nodes = [0.0 0.0; 1.0 0.0; 0.0 1.0; 1.0 1.0]
    tris = [1 2 3; 2 4 3]
    @test GLLVModels._spde_min_edge(nodes, tris) ≈ 1.0
end
