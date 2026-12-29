# refs #1220: with coordinates on a 1e-3 scale the absolute start κ = τ = 1 lies beside a
# region where the marginal is -Inf. The finite-difference gradient straddled the failure
# value (size about 1e16), no step was possible, and the fit was `converged = true`.
using GLLVModels, Test, Random

@testset "SPDE latent: a stop beside the failure region is not converged (refs #1220)" begin
    rng = MersenneTwister(11); M = 100; p = 5
    pts = rand(rng, M, 2)
    nodes, tris = spde_mesh_delaunay(pts)
    u = sin.(6 .* pts[:, 1]) .* cos.(5 .* pts[:, 2])
    Y = [0.3 * t + (0.8 - 0.3 * t) * u[j] + 0.2 * randn(rng) for t in 1:p, j in 1:M]
    fit(s) = fit_spde_latent_gllvm(Y, nodes .* s, tris, pts .* s;
                                   family = GLLVModels.Normal(), K = 1)
    ref = fit(1.0)
    @test ref.converged
    small = fit(1e-3)
    # Either the fit reaches the unit-scale optimum or it says that it did not converge.
    @test !small.converged || small.loglik > ref.loglik - 1
    @test isfinite(small.loglik)
end
