# refs #1220: with coordinates on a 1e-3 scale an explicit start κ = τ = 1 lies beside a
# region where the marginal is -Inf. No step was possible, Optim stopped on an unchanged
# step with a gradient above 1e4, and the fit was `converged = true`. The default start
# follows the mesh extent and reaches the optimum, so the start is given here.
using GLLVModels, Test, Random

@testset "SPDE latent: a stop beside the failure region is not converged (refs #1220)" begin
    rng = MersenneTwister(11); M = 100; p = 5
    pts = rand(rng, M, 2)
    nodes, tris = spde_mesh_delaunay(pts)
    u = sin.(6 .* pts[:, 1]) .* cos.(5 .* pts[:, 2])
    Y = [0.3 * t + (0.8 - 0.3 * t) * u[j] + 0.2 * randn(rng) for t in 1:p, j in 1:M]
    fit(s; kw...) = fit_spde_latent_gllvm(Y, nodes .* s, tris, pts .* s;
                                          family = GLLVModels.Normal(), K = 1, kw...)
    ref = fit(1.0)
    @test ref.converged
    small = fit(1e-3; κ_init = 1.0, τ_init = 1.0)
    # Either the fit reaches the unit-scale optimum or it says that it did not converge.
    @test !small.converged || small.loglik > ref.loglik - 1
    @test isfinite(small.loglik)

    # With the default start a very small response scale stops the same way, so the
    # warning has to point at the response and not only at the coordinates.
    tiny = @test_logs (:warn, r"rescale it to a standard deviation near 1") match_mode = :any begin
        fit_spde_latent_gllvm(Y .* 1e-6, nodes, tris, pts; family = GLLVModels.Normal(), K = 1)
    end
    @test !tiny.converged
end
