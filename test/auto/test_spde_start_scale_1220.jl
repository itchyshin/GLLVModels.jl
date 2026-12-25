# Issue #1220: the default start of the Matérn scales was κ = τ = 1 in the units of the
# coordinates. On a domain of size 1e-3 the SPDE latent fit then stopped 152 log-likelihood
# units below the optimum with converged = true. The default start now follows the domain
# extent, so the same data fit the same way in every coordinate unit.
using GLLVModels, Test, Random, LinearAlgebra

@testset "SPDE default start follows the coordinate units (#1220)" begin
    start(nodes, locs, α, κ, τ) = GLLVModels._spde_default_start(nodes, locs, α, κ, τ)
    unit = [0.0 0.0; 1.0 0.0; 0.0 0.5; 1.0 0.5]

    @testset "start values" begin
        @test start(unit, unit, 2, nothing, nothing) == (1.0, 1.0)     # as before at extent 1
        for s in (1e-3, 0.25, 1e3)
            κ, τ = start(s .* unit, s .* unit, 2, nothing, nothing)
            @test κ ≈ 1 / s && τ ≈ s
            κ1, τ1 = start(s .* unit, s .* unit, 1, nothing, nothing)
            @test κ1 ≈ 1 / s && τ1 == 1.0                              # α = 1: τ has no unit
        end
        # A value the caller gives is used as it is.
        @test start(10 .* unit, 10 .* unit, 2, 3, nothing) == (3.0, 10.0)
        @test start(10 .* unit, 10 .* unit, 2, nothing, 0.2) == (0.1, 0.2)
        @test start(10 .* unit, 10 .* unit, 2, 3, 0.2) == (3.0, 0.2)
    end

    rng = MersenneTwister(11); M = 100; p = 5
    pts = rand(rng, M, 2)
    nodes, tris = spde_mesh_delaunay(pts)             # one mesh, then scaled
    u = sin.(6 .* pts[:, 1]) .* cos.(5 .* pts[:, 2])
    Y = [0.3 * t + (0.8 - 0.3 * t) * u[j] + 0.2 * randn(rng) for t in 1:p, j in 1:M]

    @testset "the likelihood is unchanged at the matching scales, α = $α" for α in (1, 2)
        C, G = spde_fem(nodes, tris); A = spde_projector(nodes, tris, pts)
        ref = GLLVModels.spde_gaussian_marginal_loglik(Y[1, :], A,
            spde_precision(C, G, 5.0, 0.3; α = α), 0.1)
        for s in (1e-3, 1e3)
            Cs, Gs = spde_fem(s .* nodes, tris); As = spde_projector(s .* nodes, tris, s .* pts)
            Q = spde_precision(Cs, Gs, 5.0 / s, 0.3 * s^(α - 1); α = α)
            @test GLLVModels.spde_gaussian_marginal_loglik(Y[1, :], As, Q, 0.1) ≈ ref rtol = 1e-8
        end
    end

    @testset "fit_spde_latent_gllvm" begin
        fit(s) = fit_spde_latent_gllvm(Y, s .* nodes, tris, s .* pts;
                                       family = GLLVModels.Normal(), K = 1)
        base = fit(1.0)
        @test base.converged
        for s in (1e-3, 1e3)
            f = fit(s)
            @test isapprox(f.loglik, base.loglik; atol = 1e-3)         # was -109.0 at 1e-3
            @test isapprox(f.κ * s, base.κ; rtol = 1e-2)
            # Λ and τ enter through Λ/τ only, so that ratio is what the data fix.
            @test isapprox(norm(f.Λ) / (f.τ / s), norm(base.Λ) / base.τ; rtol = 1e-2)
            @test f.converged
        end
    end

    @testset "$name" for (name, fit) in (
            ("fit_spde_gaussian", s -> fit_spde_gaussian(Y[1, :], s .* nodes, tris, s .* pts)),
            ("spatial_indep", s -> spatial_indep(Y[1:2, :], s .* nodes, tris, s .* pts)))
        base = fit(1.0)
        @test base.converged
        for s in (1e-3, 1e3)
            f = fit(s)
            @test isapprox(f.loglik, base.loglik; atol = 1e-3)
            @test isapprox(f.κ * s, base.κ; rtol = 1e-2)
            @test f.converged
        end
    end
end
