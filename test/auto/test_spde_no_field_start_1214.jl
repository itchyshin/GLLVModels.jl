# An explicit start κ_init = τ_init = 1 of fit_spde_gaussian and spatial_indep /
# spatial_scalar is absolute (field variance about 0.08; it was also the default before the
# default τ start followed var(y)). A response whose
# variance is far above that puts the start on the "no field" plateau: the likelihood is
# flat in (κ, τ), so the optimiser fits the mean and the nugget, leaves (κ, τ) at the
# start and stops. On main that fit carried converged = true, tens of log-likelihood
# units below the optimum that a scaled start reaches. The verdict is now
# converged = false; the estimates and the log-likelihood are unchanged, and fits that
# move (or that are restarted at an optimum with a real field) keep converged = true.
using GLLVModels, Test, Random, LinearAlgebra, SparseArrays, Statistics

@testset "SPDE Gaussian fits left on the no-field plateau are not converged (f8-15-1214)" begin
    rng = Xoshiro(7)
    M = 60
    locs = rand(rng, M, 2)
    nodes, tris = spde_mesh_grid(locs; nx = 8, ny = 8)
    Cdiag, G = spde_fem(nodes, tris)
    A = spde_projector(nodes, tris, locs)
    Q = spde_precision(Cdiag, G, 3.0, 0.3)
    u = cholesky(Symmetric(Matrix(Q))).U \ randn(rng, size(nodes, 1))
    y = 1.0 .+ A * u .+ 0.2 .* randn(rng, M)

    base = fit_spde_gaussian(y, nodes, tris, locs)
    @test base.converged
    @test abs(log(base.κ)) > 1e-2 || abs(log(base.τ)) > 1e-2      # the fit moved

    @testset "fit_spde_gaussian, response scale $s" for s in (1e4, 1e6)
        f = fit_spde_gaussian(s .* y, nodes, tris, locs; τ_init = 1.0)
        # (κ, τ) stay at the start and the field is absent from the fitted law ...
        @test isapprox(f.κ, 1.0; rtol = 1e-4) && isapprox(f.τ, 1.0; rtol = 1e-4)
        @test f.loglik + M * log(s) < base.loglik - 10       # far below the optimum
        # ... so the fit must not be reported as converged (true on main).
        @test !f.converged
        @test isfinite(f.loglik)
        # A start on the response scale reaches the optimum and stays converged.
        g = fit_spde_gaussian(s .* y, nodes, tris, locs; τ_init = 1 / s)
        @test g.converged
        @test isapprox(g.loglik + M * log(s), base.loglik; atol = 0.1)
        # The default start follows var(y), so it reaches the optimum without `τ_init`.
        d = fit_spde_gaussian(s .* y, nodes, tris, locs)
        @test d.converged
        @test isapprox(d.loglik + M * log(s), base.loglik; atol = 0.1)
    end

    @testset "restart at the optimum keeps converged = true" begin
        r = fit_spde_gaussian(y, nodes, tris, locs; κ_init = base.κ, τ_init = base.τ)
        @test isapprox(r.loglik, base.loglik; atol = 1e-6)
        @test r.converged
    end

    @testset "spatial_indep / spatial_scalar" begin
        Y = vcat(y', (2.0 .- A * u .+ 0.2 .* randn(rng, M))')
        b = spatial_indep(Y, nodes, tris, locs)
        @test b.converged
        for fit in (spatial_indep, spatial_scalar)
            f = fit(1e4 .* Y, nodes, tris, locs; τ_init = 1.0)
            @test isapprox(f.κ, 1.0; rtol = 1e-4) && all(t -> isapprox(t, 1.0; rtol = 1e-4), f.τ)
            @test !f.converged                                   # true on main
            @test isfinite(f.loglik)
            d = fit(1e4 .* Y, nodes, tris, locs)                 # default start: scaled
            @test d.converged
            @test isapprox(d.loglik + 2M * log(1e4), fit(Y, nodes, tris, locs).loglik; atol = 0.1)
        end
        g = spatial_indep(1e4 .* Y, nodes, tris, locs; τ_init = 1e-4)
        @test g.converged
        @test isapprox(g.loglik + 2M * log(1e4), b.loglik; atol = 0.1)
    end

    @testset "both conditions are needed" begin
        flat = GLLVModels._spde_no_field_at_start
        start = [0.0, 0.0, 1.0]
        @test flat([5e-5, 0.0, 2.0], start, 1:2, -10.0, -10.0005)
        @test !flat([0.01, 0.0, 1.0], start, 1:2, -10.0, -10.0)      # a scale moved
        @test !flat(start, start, 1:2, -10.0, -10.01)                # the field matters
        @test !flat(start, start, 1:2, NaN, -10.0)
    end
end
