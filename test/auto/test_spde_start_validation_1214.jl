using Test
using GLLVModels
using Distributions
using Random
using Statistics

# fit_spde_gaussian and fit_spde_latent_gllvm put log(κ_init) and log(τ_init) in
# the start vector without checking them. A start of 0, Inf or NaN made the start
# non-finite: the optimiser never moved and the call returned a fit object with
# loglik = -Inf (converged = false) and no error. A negative start stopped inside
# `log` with a raw DomainError. fit_spde_latent_gllvm(K = 0) stopped with a raw
# MethodError from the Hessian assembly. spatial_indep already refused 0 and
# negative starts but let Inf through to the same loglik = -Inf object.
@testset "SPDE fitters refuse invalid κ_init, τ_init and K" begin
    rng = Random.Xoshiro(20261214)
    locs = rand(rng, 30, 2)
    nodes, tris = spde_mesh_grid(locs; nx = 6, ny = 6)
    y = randn(rng, 30)
    Y = Float64.(rand(rng, Poisson(2.0), 3, 30))
    Yn = randn(rng, 3, 30)

    msg(f) = try
        f()
        "no error"
    catch e
        e isa ArgumentError ? sprint(showerror, e) : "threw $(typeof(e))"
    end

    for bad in (0.0, -1.0, Inf, NaN)
        @test occursin("κ_init must be finite and positive",
            msg(() -> fit_spde_gaussian(y, nodes, tris, locs; κ_init = bad)))
        @test occursin("τ_init must be finite and positive",
            msg(() -> fit_spde_gaussian(y, nodes, tris, locs; τ_init = bad)))
        @test occursin("κ_init must be finite and positive",
            msg(() -> fit_spde_latent_gllvm(Y, nodes, tris, locs; κ_init = bad, iterations = 5)))
        @test occursin("τ_init must be finite and positive",
            msg(() -> fit_spde_latent_gllvm(Y, nodes, tris, locs; τ_init = bad, iterations = 5)))
        # The wrappers reach the same fitter.
        @test occursin("κ_init must be finite and positive",
            msg(() -> spatial_latent(Y, nodes, tris, locs; d = 1, κ_init = bad, iterations = 5)))
        @test occursin("τ_init must be finite and positive",
            msg(() -> spatial_dep(Y, nodes, tris, locs; τ_init = bad, iterations = 5)))
    end
    for bad in (Inf,)
        @test occursin("κ_init must be finite and positive",
            msg(() -> spatial_indep(Yn, nodes, tris, locs; κ_init = bad)))
        @test occursin("τ_init must be finite and positive",
            msg(() -> spatial_indep(Yn, nodes, tris, locs; τ_init = bad)))
    end
    for bad in (0, -1)
        @test occursin("K must be at least 1",
            msg(() -> fit_spde_latent_gllvm(Y, nodes, tris, locs; K = bad, iterations = 5)))
    end

    # Valid starts are untouched: the default start passed explicitly gives the same fit as
    # the default (τ₀ = 1 / (κ_init sqrt(2π var(y)))), and an integer start the same fit as
    # its Float64 value. Every loglik is finite.
    f0 = fit_spde_gaussian(y, nodes, tris, locs)
    κ0 = GLLVModels._spde_default_start(nodes, locs, 2, nothing, nothing)[1]
    f1 = fit_spde_gaussian(y, nodes, tris, locs; κ_init = κ0,
                           τ_init = GLLVModels._spde_tau_start(nothing, κ0, var(y)))
    @test isfinite(f0.loglik) && f1.loglik == f0.loglik
    e0 = fit_spde_gaussian(y, nodes, tris, locs; κ_init = 1.0, τ_init = 1.0)
    e1 = fit_spde_gaussian(y, nodes, tris, locs; κ_init = 1, τ_init = 1)
    @test isfinite(e0.loglik) && e1.loglik == e0.loglik
    g = fit_spde_latent_gllvm(Y, nodes, tris, locs; κ_init = 2.0, τ_init = 0.5, iterations = 5)
    @test isfinite(g.loglik)
end
