using Test
using GLLVModels
using JSON3
using DelimitedFiles
using Distributions: Normal

# plot_anisotropy / plot_anisotropy2: the isotropic-range geometry gllvmTMB's
# helpers draw. R side: test/fixtures/parity_plot_anisotropy/gen_parity_plot_anisotropy.R,
# refitting the miss_spatial fixture models.

const _ANISO_FIX = joinpath(@__DIR__, "..", "fixtures", "parity_plot_anisotropy")
const _ANISO_SRC = joinpath(@__DIR__, "..", "parity", "fixtures", "miss_spatial")
const _ANISO_R = JSON3.read(read(joinpath(_ANISO_FIX, "r_plot_anisotropy.json"), String))

_aniso_read(f, T) = readdlm(joinpath(_ANISO_SRC, f), ',', T)

# The geometry is exact arithmetic on κ; κ itself comes from two optimisers and is
# compared at the scorecard comparator |a-b| <= 1e-6 + 1e-4*max(|a|,|b|).
_aniso_close(a, b) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))

function _aniso_compare(fit, key::Symbol)
    r = _ANISO_R[key]
    d = plot_anisotropy(fit; axes = ("lon", "lat"))
    @test length(d) == 361 == length(r.data.x)
    @test _aniso_close(fit.κ, r.kappa)
    @test _aniso_close(d[1].range, r.range)
    @test all(_aniso_close.([q.x for q in d], Float64.(r.data.x)))
    @test all(_aniso_close.([q.y for q in d], Float64.(r.data.y)))
    @test [q.theta for q in d] ≈ Float64.(r.data.theta) atol = 1e-15
    @test all(q -> q.axis_x == "lon" && q.axis_y == "lat", d)
    @test String.(r.data.axis_x) == fill("lon", 361)
    @test String.(r.data.model_assumption) == [q.model_assumption for q in d]
    @test Bool.(r.data.anisotropy_estimated) == [q.anisotropy_estimated for q in d]
    l = plot_anisotropy2(fit; axes = ("lon", "lat"))
    @test l.data == d
    @test l.range == d[1].range == sqrt(8) / fit.κ
    @test l.kappa == fit.κ
    @test l.H == reduce(hcat, [Float64.(c) for c in r.H])
    @test l.anisotropy_estimated == r.anisotropy_estimated == false
    return d
end

@testset "plot_anisotropy data" begin
    nodes = _aniso_read("nodes.csv", Float64)
    tris = _aniso_read("tris.csv", Int)
    locs = _aniso_read("locs.csv", Float64)
    Y = _aniso_read("Y.csv", Float64)

    @testset "spatial_latent(d = 1) against R" begin
        fit = spatial_latent(:(spatial_latent(0 + trait | coords, d = 1)), Y, nodes, tris, locs;
                             family = Normal())
        @test fit.converged
        @test _aniso_close(fit.loglik, _ANISO_R[:latent].loglik)
        d = _aniso_compare(fit, :latent)
        @test d[1].x == d[1].range && d[1].y == 0 && d[1].theta == 0
        @test all(q -> q.x^2 + q.y^2 ≈ q.range^2, d)
        @test plot_anisotropy(fit)[1].axis_x == "x"
    end

    @testset "spatial_indep against R" begin
        fit = spatial_indep(:(spatial_indep(0 + trait | coords)), Y, nodes, tris, locs)
        @test fit isa SPDEIndepFit
        @test fit.converged
        @test _aniso_close(fit.loglik, _ANISO_R[:indep].loglik)
        _aniso_compare(fit, :indep)
    end

    @testset "refusals" begin
        fit = spatial_latent(:(spatial_latent(0 + trait | coords, d = 1)), Y, nodes, tris, locs;
                             family = Normal())
        @test_throws ArgumentError plot_anisotropy(fit; return_data = false)
        @test_throws ArgumentError plot_anisotropy(fit; axes = ("x",))
        @test_throws ArgumentError plot_anisotropy2(fit; model = 2)
        @test_throws ArgumentError plot_anisotropy2(fit; model = NaN)
        @test_throws ArgumentError plot_anisotropy(1.0)
        g = fit_spde_gaussian(vec(Y[1, :]), nodes, tris, locs)
        @test_throws ArgumentError plot_anisotropy(g)
        α1 = SPDELatentFit(fit.β, fit.Λ, fit.κ, fit.τ, fit.dispersion, fit.link, fit.family,
                           fit.loglik, fit.converged, fit.iterations, fit.nodes, fit.tris, fit.N, 1)
        @test_throws ArgumentError plot_anisotropy(α1)
        bad = SPDELatentFit(fit.β, fit.Λ, NaN, fit.τ, fit.dispersion, fit.link, fit.family,
                            fit.loglik, fit.converged, fit.iterations, fit.nodes, fit.tris, fit.N, 2)
        @test_throws ArgumentError plot_anisotropy2(bad)
    end
end
