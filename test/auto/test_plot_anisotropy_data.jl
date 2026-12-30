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
    d = plot_anisotropy(fit; return_data = true, axes = ("lon", "lat"))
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
    draw = plot_anisotropy(fit; axes = ("lon", "lat"))
    @test draw.data == d
    for (style, figure) in (("gg", draw), ("base", l))
        @test showable(MIME"image/svg+xml"(), figure)
        svg = sprint(show, MIME"image/svg+xml"(), figure)
        @test occursin("Anisotropy is not estimated.", svg)
        @test count("class=\"anisotropy-range\"", svg) == 1
        if haskey(ENV, "GLLVM_ANISOTROPY_SVG_DIR")
            write(joinpath(ENV["GLLVM_ANISOTROPY_SVG_DIR"], "$key-$style.svg"), svg)
        end
    end
    if haskey(ENV, "GLLVM_ANISOTROPY_SVG_DIR")
        writedlm(joinpath(ENV["GLLVM_ANISOTROPY_SVG_DIR"], "$key-fit.tsv"),
                 reshape([fit.loglik, l.kappa, l.range], 1, :))
    end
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
        @test first(plot_anisotropy(fit).data).axis_x == "x"
    end

    @testset "spatial_indep against R" begin
        fit = spatial_indep(:(spatial_indep(0 + trait | coords)), Y, nodes, tris, locs)
        @test fit isa SPDEIndepFit
        @test fit.converged
        @test _aniso_close(fit.loglik, _ANISO_R[:indep].loglik)
        _aniso_compare(fit, :indep)
    end

    @testset "Coordinate labels from ordinary wide and long spatial fits" begin
        unit = 1:size(Y, 2)
        locations = (; unit, lon=locs[:,1], lat=locs[:,2])
        mesh = make_mesh(locations, [:lon, :lat]; mesh=(nodes,tris), id_col=:unit)
        wide = (; unit, t1=Y[1,:], t2=Y[2,:])
        long = (; unit=repeat(unit; inner=2),
                response=repeat(["t1","t2"]; outer=length(unit)), value=vec(Y[1:2,:]))
        fits = (
            gllvm(:(responses(t1,t2) ~ 1 + spatial_latent(1 | coords, mesh=mesh, d=1)),
                  wide; unit=:unit, kernel_env=(; mesh)),
            gllvm(:(value ~ 0 + response + spatial_latent(0 + response | coords, mesh=mesh, d=1)),
                  long; unit=:unit, response=:response, kernel_env=(; mesh)),
        )
        for fit in fits, plotter in (plot_anisotropy, plot_anisotropy2)
            figure = plotter(fit)
            @test first(figure.data).axis_x == "lon"
            @test first(figure.data).axis_y == "lat"
            @test occursin("<svg", sprint(show, MIME"image/svg+xml"(), figure))
        end
    end

    @testset "refusals" begin
        fit = spatial_latent(:(spatial_latent(0 + trait | coords, d = 1)), Y, nodes, tris, locs;
                             family = Normal())
        @test_throws ArgumentError plot_anisotropy(fit; return_data = 1)
        @test plot_anisotropy(fit; return_data=false).data == plot_anisotropy(fit).data
        @test_throws ArgumentError plot_anisotropy2(fit; model=true)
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
