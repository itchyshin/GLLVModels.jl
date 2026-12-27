using GLLVModels
using Test
using Random

@testset "spatial × dep admission" begin
    Random.seed!(14)
    p, n = 4, 25
    Y = randn(p, n)
    coords = randn(p, 2)

    @testset "fail-loud (no silent fallback)" begin
        @test_throws ArgumentError fit_spatial_dep_gllvm(Y)
        @test_throws ArgumentError fit_spatial_dep_gllvm(Y, coords)
        msg = try
            fit_spatial_dep_gllvm(Y, coords)
            ""
        catch e
            sprint(showerror, e)
        end
        @test occursin("not implemented yet", msg)
        @test occursin("mesh", msg)
        @test occursin("SPDE", msg)
    end

    @testset "coords row count must match traits" begin
        @test_throws ArgumentError fit_spatial_dep_gllvm(Y, randn(p + 1, 2))
    end
end

@testset "miss_spatial experimental exports" begin
    # This PR owns spatial_indep. The five names added for miss_spatial carry
    # the Experimental admonition. spatial_dep does not set family, so
    # fit_spde_latent_gllvm's Poisson() default is unchanged.
    for name in (:spatial_latent, :spatial_indep, :spatial_scalar, :spatial_dep, :SPDEIndepFit)
        @test name in names(GLLVModels)
        doc = string(Base.Docs.doc(Base.Docs.Binding(GLLVModels, name)))
        @test occursin("!!! warning \"Experimental\"", doc)
    end
    @test hasmethod(spatial_indep,
        (Matrix{Float64}, Matrix{Float64}, Matrix{Int}, Matrix{Float64}))
    # Default family is behaviour, not a source string: omit `family` and
    # the fitted object is Poisson, the fitter default spatial_dep forwards.
    Random.seed!(7)
    nodes = [0.0 0.0; 1.0 0.0; 0.0 1.0; 1.0 1.0]
    tris = [1 2 4; 1 4 3]
    Y = [0 1 2 0; 1 0 1 3]
    fit = spatial_dep(Y, nodes, tris, nodes; iterations = 2, newton_maxiter = 4)
    @test fit.family == GLLVModels.Poisson()
end
