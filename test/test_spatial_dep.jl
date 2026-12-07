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

    # Shinichi 7 Dec 2026: deprecate the stub in favour of spatial_dep.
    # The ArgumentError paths above are unchanged. Base.depwarn emits only
    # when --depwarn=yes (Pkg.test sets that). The message is the constant
    # the methods pass through, so the pointer is checked either way.
    @testset "deprecated in favour of spatial_dep" begin
        msg = GLLVModels._FIT_SPATIAL_DEP_GLLVM_DEPRECATION
        @test occursin("fit_spatial_dep_gllvm is deprecated", msg)
        @test occursin("spatial_dep", msg)
        @test occursin("spatial_dep", string(@doc fit_spatial_dep_gllvm))
        if Base.JLOptions().depwarn == 1
            @test_logs (:warn, r"fit_spatial_dep_gllvm is deprecated: use spatial_dep") match_mode=:any begin
                @test_throws ArgumentError fit_spatial_dep_gllvm(Y)
            end
            @test_logs (:warn, r"fit_spatial_dep_gllvm is deprecated: use spatial_dep") match_mode=:any begin
                @test_throws ArgumentError fit_spatial_dep_gllvm(Y, coords)
            end
        end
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
    @test occursin("family = Poisson()",
        read(joinpath(dirname(pathof(GLLVModels)), "spde_latent.jl"), String))
end
