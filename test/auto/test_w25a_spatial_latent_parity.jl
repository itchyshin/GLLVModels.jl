module TestW25ASpatialLatentParity

using Test
using Random
using GLLVModels

const parse_term = GLLVModels._parse_spatial_latent_term

@testset "spatial_latent quoted options" begin
    bare = :(spatial_latent(0 + trait | coords))
    @test parse_term(:(spatial_latent(0 + trait | site, d = 2.0))).d === 2
    @test parse_term(bare) == (d = 1, unique = false, rho = 1)
    term = :(spatial_latent(0 + trait | site; d = 2, unique = true,
                             rho = 0.5, mesh = mesh, coords = ["x", "y"]))
    @test parse_term(term) == (d = 2, unique = true, rho = 0.5)
    @test parse_term(:(spatial_latent(0 + trait | site, rho = 0))).rho == 0
    @test parse_term(:(spatial_latent(0 + trait | site, coords = [x, y]))).d == 1

    for bad in (:spatial_latent, :(spatial_latent()), :(other(0 + trait | coords)),
                :(spatial_latent(coords | trait)),
                :(spatial_latent(0 + trait | f(x))), :(spatial_latent(0 + x | site)),
                :(spatial_latent(0 + trait | site, 2)),
                :(spatial_latent(0 + trait | site, d = rank)),
                :(spatial_latent(0 + trait | site, unique = 0)),
                :(spatial_latent(0 + trait | site, rho = true)),
                :(spatial_latent(0 + trait | site, mesh = f(x))),
                :(spatial_latent(0 + trait | site, extra = 1)))
        @test_throws ArgumentError parse_term(bad)
    end
    for key in (:d, :unique, :rho, :coords, :mesh)
        opt = Expr(:kw, key, 1)
        @test_throws ArgumentError parse_term(Expr(:call, :spatial_latent,
            Expr(:parameters, opt), bare.args[2], opt))
    end
    for value in (NaN, Inf, -Inf, -0.1, 1.1, missing, true)
        @test_throws ArgumentError GLLVModels._spatial_latent_literal_rho(value)
    end
    @test_throws ArgumentError GLLVModels._spatial_latent_assert_lhs(
        Expr(:call, :+, missing, :trait))
end

@testset "spatial_latent matrix and formula validation" begin
    rng = Random.Xoshiro(20261226)
    Y = rand(rng, 2, 4)
    nodes = [0.0 0.0; 1.0 0.0; 0.0 1.0]
    tris = [1 2 3]
    locs = rand(rng, 4, 2) ./ 2
    args = (Y, nodes, tris, locs)
    bare = :(spatial_latent(0 + trait | coords))
    explicit = :(spatial_latent(0 + trait | coords, d = 1, unique = false, rho = 1))

    for bad in ((vec(Y), nodes, tris, locs), (Y[1:0, :], nodes, tris, locs),
                (Y[:, 1:0], nodes, tris, locs[1:0, :]), (Y, nodes[:, 1:1], tris, locs),
                (Y, nodes[1:2, :], tris, locs), (Y, nodes, tris[:, 1:2], locs),
                (Y, nodes, zeros(Int, 0, 3), locs), (Y, nodes, tris, locs[:, 1:1]),
                (Y, nodes, tris, locs[1:3, :]), (fill(missing, size(Y)), nodes, tris, locs))
        @test_throws ArgumentError spatial_latent(bad...)
        @test_throws ArgumentError spatial_latent(bare, bad...)
    end
    for value in (NaN, Inf, -Inf), i in (1, 2, 4)
        bad = map(copy, args)
        bad[i][end] = value
        @test_throws ArgumentError spatial_latent(bad...)
        @test_throws ArgumentError spatial_latent(explicit, bad...)
    end
    for d in (0, -1, 3, false, 1.5, Inf, NaN, missing, big(typemax(Int)) + 1)
        @test_throws ArgumentError spatial_latent(args...; d = d)
        @test_throws ArgumentError spatial_latent(bare, args...; d = d)
    end
    for options in ((; K = 1), (; typo = 1), (; unique = missing),
                    (; rho = missing), (; rho = Inf), (; rho = 0.5))
        @test_throws ArgumentError spatial_latent(args...; options...)
        @test_throws ArgumentError spatial_latent(explicit, args...; options...)
    end
    @test_throws ArgumentError spatial_latent(explicit, args...; d = 2)
    @test_throws ArgumentError spatial_latent(explicit, args...; unique = true)
    @test_throws ArgumentError spatial_latent(:bad, args...)

    # Calls accepted before this slice still reach the fitter (refs #2208): a keyword
    # equal to the term's value, and coords forms that the fit does not read.
    reaches_fitter(f) = try
        f()
        false
    catch e
        e isa ArgumentError && occursin("κ_init must be finite and positive", e.msg)
    end
    for term in (bare, explicit), options in ((; d = true), (; unique = 0), (; rho = true))
        @test reaches_fitter(() -> spatial_latent(term, args...; options..., κ_init = 0.0))
    end
    for options in ((; d = true), (; rho = true), (; unique = false))
        @test reaches_fitter(() -> spatial_latent(args...; options..., κ_init = 0.0))
    end
    for term in (:(spatial_latent(false + trait | coords)),
                 :(spatial_latent(0 + trait | site, coords = [x])))
        @test reaches_fitter(() -> spatial_latent(term, args...; κ_init = 0.0))
    end

    # Stop at the fitter's start check, before mesh assembly or optimisation.
    for (term, rank) in ((bare, 2), (explicit, 1))
        err = try
            spatial_latent(term, args...; d = Int32(rank), unique = false,
                           rho = 1.0, κ_init = 0.0, iterations = 2)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test err isa ArgumentError && occursin("κ_init must be finite and positive", err.msg)
    end
end

end
