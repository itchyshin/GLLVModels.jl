module TestW21ASpdeMeshValidationParity

using GLLVModels: spde_mesh_grid
using Random
using Test

@testset "SPDE grid validation and geometry" begin
    rng = Random.Xoshiro(1226)
    points = rand(rng, 12, 2)
    unit = (0, 1)

    @testset "coordinate and padding contracts" begin
        for dims in ((0, 2), (2, 0), (2, 1), (2, 3))
            @test_throws ArgumentError spde_mesh_grid(zeros(dims))
        end
        for bad in (NaN, Inf, -Inf, missing, "1", 1 + 2im)
            for j in 1:2
                invalid = Matrix{Any}(points)
                invalid[7, j] = bad
                @test_throws ArgumentError spde_mesh_grid(invalid)
            end
            @test_throws ArgumentError spde_mesh_grid(points; pad = bad)
        end
        # A negative pad meshes an inner box; a reversed limit meshes the same box.
        @test extrema(spde_mesh_grid(points; pad = -0.1)[1][:, 1])[1] > minimum(points[:, 1])
        @test sortslices(spde_mesh_grid((1, 0), (0, 1))[1]; dims = 1) ==
              sortslices(spde_mesh_grid((0, 1), (0, 1))[1]; dims = 1)
        @test spde_mesh_grid(points) == spde_mesh_grid(points; pad = 0.1)
        @test spde_mesh_grid([0 0; 10 20]; pad = 0.05) ==
              spde_mesh_grid((-0.5, 10.5), (-1, 21))
        for flat in ([2 3], [2 3; 2 4], [2 3; 4 3], [2 3; 2 3])
            @test_throws ArgumentError spde_mesh_grid(flat; pad = 0)
            nodes, _ = spde_mesh_grid(flat; pad = 0.25)
            for j in 1:2
                lo, hi = extrema(flat[:, j])
                margin = 0.25 * max(hi - lo, 1)
                @test extrema(nodes[:, j]) == (lo - margin, hi + margin)
            end
        end
    end

    @testset "limits and dimensions" begin
        for limits in ((), (0,), (0, 1, 2), (1, 1), (1.0, nextfloat(1.0)))
            @test_throws ArgumentError spde_mesh_grid(limits, unit)
            @test_throws ArgumentError spde_mesh_grid(unit, limits)
        end
        for bad in (NaN, Inf, -Inf, missing, "0", 1 + 2im), limits in ((bad, 1), (0, bad))
            @test_throws ArgumentError spde_mesh_grid(limits, unit)
            @test_throws ArgumentError spde_mesh_grid(unit, limits)
        end
        for n in (-1, 0, 1), args in ((points,), (unit, unit))
            @test_throws ArgumentError spde_mesh_grid(args...; nx = n)
            @test_throws ArgumentError spde_mesh_grid(args...; ny = n)
        end
    end

    @testset "grid order and counter-clockwise triangles" begin
        nodes, tris = spde_mesh_grid(unit, unit; nx = 2, ny = 2)
        @test nodes == [0 0; 1 0; 0 1; 1 1]
        @test tris == [1 2 4; 1 4 3]
        for (nx, ny) in ((2, 5), (7, 3), (20, 20))
            mesh = spde_mesh_grid(points; nx, ny, pad = 0)
            @test mesh == spde_mesh_grid(extrema(points[:, 1]), extrema(points[:, 2]); nx, ny)
            nodes, tris = mesh
            @test nodes isa Matrix{Float64}
            @test tris isa Matrix{Int}
            @test size(nodes) == (nx * ny, 2)
            @test size(tris) == (2 * (nx - 1) * (ny - 1), 3)
            @test all(eachrow(tris)) do (a, b, c)
                (nodes[b, 1] - nodes[a, 1]) * (nodes[c, 2] - nodes[a, 2]) >
                (nodes[b, 2] - nodes[a, 2]) * (nodes[c, 1] - nodes[a, 1])
            end
        end
    end
end

end
