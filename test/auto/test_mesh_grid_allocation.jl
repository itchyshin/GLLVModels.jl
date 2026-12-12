using Test

# Intercept the allocation boundary while executing the actual make_mesh code.
# This makes the original trillion-vertex request safe to reproduce.
module MeshGridCapture
    struct Captured <: Exception end
    const dims = Ref((0, 0))
    function spde_mesh_grid(loc; nx, ny, pad)
        dims[] = (nx, ny)
        throw(Captured())
    end
    include(joinpath(@__DIR__, "..", "..", "src", "spde_mesh_r_api.jl"))
end

@testset "cutoff search selects before allocating" begin
    xy = (x = [0.0, 1.0, 0.0, 1.0], y = [0.0, 0.0, 1.0, 1.0])
    @test_throws MeshGridCapture.Captured MeshGridCapture.make_mesh(xy, ("x", "y"); type = :cutoff_search, n_knots = 25)
    nx, ny = MeshGridCapture.dims[]
    @info "cutoff search requested vertices" nx ny vertices = nx * ny
    @test nx * ny < 1000
end

using GLLVModels

@testset "cutoff search agrees with safe old enumeration" begin
    xy = (x = [0.0, 1.0, 0.0, 1.0], y = [0.0, 0.0, 1.0, 1.0])
    loc = hcat(xy.x, xy.y)
    target = 25
    best_dist = typemax(Int)
    best_nodes = best_tris = nothing
    for c in exp.(range(log(1e-6), log(2.0); length = 40))
        # All original candidates in the ±4 search have at least this many
        # vertices; those above 1000 cannot beat a target of 25.
        lower_dim = max(2, max(2, floor(Int, 1.2 / c) + 1) - 4)
        lower_dim^2 > 1000 && continue
        nodes, tris = GLLVModels._grid_mesh_for_cutoff(loc, c)
        dist = abs(size(nodes, 1) - target)
        if dist < best_dist
            best_dist = dist
            best_nodes, best_tris = nodes, tris
        end
        dist == 0 && break
    end
    @test best_nodes !== nothing
    @test best_dist < 1000 - target
    mesh = make_mesh(xy, ("x", "y"); type = :cutoff_search, n_knots = target)
    @test mesh.n < 1000
    @test mesh.nodes == best_nodes
    @test mesh.tris == best_tris
    @test all(isapprox.(vec(sum(mesh.A_st; dims = 2)), 1.0))
end
