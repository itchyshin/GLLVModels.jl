using GLLVModels, Test

# Record every lattice that the real make_mesh code asks for, without building a mesh.
module MeshGridCapture
    struct Captured <: Exception end
    const calls = Tuple{Int, Int}[]
    function spde_mesh_grid(loc; nx, ny, pad)
        push!(calls, (nx, ny))
        return zeros(nx * ny, 2), zeros(Int, 0, 3)
    end
    spde_projector(nodes, tris, loc) = throw(Captured())
    include(joinpath(@__DIR__, "..", "..", "src", "spde_mesh_r_api.jl"))
end

@testset "cutoff_search builds only the chosen lattice" begin
    xy = (x = [0.0, 1.0, 0.0, 1.0], y = [0.0, 0.0, 1.0, 1.0])
    for target in (25, 400)
        empty!(MeshGridCapture.calls)
        @test_throws MeshGridCapture.Captured MeshGridCapture.make_mesh(
            xy, ("x", "y"); type = :cutoff_search, n_knots = target)
        @test length(MeshGridCapture.calls) == 1
    end
end

@testset "cutoff_search chooses the same mesh as building every candidate" begin
    clouds = ((x = [0.0, 1.0, 0.0, 1.0], y = [0.0, 0.0, 1.0, 1.0]),
              (x = [0.0, 3.0, 1.5, 0.4, 2.2], y = [0.0, 0.5, 1.0, 0.7, 0.2]))
    for xy in clouds, target in (4, 25, 400)
        loc = hcat(xy.x, xy.y)
        span = maximum(maximum(loc; dims = 1) .- minimum(loc; dims = 1))
        best_dist = typemax(Int)
        best_nodes = best_tris = nothing
        # The earlier rule: coarse to fine, build each lattice, keep the first closest one.
        for c in reverse(exp.(range(log(span * 1e-6), log(span * 2); length = 40)))
            built = try
                GLLVModels._grid_mesh_for_cutoff(loc, c)
            catch err
                err isa ArgumentError || rethrow()
                continue
            end
            dist = abs(size(built[1], 1) - target)
            if dist < best_dist
                best_dist = dist
                best_nodes, best_tris = built
            end
            dist == 0 && break
        end
        mesh = make_mesh(xy, ("x", "y"); type = :cutoff_search, n_knots = target)
        @test mesh.nodes == best_nodes
        @test mesh.tris == best_tris
        @test all(isapprox.(vec(sum(mesh.A_st; dims = 2)), 1.0))
    end
end
