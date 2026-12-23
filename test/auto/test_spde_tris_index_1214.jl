using Test
using GLLVModels
using Distributions
using Random
using SparseArrays

# spde_fem and spde_projector index `nodes` (and spde_fem writes `Cdiag`) with the
# entries of `tris` under `@inbounds`, and nothing checked that those entries are
# node indices. With a 0-based `tris`, or one that points past the last node, a
# session without forced bounds checks wrote outside `Cdiag`: fit_spde_gaussian
# then segfaulted at a later allocation, and spde_fem alone reported that some
# other node "belongs to no triangle". Under `--check-bounds=yes` (Pkg.test) the
# same calls stopped with a raw BoundsError.
@testset "SPDE mesh: tris entries must be node indices" begin
    rng = Random.Xoshiro(20261214)
    locs = rand(rng, 20, 2)
    nodes, tris = spde_mesh_grid(locs; nx = 5, ny = 5)
    N = size(nodes, 1)
    y = randn(rng, 20)
    Y = Float64.(rand(rng, Poisson(2.0), 3, 20))
    tbl = (x = locs[:, 1], y = locs[:, 2])

    msg(f) = try
        f()
        "no error"
    catch e
        e isa ArgumentError ? sprint(showerror, e) : "threw $(typeof(e))"
    end

    bad_meshes = (
        ("0-based", tris .- 1, "= 0 is not a node index in 1:$N"),
        ("past the last node", tris .+ 3, "is not a node index in 1:$N"),
        ("negative", -tris, "is not a node index in 1:$N"),
    )
    # spde_fem has its own wording; the fitters below build the FEM matrices first.
    fem = Regex("triangle row \\d+ references node index -?\\d+, but there are only $N nodes")
    for (label, t, expected) in bad_meshes
        @testset "$label" begin
            @test occursin(fem, msg(() -> spde_fem(nodes, t)))
            @test occursin(expected, msg(() -> spde_projector(nodes, t, locs)))
            @test occursin(expected, msg(() -> spde_projector(nodes, t, locs; outside_tol = 1.0)))
            @test occursin(fem, msg(() -> fit_spde_gaussian(y, nodes, t, locs)))
            @test occursin(fem, msg(() -> fit_spde_latent_gllvm(Y, nodes, t, locs; iterations = 2)))
            @test occursin(fem, msg(() -> spatial_indep(randn(rng, 3, 20), nodes, t, locs)))
            @test occursin(expected, msg(() -> make_mesh(tbl, ("x", "y"); mesh = (nodes, t))))
        end
    end
    # One bad entry is located by row and column.
    one_bad = copy(tris); one_bad[7, 2] = N + 1
    @test occursin("triangle row 7 references node index $(N + 1)", msg(() -> spde_fem(nodes, one_bad)))
    @test occursin("spde_projector: tris[7, 2]", msg(() -> spde_projector(nodes, one_bad, locs)))
    # The projector also read a second column of `nodes` that may not exist.
    @test occursin("nodes must be N × 2", msg(() -> spde_projector(nodes[:, 1:1], tris, locs)))

    # A valid mesh is untouched.
    Cdiag, G = spde_fem(nodes, tris)
    xr = maximum(nodes[:, 1]) - minimum(nodes[:, 1]); yr = maximum(nodes[:, 2]) - minimum(nodes[:, 2])
    @test isapprox(sum(Cdiag), xr * yr; rtol = 1e-12)
    @test size(G) == (N, N) && isapprox(G, G'; atol = 1e-12)
    A = spde_projector(nodes, tris, locs)
    @test size(A) == (20, N)
    @test all(isapprox.(vec(sum(A; dims = 2)), 1.0; atol = 1e-12))
    @test isfinite(fit_spde_gaussian(y, nodes, tris, locs).loglik)
    @test make_mesh(tbl, ("x", "y"); mesh = (nodes, tris)).n == N
end
