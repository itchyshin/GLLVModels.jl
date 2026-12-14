using Test
using GLLVModels
using Random

# make_mesh(type = :kmeans) drew its start centres from the data rows, not from
# the distinct coordinates. Long data repeats each site once per trait, so two
# start centres were often the same point, the second owned no observation and
# the call stopped with "empty k-means cluster" (34 of 50 seeds on the table
# below). R's stats::kmeans samples its start centres from unique(x), and R's
# make_mesh caps n_knots at one fewer than the number of distinct rows.
@testset "make_mesh(type = :kmeans) with repeated coordinates" begin
    rng = Random.Xoshiro(20261214)
    xy = rand(rng, 30, 2)
    wide = (x = xy[:, 1], y = xy[:, 2])
    long = (x = repeat(xy[:, 1], 5), y = repeat(xy[:, 2], 5))      # 5 traits per site

    for seed in 1:50
        mesh = make_mesh(long, ("x", "y"); type = :kmeans, n_knots = 10, seed = seed)
        @test size(mesh.loc_centers) == (10, 2)
        @test size(unique(mesh.loc_centers; dims = 1), 1) == 10
        @test all(isapprox.(vec(sum(mesh.A_st; dims = 2)), 1.0; atol = 1e-10))
    end

    # Repeating every row does not move a k-means solution: the long table gives
    # the centres of the one-row-per-site table, seed by seed.
    for seed in (1, 7, 42)
        a = make_mesh(wide, ("x", "y"); type = :kmeans, n_knots = 10, seed = seed)
        b = make_mesh(long, ("x", "y"); type = :kmeans, n_knots = 10, seed = seed)
        @test isapprox(a.loc_centers, b.loc_centers; atol = 1e-10)
    end

    # n_knots is capped at one fewer than the number of distinct rows (R), not rows.
    few = (x = repeat([0.0, 1.0, 0.0, 1.0, 0.5], 4), y = repeat([0.0, 0.0, 1.0, 1.0, 0.5], 4))
    capped = make_mesh(few, ("x", "y"); type = :kmeans, n_knots = 12, seed = 3)
    @test size(capped.loc_centers, 1) == 4

    # -0.0 and 0.0 are one coordinate.
    zeros_tbl = (x = [0.0, -0.0, 1.0, 0.0, 1.0, 0.5], y = [0.0, 0.0, 0.0, 1.0, 1.0, 0.5])
    @test size(make_mesh(zeros_tbl, ("x", "y"); type = :kmeans, n_knots = 9, seed = 1).loc_centers, 1) == 4

    # One distinct coordinate: a named error, as in R.
    same = (x = fill(0.3, 6), y = fill(0.7, 6))
    err = try
        make_mesh(same, ("x", "y"); type = :kmeans, n_knots = 2)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test err !== nothing && occursin("two distinct coordinate rows", sprint(showerror, err))
end
