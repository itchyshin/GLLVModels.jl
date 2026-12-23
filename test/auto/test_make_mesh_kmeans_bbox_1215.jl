using Test
using GLLVModels
using Random

# make_mesh(type = :kmeans) laid its 15 x 15 lattice over the k-means centres only
# (padded by 20%). With a small n_knots the centres sit well inside the data, so
# observations fell outside the mesh and the call stopped with "lies outside the
# mesh". The lattice now covers the data and the centres together, as R bounds
# the mesh by the data.
@testset "make_mesh(type = :kmeans) covers every observation" begin
    rng = MersenneTwister(1)
    data = (x = rand(rng, 30), y = rand(rng, 30))
    for nk in (3, 5, 10, 20)
        m = make_mesh(data, ["x", "y"]; type = :kmeans, n_knots = nk)
        xlo, xhi = extrema(m.nodes[:, 1]); ylo, yhi = extrema(m.nodes[:, 2])
        @test xlo <= minimum(data.x) && xhi >= maximum(data.x)
        @test ylo <= minimum(data.y) && yhi >= maximum(data.y)
        @test all(sum(m.A_st; dims = 2) .≈ 1)   # every row is a barycentric interpolation
        @test size(m.loc_centers, 1) == nk
    end
end
