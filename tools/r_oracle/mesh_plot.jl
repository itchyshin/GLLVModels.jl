using DelimitedFiles, GLLVModels, Test

assets, pinned, output = ARGS
asset(name, T) = readdlm(joinpath(assets, "spatial-$name.csv"), ',', T; header=true)[1]
panel = asset("panel", Any)
nodes = asset("nodes", Float64)
triangles = asset("triangles", Int)
locations = (; x=Float64.(panel[:,2]), y=Float64.(panel[:,3]))
mesh = make_mesh(locations, [:x, :y]; mesh=(nodes, triangles))
read_ref(name, T) = readdlm(joinpath(pinned, "$name.tsv"), '\t', T; header=true)[1]
svg(figure) = repr(MIME"image/svg+xml"(), figure)
expected_edges = Set(Tuple(row) for row in eachrow(read_ref("edges", Int)))
plot_signature(text) = collect(eachmatch(r"""class="mesh-edge" data-i="(\d+)" data-j="(\d+)" x1="([^"]+)" y1="([^"]+)" x2="([^"]+)" y2="([^"]+)" """, text))

@testset "Ordinary mesh figures against pinned plot geometry" begin
    fig = GLLVModels.plot(mesh)
    rendered = svg(fig)
    @test count("class=\"mesh-edge\"", rendered) == length(expected_edges)
    drawn = Set((parse(Int, m[1]), parse(Int, m[2])) for m in plot_signature(rendered))
    @test drawn == expected_edges
    @test count("data-boundary=\"true\"", rendered) == size(read_ref("boundary", Int), 1)
    boundary = Set((parse(Int,m[1]), parse(Int,m[2])) for m in
        eachmatch(r"""data-i="(\d+)" data-j="(\d+)" [^>]*data-boundary="true" """, rendered))
    @test boundary == Set(Tuple(row) for row in eachrow(read_ref("boundary", Int)))
    records = collect(eachmatch(r"""class="mesh-observation" data-row="(\d+)" data-x="([^"]+)" data-y="([^"]+)" """, rendered))
    @test length(records) == size(panel, 1)
    @test [parse(Int,m[1]) for m in records] == collect(eachindex(locations.x))
    @test hcat([parse(Float64,m[2]) for m in records],
               [parse(Float64,m[3]) for m in records]) ≈ read_ref("observations", Float64)
    @test !occursin("class=\"mesh-centre\"", rendered)
    # The rendered Euclidean distance has one scale for every edge,
    # including diagonals. Pixel positions need not match base graphics.
    scales = [hypot(parse(Float64,m[3])-parse(Float64,m[5]),
                    parse(Float64,m[4])-parse(Float64,m[6])) /
              hypot((nodes[parse(Int,m[1]),:] .- nodes[parse(Int,m[2]),:])...)
              for m in plot_signature(rendered)]
    @test maximum(scales) ≈ minimum(scales) atol=1e-10
    @test_throws ArgumentError GLLVModels.plot(mesh; xlim=(2,1))
    @test_throws ArgumentError GLLVModels.plot(mesh; axes=1)
    @test_throws ArgumentError GLLVModels.plot(mesh; lwd=0)
    @test !isempty(read(joinpath(pinned,"legacy-warning.txt"),String))

    clustered = make_mesh(locations, [:x,:y]; type=:kmeans, n_knots=5, seed=42)
    marked = svg(GLLVModels.plot(clustered; axes=true, xlab="East", ylab="North",
                                 xlim=(-0.1,1.1), ylim=(-0.1,1.1), lwd=1.2))
    @test count("class=\"mesh-centre\"", marked) == size(clustered.loc_centers,1) == 5
    @test count("class=\"mesh-observation\"", marked) == size(panel,1)
    @test occursin(">East</text>", marked) && occursin(">North</text>", marked)
    @test occursin("stroke-width=\"1.2\"", marked)
    write(joinpath(output,"mesh-julia.svg"),rendered)
    write(joinpath(output,"mesh-centres-julia.svg"),marked)
end
