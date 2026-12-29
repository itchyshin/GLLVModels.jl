using DelimitedFiles, GLLVModels, LinearAlgebra, Test

@testset "Pinned fixed-kernel separability report" begin
    root = only(ARGS)
    kernel(x, y, z) = [1 x y; x 1 z; y z 1]
    a, b, c = kernel(.3, 0, 0), kernel(.15, .15 * sqrt(3), 0), kernel(.24, .18, 0)
    d = Matrix{Float64}(I, 3, 3)
    e = 2d
    permutation = [2, 3, 1]
    labels = ["u3", "u1", "u2"]
    reordered = b[permutation, permutation]
    levels = [labels, labels[permutation], labels, labels, labels]
    result = diagnose_kernel_separability((; phy = a, spatial = reordered, network = c,
                                           identity = d, diagonal = e); levels)
    expected, header = readdlm(joinpath(root, "pairs.tsv"), '\t', Any; header = true)
    @test propertynames(first(result.pairs)) == Tuple(Symbol.(vec(header)))
    @test length(result.pairs) == size(expected, 1) == 10
    for (i, heading) in enumerate(propertynames(first(result.pairs)))
        values = getproperty.(result.pairs, heading)
        if heading === :similarity
            @test values ≈ Float64.(expected[:, i]) atol=1e-14
        else
            @test values == String.(expected[:, i])
        end
    end
    @test result.similarity ≈ readdlm(joinpath(root, "similarity.tsv"), '\t', Float64) atol=1e-14
    @test result.names == ["phy", "spatial", "network", "identity", "diagonal"]
    @test result.note == chomp(read(joinpath(root, "note.txt"), String))
    @test result.thresholds == (; near_orthogonal = .25, high = .7)
    similarity = result.similarity[1, 2]
    boundary = diagnose_kernel_separability(a, b; thresholds = (near_orthogonal = similarity, high = .8))
    @test only(boundary.pairs).overlap_class == "moderate"
    @test boundary.names == ["K1", "K2"]
    @test_throws ArgumentError diagnose_kernel_separability(a)
    @test_throws ArgumentError diagnose_kernel_separability(a, b; levels = [labels, nothing])
    @test_throws ArgumentError diagnose_kernel_separability(a, b; thresholds = (near_orthogonal = .8, high = .5))
end
