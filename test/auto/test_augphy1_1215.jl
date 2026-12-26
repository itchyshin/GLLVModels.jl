# augmented_phy refuses a tree with fewer than two tips (row Q-F14-3).
using GLLVModels, Test

@testset "augmented_phy one-tip tree (1215)" begin
    @test_throws ArgumentError augmented_phy(";")
    @test_throws ArgumentError augmented_phy("A;")
    @test_throws ArgumentError augmented_phy("A:0.5;")
    err = try augmented_phy("A;"); nothing catch e; e end
    @test err isa ArgumentError
    @test occursin("at least two tips", sprint(showerror, err))
    # the smallest legal tree still builds
    phy = augmented_phy("(A:0.4,B:0.6);")
    @test phy.n_leaves == 2
end
