using GLLVModels, Test

# `build_node_perspecies` read `σ_phy[t]` for t in 1:p under `@inbounds`, so a short
# `σ_phy` was read out of bounds (a BoundsError only with --check-bounds=yes) and a long
# one was accepted. `grad_node_perspecies` read `y[t]` the same way, and `node_blups`
# broadcast a length-1 `y` against `σ_phy`, returning BLUPs for a constant trait.
@testset "node per-species solver rejects mis-sized σ_phy and y" begin
    phy = GLLVModels.augmented_phy("((A:0.3,B:0.3):0.4,(C:0.5,D:0.5):0.2);")
    σ_phy = [0.5, 0.8, 0.3, 0.9]
    y = [1.0, 2.0, 3.0, 4.0]

    @test_throws ArgumentError GLLVModels.build_node_perspecies(phy, σ_phy[1:2], 0.5)
    @test_throws ArgumentError GLLVModels.build_node_perspecies(phy, vcat(σ_phy, 9.0), 0.5)
    @test_throws ArgumentError GLLVModels.build_node_perspecies(phy, Float64[], 0.5)

    st = GLLVModels.build_node_perspecies(phy, σ_phy, 0.5)
    @test_throws ArgumentError GLLVModels.grad_node_perspecies(st, [1.0], 0.0)
    @test_throws ArgumentError GLLVModels.grad_node_perspecies(st, y[1:3], 0.0)
    @test_throws ArgumentError GLLVModels.grad_node_perspecies(st, vcat(y, 5.0), 0.0)
    @test_throws ArgumentError GLLVModels.node_blups(st, [1.0], 0.0)
    @test_throws ArgumentError GLLVModels.node_blups(st, y[1:3], 0.0)

    # Correctly sized inputs are unchanged.
    g = GLLVModels.grad_node_perspecies(st, y, 0.2)
    û, ẑ = GLLVModels.node_blups(st, y, 0.2)
    @test length(g) == 4 && all(isfinite, g)
    @test length(û) == 6 && length(ẑ) == 4 && all(isfinite, ẑ)
end
