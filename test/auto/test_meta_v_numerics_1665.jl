using GLLVModels, LinearAlgebra, Test

@testset "Known-V blocks preserve symmetry at input scale" begin
    study = ["s1", "s1"]
    variances = [9.0, 49.0]
    @test issymmetric(block_V(study, variances; rho_within=0.1))
    large_block = block_V(study, 2.0^30 .* variances; rho_within=0.1)
    @test issymmetric(large_block)

    kernel = Matrix{Float64}(I, 2, 2)
    @test_nowarn GLLVModels._exact_pair_layout(
        [1.0, 2.0], ones(2, 1), [1, 2], [1, 1], kernel, kernel, large_block)
end

@testset "Known-V Poisson mode tolerates a large initial Newton step" begin
    y = [0.0, 1_000_000.0]
    X = ones(2, 1)
    Vinv = Matrix{Float64}(I, 2, 2)
    β = X \ log.(y .+ 0.5)
    e, μ, _, ok = GLLVModels._poisson_known_v_mode(β, y, X, Vinv)
    @test ok
    @test all(isfinite, μ)
    @test norm(Vinv * e .+ μ .- y, Inf) <= 1e-8
end
