using Test
using GLLVModels

@testset "Known-V latent starts use observed unit and trait cells" begin
    y = [1., 3., 4., 4., 8., 0.]
    trait = [1, 1, 2, 1, 2, 1]
    unit = [1, 1, 1, 2, 2, 3]
    X = Float64.(trait .== (1:2)')
    spec = (T=2, d=2, unique=true, sigma_estimated=true)
    function start(ids, rows)
        GLLVModels._kvl_start(y[rows], X[rows, :], trait[rows], ids[rows], spec)
    end
    # gllvmTMB 217a2e6b, R/init-warmstart.R, .gllvmTMB_group_trait_residual_matrix.
    # Trait intercepts cancel after centring. The absent (3, 2) stays zero.
    W = [0. -2.; 2. 2.; -2. 0.]
    theta = start(unit, 1:6)
    L, _, _ = GLLVModels._kvl_unpack(theta, spec)
    @test L * L' ≈ 0.7^2 * (W' * W) / 2
    @test start(unit, [2, 1, 3, 4, 5, 6]) ≈ theta
    @test start(10 .* unit, 1:6) ≈ theta
end
