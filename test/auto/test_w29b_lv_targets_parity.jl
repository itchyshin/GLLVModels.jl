using Test
import GLLVModels

@testset "Realised eta target requires a finite, nonempty LV design" begin
    target = GLLVModels._eta_realized_lv_effects
    X = reshape([1.0, 2.0, 3.0], 3, 1)
    Z = 5 .+ 2 .* X
    Lambda = reshape([3.0, -0.5], 2, 1)

    # With no score residual, the realised slopes equal Lambda * alpha'.
    @test target(X, Z, Lambda) ≈ reshape([6.0, -1.0], 2, 1)
    @test_throws ArgumentError target(zeros(3, 0), Z, Lambda)
    for bad in (missing, NaN, Inf, -Inf)
        @test_throws ArgumentError target(reshape([1.0, bad, 3.0], 3, 1), Z, Lambda)
    end
end
