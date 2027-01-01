using Test
using SparseArrays
using GLLVModels

@testset "Grouped Gaussian likelihood in residual SD units" begin
    nll = GLLVModels._grouped_gaussian_factor_nll
    Z = sparse(ones(2, 1))
    for sigma in (1e-200, 1.0, 1e200)
        Y = sigma .* [2.0 1.0]
        normalizer = log(2pi) + 2 * log(sigma)
        @test nll(Y, [0.0], [], [], sigma) ≈ normalizer + 5 / 2 atol=1e-12 rtol=0

        # In SD units the shared factor gives covariance [2 1; 1 2].
        # Its determinant is 3 and the quadratic for [2, 1] is 2.
        grouped = nll(Y, [0.0], [Z], [fill(sigma, 1, 1)], sigma)
        @test grouped ≈ normalizer + log(3) / 2 + 1 atol=1e-12 rtol=0
    end
end
