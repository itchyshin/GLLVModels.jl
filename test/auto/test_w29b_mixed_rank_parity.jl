using GLLVModels
using LinearAlgebra
using Test

@testset "Mixed rank Exponential scores across measurement scales" begin
    G = GLLVModels
    design = Matrix{Float64}(I, 2, 2)
    covariance = zeros(2, 2)
    # With no latent variance, the joint score is the sum of two log densities.
    family = G._mixed_rank_response([G.Normal(), G.Exponential()], 2)
    for eta in (-29.0, -40.0, 40.0)
        y = [0.0, 2 * exp(eta)]
        trials = G._laplace_rank_trials(family, reshape(y, 2, 1), nothing)
        point = G._dispersed_rank_mode_value(family, y, trials, design, covariance,
                                             [0.0, eta], [0.0], nothing)
        @test point !== nothing
        if point !== nothing
            @test point.value ≈ -log(2π)/2 - eta - 2 atol=1e-12
            @test point.score ≈ [0.0, 1.0] atol=1e-12
            @test point.weight ≈ [1.0, 2.0] atol=1e-12
        end
    end

    # Reverse the observed trait order and leave the two invalid cells hidden.
    mixed = G._mixed_rank_response([G.Poisson(), G.Exponential()], 2)
    data = [NaN 1.0; exp(-40.0) -1.0]
    obs = G._masked_canonical_rank_data(mixed, data, Bool[0 1; 1 0])
    @test obs.trials == ones(2)
    point = G._masked_dispersed_rank_point(mixed, obs.y, obs.trials, design, covariance,
                                           [-40.0, 0.0], Float64[], nothing, obs.traits)
    @test point !== nothing
    if point !== nothing
        @test point.value ≈ 38.0 atol=1e-12
    end
    @test_throws ArgumentError G._masked_canonical_rank_data(mixed, data, Bool[0 1; 1 1])
end
