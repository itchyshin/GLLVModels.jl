# cv_gllvm residual_std is above 1 under the true model for every split (#1212).

using GLLVModels, Random, Statistics, Test

@testset "cv residual_std has no target of 1 (#1212)" begin
    seed = 1
    rng = MersenneTwister(seed)
    p, n = 8, 80
    Λt = [0.9 * (i == 1 ? 1.0 : 0.5) for i in 1:p]
    b = 0.3 .+ 0.3 .* randn(rng, p)
    Y = zeros(p, n)
    for s in 1:n
        z = randn(rng)
        for t in 1:p
            Y[t, s] = b[t] + Λt[t] * z + 0.6 * randn(rng)
        end
    end
    mask = rand(MersenneTwister(seed + 5), p, n) .> 0.08
    cv = cv_gllvm(Y; K = 1, mask = mask, split = :site, k_folds = 5, rng = MersenneTwister(seed))
    @test cv.residual_std > 1.2
    cv_r = cv_gllvm(Y; K = 1, mask = mask, split = :random, k_folds = 5, rng = MersenneTwister(seed))
    @test 1.05 < cv_r.residual_std < cv.residual_std
    cv_s = cv_gllvm(Y; K = 1, mask = mask, split = :species, k_folds = 4, rng = MersenneTwister(seed))
    @test cv_s.residual_std > 1.2

    for r in (cv, cv_r, cv_s)
        txt = sprint(show, MIME("text/plain"), r)
        @test !occursin("target ≈ 1", txt)
        @test occursin("usually above 1", txt)
    end
end

# The two Gaussian formulas in the CVResult docstring, on a larger design with K = 2.
@testset "cv residual_std: documented site and species values (#1212)" begin
    rng = MersenneTwister(12)
    p, n, σ = 10, 1000, 0.6
    Λ = 0.6 .* randn(rng, p, 2)
    β = 0.8 .* randn(rng, p)
    Y = β .+ Λ * randn(rng, 2, n) .+ σ .* randn(rng, p, n)
    site = cv_gllvm(Y; K = 2, split = :site, k_folds = 5, rng = MersenneTwister(3))
    @test site.residual_std ≈ sqrt(1 + sum(abs2, Λ) / (p * σ^2)) rtol = 0.06
    spec = cv_gllvm(Y; K = 2, split = :species, k_folds = 5, rng = MersenneTwister(3))
    d = β .- spec.predictions[:, 1]      # intercept minus the mean intercept of the training species
    @test spec.residual_std ≈ sqrt(1 + (sum(abs2, Λ) + sum(abs2, d)) / (p * σ^2)) rtol = 0.06
end
