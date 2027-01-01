# Zero-truncated Poisson at small rates: the score, weight and log-density that the Laplace fit
# uses, against BigFloat values of the same formulas. Subtracting rounded numbers once gave a
# negative weight at μ = 1e-12 (refs #1824).
using GLLVModels, Test, ForwardDiff

const G = GLLVModels

@testset "zero-truncated Poisson score, weight and log-density at small μ (#1824)" begin
    tp = TruncatedPoisson()
    for μ in (1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 9.99e-4, 1e-3, 9.99e-3, 1.01e-2, 0.1, 2.5, 40.0)
        b = big(μ)
        p0 = exp(-b)
        mtr = b / (1 - p0)                  # mean of the truncated count
        vtr = mtr * (1 + b - mtr)           # its variance
        # log link: dμ/dη = μ, so the weight is the variance and the score is y - mean
        w = G._glm_weight(tp, μ, 1, μ)
        @test w > 0
        @test w ≈ Float64(vtr) rtol = 1e-9
        for y in (1, 3)
            @test G._glm_score(tp, μ, 1, μ, y) ≈ Float64(y - mtr) rtol = 1e-9
        end
        for y in (1, 2, 5)
            ref = Float64(y * log(b) - b - log(big(factorial(y))) - log(1 - p0))
            @test G._glm_logpdf(tp, μ, 1, y) ≈ ref atol = 1e-13 * max(1, abs(ref))
        end
        mz, vz = G._zt_pois_meanvar(μ)      # the pair the post-fit code uses
        @test mz ≈ Float64(mtr) rtol = 1e-13
        @test vz ≈ Float64(vtr) rtol = 1e-9
    end
end

@testset "automatic derivatives pass through the small-μ branch (#1824)" begin
    tp = TruncatedPoisson()
    # d mean / dμ = 1/2 + μ/6 + O(μ³)
    d = ForwardDiff.derivative(m -> G._truncpois_excess_variance(m)[1], 1e-6)
    @test d ≈ 0.5 + 1e-6 / 6 rtol = 1e-12
    # d log-density / dη = score, on both sides of the branch at μ = 1e-3
    for μ in (1e-6, 9e-4, 1.1e-3, 0.5), y in (1, 2, 5)
        dη = ForwardDiff.derivative(η -> G._glm_logpdf(tp, exp(η), 1, y), log(μ))
        @test dη ≈ G._glm_score(tp, μ, 1, μ, y) rtol = 1e-8
    end
end
