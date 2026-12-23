using Test
using GLLVModels
using Random

# Q-F03-3 (dec-b-1215): a bracket that ends in failed refits, with the last
# finite deviance well short of the cutoff, must not report the edge of
# numerical failure as an interval bound. The side is NaN (method :partial).
@testset "_derived_bisect_side: failed-refit bracket (Q-F03-3)" begin
    bis = GLLVModels._derived_bisect_side
    cutoff = 3.841458820694124

    # Normal crossing: D(x) = x^2 (x >= 0) crosses cutoff at sqrt(cutoff).
    @test bis(x -> x^2, 0.0, 0.1, cutoff) ≈ sqrt(cutoff) atol = 1e-3

    # Refits fail beyond x = 1 while D(1) = 1 is far below the cutoff.
    D_fail_far = x -> x > 1.0 ? NaN : x^2
    @test isnan(bis(D_fail_far, 0.0, 0.1, cutoff))

    # D(1.5) = 0.95 * cutoff, then refits fail beyond x = 1.7: bound kept
    # (as before).
    D_fail_near = x -> x > 1.7 ? NaN : (0.95 * cutoff) * (x / 1.5)^2
    b = bis(D_fail_near, 0.0, 0.1, cutoff)
    @test isfinite(b)
    @test 1.5 < b < 1.8

    # Failure on the very first step stays NaN (existing behaviour).
    @test isnan(bis(x -> NaN, 0.0, 0.1, cutoff))
end

@testset "profile_ci_derived: healthy Gaussian fit unchanged (Q-F03-3)" begin
    Random.seed!(9)
    p, K, n = 6, 1, 60
    y = reshape(randn(p) .* 0.6, p, K) * randn(K, n) + 0.5 * randn(p, n)
    fit = fit_gaussian_gllvm(y; K = K)
    r = GLLVModels.profile_ci_derived(fit, θ -> θ[1]; y = y)
    @test r.method == :profile
    @test r.lower ≈ -0.796908768352951 atol = 1e-6
    @test r.upper ≈ -0.6366915259952195 atol = 1e-6
end
