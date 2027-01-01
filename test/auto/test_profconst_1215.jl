using GLLVModels, Test, Distributions

# Q-F2-5: the family `confint(...; method = :profile)` route used an absolute first step
# (floor 1e-3) and the root finder's absolute x tolerance (1e-4), the constants that
# profile_ci had (Q-F2-3). For a parameter whose SE is far below 1e-4 (a coefficient of a
# covariate in large units) the first candidate was hundreds of SEs out and the bracket
# was "narrow enough" while still tens of SEs wide, so the interval end was wrong. The
# stub below is an exactly quadratic objective, so the profile interval is est +/- z * sd
# for any sd; the same problem in different units must give the same interval in SEs.
@testset "family profile route is invariant to the scale of a parameter" begin
    z = sqrt(quantile(Chisq(1), 0.95))
    est = [0.4, 1.0]
    for sd1 in (1.0, 1e-3, 1e-5, 1e-7)
        sd = [sd1, 1.0]
        ad = GLLVModels._FamilyCI(copy(est), θ -> 0.5 * sum(((θ .- est) ./ sd) .^ 2),
                                  ["a", "b"], [:linear, :linear], _ -> nothing, _ -> nothing)
        r = GLLVModels._family_profile(ad, [1], 0.95)
        @test r.status == [:profile]
        @test (r.lower[1] - est[1]) / sd1 ≈ -z atol = 0.01
        @test (r.upper[1] - est[1]) / sd1 ≈ z atol = 0.01
    end
end
