using GLLVModels, Test, Random

# `profile_ci` on a loading: the profile log-likelihood is even in every loading (a column
# of Λ can change sign as a whole), so a constrained refit that lands on the flipped column
# returns the other side's deviance. The interval must stay on the fitted sign branch: each
# refit starts from the nearest solved point, so the path is continuous in the nuisance
# parameters. On main, K = 3, p = 7, n = 30 (seed 37) gave `Lambda_B[7,3]` (estimate -0.138)
# the interval (-0.4250, 0.4250): the upper bound was the mirror image of the lower one.
# On the fitted branch it is (-0.4250, 0.1807).
@testset "profile_ci stays on the fitted sign branch" begin
    cutoff = 3.841458820694124                       # qchisq(0.95, 1)
    Random.seed!(37)
    p, K, n = 7, 3, 30
    Λ = randn(p, K) * 0.6
    for j in 1:K, i in 1:(j - 1)
        Λ[i, j] = 0
    end
    y = Λ * randn(K, n) + 0.5 * randn(p, n)
    fit = fit_gaussian_gllvm(y; K = K)
    @test fit.converged
    names, _ = GLLVModels._profile_all_term_names(fit)
    i = findfirst(==("Lambda_B[7,3]"), names)
    θ̂ = fit.pars.θ_packed
    @test abs(θ̂[i]) < 0.2

    # Profile deviance at `c` by a refit walked from the fitted values in small steps
    # (each warm-started from the previous one), i.e. on the fitted branch.
    function deviance_on_branch(c; nsteps = 20)
        warm = vcat(θ̂[1:(i - 1)], θ̂[(i + 1):end])
        ll = fit.logLik
        for cs in range(θ̂[i], c; length = nsteps + 1)[2:end]
            ll, ok, warm = GLLVModels._profile_refit_with_fixed(fit, i, cs, y, nothing, nothing;
                                                                θ_red_warm = warm)
            ok || return NaN
        end
        return 2 * (fit.logLik - ll)
    end

    ci = GLLVModels.profile_ci(fit, i; y = y)
    @test ci.method == :profile
    @test ci.lower < θ̂[i] < ci.upper
    @test abs(ci.lower + ci.upper) > 0.1             # not the mirror image of one bound
    @test isapprox(ci.lower, -0.4250; atol = 0.01)   # fitted-branch bounds (main: +/-0.4250)
    @test isapprox(ci.upper, 0.1807; atol = 0.01)
    @test isapprox(deviance_on_branch(ci.lower), cutoff; atol = 0.05)
    @test isapprox(deviance_on_branch(ci.upper), cutoff; atol = 0.05)

    # A bound is accurate to the refits, not to the old 1e-3 stop on the deviance.
    @test isapprox(deviance_on_branch(ci.lower), cutoff; atol = 1e-4)
    @test isapprox(deviance_on_branch(ci.upper), cutoff; atol = 1e-4)

    # The trace belongs to the same branch: read off the trace, each bound is where the
    # deviance crosses the cutoff. A trace that lands on the flipped column on the upper
    # side is still below the cutoff at 0.18 and crosses it near 0.425.
    tr = tmbprofile_wrapper(fit, "Lambda_B[7,3]"; y = y)
    @test tr.lower == ci.lower && tr.upper == ci.upper
    @test issorted(tr.theta)
    @test ci.lower in tr.theta && ci.upper in tr.theta
    h = findfirst(==(θ̂[i]), tr.theta)
    @test h !== nothing
    rootD = sqrt.(max.(2 .* (tr.nll .+ fit.logLik), 0.0))
    function crossing(idx)                            # walking outward from the estimate
        for (a, b) in zip(idx[1:(end - 1)], idx[2:end])
            rootD[a] < sqrt(cutoff) <= rootD[b] || continue
            w = (sqrt(cutoff) - rootD[a]) / (rootD[b] - rootD[a])
            return tr.theta[a] + w * (tr.theta[b] - tr.theta[a])
        end
        return NaN
    end
    @test isapprox(crossing(h:-1:1), ci.lower; atol = 0.01)
    @test isapprox(crossing(h:length(tr.theta)), ci.upper; atol = 0.01)
    @test all(>(-1e-3), diff(rootD[h:end]))           # one branch: the deviance only rises
    batch = profile_curve_targets(fit, ["Lambda_B[7,3]"]; y = y)
    @test batch["Lambda_B[7,3]"].theta == tr.theta && batch["Lambda_B[7,3]"].nll == tr.nll
end
