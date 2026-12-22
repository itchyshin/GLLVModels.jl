using GLLVModels, Test, Random
import Distributions

# `confint(fit, Y; method = :bootstrap)` on a right-censored Poisson fit returned
# `n_converged = 0` and NaN limits with no message: every refit kept the original censored
# cells marked as censored, whatever count was drawn there, and the fitter stopped on a zero.
# Only the limits of the censored cells are known, so the method is refused. Wald and
# profile intervals stay available.
@testset "CensoredPoissonFit refuses bootstrap intervals (#1651)" begin
    rng = MersenneTwister(1651)
    p, n = 3, 60
    λ = [0.5, 0.3, -0.4]
    z = randn(rng, n)
    Y0 = [rand(rng, Distributions.Poisson(exp(0.8 + λ[t] * z[s]))) for t in 1:p, s in 1:n]
    cens = Y0 .> 4
    Y = min.(Y0, 4)
    @test any(cens)
    fit = fit_censored_poisson_gllvm(Y; K = 1, censored = cens)
    @test fit.converged

    for kw in ((;), (; parallel = true), (; parm = "beta[1]"), (; level = 0.9, seed = 3))
        err = try
            confint(fit, Y; method = :bootstrap, n_boot = 4, kw...)
        catch e
            e
        end
        @test err isa ArgumentError
        err isa ArgumentError &&
            @test occursin("method = :bootstrap is not supported for CensoredPoissonFit", err.msg)
    end

    wald = confint(fit, Y; method = :wald)
    @test wald.pd_hessian
    @test all(isfinite, wald.lower) && all(isfinite, wald.upper)
    prof = confint(fit, Y; method = :profile, parm = "beta[1]")
    @test prof.status == [:profile]
    @test prof.lower[1] < fit.β[1] < prof.upper[1]
end
