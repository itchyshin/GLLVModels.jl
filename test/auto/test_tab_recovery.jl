using Distributions, ForwardDiff, LinearAlgebra, GLLVModels, StableRNGs, Statistics, Test

# ADEMP. Aim: recover fixed effects and recorded-cover means in TAB and ZITAB.
# DGP: n=360 independent units, beta mean 0.53 and precision 5, rounded at
# delta=0.13. ZITAB adds independent extra zeros with probability 0.24.
# Estimands: underlying mean, log precision, extra-zero rate, recorded mean.
# Method: ordinary fixed-effect ML and an observed-information delta interval
# for the recorded mean. Performance: mean bias with its Monte Carlo SE and
# 95% coverage with binomial Monte Carlo limits. A larger reproducible check
# can be selected with GLLVM_PERF_TESTS=1. No latent effects in these cells.
@testset "TAB and ZITAB recovery" begin
    reps = get(ENV, "GLLVM_PERF_TESTS", "0") == "1" ? 80 : 16
    n, delta, true_mu, true_phi = 360, 0.13, 0.53, 5.0
    base = Distributions.Beta(true_mu * true_phi, (1 - true_mu) * true_phi)
    shifted = Distributions.Beta(true_mu * true_phi + 1, (1 - true_mu) * true_phi)
    reference_mean = ccdf(base, 1 - delta) + true_mu * (cdf(shifted, 1 - delta) - cdf(shifted, delta))
    for zero in (0.0, 0.24)
        ctor = iszero(zero) ? tab : zi_tab
        results = Matrix{Float64}(undef, reps, 4)
        covered = 0
        estimand = (1 - zero) * reference_mean
        for replicate in 1:reps
            rng = StableRNG(47100 + replicate + (iszero(zero) ? 0 : 1000))
            sample = rand(rng, base, n)
            y = [value < delta ? 0.0 : value > 1 - delta ? 1.0 : value for value in sample]
            if zero > 0
                y[rand(rng,n) .< zero] .= 0
            end
            inputs = (; unit=1:n, response=fill("cover",n), value=y)
            fit = gllvm(:(value ~ 1),inputs; unit=:unit, response=:response, family=ctor(delta))
            @test GLLVModels.is_converged(fit; include_hessian=true)
            report = family(fit)
            precision, extra = only(report.precision), only(report.zero_inflation)
            mean_recorded = first(fitted(fit))
            eta = only(coef(fit))
            results[replicate,:] = [inv(1 + exp(-eta)),log(precision),extra,mean_recorded]
            working = [eta, log(precision / (1 - precision / 10000))]
            zero > 0 && push!(working, log(extra / (1 - extra)))
            function recorded(par)
                psi = length(par) == 3 ? inv(1 + exp(-par[3])) : 0.0
                return GLLVModels._tab_recorded_mean(delta,par[1],GLLVModels._tab_precision(par[2]),psi)
            end
            gradient = ForwardDiff.gradient(recorded,working)
            error = sqrt(dot(gradient,fit.covariance * gradient))
            covered += abs(mean_recorded-estimand) <= quantile(Normal(),0.975) * error
        end
        truth = [true_mu,log(true_phi),zero,estimand]
        bias = vec(mean(results; dims=1)) - truth
        mcse = vec(std(results; dims=1)) ./ sqrt(reps)
        @test all(abs.(bias) .<= [0.035,0.15,0.055,0.035])
        @test covered >= quantile(Binomial(reps,0.95),0.025)
        @info "Cover recovery" zero reps bias mcse coverage=covered/reps nominal_mcse=sqrt(0.95*0.05/reps)
    end
end
