using GLLVModels, Test, Random
using Distributions: Poisson

# Wald intervals of a zi_nbinom2 fit when the size of one trait sits at the Poisson limit.
# The other zero-inflated and hurdle NB2 fits flag such a size and condition it out of the
# Hessian (T14 F1, test_zinb_hurdle_nb_ci_boundary_f828.jl); the adapter of `ZiFit` did not,
# so the flat log(phi) direction could pass the positive-definiteness test with an interval
# whose width follows the point where the optimiser stopped.

@testset "zi_nbinom2 Wald interval at the dispersion boundary" begin
    rng = MersenneTwister(828)
    p, n = 3, 120
    β = [1.0, 1.3, 0.8]; Λ = [0.7, -0.5, 0.6]
    z = randn(rng, n)
    Y = [rand(rng) < 0.3 ? 0 : rand(rng, Poisson(exp(β[t] + Λ[t] * z[s]))) for t in 1:p, s in 1:n]
    fit = fit_zi_gllvm(Y; family = ZiNbinom2(), K = 1)
    # The same fit with the sizes set, so the estimate does not depend on where the
    # optimiser stopped on this machine.
    pin(phi) = ZiFit(fit.family, fit.β, fit.Λ, fit.logit_zi, fit.zi, phi, fit.trials,
                     fit.loglik, true, fit.iterations, fit.min_site_eigen, fit.eigmin_floor)
    adapter(phi) = GLLVModels._family_ci(pin(phi), Y)

    @test adapter([3.0, 1e8, 1e-8]).names[(end - 2):end] == ["phi[1]", "phi[2]", "phi[3]"]
    @test adapter([3.0, 1e8, 1e-8]).boundary[(end - 2):end] == [false, true, true]
    @test !any(adapter([3.0, 1e8, 1e-8]).boundary[1:(end - 3)])
    @test !any(adapter([3.0, 4.0, 5.0]).boundary)

    # On these data the fitter itself stops at phi[1] = 6.6e6. Without the flag it was rounding
    # noise in the finite-difference Hessian that decided whether phi[1] got an interval: at
    # 2e6 the SE of log(phi[1]) was 49 with the first pair of other sizes and 73 with the second.
    @testset "one size at the limit, others $others" for others in ([13.84, 29.23], [3.0, 5.0])
        phi = [2.0e6; others]
        ci = confint(pin(phi), Y)
        ϕ = (length(ci.term) - p + 1):length(ci.term)
        @test ci.term[ϕ] == ["phi[1]", "phi[2]", "phi[3]"]
        # phi[1] is not identified: no SE, no bounds, and the fit names the term.
        @test isnan(ci.se[ϕ[1]]) && isnan(ci.lower[ϕ[1]]) && isnan(ci.upper[ϕ[1]])
        @test ci.boundary_terms == ["phi[1]"]
        @test !ci.pd_hessian
        # The other terms keep their intervals.
        rest = setdiff(eachindex(ci.term), ϕ[1])
        @test all(isfinite, ci.se[rest])
        @test all(ci.lower[rest] .< ci.estimate[rest] .< ci.upper[rest])
    end
end
