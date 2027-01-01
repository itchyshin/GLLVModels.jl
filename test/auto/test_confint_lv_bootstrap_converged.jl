# `confint_lv_effects(...; method = :bootstrap)` kept every refit that returned finite
# numbers, converged or not, and reported their count as `n_converged`. With the refits
# stopped at their iteration cap (`bootstrap_iterations = 1`) a Poisson X_lv fit reported
# `n_converged = 20` of 20 and finite percentile bounds although no refit had converged.
# A refit that did not converge is now left out, as on the `confint(fit, Y)` bootstrap route.
using Test
using GLLVModels
using Random
using Distributions: Poisson, Binomial

# The refits the bootstrap makes, replayed with the same seeds, and their own verdicts.
function _true_converged(fit, Y, X_lv, N, n_boot, seed, iters)
    simfn, refitfn = GLLVModels._lv_boot_fns(fit, Y, X_lv, N, iters)
    return count(1:n_boot) do b
        fb = refitfn(simfn(MersenneTwister(seed + b)))
        fb !== nothing && fb.converged
    end
end

@testset "confint_lv_effects bootstrap: only converged refits are used and counted" begin
    rng = MersenneTwister(5151)
    p, n, K = 5, 150, 1
    X_lv = reshape(randn(rng, n), n, 1)
    lam = [0.6, -0.45, 0.4, 0.3, -0.25]
    z = 0.7 .* X_lv[:, 1] .+ randn(rng, n)

    @testset "Poisson" begin
        b = log.([6.0, 4.0, 8.0, 5.0, 7.0])
        Y = [rand(rng, Poisson(exp(b[t] + lam[t] * z[s]))) for t in 1:p, s in 1:n]
        fit = fit_poisson_gllvm(Y; K = K, X_lv = X_lv)
        @test fit.converged
        n_boot = 14; seed = 1
        # Refits stopped after one iteration: none converges.
        @test _true_converged(fit, Y, X_lv, nothing, n_boot, seed, 1) == 0
        capped = confint_lv_effects(fit, Y, X_lv; method = :bootstrap, n_boot = n_boot,
                                    seed = seed, bootstrap_iterations = 1)
        @test capped.n_converged == 0
        @test all(isnan, capped.lower) && all(isnan, capped.upper)
        @test capped.estimate ≈ vec(extract_lv_effects(fit))
        # Default refits: the count is the number that really converged, and the
        # intervals of a healthy run are unchanged in kind.
        truth = _true_converged(fit, Y, X_lv, nothing, n_boot, seed, nothing)
        full = confint_lv_effects(fit, Y, X_lv; method = :bootstrap, n_boot = n_boot, seed = seed)
        @test full.n_converged == truth
        @test truth >= 10
        @test all(isfinite, full.lower) && all(full.lower .< full.upper)
    end

    @testset "Binomial" begin
        b = [-0.6, -0.25, 0.05, 0.35, 0.65]
        N = fill(8, p, n)
        Y = [rand(rng, Binomial(8, 1 / (1 + exp(-(b[t] + lam[t] * z[s]))))) for t in 1:p, s in 1:n]
        fit = fit_binomial_gllvm(Y; K = K, N = N, X_lv = X_lv)
        n_boot = 12; seed = 4
        for iters in (1, 2)
            truth = _true_converged(fit, Y, X_lv, N, n_boot, seed, iters)
            cb = confint_lv_effects(fit, Y, X_lv; N = N, method = :bootstrap, n_boot = n_boot,
                                    seed = seed, bootstrap_iterations = iters)
            @test cb.n_converged == truth
            truth < 10 && @test all(isnan, cb.lower) && all(isnan, cb.upper)
        end
    end

    @testset "Gaussian" begin
        Y = lam .* z' .+ 0.3 .* randn(rng, p, n)
        fit = fit_gaussian_gllvm(Y; K = K, X_lv = X_lv, iterations = 300)
        n_boot = 12; seed = 3
        for iters in (1, nothing)
            truth = _true_converged(fit, Y, X_lv, nothing, n_boot, seed, iters)
            cb = confint_lv_effects(fit, Y, X_lv; method = :bootstrap, n_boot = n_boot,
                                    seed = seed, bootstrap_iterations = iters)
            @test cb.n_converged == truth
            truth < 10 && @test all(isnan, cb.lower) && all(isnan, cb.upper)
        end
    end
end
