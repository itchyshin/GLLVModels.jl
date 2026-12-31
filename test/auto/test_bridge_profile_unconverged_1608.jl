# refs #1608: Wald intervals are refused on a fit that did not converge, but profile
# intervals are not. The Gaussian bridge route built its `ci_param_names` and `ci_estimate`
# from a Wald `confint` call, so `ci_method = "profile"` raised the Wald refusal.
using Test, GLLVModels, Random

@testset "Gaussian bridge profile on a non-converged fit (refs #1608)" begin
    G = GLLVModels
    p, n = 3, 60
    rng = MersenneTwister(1)
    x = randn(rng, n)
    X = zeros(p, n, p + 1)
    for t in 1:p, s in 1:n
        X[t, s, t] = 1.0
        X[t, s, p + 1] = x[s]
    end
    Y = [0.2t + 0.5x[s] for t in 1:p, s in 1:n] .+ [0.8, 0.6, 0.5] * randn(rng, 1, n) .+
        0.4 .* randn(rng, p, n)
    bridge_ci(fit, method) = G._bridge_compute_ci_gaussian(fit, Y, method, 0.95, 20, 1; X = X)

    stopped = fit_gaussian_gllvm(Y; K = 1, X = X, iterations = 1)
    @test !stopped.converged
    # The refusal itself stays. The bridge gives no Wald table and says why, without
    # failing the call (refs #780).
    @test_throws "did not converge" confint(stopped, Y; X = X)
    refused = bridge_ci(stopped, "wald")
    @test refused.ci_method == "wald" && isempty(refused.ci_param_names)
    @test isempty(refused.ci_lower) && isempty(refused.ci_upper)
    @test occursin("did not converge", refused.ci_note)

    healthy = fit_gaussian_gllvm(Y; K = 1, X = X)
    @test healthy.converged

    for fit in (stopped, healthy)
        ci = bridge_ci(fit, "profile")
        native = confint(fit, Y; X = X, method = :profile)
        @test ci.ci_method == "profile"
        @test ci.ci_param_names == native.term
        @test ci.ci_estimate == native.estimate
        @test isequal(ci.ci_lower, native.lower)
        @test isequal(ci.ci_upper, native.upper)
        @test any(isfinite, ci.ci_lower) && any(isfinite, ci.ci_upper)
    end

    # On a converged fit the names and estimates are still those of the Wald table.
    wald = confint(healthy, Y; X = X)
    ci = bridge_ci(healthy, "profile")
    @test ci.ci_param_names == wald.term
    @test ci.ci_estimate == wald.estimate
end
