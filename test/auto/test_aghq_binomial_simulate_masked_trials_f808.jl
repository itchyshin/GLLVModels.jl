using GLLVModels, Test, Random, Distributions, Logging

# A binomial AGHQ fit stores `NaN` trials at cells where the supplied `N` held no usable
# count. That can only be an unobserved cell, for example `N` and `Y` both `missing` there.
# `simulate` then refused the fit's own stored trials, and every bootstrap draw failed: the
# bootstrap interval came back with zero converged replicates and NaN bounds.
@testset "binomial AGHQ simulate and bootstrap with trials missing at masked cells" begin
    quiet(f) = with_logger(f, NullLogger())
    rng = Xoshiro(5); p, n = 4, 40
    z = randn(rng, n); lam = [0.8, -0.5, 0.6, 0.3]
    eta = [0.0, -0.5, -0.8, 0.5] .+ lam * transpose(z)
    N = rand(rng, 1:6, p, n)
    Y = [rand(rng, Binomial(N[t, s], 1 / (1 + exp(-eta[t, s])))) for t in 1:p, s in 1:n]
    m = trues(p, n); m[:, 3] .= false; m[2, 7] = false
    Nm = Matrix{Union{Missing, Int}}(N); Ym = Matrix{Union{Missing, Int}}(Y)
    Nm[.!m] .= missing; Ym[.!m] .= missing

    fit = quiet(() -> fit_binomial_gllvm(Ym; K = 1, N = Nm, aghq = 5))
    @test fit.integration.actual === :aghq
    @test all(isnan, fit.integration.data.trials[.!m])     # the state that used to break simulate

    S = simulate(fit, n; rng = Xoshiro(1))
    @test size(S) == (p, n)
    @test all(S[.!m] .== 0)                                 # zero trials at the unobserved cells
    @test all(0 .<= S[m] .<= N[m])                          # stored trials at the observed cells
    @test any(S[m] .> 0)

    ci = quiet(() -> confint(fit, Ym; method = :bootstrap, n_boot = 12, seed = 1))
    @test ci.n_converged >= 6

    # The same data given as a complete integer `N` with an explicit mask is the same fit,
    # and that fit could always be simulated.
    fit2 = quiet(() -> fit_binomial_gllvm(Y; K = 1, N = N, mask = m, aghq = 5))
    @test fit2.loglik ≈ fit.loglik
    @test size(simulate(fit2, n; rng = Xoshiro(1))) == (p, n)

    # Unchanged refusals: unknown trials at a new site count, and a bad explicit N.
    @test_throws ArgumentError simulate(fit, n + 1; rng = Xoshiro(1))
    @test_throws ArgumentError simulate(fit, n; N = fill(-1, p, n), rng = Xoshiro(1))
end
