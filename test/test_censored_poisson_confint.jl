using GLLVModels, Test, Random, Distributions, LinearAlgebra

# Parity scorecard row `fam_censored_poisson` (refs #1649): gllvmTMB reports Wald
# standard errors for the trait intercepts, while GLLVModels.jl had no `confint`
# method for `CensoredPoissonFit` (scorecard status FAIL, `se_missing`).
# Fixture: the scorecard's cenpois data (p = 5 traits, n = 200 units, K = 1), rows
# ordered by unit. Columns below are units. Reference: gllvmTMB c6a2bce on the same
# data, logLik -1542.94517544332 and intercept SEs
# 0.0629435871994602, 0.0591795800271774, 0.0526970413085029, 0.0524040362063727,
# 0.0485015982446749.
const _CP_Y = [
    2 4 4 3 4 3 4 2 4 0 3 1 4 1 2 0 4 0 0 2 0 4 3 3 3 0 2 2 4 1 4 2 4 1 4 1 3 2 3 4 2 4 3 4 4 2 4 4 3 2 3 2 4 0 4 1 4 0 4 4 4 1 3 4 4 4 1 3 4 1 4 3 3 2 3 4 1 4 4 2 0 2 4 4 3 2 0 2 2 2 3 4 4 0 1 1 1 4 2 4 0 4 4 4 0 0 0 4 4 0 3 4 4 3 3 4 1 1 4 4 4 3 2 3 1 4 1 4 4 1 3 4 1 2 4 2 4 2 3 1 1 4 1 4 1 4 4 4 4 2 2 4 4 2 0 3 3 1 2 0 4 1 4 4 2 4 2 4 2 1 4 0 3 4 4 4 3 4 3 1 0 1 0 3 2 3 3 4 4 3 4 3 2 4 0 3 4 4 0 4
    4 2 4 1 4 3 4 0 4 2 3 4 4 1 4 3 1 2 4 3 2 4 3 4 4 3 4 1 4 4 3 3 4 2 4 1 4 2 4 4 0 4 3 4 4 2 2 0 4 4 2 3 2 2 3 4 1 1 1 1 3 1 4 4 2 1 1 3 4 2 4 2 2 2 1 4 1 2 4 3 1 2 4 3 2 1 4 0 2 4 3 4 1 1 0 3 0 2 1 3 3 4 4 4 0 1 3 3 4 0 4 1 4 3 4 4 1 2 3 4 4 1 3 0 1 4 3 4 4 2 2 4 1 1 2 3 4 4 2 2 3 2 0 4 1 4 4 4 4 2 3 4 3 3 2 2 2 0 2 0 2 2 4 1 3 2 3 3 4 0 1 0 4 4 4 4 4 1 0 2 1 4 2 3 1 4 3 1 4 2 1 3 0 1 0 4 4 3 1 0
    3 4 4 2 3 2 4 1 4 4 4 3 4 3 2 2 4 3 3 2 1 1 1 3 4 4 4 2 4 2 1 2 4 1 4 0 4 0 4 4 4 1 2 4 1 3 3 1 3 4 4 1 4 1 4 0 4 1 1 4 4 1 3 3 2 2 1 2 4 3 4 2 3 2 0 4 4 3 4 2 1 2 4 4 4 2 4 2 4 2 4 2 1 0 1 0 1 4 3 1 4 3 4 2 1 1 1 2 2 0 4 2 4 3 1 3 2 0 4 4 3 4 4 4 1 4 4 4 4 2 1 1 3 2 4 4 4 4 1 2 4 4 1 2 2 4 4 4 4 1 4 2 4 2 4 3 2 1 1 0 3 4 4 4 4 1 2 1 2 2 4 2 3 2 4 3 4 4 1 2 0 2 1 3 2 4 3 3 4 4 1 2 2 1 2 2 4 4 1 3
    4 1 4 2 4 4 4 2 4 4 4 4 4 1 4 4 3 1 4 3 3 4 4 2 0 1 3 2 4 3 4 2 4 1 4 0 1 3 1 4 3 4 4 3 4 2 3 3 2 1 2 2 4 1 2 0 4 4 4 0 2 2 3 0 4 2 1 2 2 2 3 4 3 4 4 3 2 4 4 2 0 1 4 4 3 3 2 3 2 2 1 2 4 0 2 3 1 4 1 3 1 4 4 4 1 2 2 3 1 0 1 4 4 4 2 4 2 1 4 3 4 2 3 4 2 4 3 4 3 1 2 4 0 1 2 4 4 3 4 0 2 3 3 4 1 4 4 3 3 0 4 4 2 3 2 2 4 0 4 4 3 1 4 3 4 4 3 3 4 3 1 0 4 3 4 3 4 4 0 3 2 2 1 0 2 4 0 4 4 2 4 1 1 4 1 4 3 4 2 2
    2 4 3 0 2 2 4 1 4 3 4 2 4 3 3 2 2 3 2 1 3 2 4 2 2 1 4 4 4 2 1 4 4 2 3 3 3 2 2 4 3 4 2 4 3 1 0 4 3 4 4 3 2 1 2 4 4 4 3 3 4 1 2 4 4 2 1 3 3 3 2 3 2 1 2 1 2 1 4 0 1 1 3 4 1 1 3 2 4 4 1 3 4 1 1 3 0 3 4 1 2 4 3 2 0 2 1 4 1 3 3 2 3 4 2 3 2 3 4 2 3 3 2 4 2 4 0 4 4 3 1 4 0 1 4 0 3 0 2 1 4 4 3 2 3 4 2 2 2 3 1 4 3 3 2 1 3 2 4 2 2 4 4 4 2 4 2 3 3 2 4 1 2 1 4 4 3 3 2 4 1 3 1 2 4 2 3 4 3 2 1 4 2 4 1 3 4 1 1 1;
]
const _CP_C = [
    0 1 1 0 0 0 1 0 1 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 1 0 0 0 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 0 1 0 1 0 1 0 1 0 1 0 0 1 0 0 0 0 0 0 1 0 0 0 0 1 0 0 1 0 0 0 1 0 0 0 0 0 0 0 0 0 1 0 0 0 0 1 0 1 0 1 1 1 0 0 0 1 0 0 0 0 1 0 0 0 0 0 1 1 1 0 0 0 0 1 0 1 0 0 0 1 0 0 1 0 1 0 0 0 0 1 0 1 0 1 1 1 1 0 0 1 0 0 0 0 0 0 0 0 1 0 0 1 0 0 0 0 0 0 0 0 0 1 1 1 0 0 0 0 0 0 0 0 0 0 0 1 1 0 1 0 0 0 0 0 1 1 0 1
    1 0 1 0 1 0 1 0 1 0 0 0 1 0 0 0 0 0 1 0 0 1 0 0 1 0 1 0 1 0 0 0 1 0 1 0 1 0 1 1 0 0 0 1 1 0 0 0 1 1 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 1 0 0 1 0 0 0 1 0 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 0 0 1 0 1 0 0 0 0 1 0 0 0 1 0 1 1 0 0 0 1 0 0 0 0 0 1 0 1 0 0 0 1 0 0 0 0 1 1 0 0 0 0 0 1 0 1 1 1 1 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1 1 1 1 0 0 0 0 0 0 0 0 1 0 0 1 0 0 0 0 0 0 1 1 0 0 0
    0 0 1 0 0 0 0 0 1 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 1 0 0 0 1 0 0 0 1 0 1 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 1 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 1 0 0 0 1 1 1 0 1 0 1 0 1 0 0 0 0 0 0 1 0 0 0 0 1 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 1 1 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 0 1 0 0 0 1 1 0 0 0 1 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1 0 0 0 0 0 0 1 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 1 1 0 0
    1 0 1 0 0 1 1 0 1 0 1 1 1 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 1 0 0 0 1 0 1 0 0 0 0 0 0 1 1 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 1 1 1 0 1 0 0 1 0 0 0 0 1 0 1 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 1 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 1 0 0 1 0 0 1 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 1 0 0 1 0 1 0 0 1 0 0 0 1 0 0
    0 0 0 0 0 0 0 0 1 0 0 0 1 0 0 0 0 0 0 0 0 0 1 0 0 0 1 1 1 0 0 0 0 0 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 1 0 0 0 0 0 1 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1 0 0 0 1 1 0 0 1 0 0 1 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0;
] .== 1

@testset "censored Poisson confint (scorecard fam_censored_poisson)" begin
    Y = _CP_Y
    C = _CP_C
    f = fit_censored_poisson_gllvm(Y; K = 1, censored = C)
    @test f.converged
    @test f.loglik ≈ -1542.94517544332 atol = 1e-6

    ci = confint(f, Y)
    r_se = [0.0629435871994602, 0.0591795800271774, 0.0526970413085029,
            0.0524040362063727, 0.0485015982446749]
    idx = [findfirst(==("beta[$t]"), ci.term) for t in 1:5]
    @test all(!isnothing, idx)
    for t in 1:5
        @test ci.estimate[idx[t]] ≈ f.β[t] atol = 1e-12
        @test isapprox(ci.se[idx[t]], r_se[t]; rtol = 1e-4)
    end

    V = vcov(f, Y)
    @test size(V) == (length(ci.term), length(ci.term))
    @test all(isapprox.(sqrt.(diag(V)), ci.se; rtol = 1e-10))

    # The (lower, upper) bounds form records the same censoring.
    L = copy(Y)
    U = ifelse.(C, typemax(Int), Y)
    flu = fit_censored_poisson_gllvm(Y; K = 1, lower = L, upper = U)
    @test confint(flu, Y).se ≈ ci.se rtol = 1e-8

    # A response that is not the fitted one is refused, not silently reused.
    Yw = copy(Y); Yw[1, 1] += 1
    @test_throws ArgumentError confint(f, Yw)

    # A fit built by the legacy 7-field constructor carries no censoring data.
    fl = CensoredPoissonFit(f.β, f.Λ, f.link, f.loglik, f.converged, f.iterations, f.theta_packed)
    @test_throws ArgumentError confint(fl, Y)

    # Profile and bootstrap run on the stored censored objective.
    pr = confint(f, Y; method = :profile, parm = "beta[1]")
    @test pr.lower[1] < f.β[1] < pr.upper[1]
    bs = confint(f, Y; method = :bootstrap, n_boot = 30, seed = 1)
    @test bs.n_converged >= 25
    @test all(t -> bs.lower[findfirst(==(t), bs.term)] < bs.upper[findfirst(==(t), bs.term)], ["beta[$t]" for t in 1:5])
end
