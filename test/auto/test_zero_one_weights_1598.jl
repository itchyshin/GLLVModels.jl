# refs #1598 (D-388, item 2): Poisson weights that are all 0 or 1 only choose which cells enter
# the likelihood, so loglik, AIC and BIC are defined. BIC counts the weight-1 cells; `nobs` keeps
# counting every observed cell. Any other weight is still refused.
using GLLVModels, Test, Random, Distributions
using GLLVModels: nobs, dof, loglikelihood

@testset "Poisson fits with 0/1 weights (#1598)" begin
    rng = MersenneTwister(1598)
    p, n = 4, 40
    Y = [rand(rng, Poisson(exp(0.6 + 0.3 * sin(t * s)))) for t in 1:p, s in 1:n]
    W = ones(p, n)
    W[1, 1:5] .= 0
    W[3, 11] = 0
    M = W .== 1
    fw = fit_gllvm(Y; family = Poisson(), K = 1, weights = W)
    fm = fit_gllvm(Y; family = Poisson(), K = 1, mask = M)

    # The same fit as the one with the weight-0 cells masked.
    @test loglikelihood(fw) ≈ loglikelihood(fm) rtol = 1e-8
    @test loglikelihood(fw) == fw.loglik
    @test aic(fw) == 2 * dof(fw) - 2 * fw.loglik
    @test aic(fw) ≈ aic(fm) rtol = 1e-8

    # nobs counts every observed cell; BIC counts the weight-1 cells.
    @test nobs(fw, Y) == p * n
    @test bic(fw, Y) == dof(fw) * log(count(M)) - 2 * fw.loglik
    @test bic(fw, Y) ≈ bic(fm, Y; mask = M) rtol = 1e-8
    @test bic(fw, Y) < bic(fw, nobs(fw, Y))
    err = @test_throws ArgumentError bic(fw)
    @test occursin("supply n or Y", err.value.msg)

    # Weights that are all 1 change nothing.
    f1 = fit_gllvm(Y; family = Poisson(), K = 1, weights = ones(p, n))
    f0 = fit_gllvm(Y; family = Poisson(), K = 1)
    @test loglikelihood(f1) ≈ loglikelihood(f0) rtol = 1e-8
    @test bic(f1, Y) ≈ bic(f0, Y) rtol = 1e-8

    # A cell that is missing or masked is not counted, whatever its weight.
    Ym = Matrix{Union{Missing, Int}}(Y)
    Ym[2, 20] = missing
    fwm = fit_gllvm(Ym; family = Poisson(), K = 1, weights = W)
    @test bic(fwm, Ym) == dof(fwm) * log(count(M) - 1) - 2 * fwm.loglik
    @test nobs(fwm, Ym) == p * n - 1

    # Another response size cannot be matched to the stored weights.
    @test_throws DimensionMismatch bic(fw, Y[:, 1:(n - 1)])
    @test_throws DimensionMismatch bic(fw, Y; mask = trues(p, n - 1))
    # A fit with 0/1 weights can be printed.
    @test occursin("AIC", sprint(show, MIME("text/plain"), fw))

    # Any other weight is refused, by every one of the four.
    for w in (2.0, 0.5)
        W2 = copy(W)
        W2[2, 2] = w
        f2 = fit_gllvm(Y; family = Poisson(), K = 1, weights = W2)
        @test isfinite(f2.loglik)
        for g in (loglikelihood, aic, bic, f -> bic(f, Y))
            e = @test_throws ArgumentError g(f2)
            @test occursin("weights other than 0 and 1", e.value.msg)
        end
    end
end

@testset "select_lv with 0/1 weights uses the same counts (#1598)" begin
    rng = MersenneTwister(15981)
    p, n = 4, 40
    Y = [rand(rng, Poisson(2.0)) for _ in 1:p, _ in 1:n]
    W = ones(p, n)
    W[:, 1:3] .= 0
    f = fit_gllvm(Y; family = Poisson(), K = 1, weights = W)
    sel = select_lv(Y; family = Poisson(), Kmax = 1, criterion = :bic, weights = W)
    @test sel.bic[1] ≈ bic(f, Y) rtol = 1e-6
    @test sel.aic[1] ≈ aic(f) rtol = 1e-6
    # Three of the 40 sites have only weight-0 cells, so they are not counted as sites.
    sites = select_lv(Y; family = Poisson(), Kmax = 1, criterion = :bic_sites, weights = W)
    @test sites.bic_sites[1] ≈ bic(f, n - 3) rtol = 1e-6
    # Other weights: no log-likelihood to compare, so the sweep stops with the refusal.
    W[1, 10] = 2.0
    @test_throws ArgumentError select_lv(Y; family = Poisson(), Kmax = 1, weights = W)
end
