# Issue #1475: a Binomial fit made with trial counts `N` keeps them, and every post-fit call
# that is given no `N` uses them. Before, those calls assumed one trial per cell, so getLV
# returned scores of another model without a word and predict refused the fit's own data.
# Ruling of 23 December 2026: calls on another number of sites still work.
using GLLVModels, Test, Random, Distributions, LinearAlgebra

function _trials_data(rng, p, n, N)
    Λ = reshape(collect(range(0.9, -0.7; length = p)), p, 1)
    β = collect(range(-0.4, 0.5; length = p))
    η = β .+ Λ * randn(rng, 1, n)
    return [rand(rng, Binomial(N[t, s], 1 / (1 + exp(-η[t, s])))) for t in 1:p, s in 1:n]
end

@testset "Binomial post-fit calls use the trial counts of the fit (#1475)" begin
    p, n = 4, 40
    Nvar = [5 + (t + 2s) % 7 for t in 1:p, s in 1:n]         # differ between sites
    Ncon = repeat([10, 4, 7, 12], 1, n)                       # one count per trait
    keep = 1:25

    @testset "$name" for (name, fitter) in (("Laplace", fit_binomial_gllvm),
                                            ("variational", fit_binomial_gllvm_va))
        Y = _trials_data(MersenneTwister(1475), p, n, Nvar)
        fit = fitter(Y; K = 1, N = Nvar)
        @test fit.trials == Nvar
        ones_scores = getLV(fit, min.(Y, 1); N = ones(Int, p, n))
        @test getLV(fit, Y) == getLV(fit, Y; N = Nvar)
        @test !isapprox(getLV(fit, Y), ones_scores; atol = 0.05)
        for type in (:link, :response)
            @test predict(fit, Y; type) == predict(fit, Y; type, N = Nvar)
        end
        @test residuals(fit, Y; type = :pearson) == residuals(fit, Y; type = :pearson, N = Nvar)
        @test residuals(fit, Y; rng = MersenneTwister(3)) ==
              residuals(fit, Y; N = Nvar, rng = MersenneTwister(3))
        @test simulate(fit, n; rng = MersenneTwister(4)) ==
              simulate(fit, n; N = Nvar, rng = MersenneTwister(4))
        @test latent_score_sd(fit, Y) == latent_score_sd(fit, Y; N = Nvar)
        @test link_residual(fit, Y) == link_residual(fit, Y; N = Nvar)
        @test sigma_y_site(fit, Y) == sigma_y_site(fit, Y; N = Nvar)
        @test ordination(fit, Y).sites == ordination(fit, Y; N = Nvar).sites
        ua = ordination_uncertainty(fit, Y; n_boot = 5, rng = MersenneTwister(5))
        ub = ordination_uncertainty(fit, Y; n_boot = 5, rng = MersenneTwister(5), N = Nvar)
        @test ua.scores == ub.scores && ua.se == ub.se

        # Fewer sites: accepted with the matching N. The counts of these sites cannot be
        # known when they differ between sites, so without N the call asks for them.
        sub = getLV(fit, Y[:, keep]; N = Nvar[:, keep], rotate = false)
        @test sub ≈ getLV(fit, Y; rotate = false)[keep, :] atol = 1e-8
        @test_throws r"Pass them as `N`" getLV(fit, Y[:, keep])
        @test_throws r"Pass them as `N`" predict(fit, Y[:, keep])
        @test_throws r"Pass them as `N`" simulate(fit, 25)
        @test_throws DimensionMismatch getLV(fit, Y; N = Nvar[:, keep])
    end

    @testset "one count per trait carries over to any number of sites" begin
        Y = _trials_data(MersenneTwister(7), p, n, Ncon)
        fit = fit_binomial_gllvm(Y; K = 1, N = Ncon)
        @test getLV(fit, Y[:, keep]) == getLV(fit, Y[:, keep]; N = Ncon[:, keep])
        @test getLV(fit, Y[:, keep]; rotate = false) ≈ getLV(fit, Y; rotate = false)[keep, :] atol = 1e-8
        @test predict(fit, Y[:, keep]) == predict(fit, Y[:, keep]; N = Ncon[:, keep])
        Ynew = _trials_data(MersenneTwister(8), p, 55, repeat(Ncon[:, 1], 1, 55))
        @test size(getLV(fit, Ynew)) == (55, 1)
        @test all(simulate(fit, 55; rng = MersenneTwister(9)) .<= Ncon[:, 1])
    end

    @testset "one trial per cell: any number of sites, as before" begin
        Y = _trials_data(MersenneTwister(11), p, 80, ones(Int, p, 80))
        fit = fit_binomial_gllvm(Y; K = 1)
        @test fit.trials == ones(Int, p, 80)
        @test getLV(fit, Y[:, keep]; rotate = false) ≈ getLV(fit, Y; rotate = false)[keep, :] atol = 1e-8
        @test size(predict(fit, Y[:, keep])) == (p, 25)
        @test all(in((0, 1)), simulate(fit, 100; rng = MersenneTwister(2)))
    end

    @testset "intervals" begin
        Y = _trials_data(MersenneTwister(21), p, n, Nvar)
        fit = fit_binomial_gllvm(Y; K = 1, N = Nvar)
        a = confint(fit, Y); b = confint(fit, Y; N = Nvar)
        @test isequal(a.lower, b.lower) && isequal(a.upper, b.upper)
        X = reshape(randn(MersenneTwister(2), n), n, 1)
        fx = fit_binomial_gllvm(Y; K = 1, N = Nvar, X_lv = X)
        a = confint_lv_effects(fx, Y, X); b = confint_lv_effects(fx, Y, X; N = Nvar)
        @test isequal(a.lower, b.lower) && isequal(a.upper, b.upper)
    end

    @testset "a fit that holds no trials is read as one trial per cell" begin
        bare = BinomialFit(zeros(2), ones(2, 1), LogitLink(), -1.0, true, 1)
        @test bare.trials === nothing
        @test all(in((0, 1)), simulate(bare, 6; rng = MersenneTwister(1)))
        @test_throws r"one trial per cell is assumed" predict(bare, [0 1; 3 0])
    end

    @testset "AGHQ fits keep them with their data" begin
        Y = _trials_data(MersenneTwister(31), 3, 12, fill(6, 3, 12))
        fit = fit_binomial_gllvm(Y; K = 1, N = fill(6, 3, 12), aghq = 5)
        @test fit.trials === nothing
        a = ordination_uncertainty(fit, Y; n_boot = 3, rng = MersenneTwister(1))
        b = ordination_uncertainty(fit, Y; n_boot = 3, rng = MersenneTwister(1), N = fill(6, 3, 12))
        @test a.scores == b.scores && a.scores == getLV(fit, Y)
    end
end
