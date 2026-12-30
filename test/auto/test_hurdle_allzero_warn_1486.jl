# #1486: a species with no non-zero count gives a warning in the Hurdle-Poisson fit, as in the
# Poisson and ZIP fits. In a hurdle fit only the presence intercept runs off; the count
# intercept does not enter the likelihood and stays at its start value, so the hurdle warning
# has its own sentence. Bootstrap refits do not warn. No number changes. The fit is reported as not
# converged (#1466); a bootstrap refit is not.
using Test, GLLVModels, Logging, Random

@testset "#1486 Hurdle-Poisson all-zero warning" begin
    G = GLLVModels
    # a new logger per call, so `maxlog` never hides the first warning of `f`
    warns(f) = [string(l.message) for l in Test.collect_test_logs(f; min_level = Logging.Warn)[1]
                if occursin("no non-zero count", string(l.message))]
    rng = MersenneTwister(1486)
    Y = [rand(rng) < 0.4 ? 0 : rand(rng, 1:5) for _ in 1:4, _ in 1:60]
    Yz = copy(Y); Yz[2, :] .= 0

    Y0 = zeros(Int, 4, 25)
    fit = @test_logs (:warn, r"fit_hurdle_poisson_gllvm.*species column") match_mode = :any fit_gllvm(
        Y0; family = HurdlePoisson(), K = 1)
    @test fit isa HurdlePoissonFit

    local fz
    w = warns(() -> (fz = fit_hurdle_poisson_gllvm(Yz; K = 1)))
    @test length(w) == 1
    @test occursin("fit_hurdle_poisson_gllvm: species column(s) [2]", only(w))
    @test occursin("presence intercept", only(w))
    @test occursin("count intercept stays at its start value", only(w))
    # what the sentence says is what the fit holds: start values are logit(0.5/61) and 0
    @test fz.βz[2] < log(0.5 / 60.5) - 1
    @test fz.βc[2] == 0.0
    # reported as not converged, with its numbers kept (#1466)
    @test !fz.converged && isfinite(fz.loglik)
    @test occursin("the fit is reported as not converged", only(w))
    @test fit_hurdle_poisson_gllvm(Y; K = 1).converged
    # the other fitters keep their sentence
    wp = only(warns(() -> fit_poisson_gllvm(Yz; K = 1)))
    @test occursin("the intercept of such a species has no finite", wp) && !occursin("presence", wp)

    # no warning when every species has a non-zero count; the switch changes no number
    @test isempty(warns(() -> fit_hurdle_poisson_gllvm(Y; K = 1)))
    local fq
    @test isempty(warns(() -> (fq = fit_hurdle_poisson_gllvm(Yz; K = 1, _warn_zero_columns = false))))
    @test fq.converged
    @test fq.loglik == fz.loglik && fq.βz == fz.βz && fq.βc == fz.βc && fq.Λc == fz.Λc

    # a rare species: a bootstrap draw can lose its only presence, and the refit stays quiet
    Yr = copy(Yz); Yr[2, 7] = 2
    local fr
    @test isempty(warns(() -> (fr = fit_hurdle_poisson_gllvm(Yr; K = 1))))
    @test isempty(warns(() -> G._family_ci(fr, Yr).refit(Yz)))
    @test G._family_ci(fr, Yr).refit(Yz).converged
    @test isempty(warns(() -> confint(fr, Yr; method = :bootstrap, n_boot = 12, seed = 1)))
end
