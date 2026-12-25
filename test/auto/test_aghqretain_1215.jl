using GLLVModels, Test, Logging, Random, Distributions
# Rule 2 of aghq_outer.jl (_aghq_failure_stop): an AGHQ run that moved and then stopped on
# :adaptation_failed or :optimizer_failed before converging is discarded for a converged
# Laplace fit. Applied to the NB2 and Poisson fitters (rows Q-F8-2 and its Poisson addition).
const _AR_G = GLLVModels
const _AR_FAIL = (:adaptation_failed, :optimizer_failed)

@testset "aghqretain 1215: NB2 moved-then-failed run retains Laplace" begin
    rtrue = 0.005; rng = Xoshiro(1); p, n = 4, 60
    z = randn(rng, n); lam = [0.8, -0.5, 0.6, 0.3]
    eta = [3.0, 2.5, 3.5, 2.0] .+ lam * transpose(z)
    Y = [rand(rng, NegativeBinomial(rtrue, rtrue / (rtrue + exp(eta[t, s])))) for t in 1:p, s in 1:n]
    Y[4, :] .= 0; Y[4, 1] = 100000
    fl = with_logger(NullLogger()) do
        _AR_G.fit_nb_gllvm_grouped(Y; K = 1, group = collect(1:p))
    end
    fa = @test_logs (:warn, r"stopped on a failure before converging") match_mode = :any _AR_G.fit_nb_gllvm_grouped_aghq(Y; K = 1, aghq = 5)
    @test fa.integration.actual === :laplace
    @test fa.integration.reason in _AR_FAIL
    @test fa.integration.result.selected.parameter_shift > 0
    @test fa.converged == fl.converged
    @test fa.loglik == fl.loglik
end

@testset "aghqretain 1215: which runs the rule discards" begin
    stop = _AR_G._aghq_failure_stop
    for reason in _AR_FAIL
        @test stop((converged = false, stop_reason = reason, parameter_shift = 0.1))
        @test !stop((converged = true, stop_reason = reason, parameter_shift = 0.1))
    end
    for reason in (:warm_start_stagnation, :objective_stagnation, :no_merit_descent)
        @test !stop((converged = false, stop_reason = reason, parameter_shift = 0.1))
    end
end

# With a log-exposure offset of 15 the AGHQ run used to move and then fail, and the fit
# returned was -4.78e6 against -2715 for Laplace. The present AGHQ driver no longer moves on
# these data, and no other Poisson case that moves and then fails was found (36 data sets,
# offsets 12 to 17), so this checks what the user gets: the Laplace fit.
@testset "aghqretain 1215: Poisson fit with a large offset keeps the Laplace fit" begin
    rng = MersenneTwister(31); p, n = 4, 60
    z = randn(rng, n); lam = [0.8, -0.5, 0.6, 0.4]; b = [1.0, 0.5, 1.5, 0.2]
    eta = b .+ lam * transpose(z)
    [rand(rng, Poisson(exp(eta[i, s]))) for i in 1:p, s in 1:n]   # keep the random stream of the source fixture
    Y = [rand(rng, Poisson(exp(eta[i, s] + 15))) for i in 1:p, s in 1:n]
    off = fill(15.0, p, n)
    fl = with_logger(NullLogger()) do
        fit_poisson_gllvm(Y; K = 1, offset = off)
    end
    fa = @test_logs (:warn, r"retained Laplace") match_mode = :any fit_poisson_gllvm(Y; K = 1, aghq = 5, offset = off)
    @test fa.integration.actual === :laplace
    @test fa.converged == fl.converged
    @test fa.loglik == fl.loglik
end
