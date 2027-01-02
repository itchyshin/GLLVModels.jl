using Test
using GLLVModels
using ForwardDiff: derivative
using SpecialFunctions: loggamma

@testset "Generalized gamma near the lognormal limit" begin
    # Direct Prentice formula with enough precision to resolve both subtractions.
    function reference_logpdf(y, μ, σ, q)
        y, μ, σ, q = BigFloat.((y, μ, σ, q))
        k = inv(q^2)
        location = log(μ) - loggamma(k + σ / q) + loggamma(k) + log(k) * σ / q
        w = q * (log(y) - location) / σ
        return Float64(log(abs(q)) - log(σ * y) + k * (log(k) + w - exp(w)) - loggamma(k))
    end

    for (y, μ, σ) in ((1.3, 2.0, 0.5), (0.2, 0.4, 1.1), (10.0, 2.0, 0.1))
        for q in (-0.18, -1e-3, -2e-8, -1e-10, 1e-10, 2e-8, 1e-3, 0.18)
            @test gengamma_logpdf(y, μ, σ, q) ≈ reference_logpdf(y, μ, σ, q) atol=1e-11 rtol=0
        end
    end
    logdensity(q) = gengamma_logpdf(1.3, 2.0, 0.5, q)
    expected_score = (reference_logpdf(1.3, 2.0, 0.5, 1e-5) -
                      reference_logpdf(1.3, 2.0, 0.5, -1e-5)) / 2e-5
    @test derivative(logdensity, 0.0) ≈ expected_score atol=1e-9 rtol=0
    @test logdensity(0.0) ≈ (reference_logpdf(1.3, 2.0, 0.5, 1e-6) +
                            reference_logpdf(1.3, 2.0, 0.5, -1e-6)) / 2 atol=1e-12
    @test gengamma_logpdf(1.3f0, 2.0f0, 0.5f0, 1f-5) isa Float32
end

@testset "Independent generalized gamma restarts" begin
    y = [0.921049501937198, 0.9349171812680643, 1.0398565603321959,
         1.083391066693293, 1.0551693259567327, 0.7891306512784311,
         0.9553688404999746, 1.0118539572359813, 1.0569226191844172,
         0.9083755532557551, 0.8242311547031073, 0.9504872687983699,
         0.9303289573252831, 0.7277519213888034, 0.9891776071052977,
         0.9817186417279951, 0.9588337134401345, 0.9476071329504139]
    Y = reshape(y, 1, :)

    fit = fit_gengamma_independent(Y; n_init=3)
    @test fit.converged
    # Base R: optimize in log-location, log-scale and Q with a dgamma density
    # and the log Jacobian of exp(Q * (log(y) - location) / sigma).
    @test fit.loglik ≈ 18.85417415660857 atol=1e-8 rtol=0
    @test only(fit.β) ≈ -0.053028368 atol=1e-6 rtol=0
    @test only(fit.σ) ≈ 0.06970818 atol=1e-6 rtol=0
    @test only(fit.Q) ≈ 1.31249447 atol=1e-5 rtol=0

    single = fit_gengamma_independent(Y)
    explicit = fit_gengamma_independent(Y; n_init=1)
    @test (single.loglik, single.converged, single.iterations) ==
          (explicit.loglik, explicit.converged, explicit.iterations)
    @test single.β == explicit.β && single.σ == explicit.σ && single.Q == explicit.Q
    @test fit.loglik >= single.loglik - 1e-10
    @test fit.loglik ≈ gengamma_independent_loglik(Y, fit.β, fit.σ, fit.Q) atol=1e-12

    Y_pair = vcat(Y, 1 ./ Y)
    paired = fit_gengamma_independent(Y_pair; n_init=5, link=InverseLink())
    @test paired.converged
    @test paired.loglik ≈ 2 * fit.loglik + 2 * sum(log, Y) atol=1e-8 rtol=0
    @test paired.Q ≈ [only(fit.Q), -only(fit.Q)] atol=1e-5
    @test paired.σ ≈ fill(only(fit.σ), 2) atol=1e-6
    @test paired.loglik ≈ gengamma_independent_loglik(
        Y_pair, paired.β, paired.σ, paired.Q; link=InverseLink()) atol=1e-12

    exhausted = fit_gengamma_independent(Y; n_init=3, iterations=0)
    @test !exhausted.converged
    @test isfinite(exhausted.loglik)
    @test exhausted.iterations == 0
    @test_throws ArgumentError fit_gengamma_independent(Y; n_init=0)
    @test_throws ArgumentError fit_gengamma_independent(Y; n_init=-1)
end

@testset "Restarts improve a fixed-budget generalized gamma fit" begin
    y = [1.3699767287511384, 8.454772897126613, 7.5907554599666245,
         0.684843733877554, 78.40975037092323, 1.7358831040760863,
         11430.568136245338, 1.9132671881978547, 1.1114626067164313,
         2.21420964000246, 3.1809494751497582, 5.601930849870791]
    Y = reshape(y, 1, :)
    single = fit_gengamma_independent(Y; iterations=8)
    multi = fit_gengamma_independent(Y; iterations=8, n_init=3)
    @test multi.loglik > single.loglik + 0.5
    @test !multi.converged
    @test multi.iterations <= 8
    @test multi.loglik ≈ gengamma_independent_loglik(Y, multi.β, multi.σ, multi.Q) atol=1e-12
end
