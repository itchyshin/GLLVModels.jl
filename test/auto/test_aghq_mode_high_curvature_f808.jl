using GLLVModels, Test, Random, LinearAlgebra, Logging

# The checked-mode adapters accepted a conditional mode only if max|∇ logjoint| <= 1e-7. The
# gradient is a difference of terms of the size of the site curvature, so in Float64 it stalls
# near eps * curvature: counts near 1e9 (a log-exposure offset of 18) leave 1e-7 to 3e-6 with the
# mode correct to the last bit. Every adaptation then failed. With an offset of 15 the Laplace
# start failed, the synthetic second start passed, and its abandoned point was returned as the
# AGHQ fit (logLik -410024 where the Laplace fit has -2750).
@testset "AGHQ conditional-mode check at high site curvature" begin
    G = GLLVModels
    quiet(f) = with_logger(f, NullLogger())
    p, n = 4, 60
    λ = [0.8, -0.5, 0.6, 0.4]; β = [1.0, 0.5, 1.5, 0.2]
    z = randn(Xoshiro(31), n)
    # deterministic counts at the model mean, with a small fixed perturbation
    counts(logexp) = [round(Int, exp(β[t] + λ[t] * z[s] + logexp) * (1 + 0.01 * sin(7t + 3s))) for t in 1:p, s in 1:n]

    @testset "Poisson, log exposure $e" for e in (15.0, 18.0, 20.0)
        Y = counts(e); off = fill(e, p, n)
        lap = quiet(() -> fit_poisson_gllvm(Y; K = 1, offset = off))
        q = G.aghq_poisson_problem(Y, 1; k = 5, offset = off)
        θ = vcat(lap.β, G.pack_lambda(lap.Λ))
        caches = q.adapt(θ)                      # threw "conditional mode failed" on main
        @test length(caches) == n
        @test all(c -> all(isfinite, c.mode) && isfinite(c.logjac), caches)
        fit = quiet(() -> fit_poisson_gllvm(Y; K = 1, aghq = 5, offset = off))
        # main: the run from the Laplace optimum was unusable (:adaptation_failed at pass 1)
        @test fit.integration.result.runs[1].usable
        @test fit.integration.result.runs[1].stop_reason !== :adaptation_failed
        # these sites are so informative that quadrature and Laplace agree closely
        @test isapprox(fit.loglik, lap.loglik; atol = 0.5)
        @test isapprox(fit.β, lap.β; atol = 1e-3)
    end

    @testset "the certificate itself" begin
        # steep quadratic: mode exact, gradient not representable below ~1e-7
        H = [3.0e9 1.0e9; 1.0e9 2.0e9]; m = [0.7, -1.3]
        logjoint = v -> -dot(v - m, H * (v - m)) / 2
        @test G._aghq_mode_step_negligible(logjoint, m)
        @test G._aghq_mode_step_negligible(logjoint, m .+ 1e-14)
        @test !G._aghq_mode_step_negligible(logjoint, m .+ 1e-9)     # a real miss is still a miss
        @test !G._aghq_mode_step_negligible(logjoint, [NaN, 0.0])
        @test !G._aghq_mode_step_negligible(v -> dot(v, v) / 2, [1.0e-20, 0.0])  # not a maximum
    end

    @testset "a mode that was not found is still refused" begin
        Y = counts(2.0); off = fill(2.0, p, n)
        q = G.aghq_poisson_problem(Y, 1; k = 5, offset = off, mode_maxiter = 1)
        @test_throws ErrorException q.adapt(vcat(β, G.pack_lambda(reshape(3 .* λ, p, 1))))
    end
end
