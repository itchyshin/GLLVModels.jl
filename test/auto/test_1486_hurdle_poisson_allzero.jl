# Issue #1486: all-zero Hurdle-Poisson GLLVM warns and reports converged = false
# (matching #1422 Poisson behavior), while non-degenerate data still converges.
using Test, GLLVModels, Logging, Random, Distributions

@testset "#1486 Hurdle-Poisson all-zero matrix" begin
    Y0 = zeros(Int, 4, 25)
    for (label, run) in (
        ("fit_gllvm", () -> fit_gllvm(Y0; family = HurdlePoisson(), K = 1)),
        ("fit_hurdle_poisson_gllvm", () -> fit_hurdle_poisson_gllvm(Y0; K = 1)),
    )
        @testset "$label" begin
            fit = @test_logs (:warn, r"fit_hurdle_poisson_gllvm: species column\(s\) \[1, 2, 3, 4\]") match_mode = :any run()
            @test fit isa HurdlePoissonFit
            @test !fit.converged
            @test isfinite(fit.loglik)
            @test all(isfinite, fit.βz)
            @test all(isfinite, fit.βc)
            @test all(isfinite, fit.Λc)
        end
    end

    @testset "_warn_zero_columns = false still reports not converged" begin
        fq = fit_hurdle_poisson_gllvm(Y0; K = 1, _warn_zero_columns = false)
        @test fq isa HurdlePoissonFit
        @test !fq.converged
        @test isfinite(fq.loglik)
    end

    @testset "non-degenerate Hurdle-Poisson data still converges" begin
        rng = MersenneTwister(1486)
        p, K, n = 4, 1, 120
        βz = fill(0.6, p)
        βc = fill(log(4.0), p)
        Λc = [0.3, -0.25, 0.2, -0.3]
        Z = randn(rng, n)
        π = inv.(1 .+ exp.(-βz))
        Y = zeros(Int, p, n)
        for t in 1:p, s in 1:n
            if rand(rng) < π[t]
                μ = exp(βc[t] + Λc[t] * Z[s])
                k = rand(rng, Poisson(μ))
                while k == 0
                    k = rand(rng, Poisson(μ))
                end
                Y[t, s] = k
            end
        end
        @test all(t -> any(>(0), view(Y, t, :)), 1:p)
        logs, fit = Test.collect_test_logs(; min_level = Logging.Warn) do
            fit_hurdle_poisson_gllvm(Y; K = K)
        end
        @test isempty(filter(l -> occursin("no non-zero count", string(l.message)), logs))
        @test fit isa HurdlePoissonFit
        @test fit.converged
        @test isfinite(fit.loglik)
        @test all(isfinite, fit.βz)
        @test all(isfinite, fit.βc)
    end
end
