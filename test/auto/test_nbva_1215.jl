using Test
using GLLVModels
using TOML

# fit_nb_gllvm_va uses the shared-r dispersion verdict of fit_nb_gllvm: a fitted r above 1e6
# (the Poisson limit) warns, and r below 1e-6 sets converged = false. On origin/main the VA fit
# of Poisson data ended at r = 1.8e7, converged = true, with no message.
@testset "fit_nb_gllvm_va: shared-r dispersion verdict" begin
    GM = GLLVModels
    fixture = TOML.parsefile(joinpath(@__DIR__, "..", "fixtures", "nb_shared_r_boundary.toml"))
    p, n, K = fixture["p"], fixture["n"], fixture["K"]
    Y = reshape(Int64.(fixture["Y_column_major"]), p, n)
    fit = GM.fit_nb_gllvm_va(Y; K = K)
    @test fit.r > 1e6      # the Poisson limit is reached on this fixture
    @test_logs (:warn, r"Poisson limit") match_mode = :any GM.fit_nb_gllvm_va(Y; K = K)
    @test !(fit.converged && GM._nb_shared_r_lower(fit.r))
    @test isfinite(fit.loglik)
    @testset "a healthy NB fit is silent and keeps its verdict" begin
        Yh = [round(Int, 4.0 * (1 + 0.5 * sin(0.7 * t + 1.3 * i)) * (1 + 0.6 * cos(2.9 * i * t))) for t in 1:5, i in 1:60]
        fh = @test_logs min_level = Base.CoreLogging.Warn GM.fit_nb_gllvm_va(Yh; K = 1)
        @test 1e-6 < fh.r < 1e6
        @test isfinite(fh.loglik)
    end
end
