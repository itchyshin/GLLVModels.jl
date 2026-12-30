# gllvmTMB calls a Gamma fit with a shape of 1e8 or more a boundary fit, not converged
# (`phi_gamma_ceiling_thresh = 1e8`). The data have shapes between 1e8 and 1e12, which were
# reported as converged before.
using Test, GLLVModels, TOML

@testset "Gamma shape limit 1e8, as gllvmTMB" begin
    @testset "the rule" begin
        f = GLLVModels._gamma_shape_limit_verdict
        @test @test_logs f(true, "f", [2.0, 9.99e7])
        @test !(@test_logs (:warn, r"group\(s\) \[2\]") f(true, "f", [2.0, 1e8]))
        # a fit that is already not converged gets no second warning
        @test !(@test_logs f(false, "f", [2.0, 1e9]))
    end

    # Fixed near-deterministic values: relative errors of about 3e-5 give a shape near 2e9.
    p, n = 4, 60
    β = [0.5, 1.0, 1.5, 0.8]
    λ = [0.5, -0.4, 0.3, 0.6]
    z = [sin(1.7s) for s in 1:n]
    Y = [exp(β[t] + λ[t] * z[s]) * (1 + 3e-5 * sin(12.9898s + 78.233t)) for t in 1:p, s in 1:n]

    @testset "shared shape" begin
        fit = @test_logs (:warn, r"at or above") match_mode = :any fit_gamma_gllvm(Y; K = 1)
        @test 1e8 <= fit.α < 1e12
        @test !fit.converged
        @test isfinite(fit.loglik)
    end

    # On data like these the grouped fitters already stopped short of a maximum, so the grouped
    # routes are tested on stored data where they reported convergence before.
    fixture = TOML.parsefile(joinpath(@__DIR__, "..", "fixtures", "gamma_beta_upper_boundary.toml"))

    @testset "one shape per trait" begin
        fx = TOML.parsefile(joinpath(@__DIR__, "..", "fixtures", "usairpollution_gamma.toml"))
        Yu = reshape(Float64.(fx["Y_column_major"]), fx["p"], fx["n"])
        fit = @test_logs (:warn, r"at or above") match_mode = :any fit_gamma_gllvm_grouped(
            Yu; K = fx["K"])
        @test maximum(fit.α) >= 1e8
        @test !fit.converged
    end

    @testset "covariates" begin
        c = fixture["gamma_huge_cov"]
        dims = (fixture["p"], fixture["n"])
        Yc = reshape(Float64.(c["Y_column_major"]), dims)
        Xc = reshape(Float64.(c["X_column_major"]), dims..., fixture["q"])
        fit = @test_logs (:warn, r"at or above") match_mode = :any fit_gamma_gllvm_grouped_cov(
            Yc; X = Xc, K = fixture["K"], group = Int.(c["group"]))
        @test maximum(fit.α) >= 1e8
        @test !fit.converged
    end

    @testset "a large shape below the limit only warns" begin
        # K = 0 and relative errors of about 1e-3, so the shape is near 2e6.
        Yw = [exp(β[t]) * (1 + 1e-3 * sin(12.9898s + 78.233t)) for t in 1:p, s in 1:n]
        fit = @test_logs (:warn, r"converged is not affected") match_mode = :any fit_gamma_gllvm_grouped(
            Yw; K = 0)
        @test 1e5 < maximum(fit.α) < 1e8
        @test fit.converged
    end

end
