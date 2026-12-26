# An NB2 size at the upper boundary (r > 1e6, the Poisson limit) is flagged in the covariate-route
# fitters that only flagged nothing: converged = false and one warning naming r, numbers kept.
# fit_gllvm_cov already flags the lower end (`r:boundary`). Poisson data fitted as NB: on main
# `fit_constrained_gllvm` returned r = 3.5e10 with converged = true.
using Test, GLLVModels, Distributions, Random

function _nbedge_data(seed, p, n)
    Random.seed!(seed)
    η = 1.0 .+ 0.2 .* randn(p, 1) .+ 0.4 .* randn(1, n)
    return [rand(Poisson(exp(η[i, j]))) for i in 1:p, j in 1:n], randn(n, 2)
end

@testset "NB2 size at the upper boundary is not converged" begin
    @testset "helper" begin
        v = GLLVModels._cov_disp_upper_verdict
        @test_logs (:warn, r"NB2 size r ended at 2.0e7") !v(true, NegativeBinomial(), 2e7; caller = "t")
        @test_logs v(true, NegativeBinomial(), 20.0; caller = "t")
        @test_logs !v(false, NegativeBinomial(), 2e7; caller = "t")        # already false: no second warning
        @test_logs v(true, Gamma(), 2e7; caller = "t")                     # Gamma upper end is identified
        @test_logs v(true, Poisson(), NaN; caller = "t")
    end

    @testset "fit_constrained_gllvm" begin
        Y, X = _nbedge_data(5, 8, 100)
        fit = @test_logs (:warn, r"fit_constrained_gllvm: the NB2 size r ended at") fit_constrained_gllvm(
            Y; family = NegativeBinomial(), X = X, K = 2)
        @test fit.dispersion > 1e6
        @test !fit.converged
        @test isfinite(fit.loglik)                                          # numbers are kept
        Y, X = _nbedge_data(4, 6, 60)                                       # finite r: unchanged
        fit = @test_logs fit_constrained_gllvm(Y; family = NegativeBinomial(), X = X, K = 1)
        @test fit.dispersion < 1e6
        @test fit.converged
    end
end
