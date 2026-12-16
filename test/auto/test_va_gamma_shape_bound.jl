using GLLVModels, Test, Logging

# `fit_gamma_gllvm_va` and `fit_delta_gamma_gllvm_va` clamp `log α` to [log 1e-3, log 1e3]
# inside the objective, so the objective is exactly flat in `log α` beyond the bound and the
# gradient test passes there. On data with a relative spread of about half a percent the fit
# came back with α = 1000 and `converged = true` (the Laplace fit of the same data: α = 71723,
# log-likelihood 522.0 against an ELBO of 283.8). Such a fit is now `converged = false`,
# with a warning.

# RNG-free positive data with relative spread `cv` around a per-trait mean.
_vsb_data(p, n, cv) = [exp(0.3 * t) * (1 + cv * sin(3.0 * t + 1.7 * i) + cv * cos(0.9 * t * i))
                       for t in 1:p, i in 1:n]

@testset "Gamma / delta-Gamma VA: a shape at its bound is not converged" begin
    @testset "the verdict helper" begin
        lo, hi = log(1e-3), log(1e3)
        v(conv, x) = GLLVModels._va_shape_bound_verdict(conv, x, lo, hi; caller = "test")
        @test v(true, 0.0) === true
        @test v(false, 0.0) === false
        @test v(true, hi - 0.1) === true
        @test v(true, lo + 0.1) === true
        @test (@test_logs (:warn, r"upper bound \(1000\.0\)") v(true, hi)) === false
        @test (@test_logs (:warn, r"upper bound") v(true, hi + 5.0)) === false
        @test (@test_logs (:warn, r"lower bound \(0\.001\)") v(true, lo - 2.0)) === false
        @test (@test_logs v(false, hi + 5.0)) === false          # already not converged: no message
    end

    @testset "fit_gamma_gllvm_va" begin
        Y = _vsb_data(4, 40, 0.005)
        fit = @test_logs (:warn, r"fit_gamma_gllvm_va: the shape ended at its upper bound") match_mode = :any fit_gamma_gllvm_va(Y; K = 1)
        @test fit.α ≈ 1e3 rtol = 1e-9
        @test fit.converged == false
        @test isfinite(fit.loglik)
        # the estimates themselves are the ones from before (main a88b78d8f, Julia 1.12.6)
        @test fit.loglik ≈ 283.76131437067306 rtol = 1e-6
        @test fit.β[1] ≈ 0.29981439625767253 rtol = 1e-6

        # ordinary spread: unchanged, converged, no message
        Y2 = _vsb_data(4, 40, 0.3)
        fit2 = @test_logs min_level = Logging.Warn fit_gamma_gllvm_va(Y2; K = 1)
        @test fit2.converged
        @test fit2.α ≈ 17.25120774215191 rtol = 1e-5
        @test fit2.loglik ≈ -136.80932364324758 rtol = 1e-7
    end

    @testset "fit_delta_gamma_gllvm_va" begin
        Y = _vsb_data(4, 40, 0.005)
        Y[1, 1:3:end] .= 0.0; Y[3, 2:5:end] .= 0.0
        fit = @test_logs (:warn, r"fit_delta_gamma_gllvm_va: the shape ended at its upper bound") match_mode = :any fit_delta_gamma_gllvm_va(Y; K = 1)
        @test fit.α ≈ 1e3 rtol = 1e-9
        @test fit.converged == false
        @test fit.loglik ≈ 193.76920314152878 rtol = 1e-6

        Y2 = _vsb_data(4, 40, 0.3)
        Y2[1, 1:3:end] .= 0.0; Y2[3, 2:5:end] .= 0.0
        fit2 = @test_logs min_level = Logging.Warn fit_delta_gamma_gllvm_va(Y2; K = 1)
        @test fit2.converged
        @test fit2.α ≈ 17.57748160309531 rtol = 1e-5
        @test fit2.loglik ≈ -168.3454802617778 rtol = 1e-7
    end
end
