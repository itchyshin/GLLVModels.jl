# Post-fit Laplace audit (Q-F25-1): warning only. The 9-node adaptive Gauss-Hermite marginal is
# evaluated at the fitted parameters; the Laplace loglik more than 2 units above it warns.
using GLLVModels, Test, Distributions, Random, Logging

_audit_binary(seed; lam = [6, -5, 8, 4, -6.0], n = 40) = begin
    rng = MersenneTwister(seed); z = randn(rng, n)
    [rand(rng) < 1 / (1 + exp(-(0.3 + lam[t] * z[s]))) ? 1 : 0 for t in eachindex(lam), s in 1:n]
end
_audit_msgs(f) = (lg = Test.TestLogger(min_level = Logging.Warn); r = with_logger(f, lg); (r, lg.logs))
_is_audit(l) = occursin("Gauss-Hermite", string(l.message))

@testset "Laplace audit: warn only (Q-F25-1)" begin
    @testset "near-separated binary data warns, fit unchanged" begin
        Y = _audit_binary(1)
        fit, logs = _audit_msgs(() -> fit_gllvm(Y; family = Binomial(), K = 1))
        audit = filter(_is_audit, logs)
        @test length(audit) == 1
        @test audit[1].level == Logging.Warn
        kw = Dict(audit[1].kwargs)
        @test kw[:gap] > 2
        @test kw[:gap] ≈ kw[:laplace_loglik] - kw[:quadrature_loglik]
        # nothing about the returned fit changes: same object as the bare Laplace fitter returns
        base = with_logger(NullLogger()) do
            GLLVModels._fit_binomial_gllvm_laplace(Y; K = 1)
        end
        @test fit.loglik == base.loglik
        @test fit.converged == base.converged
        @test fit.theta_packed == base.theta_packed
        @test fit.integration === nothing
        @test fit isa GLLVModels.BinomialFit
    end
    @testset "bootstrap refits do not repeat the warning" begin
        Y = _audit_binary(1)
        fit, _ = _audit_msgs(() -> fit_gllvm(Y; family = Binomial(), K = 1))
        _, logs = _audit_msgs(() -> confint(fit, Y; method = :bootstrap, n_boot = 4, seed = 1))
        @test !any(_is_audit, logs)
    end
    @testset "benign data and unsupported settings do not warn" begin
        rng = MersenneTwister(7); n = 60; z = randn(rng, n)
        Yb = [rand(rng) < 1 / (1 + exp(-(0.2 * t + 0.6 * z[s]))) ? 1 : 0 for t in 1:5, s in 1:n]
        _, logs = _audit_msgs(() -> fit_gllvm(Yb; family = Binomial(), K = 1))
        @test !any(_is_audit, logs)
        # K = 0: no latent block, no quadrature to compare with
        _, logs = _audit_msgs(() -> fit_gllvm(_audit_binary(1); family = Binomial(), K = 0))
        @test !any(_is_audit, logs)
        # Poisson with no gap above 2
        rng = MersenneTwister(2); lam = [1.5, -1.2, 1, 0.8, -1.5, 1.0]; zp = randn(rng, 30)
        Yp = [rand(rng, Poisson(exp(-1 + lam[t] * zp[s]))) for t in 1:6, s in 1:30]
        _, logs = _audit_msgs(() -> fit_gllvm(Yp; family = Poisson(), K = 1))
        @test !any(_is_audit, logs)
    end
    @testset "an aghq request does not run the audit" begin
        _, logs = _audit_msgs(() -> fit_gllvm(_audit_binary(1); family = Binomial(), K = 1, aghq = 9))
        @test !any(_is_audit, logs)
    end
    @testset "the audit never fails a fit" begin
        fit = (loglik = -10.0, β = zeros(2), Λ = ones(2, 1))
        # an error inside the quadrature, a non-finite value, a family without a problem: no warning, no throw
        for build in (() -> error("boom"), () -> nothing,
                      () -> (adapt = th -> nothing, objective = (th, c) -> NaN))
            _, logs = _audit_msgs(() -> GLLVModels._laplace_audit_warn(build, fit, "x"))
            @test isempty(logs)
        end
        # the Poisson problem through the same helper: an inflated Laplace value warns
        Yp = [1 0 2 3; 0 1 1 0]
        pf = with_logger(NullLogger()) do
            GLLVModels._fit_poisson_gllvm_laplace(Yp; K = 1)
        end
        inflated = (loglik = pf.loglik + 10, β = pf.β, Λ = pf.Λ)
        _, logs = _audit_msgs(() -> GLLVModels._laplace_audit_warn(
            () -> GLLVModels.aghq_poisson_problem(Yp, 1; k = 9), inflated, "fit_poisson_gllvm"))
        @test count(_is_audit, logs) == 1
    end
end
