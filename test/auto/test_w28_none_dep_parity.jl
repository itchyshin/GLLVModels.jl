module W28NoneDepParityTests

using Test
using Random
using LinearAlgebra
using Distributions: Normal, Poisson
using GLLVModels

function check_argument(Y, fragment; kwargs...)
    err = try
        fit_dep_gllvm(Y; kwargs...)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test err isa ArgumentError && occursin(fragment, err.msg)
end

total_cov(f) = f.pars.Λ * f.pars.Λ' + f.pars.σ_eps^2 * I

@testset "Wave 28 standalone dep" begin
    Y = randn(Random.Xoshiro(28041), 2, 24)
    @testset "full rank and Gaussian options" begin
        # A short run makes the comparison sensitive to dropped starts or iteration limits.
        controls = (λ_init = [0.8 0.0; -0.25 0.6], σ_eps_init = 0.7, iterations = 3)
        ref = fit_gaussian_gllvm(Y; K = 2, controls...)
        for (family, link, hessian) in (("gaussian", "identity", "observed"),
                                        (:gaussian, :identity, :observed),
                                        (Normal(), IdentityLink(), :observed))
            fit = fit_dep_gllvm(Y; family, link, hessian, controls...)
            @test fit isa GllvmFit
            @test fit.model.K == fit.model.p == 2
            @test fit.n_iter == ref.n_iter
            @test fit.converged == ref.converged
            @test isfinite(fit.logLik)
            @test fit.logLik ≈ ref.logLik atol = 1e-10
            @test total_cov(fit) ≈ total_cov(ref) atol = 1e-10
            @test isposdef(Symmetric(total_cov(fit)))
            @test isempty(GLLVModels.coef(fit))
            @test GLLVModels.nobs(fit) == length(Y)
            @test GLLVModels.loglikelihood(fit) == fit.logLik
            compact = sprint(show, fit)
            @test startswith(compact, "GllvmFit(p=2, K=2, logLik=")
            @test occursin("NOT CONVERGED", compact) == !fit.converged
            @test !occursin('\n', compact)
        end
    end

    @testset "unsupported options and tiers" begin
        for family in ("poisson", :binomial, Poisson(), missing)
            check_argument(Y, "family"; family)
        end
        check_argument(Y, "identity"; link = :log)
        check_argument(Y, "observed"; hessian = "expected")
        for key in (:K, :num_lv, :rank, :d, :unique, :latent, :indep, :group, :groups)
            check_argument(Y, string(key); key => 2)
        end
        for key in (:K_W, :K_phy)
            for value in (1, -1, 0.0, missing)
                check_argument(Y, string(key); key => value)
            end
        end
        for key in (:has_diag, :has_phy_unique)
            for value in (true, 0, missing)
                check_argument(Y, string(key); key => value)
            end
        end
        check_argument(Y, "Σ_phy"; Σ_phy = I)
    end

    @testset "matrix and starting values" begin
        check_argument(zeros(0, 4), "Y")
        check_argument(zeros(2, 0), "Y")
        check_argument(zeros(2, 1), "n_sites")
        # Both 3 × 1 and 2 × 2 pack to length three.
        for bad in (ones(3, 1), ones(2, 1), ones(3), fill(NaN, 2, 2),
                    fill(Inf, 2, 2), fill(missing, 2, 2), fill("a", 2, 2))
            check_argument(Y, "λ_init"; λ_init = bad)
        end
        for bad in (0.0, -1.0, NaN, Inf, -Inf, missing, "1")
            check_argument(Y, "σ_eps_init"; σ_eps_init = bad)
        end
        bad = copy(Y)
        bad[2, 3] = Inf
        check_argument(bad, "Y[2, 3]"; family = :gaussian)
        mask = trues(size(Y))
        mask[2, :] .= false
        check_argument(Y, "trait 2"; mask)
        @test_throws DimensionMismatch fit_dep_gllvm(Y; mask = trues(2, 3))
    end
end

end
