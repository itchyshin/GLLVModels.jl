# `disp_group::Symbol` on fit_studentt_gllvm (2026-08-28) — per-trait scale σ,
# matching gllvmTMB's per-trait `log_sigma_student` (gllvmTMB.cpp:1184, length
# n_traits). `:shared` (default) stays bit-identical to the pre-existing
# single-scalar-dispersion fitter; `:species` is new. Degrees of freedom `ν`
# stays a single shared scalar under BOTH modes — per-trait `ν` is a further
# step (out of scope here); see
# docs/dev-log/decisions/2026-08-28-studentt-parameterisation.md and
# docs/dev-log/decisions/2026-08-28-per-trait-dispersion-synthesis.md. Mirrors
# the delta fitters' `disp_group` precedent (test_delta_disp_group.jl,
# commit 15388b46).
#
# Seeds 710-715 — fresh, outside test_studentt.jl's 701-709 and
# test_delta_disp_group.jl's 180-186.

using GLLVModels, Test, Random, Distributions, Statistics

@testset "Student-t family: disp_group mode (:shared / :species)" begin

    @testset ":shared ≡ omitted — bit-identical (compat safety net)" begin
        Random.seed!(710)
        p, K, n = 5, 1, 100
        Y = randn(p, n)

        f_omit = fit_studentt_gllvm(Y; K = K, nu = 4.0)
        f_shared = fit_studentt_gllvm(Y; K = K, nu = 4.0, disp_group = :shared)
        @test f_omit.disp_group == :shared
        @test f_shared.disp_group == :shared
        @test f_omit.loglik == f_shared.loglik
        @test f_omit.β == f_shared.β
        @test f_omit.Λ == f_shared.Λ
        @test f_omit.σ == f_shared.σ
        @test f_omit.σ isa Float64
    end

    @testset "invalid disp_group throws ArgumentError" begin
        Random.seed!(711)
        p, K, n = 4, 1, 40
        Y = randn(p, n)
        @test_throws ArgumentError fit_studentt_gllvm(Y; K = K, disp_group = :bogus)
    end

    @testset ":species recovers per-trait dispersion" begin
        Random.seed!(712)
        p, K, n = 8, 1, 150
        β_true = 0.4 .* randn(p)
        Λ_true = 0.3 .* randn(p, K)
        σ_true = 0.3 .+ 0.7 .* rand(p)     # genuinely different per-trait scales
        ν_true = 5.0
        Z = randn(K, n)
        η = β_true .+ Λ_true * Z
        Y = zeros(p, n)
        for t in 1:p, s in 1:n
            Y[t, s] = η[t, s] + σ_true[t] * rand(TDist(ν_true))
        end

        f = fit_studentt_gllvm(Y; K = K, nu = ν_true, disp_group = :species, iterations = 400)
        @test f isa GLLVModels.StudentTFit
        @test f.disp_group == :species
        @test f.σ isa Vector{Float64}
        @test length(f.σ) == p
        @test f.converged
        @test isfinite(f.loglik)
        @test cor(f.σ, σ_true) > 0.5
    end

    @testset ":species logLik >= :shared logLik (nesting)" begin
        Random.seed!(713)
        p, K, n = 5, 1, 120
        β_true = 0.3 .* randn(p)
        Λ_true = 0.3 .* randn(p, K)
        σ_true = 0.3 .+ 0.5 .* rand(p)
        ν_true = 6.0
        Z = randn(K, n)
        η = β_true .+ Λ_true * Z
        Y = zeros(p, n)
        for t in 1:p, s in 1:n
            Y[t, s] = η[t, s] + σ_true[t] * rand(TDist(ν_true))
        end

        f_shared = fit_studentt_gllvm(Y; K = K, nu = ν_true, disp_group = :shared, iterations = 400)
        f_species = fit_studentt_gllvm(Y; K = K, nu = ν_true, disp_group = :species, iterations = 400)
        @test f_shared.converged
        @test f_species.converged
        # :shared is the :species model with all p scales tied — a constrained
        # special case, so the (better-optimised) :species logLik should not be
        # meaningfully below the :shared logLik. Small negative slack tolerates
        # optimiser noise (LBFGS + finite-difference gradient on two different
        # objective shapes), not a systematic ordering violation.
        @test f_species.loglik >= f_shared.loglik - 1e-3
    end

    @testset "composition with hessian = :fisher" begin
        Random.seed!(714)
        p, K, n = 5, 1, 100
        β_true = 0.3 .* randn(p)
        Λ_true = 0.3 .* randn(p, K)
        σ_true = 0.3 .+ 0.4 .* rand(p)
        ν_true = 5.0
        Z = randn(K, n)
        η = β_true .+ Λ_true * Z
        Y = zeros(p, n)
        for t in 1:p, s in 1:n
            Y[t, s] = η[t, s] + σ_true[t] * rand(TDist(ν_true))
        end

        f = fit_studentt_gllvm(Y; K = K, nu = ν_true, disp_group = :species,
                               hessian = :fisher, iterations = 400)
        @test f isa GLLVModels.StudentTFit
        @test f.hessian == :fisher
        @test f.disp_group == :species
        @test f.σ isa Vector{Float64}
        @test length(f.σ) == p
        # Moved on purpose (decision Q-F27-6): this :fisher fit stops with sigma[1] = 0.015
        # (:observed gives 0.512) where the surrogate is not finite next to the estimate,
        # so it is now reported as not converged. The numbers are still returned.
        @test !f.converged
        @test isfinite(f.loglik)
    end

    @testset "direct kernel eval at θ̂ reproduces fitted loglik (per-trait σ)" begin
        Random.seed!(715)
        p, K, n = 5, 1, 100
        β_true = 0.3 .* randn(p)
        Λ_true = 0.3 .* randn(p, K)
        σ_true = 0.3 .+ 0.5 .* rand(p)
        ν_true = 4.0
        Z = randn(K, n)
        η = β_true .+ Λ_true * Z
        Y = zeros(p, n)
        for t in 1:p, s in 1:n
            Y[t, s] = η[t, s] + σ_true[t] * rand(TDist(ν_true))
        end

        f = fit_studentt_gllvm(Y; K = K, nu = ν_true, disp_group = :species, iterations = 400)
        ll_direct = GLLVModels.studentt_marginal_loglik_laplace(Y, f.Λ, f.β, f.σ;
                                                            ν = f.ν, hessian = f.hessian)
        @test ll_direct ≈ f.loglik atol = 1e-8
    end

    # Regression: a fixed per-trait `nu` with the default shared σ. On main the kernel
    # method for a scalar σ declared `ν::Real`, so a vector `ν` threw a TypeError inside
    # the objective and the fit came back with loglik = -Inf after 0 iterations.
    @testset "fixed per-trait nu with a shared σ" begin
        Random.seed!(716)
        p, K, n = 4, 1, 80
        Y = 0.4 .* randn(p, K) * randn(K, n) .+ 0.5 .* rand(TDist(4.0), p, n)
        Λ0 = 0.2 .* randn(p, K); β0 = 0.1 .* randn(p)

        # kernel: scalar σ + vector ν equals vector σ + vector ν with equal entries
        νv = [3.0, 4.0, 6.0, 9.0]
        ll_sv = GLLVModels.studentt_marginal_loglik_laplace(Y, Λ0, β0, 0.7; ν = νv)
        ll_vv = GLLVModels.studentt_marginal_loglik_laplace(Y, Λ0, β0, fill(0.7, p); ν = νv)
        @test isfinite(ll_sv)
        @test ll_sv == ll_vv
        # equal ν entries reduce to the scalar-ν shared kernel
        ll_eq = GLLVModels.studentt_marginal_loglik_laplace(Y, Λ0, β0, 0.7; ν = fill(4.0, p))
        ll_sc = GLLVModels.studentt_marginal_loglik_laplace(Y, Λ0, β0, 0.7; ν = 4.0)
        @test ll_eq ≈ ll_sc atol = 1e-8
        @test_throws ArgumentError GLLVModels.studentt_marginal_loglik_laplace(
            Y, Λ0, β0, 0.7; ν = [4.0, 4.0])

        # fit: equal entries reproduce the scalar-nu fit
        f_sc = fit_studentt_gllvm(Y; K = K, nu = 4.0)
        f_eq = fit_studentt_gllvm(Y; K = K, nu = fill(4.0, p))
        @test f_eq.converged
        @test f_eq.iterations > 0
        @test isfinite(f_eq.loglik)
        @test f_eq.loglik ≈ f_sc.loglik atol = 1e-5
        @test f_eq.σ isa Float64
        @test f_eq.σ ≈ f_sc.σ rtol = 1e-4
        @test f_eq.ν == fill(4.0, p)
        @test f_eq.disp_group == :shared

        # fit: genuinely different entries
        f_v = fit_studentt_gllvm(Y; K = K, nu = νv)
        @test f_v.converged
        @test isfinite(f_v.loglik)
        @test f_v.ν == νv
        @test GLLVModels.studentt_marginal_loglik_laplace(Y, f_v.Λ, f_v.β, f_v.σ;
                  ν = f_v.ν, hessian = f_v.hessian) ≈ f_v.loglik atol = 1e-8
    end

end
