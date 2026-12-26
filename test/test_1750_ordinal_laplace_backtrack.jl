# Regression tests for #1750: `_ordinal_laplace_mode_pertrait` must never commit
# an untested or worse halved step when all 30 backtracking trials fail.
using Test
using GLLVModels
using LinearAlgebra

@testset "#1750 ordinal Laplace mode search backtracking" begin
    @testset "exact #1750 MRE never decreases q (ProbitLink)" begin
        y = [1.0]
        Λ = reshape([1e14], 1, 1)
        β = [8.0]
        τ = reshape([0.0, 1.0], 1, 2)
        C = [3]
        link = ProbitLink()
        q0 = GLLVModels._ordinal_site_logpost_pertrait(
            y, Λ, β, τ, C, link, [0.0], nothing, nothing)
        @test isfinite(q0)
        for maxiter in (1, 100)
            z_out = GLLVModels._ordinal_laplace_mode_pertrait(
                y, Λ, β, τ, C, link; maxiter = maxiter)
            q_out = GLLVModels._ordinal_site_logpost_pertrait(
                y, Λ, β, τ, C, link, z_out, nothing, nothing)
            @test all(isfinite, z_out)
            @test isfinite(q_out)
            @test q_out >= q0
            @test z_out == [0.0]
        end
        ll = GLLVModels.ordinal_loglik_site_pertrait(
            y, Λ, β, τ, C, link; maxiter = 1)
        @test isfinite(ll)
    end

    @testset "backtracking exhaustion under LogitLink, offset, and K = 2" begin
        # LogitLink analog where all 30 halved steps fail to improve q
        y_logit = [1]
        Λ1 = reshape([1e14], 1, 1)
        β_logit = [30.0]
        τ1 = reshape([0.0, 1.0], 1, 2)
        C1 = [3]
        q0_logit = GLLVModels._ordinal_site_logpost_pertrait(
            y_logit, Λ1, β_logit, τ1, C1, LogitLink(), [0.0], nothing, nothing)
        for maxiter in (1, 100)
            z_out = GLLVModels._ordinal_laplace_mode_pertrait(
                y_logit, Λ1, β_logit, τ1, C1, LogitLink(); maxiter = maxiter)
            q_out = GLLVModels._ordinal_site_logpost_pertrait(
                y_logit, Λ1, β_logit, τ1, C1, LogitLink(), z_out, nothing, nothing)
            @test all(isfinite, z_out)
            @test isfinite(q_out)
            @test q_out >= q0_logit
            @test z_out == [0.0]
        end

        # Covariate offset path of `_ordinal_laplace_mode_pertrait`
        β_zero = [0.0]
        off = [8.0]
        q0_off = GLLVModels._ordinal_site_logpost_pertrait(
            y_logit, Λ1, β_zero, τ1, C1, ProbitLink(), [0.0], nothing, off)
        z_off = GLLVModels._ordinal_laplace_mode_pertrait(
            y_logit, Λ1, β_zero, τ1, C1, ProbitLink(); offset = off, maxiter = 1)
        q_off = GLLVModels._ordinal_site_logpost_pertrait(
            y_logit, Λ1, β_zero, τ1, C1, ProbitLink(), z_off, nothing, off)
        @test all(isfinite, z_off)
        @test isfinite(q_off)
        @test q_off >= q0_off
        @test z_off == [0.0]

        # K = 2 decoupled MRE
        y2 = [1, 1]
        Λ2 = [1e14 0.0; 0.0 1e14]
        β2 = [8.0, 8.0]
        τ2 = [0.0 1.0; 0.0 1.0]
        C2 = [3, 3]
        q0_2 = GLLVModels._ordinal_site_logpost_pertrait(
            y2, Λ2, β2, τ2, C2, ProbitLink(), zeros(2), nothing, nothing)
        z2 = GLLVModels._ordinal_laplace_mode_pertrait(
            y2, Λ2, β2, τ2, C2, ProbitLink(); maxiter = 1)
        q2 = GLLVModels._ordinal_site_logpost_pertrait(
            y2, Λ2, β2, τ2, C2, ProbitLink(), z2, nothing, nothing)
        @test all(isfinite, z2)
        @test isfinite(q2)
        @test q2 >= q0_2
        @test z2 == zeros(2)
    end

    @testset "shared-cutpoint sibling and per-trait agree and preserve monotonicity" begin
        y = [1, 2, 3, 1]
        Λ = reshape([0.5, 0.4, -0.3, 0.6], 4, 1)
        τ = [-0.5, 0.7]
        τmat = repeat(reshape(τ, 1, :), 4, 1)
        C = fill(3, 4)
        β0 = zeros(4)
        for link in (LogitLink(), ProbitLink())
            z_shared = GLLVModels._ordinal_laplace_mode(y, Λ, τ, link)
            z_pt = GLLVModels._ordinal_laplace_mode_pertrait(y, Λ, β0, τmat, C, link)
            q_shared_0 = GLLVModels._ordinal_site_logpost(
                y, Λ, τ, link, [0.0], nothing, nothing)
            q_shared = GLLVModels._ordinal_site_logpost(
                y, Λ, τ, link, z_shared, nothing, nothing)
            q_pt_0 = GLLVModels._ordinal_site_logpost_pertrait(
                y, Λ, β0, τmat, C, link, [0.0], nothing, nothing)
            q_pt = GLLVModels._ordinal_site_logpost_pertrait(
                y, Λ, β0, τmat, C, link, z_pt, nothing, nothing)
            @test isfinite(q_shared) && q_shared >= q_shared_0
            @test isfinite(q_pt) && q_pt >= q_pt_0
            @test z_pt ≈ z_shared atol = 1e-12
            η = GLLVModels._clamp_eta.(Λ * z_pt)
            s = [GLLVModels._ord_score_weight(y[t], η[t], τ, link)[1] for t in 1:4]
            @test maximum(abs, Λ' * s .- z_pt) < 1e-8
        end
    end

    @testset "normal ordinal Laplace fits converge identically" begin
        # Deterministic literal dataset pinned to gllvmTMB 0.9.0 in
        # test_ordinal_confint_missing_1214.jl.
        rows = (
            "21032113210223111102122231033211310123323102221131033111210321123201212313031332",
            "43123021343210144343302322431034133220143113203343411023422140243414104224324023",
            "01311113011111310213132303123111022112210213331202222112021312210231311101212321",
            "32502424554034311140534444305324452033113420244543201121422011134440141234302543",
        )
        Yfull = [parse(Int, rows[t][s]) for t in 1:4, s in 1:80]
        Y = Matrix{Union{Missing, Int}}(Yfull)
        Y[Yfull .== 0] .= missing
        fit = fit_ordinal_gllvm_pertrait(
            Y; K = 1, link = ProbitLink(), g_tol = 1e-8, iterations = 2000)
        @test fit isa OrdinalPerTraitFit
        @test fit.converged
        @test fit.loglik ≈ -344.80708676907 atol = 1e-5

        # Complete-matrix logit per-trait fit and shared-vs-pertrait marginal identity
        Y_logit = [
            1 2 3 1 2 3 1 2 3 1 2 3 1 2 3 1
            1 2 3 4 1 2 3 4 1 2 3 4 1 2 3 4
            1 2 1 2 1 2 1 2 1 2 1 2 1 2 1 2
        ]
        fit_logit = fit_ordinal_gllvm_pertrait(Y_logit; K = 1, iterations = 120)
        @test fit_logit isa OrdinalPerTraitFit
        @test isfinite(fit_logit.loglik)
        for s in axes(Y_logit, 2)
            ycol = view(Y_logit, :, s)
            z_s = GLLVModels._ordinal_laplace_mode_pertrait(
                ycol, fit_logit.Λ, fit_logit.β, fit_logit.τ, fit_logit.C, fit_logit.link)
            q0_s = GLLVModels._ordinal_site_logpost_pertrait(
                ycol, fit_logit.Λ, fit_logit.β, fit_logit.τ, fit_logit.C, fit_logit.link,
                [0.0], nothing, nothing)
            q_s = GLLVModels._ordinal_site_logpost_pertrait(
                ycol, fit_logit.Λ, fit_logit.β, fit_logit.τ, fit_logit.C, fit_logit.link,
                z_s, nothing, nothing)
            @test isfinite(q_s) && q_s >= q0_s - 1e-12
        end
    end
end
