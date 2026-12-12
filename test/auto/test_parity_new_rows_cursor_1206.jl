using Test
using DelimitedFiles
using Distributions
using GLLVModels

# Proposed scorecard rows (docs/dev-log/parity-scorecard/proposed-rows-cursor-1206.tsv).
# Comparator from the scorecard: coefficients, residual SDs and covariance
# entries use |a-b| <= 1e-6 + 1e-4*max(|a|,|b|). logLik uses the scorecard's
# tighter rule |a-b| <= 1e-6 + 1e-6*max(|a|,|b|). Same Gaussian ML on both sides.

const _FIX = joinpath(@__DIR__, "..", "fixtures", "parity_new_rows_cursor_1206")

_load_quant(path) = begin
    out = Dict{String,Float64}()
    for line in eachline(path)
        line = strip(line)
        isempty(line) && continue
        k, v = split(line, ","; limit = 2)
        out[String(k)] = parse(Float64, v)
    end
    out
end

_coef_ok(a, b) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))
_ll_ok(a, b) = abs(a - b) <= 1e-6 + 1e-6 * max(abs(a), abs(b))

function _check_vech(S, ref, prefix)
    p = size(S, 1)
    for j in 1:p, i in 1:j
        @test _coef_ok(S[i, j], ref["$(prefix)_$(i)_$(j)"])
    end
end

function _check_kernel_like(fit, ref)
    @test _ll_ok(fit.loglik, ref["loglik"])
    @test _coef_ok(fit.sigma_eps, ref["sigma_eps"])
    for t in 1:3
        @test _coef_ok(fit.beta[t], ref["beta_$t"])
    end
    _check_vech(fit.trait_covariances[1], ref, "S")
end

@testset "parity new rows cursor 1206" begin
    Y = readdlm(joinpath(_FIX, "Y_kernel.csv"), ',')
    K = readdlm(joinpath(_FIX, "K.csv"), ',')
    groups = vec(readdlm(joinpath(_FIX, "groups_kernel.csv"), ',', Int))

    @testset "str_kernel_indep" begin
        ref = _load_quant(joinpath(_FIX, "kernel_indep.csv"))
        fit = fit_kernel_indep_gllvm(Y, K, groups; name = :known)
        _check_kernel_like(fit, ref)
    end

    @testset "str_animal_indep" begin
        # animal_indep(A=K) is the same Gaussian fit as kernel_indep.
        ref = _load_quant(joinpath(_FIX, "animal_indep.csv"))
        fit = fit_kernel_indep_gllvm(Y, K, groups; name = :known)
        _check_kernel_like(fit, ref)
    end

    @testset "str_kernel_scalar" begin
        ref = _load_quant(joinpath(_FIX, "kernel_scalar.csv"))
        fit = fit_kernel_indep_gllvm(Y, K, groups; name = :known, common = true)
        _check_kernel_like(fit, ref)
    end

    @testset "str_kernel_scalar_alias" begin
        # Deprecated kernel_scalar() spelling. Same R numbers as common=TRUE.
        ref = _load_quant(joinpath(_FIX, "kernel_scalar_alias.csv"))
        fit = fit_kernel_indep_gllvm(Y, K, groups; name = :known, common = true)
        _check_kernel_like(fit, ref)
    end

    @testset "str_kernel_dep" begin
        ref = _load_quant(joinpath(_FIX, "kernel_dep.csv"))
        fit = fit_kernel_dep_gllvm(Y, K, groups; name = :known)
        _check_kernel_like(fit, ref)
    end

    @testset "str_animal_dep" begin
        ref = _load_quant(joinpath(_FIX, "animal_dep.csv"))
        fit = fit_kernel_dep_gllvm(Y, K, groups; name = :known)
        _check_kernel_like(fit, ref)
    end

    @testset "str_phylo_scalar" begin
        ref = _load_quant(joinpath(_FIX, "phylo_scalar.csv"))
        fit = fit_kernel_indep_gllvm(Y, K, groups; name = :known, common = true)
        _check_kernel_like(fit, ref)
    end

    @testset "str_phylo_scalar_alias" begin
        # Deprecated phylo_scalar() spelling. Same R numbers as phylo_indep(common=TRUE).
        ref = _load_quant(joinpath(_FIX, "phylo_scalar_alias.csv"))
        fit = fit_kernel_indep_gllvm(Y, K, groups; name = :known, common = true)
        _check_kernel_like(fit, ref)
    end

    @testset "str_animal_scalar" begin
        ref = _load_quant(joinpath(_FIX, "animal_scalar.csv"))
        fit = fit_kernel_indep_gllvm(Y, K, groups; name = :known, common = true)
        _check_kernel_like(fit, ref)
    end

    @testset "two-level rows" begin
        Y2 = readdlm(joinpath(_FIX, "Y_twolevel.csv"), ',')
        g2 = vec(readdlm(joinpath(_FIX, "groups_twolevel.csv"), ',', Int))
        fit = fit_twolevel_gaussian(Y2, g2; K_B = 1, K_W = 1)

        @testset "ext_extract_residual_split" begin
            ref = _load_quant(joinpath(_FIX, "residual_split.csv"))
            split = extract_residual_split(fit)
            @test _ll_ok(fit.loglik, ref["loglik"])
            for t in 1:3
                @test _coef_ok(split.sigma2_d[t], ref["sigma2_d_$t"])
                @test _coef_ok(split.sigma2_e[t], ref["sigma2_e_$t"])
            end
            _check_vech(fit.Σ_B, ref, "SB")
            _check_vech(fit.Σ_W, ref, "SW")
        end

        @testset "ext_extract_Sigma_B" begin
            ref = _load_quant(joinpath(_FIX, "extract_Sigma_B.csv"))
            sb = extract_Sigma(fit; level = :unit, part = :total)
            @test _ll_ok(fit.loglik, ref["loglik"])
            _check_vech(sb.Sigma, ref, "Sigma")
            _check_vech(sb.R, ref, "R")
        end

        @testset "ext_extract_Sigma_W" begin
            ref = _load_quant(joinpath(_FIX, "extract_Sigma_W.csv"))
            sw = extract_Sigma(fit; level = :unit_obs, part = :total)
            @test _ll_ok(fit.loglik, ref["loglik"])
            _check_vech(sw.Sigma, ref, "Sigma")
            _check_vech(sw.R, ref, "R")
        end
    end

    @testset "ext_link_residual" begin
        ref = _load_quant(joinpath(_FIX, "link_residual.csv"))
        cases = (
            ("gaussian_identity", link_residual(Normal(), IdentityLink(), 0.0, nothing)),
            ("binomial_logit", link_residual(Binomial(), LogitLink(), 0.2, nothing)),
            ("binomial_probit", link_residual(Binomial(), ProbitLink(), 0.2, nothing)),
            ("binomial_cloglog", link_residual(Binomial(), CLogLogLink(), 0.2, nothing)),
            ("poisson_log", link_residual(Poisson(), LogLink(), 2.5, nothing)),
            ("gamma_log", link_residual(Gamma(), LogLink(), 1.0, 1.7)),
            ("nbinom2_log", link_residual(NegativeBinomial(), LogLink(), 1.0, 0.8)),
            ("beta_logit", link_residual(Beta(), LogitLink(), 0.3, 4.0)),
            ("ordinal_probit", link_residual(Ordinal(), ProbitLink(), 0.0, nothing)),
            ("ordinal_logit", link_residual(Ordinal(), LogitLink(), 0.0, nothing)),
            ("student_identity", link_residual(StudentTFamily(5.0), IdentityLink(), 0.0, 1.2)),
        )
        for (key, value) in cases
            @test _coef_ok(value, ref[key])
        end
    end

    @testset "str_gaussian_reml" begin
        Y3 = readdlm(joinpath(_FIX, "Y_reml.csv"), ',')
        p, n = size(Y3)
        X = zeros(p, n, p)
        for t in 1:p, s in 1:n
            X[t, s, t] = 1
        end
        ref = _load_quant(joinpath(_FIX, "reml.csv"))
        fit = fit_gaussian_reml(Y3, X; K = 1)
        @test _ll_ok(fit.reml_loglik, ref["loglik"])
        @test _coef_ok(fit.σ_eps, ref["sigma_eps"])
        for t in 1:p
            @test _coef_ok(fit.β[t], ref["beta_$t"])
        end
        _check_vech(fit.Λ * fit.Λ', ref, "LL")
    end
end
