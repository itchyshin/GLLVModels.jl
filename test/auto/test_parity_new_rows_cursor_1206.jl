using Test
using DelimitedFiles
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
        # animal_indep(A=K) saved the same R output as kernel_indep.
        animal = _load_quant(joinpath(_FIX, "animal_indep.csv"))
        _check_kernel_like(fit, animal)
    end

    @testset "str_kernel_scalar" begin
        ref = _load_quant(joinpath(_FIX, "kernel_scalar.csv"))
        fit = fit_kernel_indep_gllvm(Y, K, groups; name = :known, common = true)
        _check_kernel_like(fit, ref)
        alias = _load_quant(joinpath(_FIX, "kernel_scalar_alias.csv"))
        _check_kernel_like(fit, alias)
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
        alias = _load_quant(joinpath(_FIX, "phylo_scalar_alias.csv"))
        _check_kernel_like(fit, alias)
        animal = _load_quant(joinpath(_FIX, "animal_scalar.csv"))
        _check_kernel_like(fit, animal)
    end

    @testset "ext_extract_residual_split" begin
        Y2 = readdlm(joinpath(_FIX, "Y_twolevel.csv"), ',')
        g2 = vec(readdlm(joinpath(_FIX, "groups_twolevel.csv"), ',', Int))
        ref = _load_quant(joinpath(_FIX, "residual_split.csv"))
        fit = fit_twolevel_gaussian(Y2, g2; K_B = 1, K_W = 1)
        split = extract_residual_split(fit)
        @test _ll_ok(fit.loglik, ref["loglik"])
        for t in 1:3
            @test _coef_ok(split.sigma2_d[t], ref["sigma2_d_$t"])
            @test _coef_ok(split.sigma2_e[t], ref["sigma2_e_$t"])
        end
        _check_vech(fit.Σ_B, ref, "SB")
        _check_vech(fit.Σ_W, ref, "SW")
    end
end
