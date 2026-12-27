using Test
using DelimitedFiles
using GLLVModels

# Follow-up pins for PR #1684 (cursor 1207): scalar / indep(common) / unique on the
# unit tier and the cluster slot, plus the soft-deprecated standalone *_unique
# spellings on a fixed kernel. R oracle: gllvmTMB 0.9.1 (79f276a56), fixtures from
# generate_unit_cluster.R. Comparator is the scorecard's own:
# coefficients/SDs/covariance entries |a-b| <= 1e-6 + 1e-4*max(|a|,|b|);
# logLik (same Gaussian ML on both sides) |a-b| <= 1e-6 + 1e-6*max(|a|,|b|).
# Cluster-slot scalar / indep(common=TRUE) / unique(common=TRUE) are NOT asserted:
# R 0.9.1 leaves the three diagonals free there (see DECISIONS in the PR).

const _FIX7 = joinpath(@__DIR__, "..", "fixtures", "parity_new_rows_cursor_1206")

_load7(path) = begin
    out = Dict{String,Float64}()
    for line in eachline(path)
        line = strip(line)
        isempty(line) && continue
        k, v = split(line, ","; limit = 2)
        out[String(k)] = parse(Float64, v)
    end
    out
end

_coef7(a, b) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))
_ll7(a, b) = abs(a - b) <= 1e-6 + 1e-6 * max(abs(a), abs(b))

function _check7(fit, ref)
    @test fit.converged
    @test _ll7(fit.loglik, ref["loglik"])
    @test _coef7(fit.sigma_eps, ref["sigma_eps"])
    for t in 1:3
        @test _coef7(fit.beta[t], ref["beta_$t"])
    end
    S = fit.trait_covariances[1]
    for j in 1:3, i in 1:j
        @test _coef7(S[i, j], ref["S_$(i)_$(j)"])
    end
end

@testset "parity unit-cluster scalar/unique cursor 1207" begin
    Y = readdlm(joinpath(_FIX7, "Y_kernel.csv"), ',')
    K = readdlm(joinpath(_FIX7, "K.csv"), ',')
    groups = vec(readdlm(joinpath(_FIX7, "groups_kernel.csv"), ',', Int))
    data = (unit = groups,)

    fit_indep = fit_gaussian_structured(Y, data; structure = [:(indep(0 + trait | unit))])
    fit_common = fit_gaussian_structured(Y, data;
        structure = [:(indep(0 + trait | unit, common = true))])

    @testset "str_indep_unit_tier" begin
        ref = _load7(joinpath(_FIX7, "unitcl_indep.csv"))
        @test ref["n_theta_diag_B"] == 3
        _check7(fit_indep, ref)
    end

    @testset "str_indep_common_unit_tier" begin
        ref = _load7(joinpath(_FIX7, "unitcl_indep_common.csv"))
        @test ref["n_theta_diag_B"] == 1
        _check7(fit_common, ref)
    end

    @testset "str_scalar_unit_tier" begin
        ref = _load7(joinpath(_FIX7, "unitcl_scalar.csv"))
        @test ref["n_theta_diag_B"] == 1
        fit = fit_gaussian_structured(Y, data; structure = [:(scalar(0 + trait | unit))])
        _check7(fit, ref)
    end

    @testset "str_unique_unit_tier" begin
        ref = _load7(joinpath(_FIX7, "unitcl_unique.csv"))
        @test ref["n_theta_diag_B"] == 3
        _check7(fit_indep, ref)
    end

    @testset "str_unique_common_unit_tier" begin
        ref = _load7(joinpath(_FIX7, "unitcl_unique_common.csv"))
        @test ref["n_theta_diag_B"] == 1
        _check7(fit_common, ref)
    end

    @testset "str_indep_cluster_slot" begin
        ref = _load7(joinpath(_FIX7, "clslot_indep.csv"))
        @test ref["n_theta_diag_species"] == 3
        _check7(fit_indep, ref)
    end

    @testset "str_unique_cluster_slot" begin
        ref = _load7(joinpath(_FIX7, "clslot_unique.csv"))
        @test ref["n_theta_diag_species"] == 3
        _check7(fit_indep, ref)
    end

    @testset "standalone *_unique on a fixed kernel (indep aliases)" begin
        for label in ("kernel_unique", "animal_unique", "phylo_unique")
            @testset "str_$label" begin
                ref = _load7(joinpath(_FIX7, "srcuniq_$label.csv"))
                fit = fit_kernel_indep_gllvm(Y, K, groups; name = :known)
                _check7(fit, ref)
            end
        end
    end
end
