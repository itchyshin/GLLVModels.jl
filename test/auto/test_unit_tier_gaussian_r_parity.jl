# fit_dep_gllvm(Y, unit) and fit_indep_gllvm(Y, unit) against gllvmTMB 0.9.3:
#   gllvmTMB(value ~ 0 + trait + trait:x + dep(0 + trait | unit), unit = "unit")
#   gllvmTMB(value ~ 0 + trait + trait:x + indep(0 + trait | unit), unit = "unit")
# on a balanced (4 per unit) and an unbalanced (1 to 6 per unit) data set. Generator and
# recorded numbers: test/fixtures/unit_tier_gaussian/.
# Comparator: |a - b| <= 1e-6 + 1e-4 * max(|a|, |b|).
using GLLVModels, Test, TOML, DelimitedFiles, LinearAlgebra

const _UTG_DIR = joinpath(@__DIR__, "..", "fixtures", "unit_tier_gaussian")
_utg_close(a, b) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))

@testset "replicated unit tier vs gllvmTMB: $set, $kind" for set in ("balanced", "unbalanced"),
                                                              kind in ("dep", "indep")
    r = TOML.parsefile(joinpath(_UTG_DIR, "unit_tier_gaussian.toml"))["$(set)_$(kind)"]
    D = readdlm(joinpath(_UTG_DIR, "unit_tier_gaussian_$set.csv"), ',', Float64; skipstart = 1)
    unit, x, Y = Int.(D[:, 1]), D[:, 2], permutedims(D[:, 3:5])
    fit = kind == "dep" ? fit_dep_gllvm(Y, unit; X = x) : fit_indep_gllvm(Y, unit; X = x)
    @test fit.converged
    @test abs(fit.loglik - r["loglik"]) <= 1e-6
    @test all(_utg_close.(vcat(fit.intercepts, vec(fit.beta)), r["b_fix"]))
    @test _utg_close(fit.sigma_eps, r["sigma_eps"])
    @test all(_utg_close.(vec(fit.Sigma_B), r["Sigma_B"]))
    se = stderror(fit)
    @test all(_utg_close.(se[1:6], r["se_b_fix"]))
    @test _utg_close(se[7], r["se_log_sigma_eps"])
    kind == "indep" && @test all(_utg_close.(se[8:10], r["se_log_sd_B"]))
    # The model really has this covariance: the other structure fits measurably differently.
    other = kind == "dep" ? "indep" : "dep"
    r2 = TOML.parsefile(joinpath(_UTG_DIR, "unit_tier_gaussian.toml"))["$(set)_$(other)"]
    @test abs(fit.loglik - r2["loglik"]) > 1
end
