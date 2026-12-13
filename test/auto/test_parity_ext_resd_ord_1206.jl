# Numeric R-vs-Julia check on the scorecard's own fits for
# ext_getREsd and ext_ordination_uncertainty.
#
# Asserted (scorecard rule |a-b| <= 1e-6 + 1e-4*max(|a|,|b|)):
#   Gaussian and Poisson latent K=1 logLik, trait intercepts, and shared Σ = ΛΛ'.
#   Gaussian residual SD.
# Not asserted (see the fixture PROVENANCE and the PR DECISIONS proposal):
#   getREsd — R refuses the scorecard Gaussian latent fit (no diag_unit block).
#   ordination scores — same estimand up to sign, but small scores miss the rule.
#   ordination SEs — Julia's se is a conditional bootstrap; R's se is a
#   joint-precision delta-method SD. Different estimand.

using Test
using DelimitedFiles
using LinearAlgebra
using GLLVModels
using Distributions: Normal, Poisson

const _FIX = joinpath(@__DIR__, "..", "fixtures", "parity_ext_resd_ord_1206")

scorecard_close(a, b) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))

function _col(path)
    M, _ = readdlm(path, ',', Float64; header = true)
    return M isa Number ? [Float64(M)] : Base.vec(Float64.(M))
end

function _mat(path)
    M, _ = readdlm(path, ',', Float64; header = true)
    return Float64.(M)
end

_beta(f::GllvmFit) = f.pars.β
_beta(f) = f.β
_lambda(f::GllvmFit) = f.pars.Λ
_lambda(f) = f.Λ
_ll(f::GllvmFit) = f.logLik
_ll(f) = f.loglik

function _wide_Y(path)
    M, hdr = readdlm(path, ',', Any; header = true)
    hdr = String.(Base.vec(hdr))
    ynames = sort([h for h in hdr if occursin(r"^y[0-9]+$", h)]; by = h -> parse(Int, h[2:end]))
    cols = [Float64.(M[:, findfirst(==(h), hdr)]) for h in ynames]
    return permutedims(reduce(hcat, cols))
end

function _assert_close(label, a, b)
    a = a isa Number ? [Float64(a)] : Base.vec(Float64.(a))
    b = b isa Number ? [Float64(b)] : Base.vec(Float64.(b))
    @test length(a) == length(b)
    @test all(scorecard_close.(a, b))
end

@testset "scorecard ext_getREsd / ext_ordination_uncertainty fit identity" begin
    status = read(joinpath(_FIX, "gauss_getREsd_status.txt"), String)
    @test occursin("diag_unit", status)

    Yg = _wide_Y(joinpath(_FIX, "gauss.csv"))
    fg = fit_gllvm(Yg; family = Normal(), K = 1)
    @test fg.converged
    _assert_close("gauss loglik", _ll(fg), _col(joinpath(_FIX, "gauss_loglik.csv")))
    _assert_close("gauss beta", _beta(fg), _col(joinpath(_FIX, "gauss_beta.csv")))
    _assert_close("gauss sigma", fg.pars.σ_eps, _col(joinpath(_FIX, "gauss_sigma_eps.csv")))
    _assert_close("gauss Sigma", _lambda(fg) * _lambda(fg)', _mat(joinpath(_FIX, "gauss_Sshared.csv")))

    Yp = Int.(round.(_wide_Y(joinpath(_FIX, "pois.csv"))))
    fp = fit_gllvm(Float64.(Yp); family = Poisson(), K = 1)
    @test fp.converged
    _assert_close("pois loglik", _ll(fp), _col(joinpath(_FIX, "pois_loglik.csv")))
    _assert_close("pois beta", _beta(fp), _col(joinpath(_FIX, "pois_beta.csv")))
    _assert_close("pois Sigma", _lambda(fp) * _lambda(fp)', _mat(joinpath(_FIX, "pois_Sshared.csv")))
end
