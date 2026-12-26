# Parity row str_twolevel_gaussian (refs #1649): R's two-level fit carries an observation-level
# sigma_eps that Julia's fit_twolevel_gaussian lacks. With one observation per (obs, trait) cell
# sigma_eps is not identified apart from the within-tier unique variance, so in gllvmTMB 0.8.0
# BOTH R fits have it fixed (default: auto-suppressed near 0.001*sd(y); known_sigma_eps = 0.3).
# The comparison uses Sigma_W(Julia) = Sigma_W(R) + sigma_eps^2 * I against the known_sigma_eps = 0.3
# fit. The default-fit comparison to Julia is already in test_namespace_numeric_p1_twin.jl ('two').
using Test, TOML, SHA, LinearAlgebra, GLLVModels

const _TLS_DIR = joinpath(@__DIR__, "..", "fixtures")
const _TLS_FX = TOML.parsefile(joinpath(_TLS_DIR, "parity_twolevel_sigma_eps",
                                        "parity_twolevel_sigma_eps.toml"))
_tls_mat(v, n) = permutedims(reshape(Float64.(v), n, n))   # row-major vector -> matrix

function _tls_load(path, trait_names, n_obs)
    p = length(trait_names)
    Y = zeros(Float64, p, n_obs); ind = zeros(Int, n_obs)
    for line in Iterators.drop(eachline(path), 1)
        isempty(line) && continue
        s = split(line, ",")
        o = parse(Int, strip(s[2], '"'))
        t = findfirst(==(strip(s[3], '"')), trait_names)
        Y[t, o] = parse(Float64, s[4]); ind[o] = parse(Int, strip(s[1], '"'))
    end
    return Y, ind
end

@testset "parity str_twolevel_gaussian: R known_sigma_eps = 0.3 vs Julia" begin
    fx = _TLS_FX
    dp = joinpath(_TLS_DIR, fx["data_file"])
    @test bytes2hex(sha256(read(dp))) == fx["data_sha256"]
    p = Int(fx["p"]); s2 = Float64(fx["known_sigma_eps"])^2
    Y, ind = _tls_load(dp, ["t$j" for j in 1:p], Int(fx["n_obs"]))
    fit = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1)
    @test fit.converged

    # sigma_eps is not identified: the two R fits (sigma_eps ~ 0.001*sd(y) vs 0.3) share one likelihood.
    @test isapprox(Float64(fx["loglik_default"]), Float64(fx["loglik_known"]); atol = 1e-6, rtol = 0)
    # Julia against the known_sigma_eps = 0.3 R fit (observed gap ~5e-8)
    @test isapprox(fit.loglik, Float64(fx["loglik_known"]); atol = 1e-6, rtol = 0)

    SB = extract_Sigma(fit; level = :unit).Sigma
    SW = extract_Sigma(fit; level = :unit_obs).Sigma
    # between-tier Sigma does not involve sigma_eps (observed gap ~1e-5)
    @test isapprox(SB, _tls_mat(fx["sigma_unit_known"], p); atol = 1e-4, rtol = 0)
    # within-tier: R's Sigma_W excludes sigma_eps^2, so Julia's Sigma_W = R's Sigma_W + sigma_eps^2 I
    Wk = _tls_mat(fx["sigma_unit_obs_known"], p)
    @test isapprox(SW, Wk + s2 * I; atol = 1e-4, rtol = 0)
    # not vacuous: without the s2 shift the match fails, and R's near-zero-sigma_eps Sigma_W
    # differs from the known fit's by ~s2
    @test maximum(abs, SW - Wk) > 0.5 * s2
    @test maximum(abs, Wk - _tls_mat(fx["sigma_unit_obs_default"], p)) > 0.5 * s2
end
