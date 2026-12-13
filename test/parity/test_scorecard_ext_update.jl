# refs #1649 — scorecard row ext_update: update(::GllvmFit) replay on the Gaussian base panel.
#
# Oracle: test/parity/fixtures/scorecard_ext_update.toml
# Tolerance: |a-b| <= 1e-6 + 1e-4 * max(|a|, |b|) (scorecard comparator).

using Test
using GLLVModels
using Distributions
using TOML
using LinearAlgebra

const _FIX = joinpath(@__DIR__, "fixtures")

parity_close(a::Real, b::Real) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))

const _Y = Matrix{Float64}([
    0.12 0.34 -0.28 0.77 -0.05 0.44 -0.33 0.16
    -0.45 0.56 0.41 -0.36 0.22 -0.18 0.08 0.53
    0.88 -0.11 0.15 0.29 -0.63 0.37 -0.46 -0.24
    0.03 0.67 -0.52 0.48 0.19 -0.27 0.25 0.39
    -0.21 -0.09 0.33 -0.14 0.51 0.62 -0.57 0.01
])

_beta(f) = [f.pars.β[j] for j in 1:length(f.pars.β)]

@testset "scorecard #1649: ext_update (update GllvmFit replay)" begin
    oracle_path = joinpath(_FIX, "scorecard_ext_update.toml")
    @test isfile(oracle_path)
    ox = TOML.parsefile(oracle_path)

    f0 = fit_gllvm(_Y; family = Normal(), K = 1)
    @test f0.replay !== nothing
    β0 = _beta(f0)
    @test parity_close(f0.logLik, Float64(ox["baseline"]["loglik"]))
    rβ = Float64.(ox["baseline"]["beta"])
    @test length(β0) == length(rβ)
    for j in eachindex(rβ)
        @test parity_close(β0[j], rβ[j])
    end

    f1 = update(f0)
    ur = ox["update_replay"]
    @test ur["ok"] === true
    @test parity_close(f1.logLik, Float64(ur["loglik"]))
    for j in eachindex(rβ)
        @test parity_close(_beta(f1)[j], Float64(ur["beta"][j]))
    end
    @test parity_close(f1.logLik, f0.logLik)

    changed = _Y .+ 0.01
    f2 = update(f0; data = changed)
    ud = ox["update_data"]
    @test ud["ok"] === true
    @test parity_close(f2.logLik, Float64(ud["loglik"]))

    f_plain = fit_gaussian_gllvm(_Y; K = 1)
    @test f_plain.replay === nothing
    # P1 twin records this refusal as MethodError (no applicable update).
    @test_throws MethodError update(f_plain)
end
