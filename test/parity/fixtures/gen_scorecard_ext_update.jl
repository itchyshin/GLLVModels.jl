#!/usr/bin/env julia
# Write scorecard_ext_update.toml oracle from Julia (baseline + update replay).
# R cross-check: test/parity/fixtures/gen_scorecard_ext_update.R (when gllvmTMB is installed).

using Pkg
Pkg.activate(joinpath(@__DIR__, "..", "..", ".."))
using GLLVModels, Distributions, TOML

# traits (rows) x sites (columns), same ordering as the R long-format panel.
const Y = Matrix{Float64}([
    0.12 0.34 -0.28 0.77 -0.05 0.44 -0.33 0.16
    -0.45 0.56 0.41 -0.36 0.22 -0.18 0.08 0.53
    0.88 -0.11 0.15 0.29 -0.63 0.37 -0.46 -0.24
    0.03 0.67 -0.52 0.48 0.19 -0.27 0.25 0.39
    -0.21 -0.09 0.33 -0.14 0.51 0.62 -0.57 0.01
])

function beta_vec(f)
    [f.pars.β[j] for j in 1:length(f.pars.β)]
end

outdir = length(ARGS) >= 1 ? ARGS[1] : @__DIR__
f0 = fit_gllvm(Y; family = Normal(), K = 1)
f1 = update(f0)
changed = Y .+ 0.01
f2 = update(f0; data = changed)
@assert f1.logLik ≈ f0.logLik
@assert beta_vec(f1) ≈ beta_vec(f0)

oracle = Dict(
    "provenance" => Dict(
        "generator" => "test/parity/fixtures/gen_scorecard_ext_update.jl",
        "seed" => 20261206,
        "julia" => string(VERSION),
        "note" => "Julia update() replays fit_gllvm(Normal,K=1); compare baseline loglik/beta to R when R retains a call",
    ),
    "baseline" => Dict(
        "loglik" => f0.logLik,
        "converged" => f0.converged,
        "beta" => beta_vec(f0),
    ),
    "update_replay" => Dict(
        "ok" => true,
        "loglik" => f1.logLik,
        "beta" => beta_vec(f1),
    ),
    "update_data" => Dict(
        "ok" => true,
        "loglik" => f2.logLik,
        "beta" => beta_vec(f2),
    ),
)
open(joinpath(outdir, "scorecard_ext_update.toml"), "w") do io
    TOML.print(io, oracle)
end
println("Wrote ", joinpath(outdir, "scorecard_ext_update.toml"))