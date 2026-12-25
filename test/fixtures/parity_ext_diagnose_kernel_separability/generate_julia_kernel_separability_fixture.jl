#!/usr/bin/env julia
# Merge R oracle + Julia pins into fixture.toml for ext_diagnose_kernel_separability.

using Pkg
Pkg.activate(joinpath(@__DIR__, "..", "..", ".."))
using GLLVModels
using Random
using TOML

const FIXTURE_DIR = @__DIR__
const R_ORACLE = joinpath(FIXTURE_DIR, "r_oracle.toml")
const OUT = joinpath(FIXTURE_DIR, "fixture.toml")

function _julia_cases()
    cases = Dict{String,Dict{String,Any}}()

    Random.seed!(15)
    p, K, n = 4, 1, 150
    Λ_true = reshape([0.7, 0.5, 0.4, -0.3], p, K)
    y = Λ_true * randn(K, n) .+ 0.5 * randn(p, n)
    fit = fit_gaussian_gllvm(y; K = K)
    r = diagnose_kernel_separability(fit)
    cases["single_tier"] = Dict(
        "separable_missing" => r.separable === missing,
        "min_principal_angle_missing" => r.min_principal_angle === missing,
    )

    Random.seed!(150)
    p, K, n = 4, 1, 100
    y = 0.5 * randn(p, n)
    fit = fit_gaussian_gllvm(y; K = K, K_W = 1)
    badpars = merge(fit.pars, (Λ = fill(0.2, p, 1), Λ_W = fill(0.2, p, 1)))
    badfit = GllvmFit(fit.model, badpars, fit.logLik, fit.n_iter, fit.converged,
                      fit.optim_result, fit.cputime)
    r = diagnose_kernel_separability(badfit)
    cases["identical_column_spaces"] = Dict(
        "separable" => r.separable,
        "min_principal_angle" => r.min_principal_angle,
    )

    Λ_B = [1.0 0.0; 0.0 1.0; 0.0 0.0; 0.0 0.0]
    Λ_W = [0.0 0.0; 0.0 0.0; 1.0 0.0; 0.0 1.0]
    pars = merge(fit.pars, (Λ = Λ_B, Λ_W = Λ_W))
    orthofit = GllvmFit(fit.model, pars, fit.logLik, fit.n_iter, fit.converged,
                        fit.optim_result, fit.cputime)
    r = diagnose_kernel_separability(orthofit)
    cases["orthogonal_tiers"] = Dict(
        "separable" => r.separable,
        "min_principal_angle" => r.min_principal_angle,
    )

    return cases
end

function _append_julia_toml!(io::IO, cases)
    for (nm, d) in cases
        println(io, "[jl.$nm]")
        for (k, v) in sort(collect(pairs(d)); by = first)
            println(io, "$k = $v")
        end
        println(io)
    end
end

isfile(R_ORACLE) || error("Run the R generator first to create $(R_ORACLE)")

cases = _julia_cases()
open(OUT, "w") do io
    println(io, "# fixture.toml — ext_diagnose_kernel_separability (refs #1649)")
    println(io, "# See PROVENANCE.md")
    println(io)
    for line in eachline(R_ORACLE)
        println(io, line)
    end
    println(io)
    _append_julia_toml!(io, cases)
end
println("Wrote ", OUT)