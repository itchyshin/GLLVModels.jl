# gllvm-parity-tag: miss_gllvmTMB_wide
#
# Numeric pin of gllvm_tmb_wide, the Julia wide-matrix front end, against R's
# gllvmTMB_wide(Y, d = 2) on the committed Gaussian fixture.
#
# PROVENANCE
#   R generator : test/fixtures/gen_namespace_gaussian_w1_p1.R
#   R call      : gllvmTMB_wide(Y, d = 2, control = ctl)
#                 Y is 200 units × 6 traits (rownames site1.., colnames t1..t6)
#   R values    : test/fixtures/ns_gauss_w1_p1.toml section [wide]
#   R data      : test/fixtures/ns_gauss_p1_data.csv (long: unit, trait, value)
#   gllvmTMB    : 0.7.1 at 9539352f66f2db2cc26b1c393e67212a359b60c9
#   The generator asserts nlminb convergence 0 and a positive-definite Hessian.
#   Current gllvmTMB main (79f276a56) still builds
#   value ~ 0 + trait + latent(0 + trait | site, d = d) and still fixes
#   sigma_eps by the Q7 rule max(1e-3 * sd(y), 1e-6) (R/fit-multi.R).
#   This test does not re-fit R. It reads those recorded values.
#
# Comparator (scorecard): |a - b| <= 1e-6 + 1e-4 * max(|a|, |b|).
# Quantities: loglik, trait intercepts, ΛΛ' (rotation-invariant), unique SDs
# sd_B = sqrt(ψ²), and the Q7 residual. Standard errors are not on
# GaussianPerVarFit, so they are not asserted.
#
# The long CSV is traits-in-rows once loaded (package layout). gllvm_tmb_wide
# takes the transpose, which is the units × traits matrix R was given.
using Test
using GLLVModels
using Distributions: Poisson
using LinearAlgebra
using TOML
using SHA
using Statistics: std

const _WIDE_DIR = joinpath(@__DIR__, "fixtures")

# R's write.csv long data (unit, trait, value) -> traits × units matrix.
function _wide_load_long(path::AbstractString, trait_names::Vector{String}, n::Integer)
    Y = fill(NaN, length(trait_names), n)
    open(path) do io
        readline(io) == "\"unit\",\"trait\",\"value\"" || error("unexpected header in $path")
        for line in eachline(io)
            isempty(line) && continue
            parts = split(line, ",")
            t = findfirst(==(strip(parts[2], '"')), trait_names)
            t === nothing && error("unrecognised trait in $path")
            Y[t, parse(Int, strip(parts[1], '"'))] = parse(Float64, parts[3])
        end
    end
    return Y
end

# Row-major vector, as written by the R generator's rowmajor(), back to a matrix.
_wide_rowmajor(v, nrow, ncol) = permutedims(reshape(Float64.(v), ncol, nrow))

_wide_tol(a, b) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))

function _wide_rel(a, b)
    den = max(abs(a), abs(b))
    return den == 0 ? 0.0 : abs(a - b) / den
end

@testset "gllvm_tmb_wide refusals" begin
    Y = [1.0 2.0; 3.0 4.0; 5.0 6.0]   # 3 units × 2 traits
    @test_throws ArgumentError gllvm_tmb_wide(Y; d = 0)
    @test_throws ArgumentError gllvm_tmb_wide(Y; d = -1)
    @test_throws ArgumentError gllvm_tmb_wide(Y; d = 1.5)
    @test_throws ArgumentError gllvm_tmb_wide(Y; d = true)
    @test :gllvm_tmb_wide in names(GLLVModels)
    @test_throws ArgumentError gllvm_tmb_wide(Y; family = Poisson())
    @test_throws ArgumentError gllvm_tmb_wide(Y; X = nothing)
    @test_throws ArgumentError gllvm_tmb_wide(Y; REML = false)
end

@testset "gllvm_tmb_wide: missing, non-finite, short data" begin
    Ym = Matrix{Union{Missing,Float64}}([1.0 2.0; 3.0 missing; 5.0 6.0])
    @test_throws ArgumentError gllvm_tmb_wide(Ym; d = 1)
    Yn = [1.0 2.0; NaN 4.0; 5.0 6.0]
    @test_throws ArgumentError gllvm_tmb_wide(Yn; d = 1)
    @test_throws ArgumentError gllvm_tmb_wide(reshape([1.0, 2.0], 1, 2); d = 1)  # one unit
end

@testset "gllvm_tmb_wide matches fit_gaussian_pervar_gllvm on the transpose" begin
    # Deterministic traits × units matrix. The wide call passes units × traits.
    p, n = 4, 24
    loads = [0.8, -0.4, 0.6, 0.2]
    scores = [sin(0.3 * s) for s in 1:n]
    Y = loads * scores' .+ 0.2 .* [cos(0.15 * t * s) for t in 1:p, s in 1:n]
    wide = permutedims(Y)
    @test size(wide) == (n, p)
    c = max(1e-3 * std(vec(wide)), 1e-6)
    direct = fit_gaussian_pervar_gllvm(Y; K = 1, fixed_residual_sd = c)
    wrapped = gllvm_tmb_wide(wide; d = 1)
    @test wrapped isa GaussianPerVarFit
    @test wrapped.converged && direct.converged
    @test wrapped.fixed_residual_sd == c
    @test wrapped.loglik == direct.loglik
    @test wrapped.β == direct.β
    @test wrapped.Λ == direct.Λ
    @test wrapped.ψ² == direct.ψ²
end

@testset "gllvm_tmb_wide vs gllvmTMB_wide (Gaussian, d = 2)" begin
    fxp = joinpath(_WIDE_DIR, "ns_gauss_w1_p1.toml")
    fx = TOML.parsefile(fxp)
    @test fx["gllvmtmb_commit"] == "9539352f66f2db2cc26b1c393e67212a359b60c9"
    dp = joinpath(_WIDE_DIR, fx["data_file"])
    @test bytes2hex(sha256(read(dp))) == fx["data_sha256"]
    p, n = Int(fx["p"]), Int(fx["n"])
    Y_traits_units = _wide_load_long(dp, String.(fx["trait_names"]), n)
    @test all(isfinite, Y_traits_units)
    wide = permutedims(Y_traits_units)          # units × traits, the matrix R fitted
    @test size(wide) == (n, p)

    w = fx["wide"]
    @test w["call"] == "gllvmTMB_wide(Y, d = 2)"
    @test w["converged"] && w["pd_hessian"]
    r_beta = Float64.(w["beta"])
    r_L = _wide_rowmajor(w["Lambda"], p, 2)
    r_sdB = Float64.(w["sd_B"])
    r_ll = Float64(w["loglik"])
    r_c = Float64(w["sigma_eps_fixed"])
    c = max(1e-3 * std(vec(wide)), 1e-6)
    @test isapprox(c, r_c; atol = 1e-15, rtol = 0)

    fit = gllvm_tmb_wide(wide; d = 2)
    @test fit.converged
    @test fit.fixed_residual_sd == c
    LL = fit.Λ * fit.Λ'
    rLL = r_L * r_L'
    sdB = sqrt.(fit.ψ²)

    pairs = Tuple{String,Float64,Float64}[]
    push!(pairs, ("loglik", fit.loglik, r_ll))
    push!(pairs, ("sigma_eps", fit.fixed_residual_sd, r_c))
    for t in 1:p
        push!(pairs, ("beta[$t]", fit.β[t], r_beta[t]))
        push!(pairs, ("sd_B[$t]", sdB[t], r_sdB[t]))
    end
    for j in 1:p, i in 1:p
        push!(pairs, ("LL[$i,$j]", LL[i, j], rLL[i, j]))
    end

    max_abs = 0.0
    max_rel = 0.0
    worst = ""
    for (name, a, b) in pairs
        da = abs(a - b)
        dr = _wide_rel(a, b)
        if da > max_abs
            max_abs = da
        end
        if dr >= max_rel
            max_rel = dr
            worst = name
        end
        @test _wide_tol(a, b)
    end
    function _group(prefix)
        sub = [p for p in pairs if startswith(p[1], prefix)]
        ga = maximum(abs(a - b) for (_, a, b) in sub)
        gr = maximum(_wide_rel(a, b) for (_, a, b) in sub)
        return ga, gr
    end
    parts = ["loglik", "sigma_eps", "beta", "sd_B", "LL"]
    detail = join(["$name abs=$( _group(name)[1] ) rel=$( _group(name)[2] )" for name in parts], " | ")
    println("WIDE_PARITY n=$(length(pairs)) max_abs=$(max_abs) max_rel=$(max_rel) worst=$(worst) | $detail")
end
