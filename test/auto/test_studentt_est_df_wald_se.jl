# Scorecard row fam_student_est_df: Wald SEs for β, Λ and σ when ν is estimated.
# ν is excluded. Comparator: |a-b| <= 1e-6 + 1e-4*max(|a|,|b|).
# sigma rows are the log-scale standard error (confint's `se` column).

using Test
using DelimitedFiles
using GLLVModels

# `Lambda[i,k]` contains a comma, so split each se.csv row on its last comma.
function _read_se(path)
    lines = readlines(path)
    out = Tuple{String,Float64}[]
    for line in lines[2:end]
        line = strip(line)
        isempty(line) && continue
        i = findlast(==(','), line)
        term = strip(line[1:i-1], ['"', ' '])
        push!(out, (term, parse(Float64, strip(line[i+1:end]))))
    end
    return out
end

const _FIX = joinpath(@__DIR__, "..", "fixtures", "fam_student_est_df_se")
const _R_LOGLIK = -1068.9467024692576160

_within(a, b) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))
_within_ll(a, b) = abs(a - b) <= 1e-6 + 1e-6 * max(abs(a), abs(b))

function _load_Y(path)
    raw = readdlm(path, ',', String)
    hdr = string.(raw[1, :])
    body = raw[2:end, :]
    ycols = sort(findall(h -> occursin(r"^y[0-9]+$", h), hdr), by = i -> parse(Int, hdr[i][2:end]))
    return permutedims(reduce(hcat, [parse.(Float64, body[:, j]) for j in ycols]))
end

@testset "fam_student_est_df Wald SEs vs gllvmTMB" begin
    Y = _load_Y(joinpath(_FIX, "student.csv"))
    fit = fit_gllvm(Y; family = StudentTFamily(), K = 1, disp_group = :species)
    @test fit isa StudentTFit
    @test fit.estimated_nu
    @test _within_ll(fit.loglik, _R_LOGLIK)

    ci = @test_logs (:warn, r"estimated ν is excluded") match_mode=:any confint(fit, Y; method = :wald)
    @test !any(startswith.(ci.term, "nu"))
    @test_throws ArgumentError confint(fit, Y; method = :profile)

    worst = 0.0
    for (term, rse) in _read_se(joinpath(_FIX, "se.csv"))
        j = findfirst(==(term), ci.term)
        @test j !== nothing
        j === nothing && continue
        @test isfinite(ci.se[j]) && ci.se[j] > 0
        @test _within(ci.se[j], rse)
        d = abs(ci.se[j] - rse)
        worst = max(worst, d / max(abs(ci.se[j]), abs(rse), 1e-6))
    end
    @info "fam_student_est_df max relative SE difference" worst
end
