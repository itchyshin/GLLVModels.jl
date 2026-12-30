# gllvm-parity-tag: miss_pedigree (scorecard row MISSING_IN_JULIA → parity pin)
#
# Numeric twin of gllvmTMB pedigree_to_A and pedigree_to_Ainv_sparse vs a frozen
# R oracle (test/fixtures/parity_miss_pedigree/oracle.json). Regenerate with:
#   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript test/fixtures/parity_miss_pedigree/gen_pedigree_oracle.R
#
# Comparator (scorecard): |a-b| <= 1e-6 + 1e-4*max(|a|,|b|).

using Test
using GLLVModels
using TOML
using LinearAlgebra
using SparseArrays

const _PED_ORACLE = joinpath(@__DIR__, "fixtures", "parity_miss_pedigree", "oracle.toml")
const _PED_CMP_ATOL = 1e-6
const _PED_CMP_RTOL = 1e-4

_scorecard_close(a::Real, b::Real) = abs(a - b) <= _PED_CMP_ATOL + _PED_CMP_RTOL * max(abs(a), abs(b))

function _scorecard_maxdiff(a::AbstractArray{<:Real}, b::AbstractArray{<:Real})
    mx = 0.0
    @inbounds for i in eachindex(a, b)
        d = abs(a[i] - b[i])
        tol = _PED_CMP_ATOL + _PED_CMP_RTOL * max(abs(a[i]), abs(b[i]))
        d > tol && (mx = max(mx, d / max(tol, 1e-300)))
    end
    return mx
end

function _oracle_pedigree_namedtuple(oracle)
    ped = oracle["pedigree"]
    sire = Vector{Union{Missing,String}}(undef, length(ped["sire"]))
    dam = Vector{Union{Missing,String}}(undef, length(ped["dam"]))
    @inbounds for i in eachindex(sire)
        s = ped["sire"][i]
        d = ped["dam"][i]
        sire[i] = (s === nothing || s == "NA") ? missing : String(s)
        dam[i] = (d === nothing || d == "NA") ? missing : String(d)
    end
    return (id = String.(ped["id"]), sire = sire, dam = dam)
end

function _sparse_from_oracle(oracle)
    n = Int(oracle["n"])
    i = collect(Int.(oracle["Ainv_i"]))
    p = collect(Int.(oracle["Ainv_p"]))
    x = collect(Float64.(oracle["Ainv_x"]))
    rows = Int[]
    cols = Int[]
    vals = Float64[]
    for col in 1:n
        for k in (p[col] + 1):p[col + 1]
            push!(rows, i[k])
            push!(cols, col)
            push!(vals, x[k])
        end
    end
    return sparse(rows, cols, vals, n, n)
end

@testset "parity miss_pedigree: pedigree_to_A / pedigree_to_Ainv_sparse vs gllvmTMB oracle" begin
    oracle = TOML.parsefile(_PED_ORACLE)
    @test oracle["schema_version"] == "parity-miss-pedigree-oracle-1"
    ped = _oracle_pedigree_namedtuple(oracle)
    n = Int(oracle["n"])
    A_r = reshape(Float64.(oracle["A_rowmajor"]), n, n)'

    A_j = pedigree_to_A(ped)
    @test size(A_j) == (n, n)
    @test _scorecard_maxdiff(A_j, A_r) == 0.0
    for i in 1:n, j in 1:n
        @test _scorecard_close(A_j[i, j], A_r[i, j])
    end

    Q_r = _sparse_from_oracle(oracle)
    Q_j = pedigree_to_Ainv_sparse(ped)
    @test size(Q_j) == (n, n)
    @test _scorecard_maxdiff(Matrix(Q_j), Matrix(Q_r)) == 0.0
    @test Q_j == Q_r

    # Exercise the newly supported row-table route against the same R values.
    rows = [(id = ped.id[i], sire = ped.sire[i], dam = ped.dam[i]) for i in eachindex(ped.id)]
    @test _scorecard_maxdiff(pedigree_to_A(rows), A_r) == 0.0
    @test _scorecard_maxdiff(Matrix(pedigree_to_Ainv_sparse(rows)), Matrix(Q_r)) == 0.0

    # Internal consistency: sparse inverse matches dense A (diagnostic, tighter than scorecard tol).
    @test maximum(abs.(Matrix(Q_j) * A_j - I)) ≤ 1e-8
end

println("parity-miss-pedigree-tests-ok")