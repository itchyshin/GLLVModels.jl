# refs #1649 — numeric twins for scorecard rows ext_extract_cross_correlations and
# ext_predict_cross_covariance on the cross_lineage_p1 Gaussian kernel_latent fixture.
#
# Oracle: test/parity/fixtures/scorecard_ext_cross_corr_cov.toml (gen_scorecard_ext_cross_corr_cov.R).
# Tolerance: |a - b| <= 1e-6 + 1e-4 * max(|a|, |b|) (scorecard comparator).

using Test
using GLLVModels
using LinearAlgebra
using TOML

const _XCC_FIX_DIR = joinpath(@__DIR__, "..", "parity", "fixtures")
const _XCC_DATA_DIR = joinpath(@__DIR__, "..", "fixtures")

parity_close(a::Real, b::Real) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))

function _parity_matrix!(M::AbstractMatrix, R::AbstractMatrix)
    size(M) == size(R) || error("matrix shape mismatch")
    for i in axes(M, 1), j in axes(M, 2)
        @test parity_close(M[i, j], R[i, j])
    end
end

function _cl_load_data(path::AbstractString, trait_names::Vector{String}, species::Vector{String},
                       n_site::Integer)
    Y = fill(NaN, length(trait_names), n_site)
    grp = zeros(Int, n_site)
    open(path) do io
        readline(io) == "\"site\",\"trait\",\"species\",\"value\"" || error("unexpected header in $path")
        for line in eachline(io)
            isempty(line) && continue
            parts = split(line, ",")
            site = parse(Int, parts[1])
            t = findfirst(==(strip(parts[2], '"')), trait_names)
            s = findfirst(==(strip(parts[3], '"')), species)
            (t === nothing || s === nothing) && error("unrecognised trait or species in $path")
            Y[t, site] = parse(Float64, parts[4])
            grp[site] = s
        end
    end
    return Y, grp
end

function _cl_load_K(path::AbstractString, species::Vector{String})
    lines = filter(!isempty, readlines(path))
    String.(strip.(split(lines[1], ","), '"')) == species || error("unexpected header in $path")
    length(lines) == length(species) + 1 || error("unexpected row count in $path")
    return reduce(vcat, [permutedims(parse.(Float64, split(l, ","))) for l in lines[2:end]])
end

@testset "scorecard #1649: ext_extract_cross_correlations & ext_predict_cross_covariance" begin
    oracle_path = joinpath(_XCC_FIX_DIR, "scorecard_ext_cross_corr_cov.toml")
    if !isfile(oracle_path)
        @warn "scorecard cross-row oracle absent" oracle_path
        @test_skip false
    else
        ox = TOML.parsefile(oracle_path)
        sp = vcat(["H$i" for i in 1:8], ["P$i" for i in 1:8])
        tr = String["h_size", "h_defence", "p_size", "p_attack"]
        dp = joinpath(_XCC_DATA_DIR, "cross_lineage_p1_data.csv")
        kp = joinpath(_XCC_DATA_DIR, "cross_lineage_p1_K.csv")
        Y, grp = _cl_load_data(dp, tr, sp, 64)
        K = _cl_load_K(kp, sp)
        K_eff = K + 1e-8 * I

        fit = fit_kernel_latent_gllvm(Y, K_eff, grp, 3; name = :cross, g_tol = 1e-8, iterations = 2000)
        @test fit.converged
        @test parity_close(fit.loglik, Float64(ox["fit"]["loglik"]))

        host_i = [1, 2]
        partner_j = [3, 4]
        r_sub = reshape(Float64.(ox["extract_cross_correlations"]["matrix"]), length(host_i), length(partner_j))

        sub = extract_cross_correlations(fit; level = :cross,
                                         traits_i = host_i, traits_j = partner_j)
        @test size(sub) == size(r_sub)
        _parity_matrix!(sub, r_sub)

        pc = ox["predict_cross_covariance"]
        row_levels = [findfirst(==(s), sp) for s in pc["row_levels"]]
        col_levels = [findfirst(==(s), sp) for s in pc["col_levels"]]
        row_traits = [findfirst(==(t), tr) for t in pc["row_traits"]]
        col_traits = [findfirst(==(t), tr) for t in pc["col_traits"]]
        out = predict_cross_covariance(fit, K; level = :cross,
                                       row_levels = row_levels, col_levels = col_levels,
                                       row_traits = row_traits, col_traits = col_traits)
        # The R oracle rows are in expand.grid order (row_level fastest). The Julia rows keep
        # the GllvmFit method's order (row_level slowest). Sort by the grid key to compare.
        jl_rows = [(out.row_level[i], out.col_level[i], out.row_trait[i], out.col_trait[i],
                    out.covariance[i], out.kernel_value[i], out.gamma_shape[i])
                   for i in eachindex(out.covariance)]
        r_cov = Float64.(pc["covariance"])
        r_kv = Float64.(pc["kernel_value"])
        r_gs = Float64.(pc["gamma_shape"])
        r_rl = [findfirst(==(s), sp) for s in pc["row_levels"]]
        r_cl = [findfirst(==(s), sp) for s in pc["col_levels"]]
        r_rt = [findfirst(==(t), tr) for t in pc["row_traits"]]
        r_ct = [findfirst(==(t), tr) for t in pc["col_traits"]]
        r_rows = NTuple{7, Float64}[]
        idx = 0
        for ct in r_ct, rt in r_rt, cl in r_cl, rl in r_rl
            idx += 1
            push!(r_rows, (Float64(rl), Float64(cl), Float64(rt), Float64(ct),
                           r_cov[idx], r_kv[idx], r_gs[idx]))
        end
        sort_jl = sort(jl_rows)
        sort_r = sort(r_rows)
        @test length(sort_jl) == length(sort_r) == 16
        @test sort(map(first, sort_jl)) == sort(map(first, sort_r))  # same grid keys
        for (a, b) in zip(sort_jl, sort_r)
            @test a[1:4] == b[1:4]
        end
        @test all(parity_close(a[5], b[5]) for (a, b) in zip(sort_jl, sort_r))
        @test all(parity_close(a[6], b[6]) for (a, b) in zip(sort_jl, sort_r))
        @test all(parity_close(a[7], b[7]) for (a, b) in zip(sort_jl, sort_r))
    end
end
