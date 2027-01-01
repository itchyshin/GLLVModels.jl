# rows5_jl.jl <row_id> <datadir> <outdir> -- Julia side of rows5.tsv. Same row and key conventions as rows_jl.jl (draft PR 1657):
# JROW[id](DATADIR) -> Dict of quantities. Run as a script it writes <outdir>/<row_id>.J.tsv; included, it only defines the rows.
using GLLVModels, LinearAlgebra
@isdefined(JROW) || (JROW = Dict{String, Function}())
function r5_csv(DATADIR, f)   # numeric csv -> (matrix, column names)
    ls = filter(!isempty, readlines(joinpath(DATADIR, f)))
    permutedims(reduce(hcat, [parse.(Float64, strip.(split(l, ','))) for l in ls[2:end]])), [String(strip(h, '"')) for h in split(ls[1], ',')]
end
r5_mat(DATADIR, f) = r5_csv(DATADIR, f)[1]
r5_kernel(DATADIR, rho) = Matrix(make_cross_kernel(r5_mat(DATADIR, "cross_AH.csv"), r5_mat(DATADIR, "cross_AP.csv"), r5_mat(DATADIR, "cross_W.csv"); rho = rho))

JROW["ext_predict_cross_covariance"] = function (DATADIR)
    Y = permutedims(r5_mat(DATADIR, "cross.csv")[:, 2:end]); K = r5_kernel(DATADIR, 0.5)
    f = fit_kernel_latent_gllvm(Y, K + 1e-8I, collect(1:size(Y, 2)), 1; name = :g)
    P = predict_cross_covariance(f, K; level = :g, row_levels = [7, 1, 24, 2], col_levels = [40, 25, 31], row_traits = [2, 1], col_traits = [3, 4])
    o = Dict{String, Any}("ll" => f.loglik, "nrow" => length(P.covariance), "conv" => f.converged, ".rule" => "exact")
    for r in eachindex(P.covariance)   # keyed by level and trait, so the two row orders do not matter
        k = join((P.row_level[r], P.col_level[r], P.row_trait[r], P.col_trait[r]), ".")
        o["cov.$k"] = P.covariance[r]; o["K.$k"] = P.kernel_value[r]; o["G.$k"] = P.gamma_shape[r]
    end
    o
end

function r5_sep_out!(o, tag, s)   # classes and recommendations as codes, because compare.py compares numbers only
    cl = ["near_orthogonal", "moderate", "high"]; rec = ["separable_candidate", "sensitivity_required", "collapse_or_single_covariance"]
    for p in s.pairs
        k = "$tag.$(p.level_1).$(p.level_2)"
        o["sim.$k"] = p.similarity; o["class.$k"] = findfirst(==(p.overlap_class), cl); o["rec.$k"] = findfirst(==(p.recommendation), rec)
    end
    o
end
JROW["ext_diagnose_kernel_separability"] = function (DATADIR)
    phy = r5_kernel(DATADIR, 0.5); neg = r5_kernel(DATADIR, -0.9); dst = r5_mat(DATADIR, "sep_dist.csv"); rnd = r5_mat(DATADIR, "sep_rand.csv")
    lab = string.("n", axes(phy, 1)); rv = reverse(axes(phy, 1)); o = Dict{String, Any}(".rule" => "exact")
    r5_sep_out!(o, "four", diagnose_kernel_separability((phy = phy, neg = neg, dst = dst, rnd = rnd)))
    r5_sep_out!(o, "reord", diagnose_kernel_separability((phy = phy, dst = dst[rv, rv]); levels = [lab, lab[rv]]))   # same nodes, other order
    r5_sep_out!(o, "thr", diagnose_kernel_separability((phy = phy, dst = dst); thresholds = (near_orthogonal = 0.9, high = 0.95)))
    r5_sep_out!(o, "diag", diagnose_kernel_separability((a = Matrix(1.0I, 5, 5), b = Matrix(2.0I, 5, 5), c = ones(5, 5))))   # no off-diagonal signal
end

if isdefined(GLLVModels, :fit_per_trait_random_slope_gaussian)   # open PR 2065; without it the row is MISSING_IN_JULIA
    JROW["ext_slope_sd_ci"] = function (DATADIR)
        D = r5_mat(DATADIR, "slope.csv"); g = Int.(D[:, 1]); x = D[:, 2:2]; Y = permutedims(D[:, 3:end]); Z = hcat(ones(length(g)), x)
        f = fit_per_trait_random_slope_gaussian(Y, g, Z; X = x)
        o = Dict{String, Any}("ll" => f.loglik, "d.sigma_eps" => f.sigma_eps, "conv" => f.converged, ".rule" => "exact")
        for j in axes(Y, 1); o["b.t$j"] = f.intercepts[j]; o["g.t$j"] = f.beta[j, 1]; o["d.sd_int.$j"] = f.sigma[j, 1]; end
        for lv in (95, 80), r in filter(r -> r.term == "slope", slope_sd_ci(f; level = lv / 100))
            j = findfirst(==(r.trait), f.trait_names)   # rows by trait name
            o["est.$lv.$j"] = r.estimate; o["lo.$lv.$j"] = r.lower; o["hi.$lv.$j"] = r.upper; o["selog.$lv.$j"] = r.se_transformed
        end
        o
    end
end

JROW["ext_profile_ci_total_variance"] = function (DATADIR)   # one column per unit: only the total variance is identified, and only it is compared
    Y = permutedims(r5_mat(DATADIR, "total_var.csv")[:, 2:end]); p, n = size(Y)
    X = zeros(p, n, p); for j in 1:p; X[j, :, j] .= 1; end
    f = fit_gaussian_gllvm(Y; K = 1, has_diag = true, X = X)
    o = Dict{String, Any}("ll" => f.logLik, "conv" => f.converged, ".rule" => "exact")
    for j in 1:p
        r = profile_ci_total_variance(f, j; level = 0.95, y = Y, X = X)
        r.method == :profile || error("trait $j: interval method is $(r.method), not profile")
        o["b.t$j"] = f.pars.β[j]; o["est.95.$j"] = r.estimate; o["lo.95.$j"] = r.lower; o["hi.95.$j"] = r.upper
    end
    o
end

JROW["ext_extract_cross_correlations_formula"] = function (DATADIR)   # formula only: Sigma comes from the R fit (rows5_data.R)
    o = Dict{String, Any}(".rule" => "exact")
    for lr in ("auto", "none")
        S, nm = r5_csv(DATADIR, "nominal_Sigma_$lr.csv")
        for r in extract_cross_correlations(S, findall(startswith("cat:"), nm); names = nm, is_covariance = true).table
            o["mr.$lr.$(r.partner)"] = r.multiple_r
        end
    end
    o
end

if abspath(PROGRAM_FILE) == @__FILE__
    row, datadir, outdir = ARGS; base = replace(row, r"_seed2$" => ""); dat = base == row ? datadir : joinpath(datadir, "seed2")
    v = try JROW[base](dat) catch e; Dict{String, Any}(".error" => first(sprint(showerror, e), 400)) end
    open(joinpath(outdir, "$row.J.tsv"), "w") do io
        for (k, x) in sort!(collect(v); by = first)
            println(io, startswith(k, ".") ? "#" * k[2:end] : k, '\t', x isa Number ? Float64(x) : replace(string(x), r"[\t\n\r]+" => " "))
        end
    end
end
