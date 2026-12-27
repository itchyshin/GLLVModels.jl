using Test
using GLLVModels
using Random
using Distributions: Normal

# Plot-ready data twins of gllvmTMB::plot_Sigma_table / plot_Sigma_heatmap / plot_correlations.
# Parity target: R's attr(plot_*(...), "gllvmTMB_data") at gllvmTMB c6a2bce, stored as CSV in
# test/fixtures/parity_plot_sigma (see PROVENANCE.md there). R is not needed to run this file.

const _FIX = joinpath(@__DIR__, "..", "fixtures", "parity_plot_sigma")

# --- CSV reader for the fixtures (R write.csv: quoted text, commas allowed inside quotes) -----
_csv_fields(l) = [m.match for m in eachmatch(r"\"[^\"]*\"|[^,]+", l)]
function _read_fixture(name)
    ls = readlines(joinpath(_FIX, name * ".csv"))
    hdr = [strip(h, '"') for h in _csv_fields(ls[1])]
    cols = Dict(h => Any[] for h in hdr)
    for l in ls[2:end]
        for (h, v) in zip(hdr, _csv_fields(l))
            push!(cols[h], v)
        end
    end
    return hdr, cols
end
function _typed(vals)
    if all(v -> v in ("TRUE", "FALSE"), vals)
        return [v == "TRUE" for v in vals]
    elseif all(v -> v == "NA" || tryparse(Float64, v) !== nothing, vals) && !any(v -> startswith(v, "\""), vals)
        return [v == "NA" ? NaN : parse(Float64, v) for v in vals]
    else
        return [strip(v, '"') for v in vals]
    end
end

# scorecard tolerance (compare.py): |a-b| <= 1e-6 + 1e-4 max(|a|,|b|), absolute 1e-4 floor below 0.05
_fit_ok(a, b) = (isnan(a) && isnan(b)) ||
    abs(a - b) <= (max(abs(a), abs(b)) < 0.05 ? 1e-4 : 1e-6) + 1e-4 * max(abs(a), abs(b))
_exact_ok(a, b) = (isnan(a) && isnan(b)) || isapprox(a, b; rtol = 1e-13, atol = 1e-13)

# Columns that exist only to carry R text/duplicates: validation_row differs by engine, and
# .estimate/.lower/.upper repeat estimate/lower/upper (kept as `estimate` for plot_correlations).
const _SKIP_R = Set(["validation_row", ".lower", ".upper"])

function _compare_to_r(data, name; ok)
    @testset "$name" _compare_to_r_body(data, name, ok)
end
function _compare_to_r_body(data, name, ok)
    hdr, cols = _read_fixture(name)
    nr = length(first(values(cols)))
    @test length(data) == nr
    length(data) == nr || return
    for h in hdr
        h in _SKIP_R && continue
        jname = Symbol(startswith(h, ".") ? h[2:end] : h)
        @test hasproperty(first(data), jname)
        hasproperty(first(data), jname) || continue
        rv = _typed(cols[h])
        jv = [getproperty(r, jname) for r in data]
        if eltype(rv) <: AbstractFloat && !(h in ("y", "i", "j"))
            good = all(ok(a, Float64(b)) for (a, b) in zip(rv, jv))
            good || @info "column differs from R" name h first(rv, 4) first(jv, 4)
            @test good
        elseif eltype(rv) <: AbstractFloat
            @test Int.(rv) == Int.(jv)
        else
            good = rv == jv
            good || @info "column differs from R" name h first(rv, 4) first(jv, 4)
            @test good
        end
    end
end

# --- tables mirroring the R generator ---------------------------------------------------------
const _RT = ["length", "mass", "wing"]
const _sigma_rows = [(level = "unit", trait_i = ti, trait_j = tj, estimate = e, lower = NaN, upper = NaN,
                      matrix = "Sigma", component = "total", diagonal = false, triangle = "upper")
                     for (ti, tj, e) in (("length", "mass", 0.22), ("length", "wing", -0.08), ("mass", "wing", 0.15))]

function _mk(level, est; matrix = "Sigma")
    tr = ["a", "b", "c", "d"]; rows = NamedTuple[]; k = 0
    for j in 1:4, i in 1:j
        k += 1
        push!(rows, (level = level, trait_i = tr[i], trait_j = tr[j], i = i, j = j, estimate = est[k],
                     lower = est[k] - 0.1, upper = est[k] + 0.1, matrix = matrix, component = "total",
                     diagonal = i == j, triangle = i == j ? "diagonal" : "upper", scale = "latent"))
    end
    return rows
end
const _e1 = [1.10, 0.31, 0.95, -0.42, 0.18, 1.32, 0.07, -0.55, 0.26, 0.83]
const _e2 = [0.90, -0.12, 1.21, 0.44, 0.09, 1.05, -0.61, 0.23, -0.30, 0.77]
function _rows2()
    r = vcat(_mk("unit", _e1), _mk("unit_obs", _e2))
    for k in (2, 14)
        r[k] = merge(r[k], (lower = NaN,))
    end
    return r
end
import Tables
# a Tables.jl source that can be read once (a second pass sees zero rows)
struct _OnePassTable; rows::Vector{NamedTuple}; it::Base.RefValue{Any}; end
_onepass(v) = _OnePassTable(v, Ref{Any}(Iterators.Stateful(v)))
Tables.istable(::Type{_OnePassTable}) = true
Tables.rowaccess(::Type{_OnePassTable}) = true
# filter(Returns(true), ...) hides the Stateful's length: on Julia 1.10 it counts only the
# REMAINING items, so Tables.jl (which sizes columns after taking row 1) under-allocates.
Tables.rows(o::_OnePassTable) = Iterators.filter(Returns(true), o.it[])
Tables.schema(o::_OnePassTable) = Tables.Schema(keys(o.rows[1]), typeof.(values(o.rows[1])))

const _corr_tbl = [(tier = t, trait_i = a, trait_j = b, correlation = c, lower = lo, upper = hi, method = m)
                   for (t, a, b, c, lo, hi, m) in (
    ("unit", "a", "b", 0.45, 0.30, 0.58, "fisher-z"), ("unit", "a", "c", -0.20, -0.35, -0.04, "fisher-z"),
    ("unit", "b", "c", 0.61, 0.50, 0.70, "fisher-z"), ("unit_obs", "a", "b", 0.12, NaN, NaN, "none"),
    ("unit_obs", "b", "c", -0.74, -0.80, -0.66, "wald"))]

@testset "plot_Sigma_table / plot_Sigma_heatmap / plot_correlations data" begin

    @testset "parity with R, table input (exact)" begin
        r2 = _rows2()
        _compare_to_r(plot_Sigma_table(_sigma_rows).data, "tbl_basic"; ok = _exact_ok)
        _compare_to_r(plot_Sigma_table(r2; include_diagonal = true, sort = :magnitude).data, "tbl_mag_diag"; ok = _exact_ok)
        _compare_to_r(plot_Sigma_table(r2; facet = :none, sort = :trait).data, "tbl_nofacet_trait"; ok = _exact_ok)
        _compare_to_r(plot_Sigma_table(r2; sort = :level).data, "tbl_level"; ok = _exact_ok)
        _compare_to_r(plot_Sigma_table(r2; show_intervals = false).data, "tbl_nointerval"; ok = _exact_ok)
        _compare_to_r(plot_Sigma_heatmap(r2).data, "hm_cov"; ok = _exact_ok)
        _compare_to_r(plot_Sigma_heatmap(r2; facet = :none, include_diagonal = false, label_digits = 3).data,
                      "hm_cov_nofacet"; ok = _exact_ok)
        _compare_to_r(plot_correlations(_corr_tbl).data, "corr_tbl"; ok = _exact_ok)
        _compare_to_r(plot_correlations(_corr_tbl; facet = :none, sort = :magnitude).data, "corr_tbl_nofacet"; ok = _exact_ok)
        levels = Dict(split(l, '\t')[1] => split(split(l, '\t')[2], ';') for l in readlines(joinpath(_FIX, "trait_levels.tsv")))
        @test plot_Sigma_heatmap(r2).meta.trait_levels == levels["hm_cov"]
    end

    @testset "parity with R, fitted Gaussian latent(d = 2) (scorecard tolerance)" begin
        W = _read_fixture("gauss_k2")[2]
        yn = ["y$k" for k in 1:6]
        Y = permutedims(reduce(hcat, [parse.(Float64, W[h]) for h in yn]))   # p x n, as the scorecard harness
        fit = fit_gllvm(Y; family = Normal(), K = 2)
        @test fit.converged
        tn = ["t$k" for k in 1:6]
        _compare_to_r(plot_Sigma_table(fit; trait_names = tn).data, "fit_table_cov"; ok = _fit_ok)
        _compare_to_r(plot_Sigma_table(fit; measure = :correlation, entries = :all, include_diagonal = false,
                                       sort = :magnitude, trait_names = tn).data, "fit_table_cor_all"; ok = _fit_ok)
        _compare_to_r(plot_Sigma_table(fit; part = :shared, entries = :unique, include_diagonal = true,
                                       sort = :trait, trait_names = tn).data, "fit_table_shared"; ok = _fit_ok)
        _compare_to_r(plot_Sigma_heatmap(fit; trait_names = tn).data, "fit_heatmap_cor"; ok = _fit_ok)
        _compare_to_r(plot_Sigma_heatmap(fit; measure = :covariance, entries = :unique, trait_names = tn).data,
                      "fit_heatmap_cov"; ok = _fit_ok)
        _compare_to_r(plot_correlations(fit; tier = :unit, trait_names = tn).data, "fit_corr"; ok = _fit_ok)
        levels = Dict(split(l, '\t')[1] => split(split(l, '\t')[2], ';') for l in readlines(joinpath(_FIX, "trait_levels.tsv")))
        @test plot_Sigma_heatmap(fit; trait_names = tn).meta.trait_levels == levels["fit_heatmap_cor"]

        # values equal the extractors (no second computation path)
        S = extract_Sigma(fit; level = :unit, part = :total).Sigma
        d = plot_Sigma_table(fit; entries = :all, include_diagonal = true, sort = :trait).data
        @test all(r.estimate == S[r.i, r.j] for r in d)
        R = extract_correlations(fit)
        c = plot_correlations(fit).data
        @test all(r.correlation == R[findfirst(==(r.trait_i), ["trait_$k" for k in 1:6]),
                                     findfirst(==(r.trait_j), ["trait_$k" for k in 1:6])] for r in c)
        @test length(c) == 15 && all(isnan, (r.lower for r in c)) && all(r -> r.method == "none", c)

        @testset "unique part and levels of a fit" begin
            u = plot_Sigma_table(fit; part = :unique, include_diagonal = true)
            @test all(r -> r.matrix == "Psi" && r.diagonal && r.component == "unique", u.data)
            two = plot_Sigma_table(fit; level = [:unit, "unit_obs"], entries = :diag, include_diagonal = true)
            @test two.meta.level == ["unit", "unit_obs"] && length(two.data) == 12
            none = plot_Sigma_table(fit; level = [:unit, :unit_obs], entries = :diag, include_diagonal = true, facet = :none)
            @test all(r.facet == "All rows" && occursin(" | ", r.pair_label) for r in none.data)
            @test_throws ArgumentError plot_Sigma_table(fit; level = :nonsense)
            @test_throws ArgumentError plot_correlations(fit; tier = :site)
            @test_throws ArgumentError plot_correlations(fit; pair = ("trait_1", "nope"))
            @test length(plot_correlations(fit; pair = ("trait_3", "trait_1")).data) == 1
        end
    end

    @testset "entries, diagonal, sort, facet (table input)" begin
        r2 = _rows2()
        n(; kw...) = length(plot_Sigma_table(r2; kw...).data)
        # entries are not re-filtered for table input (R filters only the diagonal); counts follow the rows
        @test n() == 2 * 6                                   # diagonal dropped by default
        @test n(include_diagonal = true) == 20
        d = plot_Sigma_table(r2; sort = :estimate).data
        @test issorted([(r.facet, r.estimate) for r in d])
        m = plot_Sigma_table(r2; sort = :magnitude, facet = :none).data
        @test issorted(abs.(getproperty.(m, :estimate)))
        @test [r.y for r in m] == collect(length(m):-1:1)
        @test [r.row_key for r in m] == ["$(k)__" * r.pair_label for (k, r) in enumerate(m)]
        # String choices, Symbol choices, and missing bounds behave alike
        a = plot_Sigma_table(r2; sort = "magnitude", facet = "none").data
        @test isequal(a, m)
        miss = [merge(r, (lower = missing, upper = missing)) for r in _sigma_rows]
        pm = plot_Sigma_table(miss)
        @test all(r -> isnan(r.lower) && !r.has_interval && !r.draw_interval, pm.data)
        @test pm.meta.interval_status == "none"
        @test plot_Sigma_table(r2).meta.interval_status == "partial"
        @test plot_Sigma_table(_mk("unit", _e1)).meta.interval_status == "provided"
        # diagonal rows are labelled "<trait> variance"
        dd = plot_Sigma_table(r2; include_diagonal = true).data
        @test count(r -> endswith(r.pair_label, " variance"), dd) == 8
        # level names go through the canonical mapping
        bw = vcat(_mk("B", _e1), _mk("W", _e2))
        @test plot_Sigma_table(bw).meta.level == ["unit", "unit_obs"]
        # sign column and tie-break by pair label
        tie = [(level = "unit", trait_i = "a", trait_j = t, estimate = 0.0, lower = NaN, upper = NaN,
                matrix = "Sigma", component = "total", diagonal = false, triangle = "upper") for t in ("c", "b")]
        td = plot_Sigma_table(tie).data
        @test [r.pair_label for r in td] == ["a - b", "a - c"] && all(r -> r.sign == "zero", td)
    end

    @testset "heatmap details" begin
        cov = plot_Sigma_heatmap(_rows2(); measure = :covariance)
        @test cov.meta.fill_limits == (-1.32, 1.32) && !cov.meta.is_correlation && cov.meta.fill_name == "Estimate"
        @test cov.meta.interval_status == "not_displayed"
        @test [r.label for r in cov.data][1:3] == ["1.10", "0.31", "0.95"]
        @test all(r -> r.trait_x == r.trait_j && r.trait_y == r.trait_i, cov.data)
        corr = vcat([merge(r, (matrix = "R", estimate = clamp(r.estimate, -1.2, 1.2))) for r in _mk("unit", _e1)])
        h = plot_Sigma_heatmap(corr)
        @test h.meta.fill_limits == (-1.0, 1.0) && h.meta.is_correlation
        @test maximum(r.fill_estimate for r in h.data) == 1.0   # clamped to [-1, 1]
        @test all(r.label_colour == (abs(r.fill_estimate) >= 0.55 ? "light" : "dark") for r in h.data)
        @test plot_Sigma_heatmap(_rows2(); label_digits = 0).data[1].label == "1"
        # heatmap tables need no lower/upper columns
        slim = [Base.structdiff(r, NamedTuple{(:lower, :upper)}) for r in _rows2()]
        @test length(plot_Sigma_heatmap(slim).data) == 20
        @test_throws ArgumentError plot_Sigma_table(slim)    # forest needs the bounds
    end

    @testset "named refusals" begin
        r2 = _rows2()
        msg(f) = try; f(); ""; catch e; e isa ArgumentError ? e.msg : rethrow(); end
        @test occursin("`entries`", msg(() -> plot_Sigma_table(r2; entries = :middle)))
        @test occursin("plot_Sigma_table", msg(() -> plot_Sigma_table(r2; entries = :middle)))
        @test occursin("`part`", msg(() -> plot_Sigma_table(r2; part = :phylo)))
        @test occursin("`measure`", msg(() -> plot_Sigma_table(r2; measure = :precision)))
        @test occursin("`facet`", msg(() -> plot_Sigma_table(r2; facet = :wrap)))
        @test occursin("`sort`", msg(() -> plot_Sigma_table(r2; sort = :random)))
        @test occursin("plot_Sigma_heatmap", msg(() -> plot_Sigma_heatmap(r2; entries = :middle)))
        @test occursin("plot_correlations", msg(() -> plot_correlations(_corr_tbl; sort = :random)))
        @test occursin("`show_intervals`", msg(() -> plot_Sigma_table(r2; show_intervals = 1)))
        @test occursin("`label_digits`", msg(() -> plot_Sigma_heatmap(r2; label_digits = -1)))
        @test occursin("missing required column", msg(() -> plot_Sigma_table([(a = 1,)])))
        @test occursin("estimate", msg(() -> plot_Sigma_table([(level = "unit",)])))
        @test occursin("correlation", msg(() -> plot_correlations([(tier = "unit", trait_i = "a", trait_j = "b")])))
        @test occursin("Tables.jl", msg(() -> plot_Sigma_table(42)))
        @test occursin("no Sigma table rows", msg(() -> plot_Sigma_table(filter(r -> r.diagonal, r2))))
        @test occursin("no correlation rows", msg(() -> plot_correlations(_corr_tbl[1:0])))
        @test plot_Sigma_table(filter(r -> r.diagonal, r2); include_diagonal = true).data |> length == 8
    end

    @testset "fit-input refusals" begin
        Random.seed!(11)
        Y = randn(4, 60) .+ randn(1, 60) .* [1.0, 0.8, -0.6, 0.3]
        fit = fit_gllvm(Y; family = Normal(), K = 1)
        @test_throws ArgumentError plot_Sigma_table(fit; measure = :correlation, part = :shared)
        @test_throws ArgumentError plot_Sigma_table(fit; trait_names = ["a", "b"])
        @test length(plot_Sigma_table(fit).data) == 6      # upper triangle of 4 traits, no diagonal
        @test length(plot_Sigma_heatmap(fit).data) == 16   # R default: all entries with diagonal
        @test all(r -> r.diagonal ? r.estimate ≈ 1 : true, plot_Sigma_heatmap(fit).data)
    end

    @testset "TwoLevelFit input equals the extractors" begin
        Random.seed!(5)
        ind = repeat(1:30, inner = 4)
        zb = randn(30)[ind]; zw = randn(120)
        Y = [1.0, 0.7, -0.5, 0.4] .* zb' .+ [0.3, -0.6, 0.5, 0.8] .* zw' .+ 0.4 .* randn(4, 120)
        tf = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1)
        for (lv, corr) in ((:unit, correlation_B(tf)), (:unit_obs, correlation_W(tf)))
            c = plot_correlations(tf; tier = lv).data
            @test length(c) == 6 && all(r -> r.tier == String(lv), c)
            @test all(r -> r.correlation == corr[parse(Int, r.trait_i[end]), parse(Int, r.trait_j[end])], c)
            S = extract_Sigma(tf; level = lv).Sigma
            t = plot_Sigma_table(tf; level = lv, entries = :unique, include_diagonal = true).data
            @test length(t) == 10 && all(r -> r.estimate == S[r.i, r.j], t)
        end
    end
    @testset "remaining refusals and keyword values (fit input)" begin
        Random.seed!(11)
        Y = randn(4, 60) .+ randn(1, 60) .* [1.0, 0.8, -0.6, 0.3]
        fit = fit_gllvm(Y; family = Normal(), K = 1)
        msg(f) = try; f(); ""; catch e; e isa ArgumentError ? e.msg : rethrow(); end
        # non-Symbol/String level, tier and malformed pair name the argument
        @test occursin("`level`", msg(() -> plot_Sigma_table(fit; level = 1)))
        @test occursin("`level`", msg(() -> plot_Sigma_table(fit; level = [:unit, 2])))
        @test occursin("`tier`", msg(() -> plot_correlations(fit; tier = 1)))
        @test occursin("`pair`", msg(() -> plot_correlations(fit; pair = ("trait_1",))))
        @test occursin("`pair`", msg(() -> plot_correlations(fit; pair = "trait_1")))
        @test occursin("`show_intervals`", msg(() -> plot_correlations(fit; show_intervals = "yes")))
        @test occursin("`facet`", msg(() -> plot_correlations(fit; facet = :wrap)))
        @test occursin("`part`", msg(() -> plot_Sigma_heatmap(fit; part = :phylo)))
        @test occursin("only available with `part = :total`", msg(() -> plot_Sigma_heatmap(fit; part = :shared)))
        @test occursin("no Sigma table rows", msg(() -> plot_Sigma_table(fit; entries = :diag)))
        # entries not exercised elsewhere: :lower and :offdiag from a fit
        lo = plot_Sigma_table(fit; entries = :lower).data
        @test length(lo) == 6 && all(r -> r.triangle == "lower" && r.i > r.j, lo)
        off = plot_Sigma_table(fit; entries = :offdiag).data
        @test length(off) == 12 && all(r -> r.i != r.j, off)
        # show_intervals = true is allowed and, with NaN bounds, still draws nothing
        st = plot_Sigma_table(fit; show_intervals = true)
        @test all(r -> !r.has_interval && !r.draw_interval && !r.has_uncertainty_display, st.data)
        # ... and with bounds it equals the default; false switches the line off
        @test isequal(plot_Sigma_table(_rows2(); show_intervals = true).data, plot_Sigma_table(_rows2()).data)
        @test all(r -> !r.draw_interval && !r.has_uncertainty_display, plot_Sigma_table(_rows2(); show_intervals = false).data)
        @test all(r -> r.draw_interval, plot_correlations(_corr_tbl[1:3]; show_intervals = true).data)
        @test !any(r -> r.draw_interval, plot_correlations(_corr_tbl[1:3]; show_intervals = false).data)
        # heatmap on a fit with a non-default part (covariance scale) and the Psi diagonal
        sh = plot_Sigma_heatmap(fit; part = :shared, measure = :covariance)
        @test length(sh.data) == 16 && all(r -> r.component == "shared", sh.data) && !sh.meta.is_correlation
        un = plot_Sigma_heatmap(fit; part = :unique, measure = :covariance)
        @test length(un.data) == 4 && all(r -> r.matrix == "Psi" && r.diagonal, un.data)
        # plot_correlations on a fit: facet = :none, sort = :magnitude, trait_names
        tn = ["w", "x", "y", "z"]
        cf = plot_correlations(fit; facet = :none, sort = :magnitude, trait_names = tn)
        @test length(cf.data) == 6 && all(r -> r.facet == "All rows", cf.data)
        @test issorted(abs.(getproperty.(cf.data, :correlation)))
        @test all(r -> r.trait_i in tn && r.trait_j in tn, cf.data)
        @test cf.meta.interval_status == "none"
    end

    @testset "one-pass Tables.jl sources and a stray estimate column" begin
        r2 = _rows2()
        @test length(plot_correlations(_onepass(_corr_tbl)).data) == length(_corr_tbl)
        sg = plot_Sigma_table(_onepass(r2); include_diagonal = true).data
        @test length(sg) == length(r2)
        @test length(plot_Sigma_heatmap(_onepass(r2)).data) == length(r2)
        stray = [merge(r, (estimate = 99.0,)) for r in _corr_tbl]
        d = plot_correlations(stray).data
        @test all(r -> r.estimate == r.correlation, d)
        @test keys(plot_correlations(_corr_tbl).data[1])[1] == :estimate
    end
end
