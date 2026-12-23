using Test
using GLLVModels
using JSON3
using Random
using Distributions: Normal
using Printf

# plot_rotated_loadings: the data behind gllvmTMB's plot_rotated_loadings()
# (attr(p, "gllvmTMB_data") and gllvmTMB_meta). R side:
# test/fixtures/parity_plot_rotated_loadings/gen_parity_plot_rotated_loadings.R.

const _ROT_FIX = joinpath(@__DIR__, "..", "fixtures", "parity_plot_rotated_loadings")
const _ROT_R = JSON3.read(read(joinpath(_ROT_FIX, "r_plot_rotated_loadings.json"), String))

_rot_vec(x) = x isa AbstractVector ? collect(x) : [x]
_rot_str(v) = v === nothing ? missing : string(v)

const _ROT_STRING_COLS = (:level, :trait, :axis, :rotation, :sign_anchor, :anchor_trait,
                          :loading_scale, :level_label, :trait_label, :axis_label, :label,
                          :label_colour)
const _ROT_NUM_COLS = (:loading, :abs_loading, :axis_variance, :axis_share)

# Table-input rows go through the same arithmetic as R: every column is exact.
# Fit-input rows (`fit = true`) wrap two engines' rotations. Both stop varimax on
# a loose criterion (R stats::varimax eps = 1e-5, Julia tol = 1e-6); on this fit
# R's own default-eps and eps = 1e-14 varimax loadings differ by 5.9e-4. So the
# fit path compares loadings at 1e-3 and checks `label` / `label_colour`
# against Julia's own loadings (the 2-decimal labels and the 0.62 colour cutoff
# can flip on a 1e-4 difference); every other column is compared exactly.
function _rot_compare(jl, key::Symbol; fit::Bool = false, numeric::Bool = true)
    r = _ROT_R[key]
    rd = r.data
    n = length(_rot_vec(rd.loading))
    @test length(jl.data) == n
    for c in _ROT_STRING_COLS
        fit && c in (:label, :label_colour) && continue
        rc = Symbol("." * String(c))
        src = haskey(rd, rc) ? rd[rc] : rd[c]
        @test isequal([_rot_str(v) for v in _rot_vec(src)],
                      [row[c] isa Missing ? missing : string(row[c]) for row in jl.data])
    end
    if numeric
        atol = fit ? 1e-3 : 0.0
        for c in _ROT_NUM_COLS
            @test all(abs.(Float64.(_rot_vec(rd[c])) .- [row[c] for row in jl.data]) .<= atol)
        end
    end
    if fit
        loads = [row.loading for row in jl.data]
        @test [row.label for row in jl.data] == [Printf.@sprintf("%.*f", jl.meta.digits, v) for v in loads]
        cut = 0.62 * maximum(abs, loads)
        @test [row.label_colour for row in jl.data] == [abs(v) >= cut ? "white" : "#2B2B2B" for v in loads]
    end
    @test Bool.(_rot_vec(rd.order_axes)) == [row.order_axes for row in jl.data]
    @test String.(_rot_vec(r.trait_levels)) == jl.meta.trait_levels
    @test String.(_rot_vec(r.axis_levels)) == jl.meta.axis_levels
    @test r.faceted == jl.meta.faceted
    m = r.meta
    @test m.type == jl.meta.type
    @test m.source == jl.meta.source
    @test String.(_rot_vec(m.level)) == jl.meta.level
    @test m.interval_status == jl.meta.interval_status
    @test m.rotation_status == jl.meta.rotation_status
    @test isempty(_rot_vec(m.notes)) && isempty(jl.meta.notes)
end

function _rot_table(key::Symbol)
    rd = _ROT_R[key].data
    cols = (:level, :trait, :axis, :rotation, :sign_anchor, :anchor_trait, :loading_scale)
    nt = NamedTuple{cols}(Tuple([_rot_str(v) for v in _rot_vec(rd[c])] for c in cols))
    return merge(nt, (loading = Float64.(_rot_vec(rd.loading)),
                      abs_loading = Float64.(_rot_vec(rd.abs_loading)),
                      axis_variance = Float64.(_rot_vec(rd.axis_variance)),
                      axis_share = Float64.(_rot_vec(rd.axis_share)),
                      order_axes = Bool.(_rot_vec(rd.order_axes))))
end

@testset "plot_rotated_loadings data" begin
    @testset "table input equals R exactly" begin
        _rot_compare(plot_rotated_loadings(_rot_table(:tbl_doc)), :tbl_doc)
        jl = plot_rotated_loadings(_rot_table(:tbl_doc_limits); limits = (-1, 1),
                                   show_values = false, sort = :abs_loading)
        _rot_compare(jl, :tbl_doc_limits)
        @test jl.meta.limits == (-1.0, 1.0)
        @test jl.meta.show_values == false
        _rot_compare(plot_rotated_loadings(_rot_table(:tbl_two_levels)), :tbl_two_levels)
        _rot_compare(plot_rotated_loadings(_rot_table(:tbl_two_nofacet); facet = :none,
                                           sort = :trait), :tbl_two_nofacet)
        doc = plot_rotated_loadings(_rot_table(:tbl_doc))
        @test doc.meta.limits == (-0.72, 0.72)
        @test doc.meta.show_values
        @test plot_rotated_loadings(_rot_table(:tbl_doc); sort = "trait").meta.trait_levels ==
              ["bill", "wing", "body"]
    end

    @testset "fitted Gaussian latent(d = 2) against R" begin
        lines = readlines(joinpath(_ROT_FIX, "Y.csv"))
        W = [parse.(Float64, split(l, ',')[2:end]) for l in lines[2:end]]
        Y = reduce(hcat, W)                        # p x n: one column per site
        tn = ["t$k" for k in 1:size(Y, 1)]
        fit = fit_gllvm(Y; family = Normal(), K = 2)
        @test fit.converged
        _rot_compare(plot_rotated_loadings(fit, Y; trait_names = tn), :fit_default; fit = true)
        _rot_compare(plot_rotated_loadings(fit, Y; trait_names = tn, loading_scale = :raw,
                                           sort = :abs_loading, digits = 3), :fit_raw_abs; fit = true)
        _rot_compare(plot_rotated_loadings(fit, Y; trait_names = tn, anchor_traits = ["t6", "t1"]),
                     :fit_anchor; fit = true)
        # Promax: after #1692, `_promax_rotation` uses stats::promax column
        # scaling `diag(solve(U'U))`, so the fitted loadings match R at 1e-3
        # like the varimax cases (R and Julia still stop varimax on a loose
        # criterion).
        pm = plot_rotated_loadings(fit, Y; trait_names = tn, method = :promax, sort = :trait)
        _rot_compare(pm, :fit_promax_trait; fit = true, numeric = false)
        @test all(abs.(Float64.(_rot_vec(_ROT_R[:fit_promax_trait].data.loading)) .-
                       [row.loading for row in pm.data]) .<= 1e-3)
        # method = :none: R leaves the raw loadings unordered and unanchored. Raw
        # loadings are identified only up to rotation, so compare the R-defined
        # flags and the rotation-invariant row sums of squares, not the loadings.
        jl = plot_rotated_loadings(fit, Y; trait_names = tn, method = :none, loading_scale = :raw)
        r = _ROT_R[:fit_none]
        @test jl.meta.rotation_status == r.meta.rotation_status == "rotation_ambiguous_loadings"
        @test all(row -> row.order_axes == false && row.sign_anchor == "none" &&
                         ismissing(row.anchor_trait), jl.data)
        @test all(ismissing, [_rot_str(v) for v in _rot_vec(r.data.anchor_trait)])
        h2(rows, t) = sum(abs2, [Float64(rows.loading[i]) for i in eachindex(rows.loading) if rows.trait[i] == t])
        rr = (loading = _rot_vec(r.data.loading), trait = String.(_rot_vec(r.data.trait)))
        jr = (loading = [row.loading for row in jl.data], trait = [row.trait for row in jl.data])
        @test all(abs.([h2(jr, t) for t in tn] .- [h2(rr, t) for t in tn]) .<= 1e-4)
        @test jl.meta.source == "extract_rotated_loadings_table"
    end

    @testset "fit path matches the table path" begin
        Random.seed!(3)
        Y = randn(4, 80) .+ randn(1, 80) .* [1.0, 0.8, -0.6, 0.3]
        fit = fit_gllvm(Y; family = Normal(), K = 1)
        a = plot_rotated_loadings(fit, Y)
        @test [r.trait for r in a.data] == ["trait_1", "trait_2", "trait_3", "trait_4"]
        @test all(r -> r.axis == "LV1" && r.axis_label == "LV1 (100%)", a.data)
        b = plot_rotated_loadings(a.data)
        @test [r.loading for r in b.data] == [r.loading for r in a.data]
        @test b.meta.trait_levels == a.meta.trait_levels
        @test b.meta.source == "data"
        @test a.meta.rotation_status == "varimax_ordered_sign_anchored"
        @test count(r -> r.label_colour == "white", a.data) ==
              count(r -> abs(r.loading) >= 0.62 * maximum(abs(q.loading) for q in a.data), a.data)
    end

    @testset "edge cases and errors" begin
        z = _rot_table(:tbl_doc)
        z = merge(z, (loading = zeros(6), abs_loading = zeros(6)))
        zr = plot_rotated_loadings(z)
        @test zr.meta.limits === nothing
        @test all(r -> r.label_colour == "#2B2B2B" && r.label == "0.00", zr.data)
        @test_throws ArgumentError plot_rotated_loadings(_rot_table(:tbl_doc); sort = :bogus)
        @test_throws ArgumentError plot_rotated_loadings(_rot_table(:tbl_doc); facet = :wrap)
        @test_throws ArgumentError plot_rotated_loadings(_rot_table(:tbl_doc); digits = -1)
        @test_throws ArgumentError plot_rotated_loadings(_rot_table(:tbl_doc); show_values = 1)
        @test_throws ArgumentError plot_rotated_loadings(_rot_table(:tbl_doc); limits = (1, -1))
        @test_throws ArgumentError plot_rotated_loadings(Base.structdiff(_rot_table(:tbl_doc), (axis_share = 0,)))
        @test_throws ArgumentError plot_rotated_loadings(1.0)
        Random.seed!(4)
        Y = randn(3, 50) .+ randn(1, 50) .* [1.0, 0.5, -0.5]
        fit = fit_gllvm(Y; family = Normal(), K = 1)
        @test_throws ArgumentError plot_rotated_loadings(fit)
        @test_throws ArgumentError plot_rotated_loadings(fit, Y; trait_names = ["a", "b"])
        @test_throws ArgumentError plot_rotated_loadings(fit, Y; anchor_traits = ["nope"])
        @test_throws ArgumentError plot_rotated_loadings(fit, Y; method = :oblimin)
        @test_throws ArgumentError plot_rotated_loadings(fit, Y; loading_scale = :std)
    end
end
