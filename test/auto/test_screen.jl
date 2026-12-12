using Test
using GLLVModels
using Distributions: Binomial, Poisson, Normal
using Tables

const _SCR_FIX = joinpath(@__DIR__, "..", "fixtures", "parity_screen")

# Minimal CSV reader: double-quoted fields may contain commas (R write.csv style).
function _scr_split(line)
    out, buf, inq = String[], IOBuffer(), false
    for ch in line
        if ch == '"'
            inq = !inq
        elseif ch == ',' && !inq
            push!(out, String(take!(buf)))
        else
            write(buf, ch)
        end
    end
    push!(out, String(take!(buf)))
    return out
end

function _scr_read(path)
    lines = readlines(path)
    hdr = _scr_split(lines[1])
    rows = [_scr_split(l) for l in lines[2:end]]
    foreach(r -> @assert(length(r) == length(hdr)), rows)
    return hdr, rows
end

function _scr_data(case)
    hdr, rows = _scr_read(joinpath(_SCR_FIX, "case$(case)_data.csv"))
    Y = Matrix{Union{Missing,Float64}}(missing, length(hdr), length(rows))
    for (j, r) in enumerate(rows), (i, c) in enumerate(r)
        c == "NA" || (Y[i, j] = parse(Float64, c))
    end
    return Y, hdr
end

function _scr_same(jv, rv::AbstractString)
    rv == "NA" && return ismissing(jv)
    jv isa AbstractString && return jv == rv
    ismissing(jv) && return false
    return isapprox(Float64(jv), parse(Float64, rv); rtol = 1e-12, atol = 1e-14)
end

function _scr_compare(jrows, case, table; filter_scope = nothing)
    hdr, rrows = _scr_read(joinpath(_SCR_FIX, "case$(case)_$(table).csv"))
    if filter_scope !== nothing
        si = findfirst(==("scope"), hdr)
        rrows = [r for r in rrows if r[si] in filter_scope]
    end
    length(jrows) == length(rrows) || return false
    ok = true
    for (jr, rr) in zip(jrows, rrows)
        Set(keys(jr)) == Set(Symbol.(hdr)) || return false
        for (k, h) in enumerate(hdr)
            ok &= _scr_same(jr[Symbol(h)], rr[k])
        end
    end
    return ok
end

@testset "screen_control" begin
    c = screen_control()
    @test c isa ScreenControl
    @test (c.rare_warn_n, c.rare_strong_n) == (10, 5)
    @test c.prevalence_warn == (0.05, 0.95) && c.prevalence_strong == (0.02, 0.98)
    @test (c.phi_warn, c.phi_strong, c.hamming_rate_warn) == (0.90, 0.95, 0.01)
    @test (c.discordant_warn_n, c.discordant_strong_n) == (10, 5)
    @test_throws ArgumentError screen_control(rare_warn_n = -1)
    @test_throws ArgumentError screen_control(phi_warn = 1.5)
    @test_throws ArgumentError screen_control(prevalence_warn = (0.9, 0.1))
    @test_throws ArgumentError screen_control(prevalence_strong = (0.1,))
    @test_throws ArgumentError screen_control(module_ = :gaussian)
    @test screen_control(; var"module" = "binomial") isa ScreenControl
    @test_throws ArgumentError screen_control(; var"module" = :gaussian)
    @test_throws ArgumentError screen_control(separation = "fixed")
    @test_throws ArgumentError screen_control(separation_tolerance = 1e-4)
    @test_throws ArgumentError screen_control(bogus = 1)
end

@testset "screen_gllvm trait status branches" begin
    n = 1000
    pick(k) = [i <= k ? 1 : 0 for i in 1:n]
    Y = permutedims(hcat(
        zeros(Int, n),      # constant (all failures)
        ones(Int, n),       # constant (all successes)
        pick(3),            # minority 3 < 5: strong
        pick(7),            # 5 <= 7 < 10: moderate
        pick(15),           # prevalence 0.015 < 0.02: extreme_imbalance
        pick(30),           # prevalence 0.03: imbalance
        pick(980),          # prevalence 0.98, minority 20: not extreme (0.98 !> 0.98), imbalance
        pick(500)))         # pass
    s = screen_gllvm(Y; trait_names = ["c0", "c1", "strong", "moderate", "extreme", "imb", "hi", "ok"])
    t = screen_table(s, :traits)
    got = [(r.status, r.severity, r.action) for r in t]
    @test got == [
        ("FAIL", "constant", "exclude_from_latent_block"),
        ("FAIL", "constant", "exclude_from_latent_block"),
        ("WARN", "strong", "inspect"),
        ("WARN", "moderate", "inspect"),
        ("INFO", "extreme_imbalance", "keep"),
        ("INFO", "imbalance", "keep"),
        ("INFO", "imbalance", "keep"),
        ("PASS", "none", "keep")]
    @test t[3].minority_count == 3 && t[3].n_success == 3 && t[3].n_failure == 997
    @test t[3].prevalence == 0.003 && t[8].info_fraction == 1.0
    @test t[1].n_obs == n && t[1].n_units == n && t[1].invalid_n == 0
    # custom thresholds change the verdict
    s2 = screen_gllvm(Y; control = screen_control(rare_warn_n = 40), trait_names = string.(1:8))
    @test screen_table(s2, "traits")[6].severity == "moderate"
    # R string table access and recommendations drop PASS rows
    recs = screen_table(s, :recommendations)
    @test all(r.status != "PASS" for r in recs)
    @test count(r -> r.scope == "trait", recs) == 7
end

@testset "screen_gllvm invalid and empty traits" begin
    Y = Union{Missing,Float64}[1 0 1 0 2 1 0 1 0 1;
                               missing missing missing missing missing missing missing missing missing missing]
    t = screen_table(screen_gllvm(Y), :traits)
    @test (t[1].status, t[1].severity, t[1].action, t[1].invalid_n) == ("FAIL", "invalid", "unsupported", 1)
    @test t[1].message == "invalid binomial values were found"
    @test t[2].message == "no usable binomial denominator was available"
    @test t[2].n_obs == 0 && ismissing(t[2].prevalence) && ismissing(t[2].minority_rate)
    p = screen_table(screen_gllvm(Y), :pairs)
    @test length(p) == 1 && p[1].status == "NOT_CHECKED" && ismissing(p[1].trait_i)
    @test p[1].message == "pairwise duplicate screening is implemented for Bernoulli rows only"
    # NaN counts as unobserved
    Yn = Float64[1 0 1 0 NaN; 0 1 0 1 1]
    @test screen_table(screen_gllvm(Yn), :traits)[1].n_obs == 4
end

@testset "screen_gllvm pair status branches" begin
    n = 600
    x = [isodd(i) ? 1 : 0 for i in 1:n]
    flipk(k) = [i <= k ? 1 - x[i] : x[i] for i in 1:n]
    Y = permutedims(hcat(x, x, 1 .- x, flipk(3), flipk(8), flipk(10), flipk(20), flipk(100)))
    nm = ["x", "dup", "comp", "k3", "k8", "k10", "k20", "k100"]
    p = screen_table(screen_gllvm(Y; trait_names = nm), :pairs)
    pr(a, b) = only(r for r in p if r.trait_i == a && r.trait_j == b)
    @test length(p) == 28
    @test (pr("x", "dup").status, pr("x", "dup").severity) == ("FAIL", "duplicate")
    @test pr("x", "dup").action == "collapse_or_recode"
    @test (pr("x", "comp").status, pr("x", "comp").severity) == ("FAIL", "complement")
    @test (pr("x", "k3").status, pr("x", "k3").severity) == ("WARN", "strong")        # 3 < 5
    @test (pr("x", "k8").status, pr("x", "k8").severity) == ("WARN", "moderate")      # 8 < 10
    @test (pr("x", "k10").status, pr("x", "k10").severity) == ("WARN", "strong_association")
    @test (pr("x", "k20").status, pr("x", "k20").severity) == ("WARN", "association")
    @test (pr("x", "k100").status, pr("x", "k100").severity) == ("PASS", "none")
    r = pr("x", "k10")
    @test r.n_pair == n && r.discordant_n == 10 && r.hamming_rate == 10 / n
    @test r.n_00 + r.n_01 + r.n_10 + r.n_11 == n
    @test isapprox(r.phi, 1 - 2 * 10 / n; atol = 1e-12)
    # hamming-rate rule: few-enough discordant is not required when the rate is low
    nbig = 5000
    xb = [isodd(i) ? 1 : 0 for i in 1:nbig]
    yb = [i <= 20 ? 1 - xb[i] : xb[i] for i in 1:nbig]    # 20 discordant, rate 0.004
    pb = screen_table(screen_gllvm(permutedims(hcat(xb, yb))), :pairs)
    @test (pb[1].severity, pb[1].message) == ("moderate", "the two traits are near-duplicates on paired rows")
    # single trait: empty pair table
    @test isempty(screen_table(screen_gllvm(reshape(x, 1, :)), :pairs))
end

@testset "screen_gllvm jaccard branch and constant-pair phi" begin
    n = 400
    a = [i <= 100 ? 1 : 0 for i in 1:n]
    b = [i <= 100 ? 1 : 0 for i in 1:n]
    b[101] = 1; b[102] = 1; b[103] = 1; b[104] = 1; b[105] = 1; b[106] = 1; b[107] = 1; b[108] = 1; b[109] = 1; b[110] = 1; b[111] = 1; b[112] = 1
    r = screen_table(screen_gllvm(permutedims(hcat(a, b))), :pairs)[1]
    @test r.discordant_n == 12 && r.jaccard == 100 / 112
    # a constant trait gives phi = missing and is still screened by discordant count
    z = zeros(Int, n)
    rz = screen_table(screen_gllvm(permutedims(hcat(a, z))), :pairs)[1]
    @test ismissing(rz.phi) && rz.jaccard == 0.0 && rz.status == "PASS"
end

@testset "screen_gllvm not-checked path and links" begin
    Y = Float64[1 0 1 0 1 0 1 1 0 0; 0 1 1 0 0 1 1 0 0 1]
    for fam in (Poisson(), Normal())
        s = screen_gllvm(Y; family = fam)
        t = screen_table(s, :traits)
        @test all(r.status == "NOT_CHECKED" && r.severity == "not_checked" && r.action == "unsupported" for r in t)
        @test all(r.message == "only binomial(logit/probit/cloglog) is screened in v1" for r in t)
        @test isempty(screen_table(s, :pairs))
        @test all(r.scope == "trait" && r.status == "NOT_CHECKED" for r in screen_table(s, :recommendations))
    end
    for lk in (GLLVModels.LogitLink(), GLLVModels.ProbitLink(), GLLVModels.CLogLogLink())
        @test screen_table(screen_gllvm(Y; link = lk), :traits)[1].status == "WARN"  # minority 4 of 10
    end
    @test screen_table(screen_gllvm(Y; link = GLLVModels.ProbitLink()), :settings)[1].link == "probit"
    @test screen_table(screen_gllvm(Y; link = GLLVModels.LogLink()), :traits)[1].status == "NOT_CHECKED"
end

@testset "screen_gllvm refusals and argument checks" begin
    Y = Float64[1 0 1 0; 0 1 0 1]
    for kw in (:separation, :known_groups, :weights, :missing, :formula, :data, :Xcoef_fixed)
        err = try screen_gllvm(Y; NamedTuple{(kw,)}((nothing,))...); nothing catch e; e end
        @test err isa ArgumentError
        @test occursin("`$kw`", err.msg)
    end
    @test_throws ArgumentError screen_gllvm(Y; bogus = 1)
    @test_throws ArgumentError screen_gllvm(Y; trait_names = ["a"])
    @test_throws ArgumentError screen_gllvm(Y; trait_names = ["a", "a"])
    @test_throws ArgumentError screen_table(screen_gllvm(Y), :summary)
    @test_throws ArgumentError screen_table(screen_gllvm(Y), :separation)
    @test screen_table(screen_gllvm(Y; trait_names = [:u, :v]), :traits)[2].trait == "v"
    s = screen_gllvm(Y)
    @test sprint(show, MIME"text/plain"(), s) isa String
end

@testset "screen parity with gllvmTMB c6a2bce (cell by cell)" begin
    for case in ("A", "B", "C", "D")
        @testset "case $case" begin
            Y, names = _scr_data(case)
            s = screen_gllvm(Y; trait_names = names)
            @test _scr_compare(screen_table(s, :traits), case, "traits")
            @test _scr_compare(screen_table(s, :pairs), case, "pairs")
            @test _scr_compare(screen_table(s, :recommendations), case, "recommendations";
                               filter_scope = ("trait", "pair"))
        end
    end
    @testset "case E (non-binomial, NOT_CHECKED)" begin
        Y, names = _scr_data("A")
        s = screen_gllvm(Y; family = Poisson(), trait_names = names)
        @test _scr_compare(screen_table(s, :traits), "E", "traits")
        @test _scr_compare(screen_table(s, :pairs), "E", "pairs")
        @test _scr_compare(screen_table(s, :recommendations), "E", "recommendations";
                           filter_scope = ("trait", "pair"))
    end
    # fixtures really exercise the branches (guards against a vacuous parity test)
    sev(case, tb) = begin
        Y, nm = _scr_data(case)
        Set(r.severity for r in screen_table(screen_gllvm(Y; trait_names = nm), tb))
    end
    @test issubset(["constant", "strong", "duplicate", "complement"], collect(union(sev("A", :traits), sev("A", :pairs))))
    @test issubset(["extreme_imbalance", "imbalance", "strong_association", "association"],
                   collect(union(sev("B", :traits), sev("B", :pairs))))
    @test "no_overlap" in sev("C", :pairs)
    @test "invalid" in sev("D", :traits)
end

@testset "screen_control argument validation (every argument)" begin
    msg(f) = try; f(); ""; catch e; e isa ArgumentError ? e.msg : rethrow(); end
    for (arg, bad) in ((:rare_warn_n, -1), (:rare_warn_n, NaN), (:rare_warn_n, Inf), (:rare_warn_n, true),
                       (:rare_warn_n, "5"), (:rare_strong_n, -0.5), (:rare_strong_n, nothing),
                       (:discordant_warn_n, -1), (:discordant_strong_n, -1), (:discordant_strong_n, NaN))
        @test occursin("`$arg` must be a non-negative finite number", msg(() -> screen_control(; NamedTuple{(arg,)}((bad,))...)))
    end
    for (arg, bad) in ((:phi_warn, -0.1), (:phi_warn, NaN), (:phi_warn, true), (:phi_strong, 1.01),
                       (:phi_strong, "0.9"), (:hamming_rate_warn, 2), (:hamming_rate_warn, -1e-9))
        @test occursin("`$arg` must be between 0 and 1", msg(() -> screen_control(; NamedTuple{(arg,)}((bad,))...)))
    end
    for arg in (:prevalence_warn, :prevalence_strong)
        for bad in ((0.1, 0.1), (0.5, 0.2), (-0.1, 0.5), (0.5, 1.5), (0.1, 0.5, 0.9), (true, false), 0.5, (0.1, NaN))
            @test occursin("`$arg` must be a length-two increasing pair", msg(() -> screen_control(; NamedTuple{(arg,)}((bad,))...)))
        end
    end
    @test occursin("unknown keyword `bogus`", msg(() -> screen_control(bogus = 1)))
    @test occursin("`separation` is not implemented", msg(() -> screen_control(separation = "fixed")))
    @test occursin("`module` must be :binomial", msg(() -> screen_control(module_ = "gaussian")))
    # boundary values are accepted; vector pairs are accepted; counts truncate toward zero as R's as.integer
    c = screen_control(rare_warn_n = 0, phi_warn = 0, phi_strong = 1, hamming_rate_warn = 0,
                       prevalence_warn = [0.0, 1.0], prevalence_strong = (0.1, 0.2))
    @test c.rare_warn_n == 0 && c.phi_warn == 0.0 && c.phi_strong == 1.0 && c.hamming_rate_warn == 0.0
    @test c.prevalence_warn == (0.0, 1.0) && c.prevalence_strong == (0.1, 0.2)
    c2 = screen_control(rare_warn_n = 7.9, rare_strong_n = 2.5, discordant_warn_n = 12.7, discordant_strong_n = 3.2, module_ = "binomial")
    @test (c2.rare_warn_n, c2.rare_strong_n, c2.discordant_warn_n, c2.discordant_strong_n) == (7, 2, 12, 3)
    # every threshold is honoured by the screen (pair x vs x with 20 flips of 600: phi = 0.9333, jaccard ~ 0.935)
    n = 600
    x = [isodd(i) ? 1 : 0 for i in 1:n]
    y = [i <= 20 ? 1 - x[i] : x[i] for i in 1:n]
    Yp = permutedims(hcat(x, y))
    sev(ctl) = screen_table(screen_gllvm(Yp; control = ctl), :pairs)[1].severity
    @test sev(screen_control()) == "association"
    @test sev(screen_control(phi_warn = 0.95)) == "none"
    @test sev(screen_control(phi_strong = 0.93)) == "strong_association"
    @test sev(screen_control(discordant_warn_n = 25)) == "moderate"
    @test sev(screen_control(discordant_strong_n = 25)) == "strong"
    @test sev(screen_control(hamming_rate_warn = 0.05)) == "moderate"
    # trait thresholds: prevalence_warn / prevalence_strong / rare_* change the trait verdict
    t30 = reshape([i <= 30 ? 1 : 0 for i in 1:1000], 1, :)     # prevalence 0.03, minority 30
    tsev(ctl) = screen_table(screen_gllvm(t30; control = ctl), :traits)[1].severity
    @test tsev(screen_control()) == "imbalance"
    @test tsev(screen_control(prevalence_warn = (0.0, 1.0))) == "none"
    @test tsev(screen_control(prevalence_strong = (0.04, 0.96))) == "extreme_imbalance"
    @test tsev(screen_control(rare_warn_n = 31)) == "moderate"
    @test tsev(screen_control(rare_strong_n = 31, rare_warn_n = 40)) == "strong"
end

@testset "screen_gllvm pair verdicts via co-presence overlap (jaccard) and missing cells" begin
    # high co-presence overlap but modest phi (many shared zeros): the jaccard branches
    function jpair(n11, n10, n01, n00; ctl = screen_control())
        a = vcat(fill(1, n11), fill(1, n10), fill(0, n01), fill(0, n00))
        b = vcat(fill(1, n11), fill(0, n10), fill(1, n01), fill(0, n00))
        return screen_table(screen_gllvm(permutedims(hcat(a, b)); control = ctl), :pairs)[1]
    end
    r1 = jpair(950, 12, 13, 25)           # jaccard 0.974, phi ~ 0.65
    @test r1.phi < 0.9 && r1.jaccard >= 0.95
    @test (r1.status, r1.severity) == ("WARN", "strong_association")
    @test r1.message == "the two traits have extremely high co-presence overlap"
    r2 = jpair(900, 30, 30, 40)           # jaccard 0.9375, phi ~ 0.54
    @test r2.phi < 0.9 && 0.9 <= r2.jaccard < 0.95
    @test (r2.status, r2.severity) == ("WARN", "association")
    @test r2.message == "the two traits have very high co-presence overlap"
    # missing cells: pairs use only rows observed in both traits; traits use all their own observed rows
    Y = Union{Missing,Float64}[1 0 1 0 1 0 1 0 1 0 1 0;
                               1 0 missing 0 1 missing 1 0 1 0 1 0;
                               missing missing missing missing missing missing 1 0 1 0 1 0]
    s = screen_gllvm(Y)
    t = screen_table(s, :traits); p = screen_table(s, :pairs)
    @test [r.n_obs for r in t] == [12, 10, 6] && [r.n_valid for r in t] == [12, 10, 6]
    @test [(r.trait_i, r.trait_j, r.n_pair) for r in p] == [("trait1", "trait2", 10), ("trait1", "trait3", 6), ("trait2", "trait3", 6)]
    @test all(r -> r.status == "FAIL" && r.severity == "duplicate", p)
    # a pair with no overlapping observed rows is NOT_CHECKED even when the traits are valid
    Yn = Union{Missing,Float64}[1 0 1 0 missing missing missing missing;
                                missing missing missing missing 1 0 1 0]
    pn = screen_table(screen_gllvm(Yn), :pairs)[1]
    @test (pn.status, pn.severity, pn.n_pair, pn.discordant_n) == ("NOT_CHECKED", "no_overlap", 0, 0)
    @test ismissing(pn.phi) && ismissing(pn.hamming_rate)
end

@testset "screen_gllvm edge inputs: single trait, constant trait, settings, show" begin
    # single trait, all zero: one FAIL row, no pair rows, no pair recommendations
    s0 = screen_gllvm(zeros(Int, 1, 50))
    t0 = screen_table(s0, :traits)
    @test length(t0) == 1 && (t0[1].status, t0[1].severity) == ("FAIL", "constant")
    @test t0[1].n_success == 0 && t0[1].n_failure == 50 && t0[1].prevalence == 0.0
    @test isempty(screen_table(s0, :pairs)) && all(r -> r.scope == "trait", screen_table(s0, :recommendations))
    # single trait, all one
    t1 = screen_table(screen_gllvm(ones(Int, 1, 50)), :traits)[1]
    @test (t1.status, t1.severity, t1.prevalence, t1.n_failure) == ("FAIL", "constant", 1.0, 0.0)
    # a constant trait next to a varying trait: pair is still screened (phi missing)
    sc = screen_gllvm(Int[1 1 1 1 1 1 1 1 1 1 1 1; 1 0 1 0 1 0 1 0 1 0 1 0])
    @test ismissing(screen_table(sc, :pairs)[1].phi)
    # settings table
    st = screen_table(screen_gllvm(Float64[1 0 1; 0 1 1]), :settings)
    @test length(st) == 1 && st[1] == (module_ = "binomial", family = "binomial", link = "logit",
                                         n_traits = 2, n_units = 3, n_cells = 6)
    sp = screen_table(screen_gllvm(Float64[1 0 1; 0 1 1]; family = Poisson()), :settings)[1]
    @test sp.family == "Poisson" && ismissing(sp.link)
    @test screen_table(screen_gllvm(Float64[1 0 1; 0 1 1]; link = GLLVModels.CLogLogLink()), "settings")[1].link == "cloglog"
    @test_throws ArgumentError screen_table(screen_gllvm(Float64[1 0 1; 0 1 1]), "nope")
    # show: all-PASS, one recommendation (singular), several (plural)
    pass = screen_gllvm(Int[1 0 1 0 1 0 1 0 1 0 1 1 0 0 1 0 1 1 0 0;
                            0 0 1 1 0 1 0 1 0 1 1 0 1 0 0 1 1 0 1 0])
    sh(s) = sprint(show, MIME"text/plain"(), s)
    @test occursin("No pre-fit FAIL/WARN recommendations.", sh(pass))
    @test occursin("GLLVModels pre-fit response screen", sh(pass))
    one = sh(s0)
    @test occursin("FAIL 1", one) && occursin("Inspect 1 recommendation;", one)
    many = sh(sc)
    @test occursin("FAIL 1 | WARN 2", many) && occursin("Inspect 3 recommendations;", many)
end

# Minimal offset-axes matrix (axes 0:p-1 x 5:n+4); OffsetArrays is not a test dependency.
struct _ScrOffsetMatrix{T} <: AbstractMatrix{T}
    a::Matrix{T}
end
Base.size(m::_ScrOffsetMatrix) = size(m.a)
Base.axes(m::_ScrOffsetMatrix) = (0:size(m.a, 1) - 1, 5:size(m.a, 2) + 4)
Base.getindex(m::_ScrOffsetMatrix, i::Int, j::Int) = m.a[i + 1, j - 4]
Base.IndexStyle(::Type{<:_ScrOffsetMatrix}) = IndexCartesian()

@testset "screen_gllvm: offset-axes input and empty-table schema" begin
    Y = Float64[0 1 0 1 1 0 1 0; 1 0 1 1 0 0 1 1; 1 1 0 0 1 0 1 0]
    so = screen_gllvm(_ScrOffsetMatrix(Y))
    s1 = screen_gllvm(Y)
    @test so.traits == s1.traits && so.pairs == s1.pairs && so.recommendations == s1.recommendations
    @test screen_table(so, :settings) == screen_table(s1, :settings)

    cols(t) = Tables.columnnames(Tables.columntable(t))
    trait_cols = cols(screen_table(s1, :traits))
    pair_cols = cols(screen_table(s1, :pairs))
    rec_cols = cols(screen_table(s1, :recommendations))
    # one trait: no pairs; empty 0 x 0 input: every table empty; unsupported family: no pairs
    for s in (screen_gllvm(Y[1:1, :]), screen_gllvm(zeros(0, 0)),
              screen_gllvm(Y; family = Poisson()))
        @test isempty(screen_table(s, :pairs))
        @test cols(screen_table(s, :pairs)) == pair_cols
    end
    s0 = screen_gllvm(zeros(0, 0))
    @test cols(screen_table(s0, :traits)) == trait_cols
    @test cols(screen_table(s0, :recommendations)) == rec_cols
    # nothing flagged: empty recommendations keep their columns
    pass = screen_gllvm(Int[1 0 1 0 1 0 1 0 1 0 1 1 0 0 1 0 1 1 0 0;
                            0 0 1 1 0 1 0 1 0 1 1 0 1 0 0 1 1 0 1 0])
    @test isempty(screen_table(pass, :recommendations))
    @test cols(screen_table(pass, :recommendations)) == rec_cols
    @test Tables.schema(screen_table(pass, :recommendations)).types == ntuple(_ -> String, 6)
    # the declared empty-table column types admit every value of the non-empty tables
    # (NOT_CHECKED trait rows carry `missing` counts)
    fits(rows, S) = all(r -> keys(r) == fieldnames(S) &&
                             all(v isa fieldtype(S, i) for (i, v) in enumerate(values(r))), rows)
    Ym = Float64[0 1 0 1 1 0 1 0; 1 0 1 1 0 0 1 1; 1 1 1 1 1 1 1 1; NaN 0 1 0 0 1 0 1]
    for s in (s1, screen_gllvm(Ym), screen_gllvm(Y; family = Poisson()))
        @test fits(s.traits, GLLVModels._SCREEN_TRAIT_SCHEMA)
        @test fits(s.pairs, GLLVModels._SCREEN_PAIR_SCHEMA)
        @test fits(s.recommendations, GLLVModels._SCREEN_REC_SCHEMA)
    end
end
