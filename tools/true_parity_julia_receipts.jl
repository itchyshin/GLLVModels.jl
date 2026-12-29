#!/usr/bin/env julia
# Julia-side receipts for the true-parity checker (tools/true_parity_check.mjs, clauses C1/C8).
#
# Companion of tools/true_parity_fixture_receipts.py. That tool can only bind a row whose fixture
# stores BOTH the R value and the Julia value. The rows handled here have fixtures holding only
# R's side; their twin tests compute the Julia side when they run. This script runs the SAME Julia
# computation the twin test runs, against the same tracked R fixture, and writes the fresh Julia
# value next to the R value copied from the fixture.
#
# Rules this file keeps
#   * R values are copied from the tracked fixtures (parsed with the TOML stdlib / the same
#     helper the tests use). Nothing on the R side is recomputed, refitted or typed here. The only
#     transform is the one the test itself applies (a fixed +-1 sign alignment of a latent score,
#     and atanh/log on the profile bounds, both named in the case note).
#   * The Julia side is computed by calling the package functions with the inputs and settings
#     the test uses. The computation for each case is copied from the test, and the test file:line
#     is recorded in `julia_source` (line numbers are looked up in the test text at run time, so a
#     moved or edited test changes the citation rather than leaving a stale one).
#   * A tolerance is READ from the existing assertion in the test (file:line recorded with the
#     line's text; the line must contain the quoted fragment, so an edited assertion fails this
#     script). Quantities the test does not assert have no case.
#   * A case whose recomputed difference exceeds its tolerance aborts the run (exit 1); nothing
#     is written for it, and the row must not be bound.
#   * src/, the tests and the fixtures are not modified.
#   * Section 13 ("c1-behaviour") writes BEHAVIOUR receipts (itchyshin/GLLVModels.jl#684 item 2) for
#     rows whose R behaviour is a printed table or a refusal, so there is no number to compare. Its
#     receipts carry a top-level `behaviour` block (schema in docs/dev-log/core070/true-parity-latest/
#     GATES.md, "Ruling 2"), not a `comparison` block. Every label is derived from a raw artefact
#     (R's printed text and recorded conditions under test/fixtures/c1_behaviour_p1/, the text Julia
#     prints and the exception Julia raises, produced fresh here) by the same helper file the twin
#     test includes; no label is typed. --check requires these labels to be identical to the
#     committed ones.
#
# Usage (from the repository root; see "Environment" below)
#   OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=4 julia --project=. tools/true_parity_julia_receipts.jl
#   OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=4 julia --project=. tools/true_parity_julia_receipts.jl --check
#
# Add --only=<section> (repeatable, e.g. --only=c1-behaviour) to write or check just that section.
# The names are the ones listed in build() below.
#
# --check re-runs every computation and compares with the committed receipts, STRICTLY:
#   * fixture and test sha256, case ids, R values and tolerances must be identical;
#   * every recomputed Julia value must equal the committed one within
#       1e-3 * tolerance + 100 * eps * max(1, |value|)
#     per element (a thousandth of the tolerance, never the tolerance itself). Bitwise identity is
#     not required, because optimiser-driven values can differ in the last digits across Julia or
#     BLAS builds; a change in a value larger than this allowance means the code or fixture moved
#     and the receipts must be regenerated and reviewed;
#   * each case must still satisfy abs_diff <= tolerance.
#   Julia version and GLLVModels source commit are reported if they differ from the receipt
#   (informational; the value check above is what fails).
#
# Environment: runs under the package's own project (`--project=.`). It uses only GLLVModels,
# Distributions-free stdlib pieces (TOML, SHA, Statistics, Random, LinearAlgebra) and, for the
# temporal rows, test/fixtures/temporal_p1/fixture_helpers.jl, which the temporal tests include.
# No package from test/Project.toml is needed. Runtime on a Mac Studio with
# OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=4: a few minutes.

using GLLVModels, TOML, SHA, Statistics, Random, LinearAlgebra
using Distributions: Normal, NegativeBinomial, Poisson   # root-project dependency; family marker for select_lv (section 7) and the namespace numeric twins (section 9)
const GMJ = GLLVModels

const ROOT = normpath(joinpath(@__DIR__, ".."))
const OUT_DIR = "docs/dev-log/core070/true-parity-latest/receipts/julia-twins"
const P1_SHA = "9539352f66f2db2cc26b1c393e67212a359b60c9"
const GENERATOR = "tools/true_parity_julia_receipts.jl"
const CHECK_FRACTION = 1e-3        # of the case tolerance
const CHECK_EPS_MULT = 100         # rounding allowance, in eps(Float64) * max(1, |value|)

include(joinpath(ROOT, "test", "fixtures", "temporal_p1", "fixture_helpers.jl"))
include(joinpath(ROOT, "test", "fixtures", "aghq_p1", "aghq_p1_helpers.jl"))   # the aghq twin test includes the same file

# ---------------------------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------------------------
struct Fail <: Exception
    msg::String
end
fail(msg) = throw(Fail(msg))

sha_file(rel) = bytes2hex(sha256(read(joinpath(ROOT, rel))))
filelines(rel) = readlines(joinpath(ROOT, rel))

"""Line number of the line of `rel` containing `frag`. Without `nth` the fragment must occur on
exactly one line (so a citation can never silently point at the wrong assertion)."""
function findline(rel, frag; nth = nothing)
    hits = [n for (n, l) in enumerate(filelines(rel)) if occursin(frag, l)]
    isempty(hits) && fail("$rel: fragment $(repr(frag)) not found")
    if nth === nothing
        length(hits) == 1 || fail("$rel: fragment $(repr(frag)) is on $(length(hits)) lines $(hits); make it unique or give nth")
        return hits[1]
    end
    nth <= length(hits) || fail("$rel: fragment $(repr(frag)) occurrence $nth not found")
    return hits[nth]
end

"""Tolerance literal of the assertion on the test line containing `frag` (`nth`-th such line).
The literal read is the first `<=`, `<` or `atol =` number AFTER the fragment on that line."""
function test_tolerance(rel, frag; nth = nothing, after = frag)
    n = findline(rel, frag; nth)
    text = filelines(rel)[n]
    i = findfirst(after, text)
    i === nothing && fail("$rel:$n: $(repr(after)) not on the line")
    rest = text[nextind(text, last(i)):end]
    m = match(r"(?:<=|<|atol\s*=)\s*([0-9]+(?:\.[0-9]+)?(?:e-?[0-9]+)?)", rest)
    m === nothing && fail("$rel:$n: no tolerance literal after $(repr(after)) in $(strip(text))")
    return parse(Float64, m.captures[1]), "$rel:$n", String(strip(text))
end

cite(rel, frag; nth = nothing) = "$rel:$(findline(rel, frag; nth))"

asvec(x::Number) = Float64(x)
asvec(x::AbstractArray) = vec(Float64.(x))
asvec(x::AbstractVector) = Float64.(x)

absdiff(r::Number, j::Number) = abs(r - j)
function absdiff(r::AbstractVector, j::AbstractVector)
    (length(r) == length(j) && !isempty(r)) || fail("vector length mismatch $(length(r)) vs $(length(j))")
    return maximum(abs.(r .- j))
end

struct Case
    fields::Vector{Pair{String,Any}}
end

"""Build one comparison case. `tol` is (value, "file:line", line text) from `test_tolerance`
(or an explicit triple for the two derived statistical bounds of bootstrap_temporal)."""
function mkcase(id, quantity, r_source, julia_source, r, j, tol, note)
    rv, jv = asvec(r), asvec(j)
    d = absdiff(rv, jv)
    t, src, line = tol
    d <= t || fail("$id: abs diff $d > tolerance $t ($src); do not bind the row")
    return Case(Pair{String,Any}[
        "case_id" => id, "quantity" => quantity, "r_source" => r_source, "julia_source" => julia_source,
        "r_value" => rv, "julia_value" => jv, "abs_diff" => d, "tolerance" => t,
        "tolerance_source" => src, "tolerance_source_line" => line, "note" => note])
end

struct Receipt
    source_ids::Vector{String}
    origin_pr::String
    fixtures::Vector{String}
    tests::Vector{String}
    what_this_is_not::String
    cases::Vector{Case}
end

gllvmodels_commit() = strip(read(setenv(`git log -1 --format=%H -- src Project.toml`; dir = ROOT), String))

# ---------------------------------------------------------------------------------------------
# JSON: a writer that reproduces Python's json.dumps(obj, indent=2, ensure_ascii=False) byte for
# byte (so the receipts share the exact layout of the zi receipts), and a small reader for --check.
# ---------------------------------------------------------------------------------------------
function pyfloat(x::Float64)
    isfinite(x) || fail("non-finite number in receipt")
    x == 0 && return signbit(x) ? "-0.0" : "0.0"
    s = string(x)
    neg = startswith(s, "-")
    neg && (s = s[2:end])
    mant, ex = occursin('e', s) ? (split(s, 'e')...,) : (s, "0")
    ex10 = parse(Int, ex)
    ip, fp = occursin('.', mant) ? (split(mant, '.')...,) : (mant, "")
    digits = ip * fp
    pointpos = length(ip) + ex10                      # value = 0.DIGITS * 10^pointpos after strip
    lead = length(digits) - length(lstrip(==('0'), digits))
    digits = lstrip(==('0'), digits)
    pointpos -= lead
    digits = rstrip(==('0'), digits)
    isempty(digits) && (digits = "0")
    e = pointpos - 1                                  # scientific exponent
    body = if e < -4 || e >= 16
        m = length(digits) == 1 ? digits : digits[1] * "." * digits[2:end]
        m * "e" * (e < 0 ? "-" : "+") * lpad(string(abs(e)), 2, '0')
    elseif e >= 0
        intpart = length(digits) > e + 1 ? digits[1:e+1] : rpad(digits, e + 1, '0')
        frac = length(digits) > e + 1 ? digits[e+2:end] : "0"
        intpart * "." * frac
    else
        "0." * "0"^(-e - 1) * digits
    end
    return neg ? "-" * body : body
end

function jstring(s::AbstractString)
    io = IOBuffer()
    print(io, '"')
    for c in s
        c == '"' ? print(io, "\\\"") : c == '\\' ? print(io, "\\\\") :
        c == '\n' ? print(io, "\\n") : c == '\t' ? print(io, "\\t") :
        c == '\r' ? print(io, "\\r") : c < ' ' ? print(io, "\\u", lpad(string(Int(c), base = 16), 4, '0')) :
        print(io, c)
    end
    print(io, '"')
    return String(take!(io))
end

function jwrite(io::IO, x, ind::Int = 0)
    pad(n) = " "^(2n)
    if x isa AbstractString
        print(io, jstring(x))
    elseif x isa Bool
        print(io, x ? "true" : "false")
    elseif x isa Integer
        print(io, x)
    elseif x isa Real
        print(io, pyfloat(Float64(x)))
    elseif x isa Case
        jwrite(io, x.fields, ind)
    elseif x isa AbstractVector{<:Pair}
        if isempty(x)
            print(io, "{}")
        else
            println(io, "{")
            for (i, (k, v)) in enumerate(x)
                print(io, pad(ind + 1), jstring(k), ": ")
                jwrite(io, v, ind + 1)
                println(io, i < length(x) ? "," : "")
            end
            print(io, pad(ind), "}")
        end
    elseif x isa AbstractVector
        if isempty(x)
            print(io, "[]")
        else
            println(io, "[")
            for (i, v) in enumerate(x)
                print(io, pad(ind + 1))
                jwrite(io, v, ind + 1)
                println(io, i < length(x) ? "," : "")
            end
            print(io, pad(ind), "]")
        end
    else
        fail("cannot serialise $(typeof(x))")
    end
end

function jrender(x)
    io = IOBuffer()
    jwrite(io, x)
    println(io)
    return String(take!(io))
end

# Minimal JSON reader (objects -> Dict, arrays -> Vector, numbers -> Float64/Int, strings, bool, null).
function jparse(s::AbstractString)
    i = Ref(1)
    peekc() = i[] <= lastindex(s) ? s[i[]] : '\0'
    function ws()
        while i[] <= lastindex(s) && isspace(s[i[]])
            i[] = nextind(s, i[])
        end
    end
    function val()
        ws()
        c = peekc()
        if c == '{'
            i[] += 1; d = Dict{String,Any}(); ws()
            if peekc() == '}'; i[] += 1; return d; end
            while true
                ws(); k = str(); ws(); peekc() == ':' || fail("json: ':' expected"); i[] += 1
                d[k] = val(); ws()
                if peekc() == ','; i[] += 1; continue; end
                peekc() == '}' || fail("json: '}' expected"); i[] += 1; return d
            end
        elseif c == '['
            i[] += 1; a = Any[]; ws()
            if peekc() == ']'; i[] += 1; return a; end
            while true
                push!(a, val()); ws()
                if peekc() == ','; i[] += 1; continue; end
                peekc() == ']' || fail("json: ']' expected"); i[] += 1; return a
            end
        elseif c == '"'
            return str()
        elseif startswith(SubString(s, i[]), "true"); i[] += 4; return true
        elseif startswith(SubString(s, i[]), "false"); i[] += 5; return false
        elseif startswith(SubString(s, i[]), "null"); i[] += 4; return nothing
        else
            m = match(r"^-?[0-9]+(\.[0-9]+)?([eE][-+]?[0-9]+)?", SubString(s, i[]))
            m === nothing && fail("json: bad token at $(i[])")
            i[] += length(m.match)
            return (m.captures[1] === nothing && m.captures[2] === nothing) ? parse(Int, m.match) : parse(Float64, m.match)
        end
    end
    function str()
        peekc() == '"' || fail("json: string expected"); i[] += 1
        io = IOBuffer()
        while true
            c = peekc(); i[] = nextind(s, i[])
            if c == '"'; break
            elseif c == '\\'
                e = peekc(); i[] = nextind(s, i[])
                if e == 'u'
                    print(io, Char(parse(Int, SubString(s, i[], i[] + 3), base = 16))); i[] += 4
                else
                    print(io, e == 'n' ? '\n' : e == 't' ? '\t' : e == 'r' ? '\r' : e)
                end
            else
                print(io, c)
            end
        end
        return String(take!(io))
    end
    v = val(); ws()
    i[] > lastindex(s) || fail("json: trailing characters")
    return v
end

# ---------------------------------------------------------------------------------------------
# Receipt assembly
# ---------------------------------------------------------------------------------------------
function receipt_object(r::Receipt)
    return Pair{String,Any}[
        "schema" => "true-parity-julia-twin-receipt/v1",
        "source_ids" => r.source_ids,
        "verdict" => "PASS",
        "evidence_kind" => "julia_recomputed_vs_recorded_r",
        "pin" => "P1",
        "reference_commit" => P1_SHA,
        "origin_pr" => r.origin_pr,
        "generator" => GENERATOR,
        "julia_version" => string(VERSION),
        "gllvmodels_commit" => gllvmodels_commit(),
        "source_fixtures" => [Pair{String,Any}["path" => p, "sha256" => sha_file(p)] for p in r.fixtures],
        "source_tests" => [Pair{String,Any}["path" => p, "sha256" => sha_file(p)] for p in r.tests],
        "what_this_is_not" => r.what_this_is_not,
        "comparison" => Pair{String,Any}["pin" => "P1", "cases" => r.cases],
    ]
end

const NOT_A_FIXTURE_PAIR = "R values are copied from the tracked fixture. Julia values are computed " *
    "fresh by tools/true_parity_julia_receipts.jl, which repeats the computation of the cited twin " *
    "test with the same inputs and settings; R was not run and is not recomputed here."

# =============================================================================================
# 1. boundary-inference: chibar2_pvalue, variance_lrt
#    test/test_chibar2_variance_lrt_p1_twin.jl (itchyshin/GLLVModels.jl#548)
# =============================================================================================
function receipts_chibar()
    fxp = "test/parity/fixtures/chibar2_p1_fixture.toml"
    tp = "test/test_chibar2_variance_lrt_p1_twin.jl"
    fx = TOML.parsefile(joinpath(ROOT, fxp))
    fx["gllvmtmb_pin_sha"] == P1_SHA || fail("chibar fixture is not pinned at P1")

    rows = fx["chibar2_pvalue"]
    r_p = [Float64(row["pvalue"]) for row in rows]
    j_p = [Float64(chibar2_pvalue(row["LRT"], row["q"])) for row in rows]          # test line cited below
    tol_p = test_tolerance(tp, "chibar2_pvalue(LRT, q) ≈ pvalue")
    c1 = mkcase("P1-JULIA-CHIBAR2-PVALUE", "chibar2_pvalue(LRT, q) over the fixture grid (q = 1,2,3; 17 LRT values each)",
        "$fxp [[chibar2_pvalue]].pvalue ($(length(rows)) rows, fixture order)",
        "GLLVModels.chibar2_pvalue(row.LRT, row.q), as called at $(cite(tp, "chibar2_pvalue(LRT, q) ≈ pvalue"))",
        r_p, j_p, tol_p,
        "Closed-form chi-bar-square survival values. One vector case: abs_diff is the maximum over all rows, each of which the test asserts separately at this tolerance.")
    r1 = Receipt(["boundary-inference/chibar2_pvalue"], "itchyshin/GLLVModels.jl#548", [fxp], [tp],
        NOT_A_FIXTURE_PAIR, [c1])

    vrows = fx["variance_lrt"]
    vr = [variance_lrt(row["ll_full"], row["ll_reduced"]; n_boundary = row["n_boundary"]) for row in vrows]  # test line ~61
    cl = mkcase("P1-JULIA-VARIANCE-LRT-LRT", "variance_lrt(...).LRT over the 5 fixture rows",
        "$fxp [[variance_lrt]].LRT", "GLLVModels.variance_lrt(ll_full, ll_reduced; n_boundary).LRT, as called at $(cite(tp, "variance_lrt(row["))",
        [Float64(row["LRT"]) for row in vrows], [Float64(r.LRT) for r in vr], test_tolerance(tp, "r.LRT ≈ row"),
        "The test also asserts n_boundary equality (exact, no tolerance), so it has no numeric case.")
    cp = mkcase("P1-JULIA-VARIANCE-LRT-PVALUE", "variance_lrt(...).pvalue over the 5 fixture rows",
        "$fxp [[variance_lrt]].pvalue", "GLLVModels.variance_lrt(ll_full, ll_reduced; n_boundary).pvalue, as called at $(cite(tp, "variance_lrt(row["))",
        [Float64(row["pvalue"]) for row in vrows], [Float64(r.pvalue) for r in vr], test_tolerance(tp, "r.pvalue ≈ row"),
        "Self-Liang chi-bar-square p-value through the variance-component wrapper.")
    r2 = Receipt(["boundary-inference/variance_lrt"], "itchyshin/GLLVModels.jl#548", [fxp], [tp],
        NOT_A_FIXTURE_PAIR, [cl, cp])
    return ["boundary-inference/chibar2_pvalue.json" => r1, "boundary-inference/variance_lrt.json" => r2]
end

# =============================================================================================
# 2. ordinal/ordinal_logit   test/test_ordinal_logit_twin.jl (itchyshin/GLLVModels.jl#528)
# =============================================================================================
# Verbatim from test/test_ordinal_logit_twin.jl (_load_ordinal_logit_csv).
function _load_ordinal_logit_csv(path::AbstractString, trait_names::Vector{String}, n_unit::Integer)
    Y = zeros(Int, length(trait_names), n_unit)
    open(path) do io
        readline(io)                          # header: "unit","trait","value"
        for line in eachline(io)
            isempty(line) && continue
            parts = split(line, ",")
            unit = parse(Int, strip(parts[1], '"'))
            trait = strip(parts[2], '"')
            value = parse(Int, parts[3])
            t = findfirst(==(trait), trait_names)
            t === nothing && error("unrecognised trait \"$trait\" in $path")
            Y[t, unit] = value
        end
    end
    return Y
end

function receipts_ordinal()
    fxp = "test/fixtures/ordinal_logit_p1.toml"
    tp = "test/test_ordinal_logit_twin.jl"
    fixture = TOML.parsefile(joinpath(ROOT, fxp))
    fixture["gllvmtmb_commit"] == P1_SHA || fail("ordinal fixture is not pinned at P1")
    trait_names = String.(fixture["trait_names"])
    n_unit = Int(fixture["n_unit"])
    datap = "test/fixtures/" * fixture["data_file"]
    bytes2hex(sha256(read(joinpath(ROOT, datap)))) == fixture["data_sha256"] || fail("ordinal data csv drifted")

    Y = _load_ordinal_logit_csv(joinpath(ROOT, datap), trait_names, n_unit)
    fit = fit_gllvm(Y; family = ordinal_logit(), K = 1)                               # test line ~118
    fit.converged || fail("ordinal fit did not converge")
    r = fixture["r_reference"]

    # (2) Laplace marginal AT R's fitted (beta, Lambda, tau), exactly as in the test.
    β_r = Float64.(r["b_fix"])
    λ_r = Float64.(r["lambda_b"])
    Λ_r = reshape(λ_r, length(trait_names), 1)
    cp2 = Float64.(r["cutpoint_2"])
    cp3 = Float64.(r["cutpoint_3"])
    τ_r = zeros(length(trait_names), 3)
    for t in eachindex(trait_names)
        τ_r[t, 2] = cp2[t]
        τ_r[t, 3] = cp3[t]
    end
    C = fill(4, length(trait_names))
    ll_at_r = GLLVModels.ordinal_marginal_loglik_laplace_pertrait(Y, Λ_r, β_r, τ_r, C; link = LogitLink())

    LLt_julia = fit.Λ * fit.Λ'
    LLt_r = reduce(hcat, [Float64.(row) for row in r["lambda_lambda_t"]])'

    fitc = cite(tp, "fit = fit_gllvm(Y; family = ordinal_logit(), K = 1)")
    cases = [
        mkcase("P1-JULIA-ORDINAL-LOGIT-LOGLIK-OPTIMUM", "logLik at each side's own optimum",
            "$fxp [r_reference.loglik]", "GLLVModels.fit_gllvm(Y; family = ordinal_logit(), K = 1).loglik, as at $fitc",
            r["loglik"], fit.loglik, test_tolerance(tp, "isapprox(fit.loglik, r[\"loglik\"]"),
            "Y is read from test/fixtures/ordinal_logit_p1_data.csv (sha256 checked against the fixture), as in the test."),
        mkcase("P1-JULIA-ORDINAL-LOGIT-CROSS-OBJECTIVE-AT-R-PARAMETERS", "Julia Laplace marginal evaluated at R's fitted (beta, Lambda, tau)",
            "$fxp [r_reference.loglik]",
            "GLLVModels.ordinal_marginal_loglik_laplace_pertrait(Y, Lambda_r, beta_r, tau_r, C; link = LogitLink()), as at $(cite(tp, "ll_at_r = GLLVModels.ordinal_marginal_loglik_laplace_pertrait"))",
            r["loglik"], ll_at_r, test_tolerance(tp, "isapprox(ll_at_r, r[\"loglik\"]"),
            "Likelihood-function identity at R's parameters, independent of either optimiser's path."),
        mkcase("P1-JULIA-ORDINAL-LOGIT-CUTPOINT-2", "cutpoint_2 per trait (t1, t2, t3)",
            "$fxp [r_reference.cutpoint_2]", "GLLVModels fit.tau[:, 2] from the same fit, as compared at $(cite(tp, "fit.τ[t, 2], r[\"cutpoint_2\"][t]"))",
            cp2, [fit.τ[t, 2] for t in eachindex(trait_names)], test_tolerance(tp, "fit.τ[t, 2], r[\"cutpoint_2\"][t]"),
            "Per-trait assertion in the test; vector case takes the maximum."),
        mkcase("P1-JULIA-ORDINAL-LOGIT-CUTPOINT-3", "cutpoint_3 per trait (t1, t2, t3)",
            "$fxp [r_reference.cutpoint_3]", "GLLVModels fit.tau[:, 3] from the same fit, as compared at $(cite(tp, "fit.τ[t, 3], r[\"cutpoint_3\"][t]"))",
            cp3, [fit.τ[t, 3] for t in eachindex(trait_names)], test_tolerance(tp, "fit.τ[t, 3], r[\"cutpoint_3\"][t]"),
            "Per-trait assertion in the test; vector case takes the maximum."),
        mkcase("P1-JULIA-ORDINAL-LOGIT-LAMBDA-LAMBDA-T", "Lambda Lambda' (3 x 3, flattened column-major)",
            "$fxp [r_reference.lambda_lambda_t]", "GLLVModels fit.Λ * fit.Λ' from the same fit, as compared at $(cite(tp, "isapprox(LLt_julia, Matrix(LLt_r)"))",
            Matrix(LLt_r), LLt_julia, test_tolerance(tp, "isapprox(LLt_julia, Matrix(LLt_r)"),
            "Sign-free loading target (K = 1 loadings are identified only up to sign). R matrix is symmetric, so row/column-major flattening agree."),
    ]
    return ["ordinal/ordinal_logit.json" => Receipt(["ordinal/ordinal_logit"], "itchyshin/GLLVModels.jl#528",
        [fxp, datap], [tp], NOT_A_FIXTURE_PAIR, cases)]
end

# =============================================================================================
# 3. latent-scores/extract_latent_scores (+ .gllvmTMB_multi)
#    test/test_extract_latent_scores.jl (itchyshin/GLLVModels.jl#531)
#    The R z matrices in the fixture come from extract_latent_scores() called on a fit of class
#    gllvmTMB_multi (test header; generate_fixture.R), i.e. the .gllvmTMB_multi method through the
#    generic, so one receipt backs both rows. `.default` is not bound: see the PR text.
# =============================================================================================
_els_read_csv(path) = (lines = readlines(path); permutedims(reduce(hcat, [parse.(Float64, split(l, ',')) for l in lines[2:end]])))
_els_read_vector(path) = parse.(Float64, readlines(path))
_els_read_scalar(path) = parse(Float64, only(readlines(path)))

function receipts_latent_scores()
    dir = "test/fixtures/extract_latent_scores_p1"
    tp = "test/test_extract_latent_scores.jl"
    sums = Dict(split(l)[2] => split(l)[1] for l in readlines(joinpath(ROOT, dir, "SHA256SUMS.txt")) if !isempty(strip(l)))
    used = String[]
    function load(name, f)
        path = joinpath(ROOT, dir, name)
        bytes2hex(sha256(read(path))) == sums[name] || fail("$dir/$name sha256 differs from SHA256SUMS.txt")
        push!(used, "$dir/$name")
        return f(path)
    end
    Y_gauss_sites = load("Y_gauss.csv", _els_read_csv)
    Y_pois_sites = load("Y_pois.csv", _els_read_csv)
    z_r_gauss = load("z_gauss_unit.csv", _els_read_csv)
    z_r_pois = load("z_pois_unit.csv", _els_read_csv)
    Lambda_r_gauss = load("Lambda_gauss_hat.csv", _els_read_csv)
    Lambda_r_pois = load("Lambda_pois_hat.csv", _els_read_csv)
    beta_r_gauss = load("beta_gauss_hat.txt", _els_read_vector)
    beta_r_pois = load("beta_pois_hat.txt", _els_read_vector)
    sigma_eps_r = load("sigma_eps_hat.txt", _els_read_scalar)

    Y_gauss = permutedims(Y_gauss_sites)
    Y_pois = Int.(permutedims(Y_pois_sites))
    p, n = size(Y_gauss)
    K = size(z_r_gauss, 2)
    X = zeros(p, n, p)
    for i in 1:p, s in 1:n
        X[i, s, i] = 1.0
    end

    # Gaussian own optimum (test "Gaussian: own optimum").
    fit = fit_gaussian_gllvm(Y_gauss; K = K, X = X)
    z = extract_latent_scores(fit, Y_gauss; level = :unit, X = X)
    Lambda_j = getLoadings(fit; rotate = false)
    LZt_j_g = Lambda_j * z'
    LZt_r_g = Lambda_r_gauss * z_r_gauss'

    # Gaussian at R's fitted parameters (test "Gaussian: at R's fitted parameters").
    fit0 = fit_gaussian_gllvm(Y_gauss; K = K, X = X)
    fit_atR = GLLVModels.GllvmFit(fit0.model,
        merge(fit0.pars, (Λ = Lambda_r_gauss, β = beta_r_gauss, σ_eps = sigma_eps_r)),
        fit0.logLik, fit0.n_iter, fit0.converged, fit0.optim_result, fit0.cputime,
        fit0.integration)
    z_atR_g = extract_latent_scores(fit_atR, Y_gauss; level = :unit, X = X)

    # Poisson own optimum and at R's parameters.
    fitp = fit_poisson_gllvm(Y_pois; K = K)
    zp = extract_latent_scores(fitp, Y_pois; level = :unit)
    LZt_j_p = getLoadings(fitp; rotate = false) * zp'
    LZt_r_p = Lambda_r_pois * z_r_pois'
    fit0p = fit_poisson_gllvm(Y_pois; K = K)
    fit_atR_p = GLLVModels.PoissonFit(beta_r_pois, Lambda_r_pois, fit0p.link, fit0p.loglik,
        fit0p.converged, fit0p.iterations, fit0p.alpha_lv, fit0p.theta_packed, fit0p.hessian,
        fit0p.integration)
    z_atR_p = extract_latent_scores(fit_atR_p, Y_pois; level = :unit)

    # NB2 (NBGroupedFit, per-trait dispersion) at R's parameters.
    Y_nb2_sites = load("Y_nb2.csv", _els_read_csv)
    z_r_nb2 = load("z_nb2_unit.csv", _els_read_csv)
    Lambda_r_nb2 = load("Lambda_nb2_hat.csv", _els_read_csv)
    beta_r_nb2 = load("beta_nb2_hat.txt", _els_read_vector)
    phi_r_nb2 = load("phi_nb2_hat.txt", _els_read_vector)
    Y_nb2 = Int.(permutedims(Y_nb2_sites))
    fit_atR_nb = GLLVModels.NBGroupedFit(beta_r_nb2, Lambda_r_nb2, phi_r_nb2,
        collect(1:size(Y_nb2, 1)), LogLink(), NaN, true, 0)
    z_atR_nb = extract_latent_scores(fit_atR_nb, Y_nb2; level = :unit)

    calc = "GLLVModels.extract_latent_scores(fit, Y; level = :unit)"
    function c(id, q, rsrc, jsrc, r, j, tol, note)
        return mkcase(id, q, rsrc, jsrc, r, j, tol, note)
    end
    cases = [
        c("P1-JULIA-ELS-GAUSSIAN-Z-AT-R-PARAMETERS", "Gaussian K = 2 latent scores (15 x 2, column-major) at R's fitted parameters",
            "$dir/z_gauss_unit.csv (R extract_latent_scores(level = \"unit\"))",
            "$calc on a GllvmFit carrying R's Lambda, beta, sigma_eps, as at $(cite(tp, "z_atR = extract_latent_scores(fit_atR, Y_gauss"))",
            z_r_gauss, z_atR_g, test_tolerance(tp, "isapprox(z_atR, z_r_gauss"),
            "Isolates the definition of the score from optimiser differences, as the test does."),
        c("P1-JULIA-ELS-POISSON-Z-AT-R-PARAMETERS", "Poisson K = 2 latent scores (15 x 2, column-major) at R's fitted parameters",
            "$dir/z_pois_unit.csv (R extract_latent_scores(level = \"unit\"))",
            "$calc on a PoissonFit carrying R's beta and Lambda, as at $(cite(tp, "z_atR = extract_latent_scores(fit_atR, Y_pois"))",
            z_r_pois, z_atR_p, test_tolerance(tp, "isapprox(z_atR, z_r_pois"),
            "Laplace-Newton posterior mode at R's parameters."),
        c("P1-JULIA-ELS-NB2-Z-AT-R-PARAMETERS", "NB2 (per-trait dispersion) K = 2 latent scores (60 x 2, column-major) at R's fitted parameters",
            "$dir/z_nb2_unit.csv (R extract_latent_scores(level = \"unit\"))",
            "$calc on an NBGroupedFit carrying R's beta, Lambda, phi, as at $(cite(tp, "z_atR = extract_latent_scores(fit_atR, Y_nb2"))",
            z_r_nb2, z_atR_nb, test_tolerance(tp, "isapprox(z_atR, z_r_nb2"),
            "Own (larger) fixture dataset, see generate_fixture.R."),
        c("P1-JULIA-ELS-GAUSSIAN-LAMBDA-Z-OWN-OPTIMUM", "Gaussian Lambda z' (6 x 15, column-major), each side at its own optimum",
            "$dir/Lambda_gauss_hat.csv and z_gauss_unit.csv (Lambda_R z_R')",
            "GLLVModels getLoadings(fit; rotate = false) * extract_latent_scores(fit, Y; level = :unit, X)', as at $(cite(tp, "LZt_j = Lambda_j * z'", nth = 1))",
            LZt_r_g, LZt_j_g, test_tolerance(tp, "isapprox(LZt_j, LZt_r", nth = 1),
            "Rotation- and sign-invariant product: (Lambda, z) are identified only up to an orthogonal rotation."),
        c("P1-JULIA-ELS-POISSON-LAMBDA-Z-OWN-OPTIMUM", "Poisson Lambda z' (6 x 15, column-major), each side at its own optimum",
            "$dir/Lambda_pois_hat.csv and z_pois_unit.csv (Lambda_R z_R')",
            "GLLVModels getLoadings(fit; rotate = false) * extract_latent_scores(fit, Y; level = :unit)', as at $(cite(tp, "LZt_j = Lambda_j * z'", nth = 2))",
            LZt_r_p, LZt_j_p, test_tolerance(tp, "isapprox(LZt_j, LZt_r", nth = 2),
            "Rotation- and sign-invariant product."),
    ]
    note = NOT_A_FIXTURE_PAIR * " The R z matrices were produced by extract_latent_scores() on a fit of class gllvmTMB_multi."
    return ["latent-scores/extract_latent_scores.json" => Receipt(
        ["latent-scores/extract_latent_scores", "latent-scores/extract_latent_scores.gllvmTMB_multi"],
        "itchyshin/GLLVModels.jl#531", [dir * "/SHA256SUMS.txt"; unique(used)], [tp], note, cases)]
end

# =============================================================================================
# 4. temporal/*   test/test_temporal_fit_receipts.jl (#563) and test/test_temporal_helpers.jl (#543)
# =============================================================================================
const TFR = "test/test_temporal_fit_receipts.jl"
const TH = "test/test_temporal_helpers.jl"
const TDIR = "test/fixtures/temporal_p1"

# Verbatim from test/test_temporal_helpers.jl (theta_scale).
theta_scale(structure, v) = ismissing(v) ? missing :
    structure == "ar1" ? atanh(v / (1 - 1e-6)) : log(v)

struct TFit
    c::Dict{String,Any}
    at_r
    at_rt
    at_j
    cross::Dict{String,Any}
end

function temporal_fits()
    F = temporal_p1_load("fits.toml")
    F["gllvmTMB_commit"] == P1_SHA || fail("fits.toml not pinned at P1")
    temporal_p1_sha("fits.toml") == TEMPORAL_P1_SHA256["fits.toml"] || fail("fits.toml sha differs from the test's table")
    Xc = temporal_p1_load("cross_objective.toml")
    temporal_p1_sha("cross_objective.toml") == TEMPORAL_P1_SHA256["cross_objective.toml"] || fail("cross_objective.toml sha differs")
    cross = Dict(c["id"] => c for c in Xc["cells"])
    fits = TFit[]
    for c in F["fits"]
        rpar = temporal_p1_vec(c["par"]); rtight = temporal_p1_vec(c["par_tight"])
        at_r = temporal_p1_fit(F, c; start = rpar, iterations = 0)                    # TFR:~38
        at_rt = temporal_p1_fit(F, c; start = rtight, iterations = 0)
        xc = cross[c["id"]]
        at_j = temporal_p1_fit(F, c; start = temporal_p1_vec(xc["julia_par"]), iterations = 0)
        push!(fits, TFit(c, at_r, at_rt, at_j, xc))
    end
    return F, fits
end

fixture_paths(names...) = [TDIR * "/" * n for n in names]

function mode_row(F, fits, which::Function, source_id, stem)
    sel = filter(f -> which(f.c), fits)
    ids = [f.c["id"] for f in sel]
    fxs = "$TDIR/fits.toml"
    idnote = "Fits (fixture order): " * join(ids, ", ") * "."
    cases = Case[]
    catv(f) = vcat(f...)
    push!(cases, mkcase("P1-JULIA-$(stem)-NLL-AT-R-COORDINATES", "Julia NLL at R's opt\$par vs R's objective, per fit",
        "$fxs [fits.objective]", "-GLLVModels.fit_temporal_gllvm(...; start = R par, iterations = 0).loglik, as at $(cite(TFR, "@test abs(-at_r.loglik - c[\"objective\"])"))",
        [f.c["objective"] for f in sel], [-f.at_r.loglik for f in sel],
        test_tolerance(TFR, "@test abs(-at_r.loglik - c[\"objective\"])"), idnote))
    push!(cases, mkcase("P1-JULIA-$(stem)-NLL-AT-R-TIGHT-COORDINATES", "Julia NLL at R's tight-tolerance opt\$par vs R's tight objective, per fit",
        "$fxs [fits.objective_tight]", "-GLLVModels.fit_temporal_gllvm(...; start = R par_tight, iterations = 0).loglik, as at $(cite(TFR, "@test abs(-at_rt.loglik - c[\"objective_tight\"])"))",
        [f.c["objective_tight"] for f in sel], [-f.at_rt.loglik for f in sel],
        test_tolerance(TFR, "@test abs(-at_rt.loglik - c[\"objective_tight\"])"), idnote))
    push!(cases, mkcase("P1-JULIA-$(stem)-CROSS-OBJECTIVE-AT-JULIA-OPTIMUM", "R's objective at the recorded Julia optimum vs Julia NLL there, per fit",
        "$TDIR/cross_objective.toml [cells.r_fn_at_julia_par]", "-GLLVModels.fit_temporal_gllvm(...; start = recorded julia_par, iterations = 0).loglik, as at $(cite(TFR, "@test abs(-at_j.loglik - xc[\"r_fn_at_julia_par\"])"))",
        [f.cross["r_fn_at_julia_par"] for f in sel], [-f.at_j.loglik for f in sel],
        test_tolerance(TFR, "@test abs(-at_j.loglik - xc[\"r_fn_at_julia_par\"])"), idnote))
    push!(cases, mkcase("P1-JULIA-$(stem)-SIGMA-T-AT-R-COORDINATES", "Temporal covariance Sigma_T at R's coordinates (all fits, flattened)",
        "$fxs [fits.Sigma_T]", "GLLVModels fit.Sigma_T at R par, as compared at $(cite(TFR, "vec(at_r.Sigma_T)"))",
        catv([temporal_p1_vec(f.c["Sigma_T"]) for f in sel]), catv([vec(f.at_r.Sigma_T) for f in sel]),
        test_tolerance(TFR, "vec(at_r.Sigma_T)"), idnote))
    push!(cases, mkcase("P1-JULIA-$(stem)-AIC-AT-R-COORDINATES", "AIC at R's coordinates, per fit",
        "$fxs [fits.AIC]", "GLLVModels aic(fit) at R par, as at $(cite(TFR, "abs(aic(at_r) - c[\"AIC\"])"))",
        [f.c["AIC"] for f in sel], [aic(f.at_r) for f in sel], test_tolerance(TFR, "abs(aic(at_r) - c[\"AIC\"])"), idnote))
    push!(cases, mkcase("P1-JULIA-$(stem)-BIC-AT-R-COORDINATES", "BIC at R's coordinates, per fit",
        "$fxs [fits.BIC]", "GLLVModels bic(fit) at R par, as at $(cite(TFR, "abs(bic(at_r) - c[\"BIC\"])"))",
        [f.c["BIC"] for f in sel], [bic(f.at_r) for f in sel], test_tolerance(TFR, "abs(bic(at_r) - c[\"BIC\"])"), idnote))
    return sel, cases
end

function optimum_case(F, sel, stem)
    # test/test_temporal_fit_receipts.jl "(iii) between optima": a fit is held to |dll| <= 1e-6 when
    # Julia does not sit at a higher optimum than R's stopping point; cells where it does are
    # handled by the test through R's own objective (they are the cross-objective cases above) and
    # are listed here, not silently dropped.
    used, dropped = TFit[], String[]
    rv, jv = Float64[], Float64[]
    for f in sel
        jf = temporal_p1_fit(F, f.c; g_tol = TEMPORAL_P1_GTOL, iterations = TEMPORAL_P1_ITERATIONS)
        dll = jf.loglik - (-f.c["objective_tight"])
        dll >= -1e-8 || fail("$(f.c["id"]): Julia optimum is worse than R's by $dll")
        if dll > 1e-6
            push!(dropped, f.c["id"])
        else
            push!(used, f); push!(rv, -f.c["objective_tight"]); push!(jv, jf.loglik)
        end
    end
    isempty(used) && return nothing
    note = "Fits compared: " * join([f.c["id"] for f in used], ", ") * ". " *
        (isempty(dropped) ? "No fit was excluded." :
         "Excluded, because Julia reached a higher local optimum than R's stopping point (the test checks those through R's own objective at Julia's point instead, see the cross-objective case): " *
         join(dropped, ", ") * ".") * " Julia fit settings g_tol = $(TEMPORAL_P1_GTOL), iterations = $(TEMPORAL_P1_ITERATIONS), as the test."
    return mkcase("P1-JULIA-$(stem)-LOGLIK-AT-OPTIMA", "logLik at each side's own optimum, per fit",
        "$TDIR/fits.toml [fits.objective_tight] (negated)", "GLLVModels.fit_temporal_gllvm(...; g_tol, iterations).loglik, as at $(cite(TFR, "dll = jf.loglik - (-c[\"objective_tight\"])"))",
        rv, jv, test_tolerance(TFR, "@test abs(dll) <= 1e-6"; after = "abs(dll)"), note)
end

function receipts_temporal()
    F, fits = temporal_fits()
    fitf = "$TDIR/fits.toml"
    common_fx = fixture_paths("fits.toml", "cross_objective.toml")
    out = Pair{String,Receipt}[]
    not_pair = NOT_A_FIXTURE_PAIR

    # -- temporal_indep / temporal_dep / temporal_latent --------------------------------------
    for (mode_pred, sid, stem) in (
            (c -> c["mode"] == "indep", "temporal/temporal_indep", "TEMPORAL-INDEP"),
            (c -> c["mode"] == "dep", "temporal/temporal_dep", "TEMPORAL-DEP"),
            (c -> c["mode"] == "latent", "temporal/temporal_latent", "TEMPORAL-LATENT"))
        sel, cases = mode_row(F, fits, mode_pred, sid, stem)
        oc = optimum_case(F, sel, stem)
        oc === nothing || push!(cases, oc)
        if sid == "temporal/temporal_latent"
            # getLV vs R's reported conditional scores and loadings (TFR: getLV block).
            lvs = [(f, getLV(f.at_r)) for f in sel]
            zr = Float64[]; zj = Float64[]; lr = Float64[]; lj = Float64[]
            for (f, lv) in lvs
                z = temporal_p1_vec(f.c["report_z_temporal_state"])
                length(z) == size(lv.scores, 1) || fail("$(f.c["id"]): score length")
                append!(zr, lv.sign.multiplier .* z); append!(zj, lv.scores[:, 1])
                append!(lr, temporal_p1_vec(f.c["report_Lambda_temporal"])); append!(lj, vec(f.at_r.loadings))
            end
            push!(cases, mkcase("P1-JULIA-TEMPORAL-LATENT-GETLV-SCORES", "conditional latent state scores at R's coordinates, per fit (concatenated)",
                "$fitf [fits.report_z_temporal_state] times the +-1 sign multiplier of getLV's anchor", "GLLVModels.getLV(fit).scores[:, 1] at R par, as at $(cite(TFR, "lv.scores[:, 1] .- lv.sign.multiplier .* zR"))",
                zr, zj, test_tolerance(TFR, "@test d <= 1e-10"; after = "@test d"),
                "The R score is multiplied by getLV's sign multiplier (exactly +1 or -1), as the test does, because a rank-one loading is identified only up to sign."))
            push!(cases, mkcase("P1-JULIA-TEMPORAL-LATENT-LOADINGS-AT-R-COORDINATES", "temporal loadings at R's coordinates, per fit (concatenated)",
                "$fitf [fits.report_Lambda_temporal]", "GLLVModels fit.loadings at R par, as compared at $(cite(TFR, "vec(at_r.loadings)"))",
                lr, lj, test_tolerance(TFR, "vec(at_r.loadings)"), "Compared at R's own coordinates, so no sign alignment is needed."))
        end
        push!(out, "temporal/$(split(sid, '/')[2]).json" => Receipt([sid], "itchyshin/GLLVModels.jl#563",
            [fitf, "$TDIR/cross_objective.toml"], [TFR, "$TDIR/fixture_helpers.jl"], not_pair, cases))
    end

    # -- extract_temporal (all 21 fits) ---------------------------------------------------------
    tv_r = Float64[]; tv_j = Float64[]; va_r = Float64[]; va_j = Float64[]; ld_r = Float64[]; ld_j = Float64[]
    for f in fits
        e = extract_temporal(f.at_r)
        push!(tv_r, f.c["time_value"]); push!(tv_j, e.time.value)
        append!(va_r, temporal_p1_vec(f.c["variance"])); append!(va_j, e.variance.value)
        if haskey(f.c, "loadings")
            append!(ld_r, temporal_p1_vec(f.c["loadings"])); append!(ld_j, vec(e.loadings))
        end
    end
    xid = "Fits: all $(length(fits)) in fits.toml."
    xcases = [
        mkcase("P1-JULIA-EXTRACT-TEMPORAL-TIME-VALUE", "extract_temporal(fit).time.value at R's coordinates, per fit",
            "$fitf [fits.time_value]", "GLLVModels.extract_temporal(fit).time.value, as at $(cite(TFR, "abs(e.time.value - c[\"time_value\"])"))",
            tv_r, tv_j, test_tolerance(TFR, "abs(e.time.value - c[\"time_value\"])"), xid),
        mkcase("P1-JULIA-EXTRACT-TEMPORAL-VARIANCE", "extract_temporal(fit).variance.value at R's coordinates (all fits, concatenated)",
            "$fitf [fits.variance]", "GLLVModels.extract_temporal(fit).variance.value, as at $(cite(TFR, "e.variance.value ≈"))",
            va_r, va_j, test_tolerance(TFR, "e.variance.value ≈"), xid),
        mkcase("P1-JULIA-EXTRACT-TEMPORAL-LOADINGS", "extract_temporal(fit).loadings at R's coordinates (fits that have loadings, concatenated)",
            "$fitf [fits.loadings]", "GLLVModels.extract_temporal(fit).loadings, as at $(cite(TFR, "vec(e.loadings) ≈"))",
            ld_r, ld_j, test_tolerance(TFR, "vec(e.loadings) ≈"),
            "Fits with loadings: dep and latent modes. " * xid),
    ]
    push!(out, "temporal/extract_temporal.json" => Receipt(["temporal/extract_temporal"], "itchyshin/GLLVModels.jl#563",
        [fitf], [TFR, "$TDIR/fixture_helpers.jl"], not_pair, xcases))

    # -- forecast_temporal -----------------------------------------------------------------------
    R = temporal_p1_load("forecast.toml")
    R["gllvmTMB_commit"] == P1_SHA || fail("forecast.toml not pinned")
    byid = Dict(f.c["id"] => f for f in fits)
    fa = byid[R["ar1"]["fit_id"]].at_r
    future = (series = String.(R["ar1"]["future_series"]), occasion = temporal_p1_vec(R["ar1"]["future_occasion"]),
        trait = String.(R["ar1"]["future_trait"]))
    fc = forecast_temporal(fa, future; se_fit = true)
    cfit = byid[R["ar1"]["fit_id"]].c
    neg = temporal_p1_fit(F, cfit; start = temporal_p1_vec(R["ar1"]["negative_par"]), iterations = 0)
    fn = forecast_temporal(neg, future; se_fit = true)
    fo = byid[R["ou"]["fit_id"]].at_r
    future_ou = (series = String.(R["ou"]["future_series"]), elapsed = temporal_p1_vec(R["ou"]["future_elapsed"]),
        trait = String.(R["ou"]["future_trait"]))
    fco = forecast_temporal(fo, future_ou; se_fit = true)
    ffx = "$TDIR/forecast.toml"
    function fcase(id, q, key, field, fcobj, callnote, frag)
        return mkcase(id, q, "$ffx [$key.$field]", "GLLVModels.forecast_temporal(fit, future; se_fit = true).$(field == "est" || endswith(field, "_est") ? "est" : "se_fit"), as at $(cite(TH, frag))",
            temporal_p1_vec(R[key][field]), getproperty(fcobj, (field == "est" || endswith(field, "_est")) ? :est : :se_fit),
            test_tolerance(TH, frag), callnote)
    end
    fcases = [
        fcase("P1-JULIA-FORECAST-TEMPORAL-AR1-EST", "forecast est, AR1 temporal_indep fit at R's coordinates (12 future cells)", "ar1", "est", fc,
            "fit $(R["ar1"]["fit_id"]) at R par (program-forecast.R:47).", "fc.est .- temporal_p1_vec(R[\"ar1\"][\"est\"])"),
        fcase("P1-JULIA-FORECAST-TEMPORAL-AR1-SE-FIT", "forecast se.fit, AR1 temporal_indep fit at R's coordinates", "ar1", "se_fit", fc,
            "fit $(R["ar1"]["fit_id"]) at R par.", "fc.se_fit .- temporal_p1_vec(R[\"ar1\"][\"se_fit\"])"),
        fcase("P1-JULIA-FORECAST-TEMPORAL-AR1-NEGATIVE-EST", "forecast est, AR1 fit with negative persistence (phi = -0.6)", "ar1", "negative_est", fn,
            "negative_par from the fixture.", "fn.est .- temporal_p1_vec(R[\"ar1\"][\"negative_est\"])"),
        fcase("P1-JULIA-FORECAST-TEMPORAL-AR1-NEGATIVE-SE-FIT", "forecast se.fit, AR1 fit with negative persistence (phi = -0.6)", "ar1", "negative_se_fit", fn,
            "negative_par from the fixture.", "fn.se_fit .- temporal_p1_vec(R[\"ar1\"][\"negative_se_fit\"])"),
        fcase("P1-JULIA-FORECAST-TEMPORAL-OU-EST", "forecast est, OU temporal_indep fit at R's coordinates (6 future cells)", "ou", "est", fco,
            "fit $(R["ou"]["fit_id"]) at R par (program-forecast.R:104).", "fco.est .- temporal_p1_vec(R[\"ou\"][\"est\"])"),
        fcase("P1-JULIA-FORECAST-TEMPORAL-OU-SE-FIT", "forecast se.fit, OU temporal_indep fit at R's coordinates", "ou", "se_fit", fco,
            "fit $(R["ou"]["fit_id"]) at R par.", "fco.se_fit .- temporal_p1_vec(R[\"ou\"][\"se_fit\"])"),
    ]
    push!(out, "temporal/forecast_temporal.json" => Receipt(["temporal/forecast_temporal"], "itchyshin/GLLVModels.jl#543",
        [ffx, fitf], [TH, "$TDIR/fixture_helpers.jl"], not_pair, fcases))

    # -- compare_temporal -------------------------------------------------------------------------
    Cc = temporal_p1_load("compare.toml")
    Cc["gllvmTMB_commit"] == P1_SHA || fail("compare.toml not pinned")
    ll_r = Float64[]; ll_j = Float64[]; aic_r = Float64[]; aic_j = Float64[]; used = String[]
    for key in ("selection", "all_modes", "replicated")
        r = Cc[key]
        fs = [byid[id].at_r for id in r["fit_ids"]]
        res = compare_temporal(; (Symbol(m) => f for (m, f) in zip(r["model"], fs))...)
        append!(ll_r, temporal_p1_vec(r["logLik"])); append!(ll_j, res.logLik)
        append!(aic_r, temporal_p1_vec(r["AIC"])); append!(aic_j, res.AIC)
        push!(used, "$key ($(join(r["model"], ", ")))")
        res.df == Int.(r["df"]) || fail("compare_temporal df differs from R in $key")
    end
    cfx = "$TDIR/compare.toml"
    ccases = [
        mkcase("P1-JULIA-COMPARE-TEMPORAL-LOGLIK", "compare_temporal(...).logLik over the three fixture candidate sets (concatenated)",
            "$cfx [selection|all_modes|replicated].logLik", "GLLVModels.compare_temporal(; model = fit, ...).logLik on fits at R's coordinates, as at $(cite(TH, "out.logLik .- temporal_p1_vec(r[\"logLik\"])"))",
            ll_r, ll_j, test_tolerance(TH, "out.logLik .- temporal_p1_vec(r[\"logLik\"])"),
            "Sets: " * join(used, "; ") * ". df is asserted equal (exact) by the test and by this script, but has no tolerance, so it is not a case."),
        mkcase("P1-JULIA-COMPARE-TEMPORAL-AIC", "compare_temporal(...).AIC over the three fixture candidate sets (concatenated)",
            "$cfx [selection|all_modes|replicated].AIC", "GLLVModels.compare_temporal(...).AIC, as at $(cite(TH, "out.AIC .- temporal_p1_vec(r[\"AIC\"])"))",
            aic_r, aic_j, test_tolerance(TH, "out.AIC .- temporal_p1_vec(r[\"AIC\"])"),
            "Sets: " * join(used, "; ") * "."),
    ]
    push!(out, "temporal/compare_temporal.json" => Receipt(["temporal/compare_temporal"], "itchyshin/GLLVModels.jl#543",
        [cfx, fitf], [TH, "$TDIR/fixture_helpers.jl"], not_pair, ccases))

    # -- profile_temporal -------------------------------------------------------------------------
    P = temporal_p1_load("profile.toml")
    P["gllvmTMB_commit"] == P1_SHA || fail("profile.toml not pinned")
    est_r = Float64[]; est_j = Float64[]; th_r = Float64[]; th_j = Float64[]; tv_r2 = Float64[]; tv_j2 = Float64[]
    bd_r = Float64[]; bd_j = Float64[]; bd_ids = String[]; bd_skipped = String[]
    for key in ("ar1", "ar1_constrained", "ou", "ar1_default")
        r = P[key]
        c = byid[r["fit_id"]].c
        f = byid[r["fit_id"]].at_r
        idx = GMJ.TemporalLayout(size(f.X, 2), f.spec).time
        pr = isempty(r["parm_range_offset"]) ? (-Inf, Inf) : Tuple(f.parameters[idx] .+ temporal_p1_vec(r["parm_range_offset"]))
        o = profile_temporal(f; ystep = r["ystep"], ytol = r["ytol"], parm_range = pr)
        push!(est_r, r["estimate"]); push!(est_j, o.estimate)
        for side in (:lower, :upper)
            rv = temporal_p1_num(r[String(side)]); jv = getproperty(o, side)
            ismissing(rv) == ismissing(jv) || fail("profile $key $side: missing pattern differs from R")
            if !ismissing(rv) && !ismissing(jv) && isfinite(rv)
                isfinite(jv) || fail("profile $key $side: Julia bound infinite, R finite")
                push!(bd_r, theta_scale(c["structure"], rv)); push!(bd_j, theta_scale(c["structure"], jv))
                push!(bd_ids, "$key.$side")
            else
                push!(bd_skipped, "$key.$side (R: $(r[String(side)]); Julia agrees on missing/infinite)")
            end
        end
        tr = GMJ._temporal_tmbprofile(f; ystep = r["ystep"], ytol = r["ytol"], parm_range = pr)
        rt = temporal_p1_vec(r["trace_theta"])
        length(tr.theta) == length(rt) || fail("profile $key trace length differs")
        append!(th_r, rt); append!(th_j, tr.theta)
        rvv = [temporal_p1_num(v) for v in r["trace_value"]]
        all(ismissing.(rvv) .== ismissing.(tr.value)) || fail("profile $key trace missing pattern differs")
        for (a, b) in zip(rvv, tr.value)
            (ismissing(a) || ismissing(b)) && continue
            push!(tv_r2, a); push!(tv_j2, b)
        end
    end
    pfx = "$TDIR/profile.toml"
    pcases = [
        mkcase("P1-JULIA-PROFILE-TEMPORAL-ESTIMATE", "profile_temporal(fit).estimate over the four fixture profiles",
            "$pfx [ar1|ar1_constrained|ou|ar1_default].estimate", "GLLVModels.profile_temporal(fit; ystep, ytol, parm_range).estimate on the fit at R's coordinates, as at $(cite(TH, "abs(out.estimate - r[\"estimate\"])"))",
            est_r, est_j, test_tolerance(TH, "abs(out.estimate - r[\"estimate\"])"), "Profiles: ar1, ar1_constrained, ou, ar1_default."),
        mkcase("P1-JULIA-PROFILE-TEMPORAL-TRACE-THETA", "profile walk: visited theta displacements (concatenated over the four profiles)",
            "$pfx [*].trace_theta", "GLLVModels._temporal_tmbprofile(fit; ...).theta, as at $(cite(TH, "tr.theta .- rt"))",
            th_r, th_j, test_tolerance(TH, "tr.theta .- rt"), "The walk must visit the same displacements as TMB::tmbprofile."),
        mkcase("P1-JULIA-PROFILE-TEMPORAL-TRACE-VALUE", "profile walk: profiled objective values (concatenated; positions where both sides are non-missing)",
            "$pfx [*].trace_value", "GLLVModels._temporal_tmbprofile(fit; ...).value, as at $(cite(TH, "d = maximum(abs, skipmissing(rv .- tr.value))"))",
            tv_r2, tv_j2, test_tolerance(TH, "@test d <= 1e-5"; after = "@test d"),
            "The test asserts the missing pattern is identical (this script asserts it too) and compares the rest."),
    ]
    if !isempty(bd_r)
        push!(pcases, mkcase("P1-JULIA-PROFILE-TEMPORAL-FINITE-BOUNDS", "profile_temporal lower/upper bounds that are finite in R, on the theta scale",
            "$pfx [*].lower/upper, mapped to theta by atanh(v / (1 - 1e-6)) (AR1) or log(v) (OU), as the test does",
            "GLLVModels.profile_temporal(...).lower/upper mapped the same way, as at $(cite(TH, "theta_scale(c[\"structure\"], jv) - theta_scale(c[\"structure\"], rv)"))",
            bd_r, bd_j, test_tolerance(TH, "theta_scale(c[\"structure\"], jv) - theta_scale(c[\"structure\"], rv)"),
            "Bounds compared: " * join(bd_ids, ", ") * ". Not numeric cases (the test asserts agreement of the missing/infinite pattern, not a tolerance): " * join(bd_skipped, "; ") * "."))
    end
    push!(out, "temporal/profile_temporal.json" => Receipt(["temporal/profile_temporal"], "itchyshin/GLLVModels.jl#543",
        [pfx, fitf], [TH, "$TDIR/fixture_helpers.jl"], not_pair, pcases))

    # -- bootstrap_temporal ------------------------------------------------------------------------
    B = temporal_p1_load("bootstrap.toml")
    B["gllvmTMB_commit"] == P1_SHA || fail("bootstrap.toml not pinned")
    cb = only(filter(c -> c["id"] == B["fit_id"], F["fits"]))
    fi = temporal_p1_fit(F, cb)
    jb = bootstrap_temporal(fi; n_boot = 200, seed = 260931)                          # TH: jb = bootstrap_temporal(fi; n_boot=200, seed=260931)
    ok = isempty.(jb.error)
    (sum(ok) >= 190 && B["n_converged"] >= 190) || fail("fewer than 190 converged bootstrap replicates")
    te = Float64.(jb.time_estimate[ok])
    rmean = B["time_estimate_mean"]; rsd = B["time_estimate_sd"]
    se = sqrt(rsd^2 / B["n_converged"] + std(te)^2 / length(te))
    bfx = "$TDIR/bootstrap.toml"
    bcite_mean = cite(TH, "abs(mean(te) - rmean) <= 4 * se")
    bcite_sd = cite(TH, "0.75 <= std(te) / rsd <= 1 / 0.75")
    bnote = "bootstrap_temporal is stochastic, so the test's acceptance is statistical, and this case records exactly that band. n_boot = 200, seed = 260931, fit $(B["fit_id"]); $(sum(ok)) of 200 Julia replicates converged (R: $(B["n_converged"]))."
    bcases = [
        mkcase("P1-JULIA-BOOTSTRAP-TEMPORAL-TIME-ESTIMATE-MEAN", "mean of the bootstrap time_estimate distribution, Julia vs R (n_boot = 200)",
            "$bfx [time_estimate_mean]", "mean of GLLVModels.bootstrap_temporal(fit; n_boot = 200, seed = 260931).time_estimate over converged replicates, as at $bcite_mean",
            rmean, mean(te), (4 * se, bcite_mean, "@test abs(mean(te) - rmean) <= 4 * se"),
            bnote * " Tolerance is the test's 4 standard errors of the difference of means, se = sqrt(sd_R^2 / n_R + sd_J^2 / n_J), evaluated from this run ($(4 * se))."),
        mkcase("P1-JULIA-BOOTSTRAP-TEMPORAL-TIME-ESTIMATE-LOG-SD", "log sd of the bootstrap time_estimate distribution, Julia vs R (n_boot = 200)",
            "$bfx [time_estimate_sd] (log scale)", "log(sd of GLLVModels.bootstrap_temporal(...).time_estimate over converged replicates), as at $bcite_sd",
            log(rsd), log(std(te)), (log(1 / 0.75), bcite_sd, "@test 0.75 <= std(te) / rsd <= 1 / 0.75"),
            bnote * " The test asserts the ratio sd_J / sd_R lies in [0.75, 1/0.75]; on the log scale that is |log sd_J - log sd_R| <= log(1/0.75) = $(log(1 / 0.75)), the same band."),
    ]
    push!(out, "temporal/bootstrap_temporal.json" => Receipt(["temporal/bootstrap_temporal"], "itchyshin/GLLVModels.jl#543",
        [bfx, fitf], [TH, "$TDIR/fixture_helpers.jl"], not_pair, bcases))
    return out
end

# =============================================================================================
# 5. aghq/*   test/test_aghq_p1_twin.jl
#    Fourteen policy rows twinned against R at P1: Poisson / NB2 / ordinal-probit / Tweedie / delta-gamma / binomial / Gaussian fits with the same
#    aghq request R was given. Per row: the integration used (used flag and node count, vector
#    case, integers compared with the test's <= 0.5), logLik at each side's optimum, intercepts,
#    loadings (sign-aligned to R's, a fixed +-1 on the single axis) and, for Gaussian, the residual
#    SD. R values are copied from test/fixtures/aghq_p1/aghq_p1.toml; Julia values come from
#    aghq_p1_fit in test/fixtures/aghq_p1/aghq_p1_helpers.jl, the function the test calls.
#    AGHQ-POLICY-TRAITS20 is the same observation as AGHQ-POLICY-AUTO-ENFORCE-CUTOFF.
# =============================================================================================
function receipts_aghq()
    fxp = "test/fixtures/aghq_p1/aghq_p1.toml"
    hp = "test/fixtures/aghq_p1/aghq_p1_helpers.jl"
    tp = "test/test_aghq_p1_twin.jl"
    fx = TOML.parsefile(joinpath(ROOT, fxp))
    fx["gllvmtmb_commit"] == P1_SHA || fail("aghq fixture is not pinned at P1")
    rows = ["AGHQ-AUTO-K-POISSON", "AGHQ-AUTO-K-NB2", "AGHQ-AUTO-K-ORDINAL", "AGHQ-AUTO-K-TWEEDIE", "AGHQ-AUTO-K-DELTA", "AGHQ-AUTO-K-BINOMIAL", "AGHQ-AUTO-K-GAUSSIAN", "AGHQ-DEFAULT-OFF",
        "AGHQ-POLICY-OFF", "AGHQ-POLICY-EXPLICIT", "AGHQ-POLICY-EXPLICIT-BYPASS-CUTOFF",
        "AGHQ-POLICY-AUTO-ENFORCE-CUTOFF", "AGHQ-POLICY-TRAITS19", "AGHQ-POLICY-TRAITS20"]
    for (_, ds) in fx["dataset"]
        sha_file("test/fixtures/aghq_p1/" * ds["file"]) == ds["sha256"] || fail("aghq data csv $(ds["file"]) drifted")
    end
    fits = Dict{String,Any}()
    out = Pair{String,Receipt}[]
    callc = cite(tp, "aghq_p1_fit(fx, id)"; nth = 2)
    for row in rows
        id = aghq_p1_fit_id(row)
        r = fx["case"][id]["r"]
        r["converged"] === true || fail("$row: R did not converge; not a valid twin")
        j = get!(fits, id) do
            aghq_p1_fit(fx, id)
        end
        j.converged || fail("$row: Julia fit did not converge")
        j.used && j.reason !== :converged && fail("$row: Julia AGHQ reason is $(j.reason), not :converged")
        c = fx["case"][id]; ds = fx["dataset"][c["dataset"]]
        short = replace(row, "AGHQ-" => "")
        pre = "P1-JULIA-AGHQ-$short"
        desc = "$(ds["family"]) p = $(ds["p"]), n = $(ds["n_unit"]) (seed $(ds["seed"])), aghq request \"$(c["aghq_request"])\""
        rsrc(f) = "$fxp [case.$id.r].$f"
        jsrc(f) = "GLLVModels $(ds["family"] == "gaussian" ? "fit_gllvm(Normal())" : ds["family"] == "nb2" ? "fit_gllvm(NegativeBinomial(), disp_group = :species)" : ds["family"] == "ordinal" ? "fit_gllvm(Ordinal(), link = ProbitLink())" : ds["family"] == "tweedie" ? "fit_gllvm(TweedieED(1.0, 1.5), disp_group = :species, power_group = :species)" : ds["family"] == "delta_gamma" ? "fit_gllvm(DeltaGamma(), predictor = :shared, disp_group = :species)" : "fit_" * ds["family"] * "_gllvm")(...; K = 1, aghq = $(c["aghq_request"] == "default" ? "false" : repr(aghq_p1_request(c["aghq_request"])))) via $hp aghq_p1_fit, as called at $callc: $f"
        note = "Data read from test/fixtures/aghq_p1/$(ds["file"]) (sha256 checked); $desc. R and Julia both converged (R: " *
               (r["used"] ? "aghq\$converged" : "optimiser code 0") * "; Julia: fit.converged" * (j.used ? " and reason :converged" : "") * ")."
        cases = Any[
            mkcase("$pre-DECISION", "integration actually used: [AGHQ used (1/0), node count k] (Laplace = [0, 0])",
                rsrc("used, k"), jsrc("integration.actual, integration.k"),
                Float64[r["used"], r["k"]], Float64[j.used, j.nodes],
                test_tolerance(tp, "maximum(abs.(dec_j .- dec_r))"),
                note * " Integers, so the test's <= 0.5 is exact equality."),
            mkcase("$pre-LOGLIK", "logLik at each side's own optimum",
                rsrc("loglik"), jsrc("loglik"), r["loglik"], j.loglik,
                test_tolerance(tp, "isapprox(j.loglik, r[\"loglik\"]"), note),
            mkcase("$pre-BETA", "per-trait intercepts at each side's own optimum",
                rsrc("beta"), jsrc("beta"), Float64.(r["beta"]), j.beta,
                test_tolerance(tp, "isapprox(j.beta,"), note),
            mkcase("$pre-LAMBDA", "loadings at each side's own optimum, sign-aligned to R",
                rsrc("lambda"), jsrc("lambda (times +-1 so that sum(lambda_julia * lambda_R) >= 0)"), Float64.(r["lambda"]), j.lambda,
                test_tolerance(tp, "isapprox(j.lambda,"), note * " The single latent axis is identified up to sign; Julia's loadings are multiplied by the +-1 the test applies."),
        ]
        if ds["family"] == "gaussian"
            push!(cases, mkcase("$pre-SIGMA-EPS", "residual SD at each side's own optimum",
                rsrc("sigma_eps"), jsrc("pars.σ_eps"), r["sigma_eps"], j.sigma_eps,
                test_tolerance(tp, "isapprox(j.sigma_eps,"), note))
        end
        if ds["family"] == "nb2"
            push!(cases, mkcase("$pre-LOG-PHI", "per-trait NB2 dispersion log(phi) at each side's own optimum",
                rsrc("phi (log)"), jsrc("r_group (log)"), log.(Float64.(r["phi"])), log.(j.phi),
                test_tolerance(tp, "isapprox(log.(j.phi)"), note * " Compared on the log scale, the optimised scale; R's phi is Julia's r (Var = mu + mu^2/phi)."))
        end
        if ds["family"] == "delta_gamma"
            push!(cases, mkcase("$pre-LOG-PHI", "per-trait Gamma CV log(phi) at each side's own optimum",
                rsrc("phi (log)"), jsrc("1/sqrt(α) (log)"), log.(Float64.(r["phi"])), log.(j.phi),
                test_tolerance(tp, "isapprox(log.(j.phi)"), note * " Compared on the log scale, the optimised scale; R's phi is the Gamma coefficient of variation (shape = 1/phi^2), Julia's alpha is the shape, so Julia's phi is 1/sqrt(alpha). One latent drives both parts through one shared predictor on both sides."))
        end
        if ds["family"] == "tweedie"
            push!(cases, mkcase("$pre-LOG-PHI", "per-trait Tweedie dispersion log(phi) at each side's own optimum",
                rsrc("phi (log)"), jsrc("φ (log)"), log.(Float64.(r["phi"])), log.(j.phi),
                test_tolerance(tp, "isapprox(log.(j.phi)"), note * " Compared on the log scale, the optimised scale; same Var = phi mu^power on both sides."))
            push!(cases, mkcase("$pre-POWER", "per-trait Tweedie power (1, 2) at each side's own optimum",
                rsrc("power"), jsrc("power"), Float64.(r["power"]), j.power,
                test_tolerance(tp, "isapprox(j.power,"), note * " Compared on the natural scale both engines report (R: 1 + plogis(logit_p_tweedie); Julia: 1 + 1/(1+exp(-xi))); per-trait power and per-trait dispersion, gllvmTMB's tweedie()."))
        end
        if ds["family"] == "ordinal"
            push!(cases, mkcase("$pre-LOG-INCREMENTS", "free cutpoint log-increments (tau_1 = 0 fixed) at each side's own optimum",
                rsrc("log_incr"), jsrc("log diff of tau (per trait, trait by trait)"), Float64.(r["log_incr"]), j.log_incr,
                test_tolerance(tp, "isapprox(j.log_incr,"), note * " R's ordinal_log_increments and Julia's log cutpoint spacings, per trait in trait order; probit link, per-trait intercepts and cutpoints."))
        end
        push!(out, "aghq/$row.json" => Receipt(["aghq/$row"], "itchyshin/GLLVModels.jl#586",
            ["$fxp", "test/fixtures/aghq_p1/" * ds["file"], hp], [tp], NOT_A_FIXTURE_PAIR, cases))
    end
    return out
end

# 6. isdm: the integrated SDM through R's public door, R-at-P1 fits vs Julia
#    test/parity/isdm_cases.jl "iSDM P1 paired twins" (itchyshin/GLLVModels.jl#546)
#    Four paired fits (predict, ms3, srcform_pois, srcform_mixed). The R side is r_values_p1.toml;
#    the Julia side is the same table, marginal and fit the test builds.
# =============================================================================================
using Distributions: Poisson, Binomial
include(joinpath(ROOT, "test", "fixtures", "isdm", "isdm_fixture_io.jl"))

# Which isdm rows each paired fit is evidence for (decided in
# docs/dev-log/core070/true-parity-latest/audit-isdm-546-2026-10-01.md).
const ISDM_FIT_ROWS = Dict(
    "predict"       => ["isdm/ISDM-MIXED", "isdm/ISDM-SUPPORT", "isdm/ISDM-WITHIN-TRAIT-ADMIT"],
    "ms3"           => ["isdm/ISDM-SUPPORT", "isdm/ISDM-THREE", "isdm/ISDM-WITHIN-TRAIT-ADMIT"],
    "srcform_pois"  => ["isdm/ISDM-MASKED-COLUMNS", "isdm/ISDM-SUPPORT"],
    "srcform_mixed" => ["isdm/ISDM-MASKED-COLUMNS", "isdm/ISDM-MIXED", "isdm/ISDM-SUPPORT", "isdm/ISDM-WITHIN-TRAIT-ADMIT"],
)

function receipts_isdm()
    tp = "test/parity/isdm_cases.jl"
    rvp = "test/fixtures/isdm/r_values_p1.toml"
    jep = "test/fixtures/isdm/julia_estimates_p1.toml"
    RV = isdm_r_values()
    JE = TOML.parsefile(joinpath(ROOT, jep))
    RV["gllvmtmb_sha"] == P1_SHA || fail("isdm r_values_p1.toml is not pinned at P1")
    out = Pair{String,Receipt}[]
    function by_name_(names_from, vals, names_to)
        Set(names_from) == Set(names_to) || fail("isdm coefficient names do not pair: $names_from vs $names_to")
        return [vals[findfirst(==(n), names_from)] for n in names_to]
    end
    f_ll = "isdm_marginal_loglik_laplace(tab, RΛ, rb) - r[\"loglik\"]"
    f_x = "abs(RV[\"xobj\"][name] - jll)"
    f_b = "maximum(abs.(ft.b_fix .- rb))"
    f_e = "maximum(abs.(ft.eta .- Float64.(r[\"eta\"])))"
    tol_ll = test_tolerance(tp, f_ll)
    tol_x = test_tolerance(tp, f_x)
    tol_b = test_tolerance(tp, f_b)
    tol_e = test_tolerance(tp, f_e)
    for name in ISDM_CASES
        r = RV["cases"][name]; j = JE["julia"][name]
        c = isdm_case(name)
        csvp = "test/fixtures/isdm/" * c.csv
        bytes2hex(open(sha256, joinpath(ROOT, csvp))) == r["fixture_sha256"] || fail("isdm $name fixture sha256 drifted")
        dat = read_isdm_csv(c.csv)
        length(dat.value) == r["fixture_rows"] || fail("isdm $name fixture row count")
        tab = isdm_table(c.formula, dat; family = c.family)
        rb = by_name_(r["b_fix_names"], Float64.(r["b_fix"]), tab.X_names)
        K = Int(r["K"])
        RΛ = K == 0 ? zeros(2, 0) : reshape(Float64.(r["Lambda_B_colmajor"]), :, K)
        ll_at_r = isdm_marginal_loglik_laplace(tab, RΛ, rb)
        jb = by_name_(j["b_fix_names"], Float64.(j["b_fix"]), tab.X_names)
        JΛ = j["K"] == 0 ? zeros(2, 0) : GMJ.unpack_lambda(Float64.(j["theta_rr_B"]), 2, Int(j["K"]))
        jll = isdm_marginal_loglik_laplace(tab, JΛ, jb)
        ft = fit_isdm_gllvm(tab)
        (ft.converged && all(ft.cell_converged)) || fail("isdm $name fresh fit did not converge")
        r["convergence"] == 0 || fail("isdm $name: R did not converge")
        pre = "P1-JULIA-ISDM-" * uppercase(replace(name, "_" => "-"))
        cases = [
            mkcase("$pre-LOGLIK-AT-R-OPTIMUM", "Julia Laplace marginal at R's fitted (b_fix, Lambda) vs R's logLik",
                "$rvp [cases.$name].loglik (R nlminb optimum through gllvmTMB(family = isdm_sources(...)) at P1)",
                "GLLVModels.isdm_marginal_loglik_laplace(isdm_table(formula, data; family), Lambda_R, b_fix_R), as at $(cite(tp, f_ll))",
                r["loglik"], ll_at_r, tol_ll,
                "Same data (sha256 checked), same parameter vector, same Laplace objective: the Julia design and offset must reproduce R's. Coefficients are paired by name, as in the test."),
            mkcase("$pre-CROSS-OBJECTIVE-AT-JULIA-OPTIMUM", "R's objective at Julia's optimum vs Julia's logLik there",
                "$rvp [xobj].$name (R TMB objective evaluated at the recorded Julia estimate, sign flipped to logLik)",
                "GLLVModels.isdm_marginal_loglik_laplace(...) at the recorded Julia estimate in $jep [julia.$name], as at $(cite(tp, f_x))",
                RV["xobj"][name], jll, tol_x,
                "The recorded Julia estimate is the fit the test reproduces to 1e-8 on a fresh run; this receipt evaluates the objective at that recorded point, as the test does at the cited line."),
            mkcase("$pre-B-FIX", "fresh Julia fit b_fix vs R b_fix (paired by coefficient name; maximum absolute difference)",
                "$rvp [cases.$name].b_fix",
                "GLLVModels.fit_isdm_gllvm(tab).b_fix, as at $(cite(tp, f_b))",
                rb, ft.b_fix, tol_b,
                "R's nlminb stops with max abs gradient 3.9e-4 to 9.0e-4 on the K = 0 fits, so this is a loose absolute bound; the test records the same finding. The test also asserts Julia's logLik is not below R's (one-sided), which is not a case here."),
            mkcase("$pre-ETA", "fresh Julia fit linear predictor vs R's (maximum absolute difference over all rows)",
                "$rvp [cases.$name].eta",
                "GLLVModels.fit_isdm_gllvm(tab).eta, as at $(cite(tp, f_e))",
                Float64.(r["eta"]), ft.eta, tol_e,
                "Row order is the fixture's; R's eta and Julia's eta are both per long-table row."),
        ]
        push!(out, "isdm/$name.json" => Receipt(copy(ISDM_FIT_ROWS[name]), "itchyshin/GLLVModels.jl#546",
            [rvp, jep, csvp], [tp, "test/fixtures/isdm/isdm_fixture_io.jl"],
            NOT_A_FIXTURE_PAIR * " The check is a fit-level logLik and estimate comparison on one fitted case; it does not restate any admission predicate.",
            cases))
    end
    return out
end

# =============================================================================================
# 6b. isdm admission twins: five more R-at-P1 vs Julia fitted cases, each built to reach one positive
#     admission that the four fits above do not (audit-isdm-546-2026-10-01.md).
#     test/parity/isdm_admission_twins.jl (itchyshin/GLLVModels.jl#661)
# =============================================================================================
include(joinpath(ROOT, "test", "fixtures", "isdm", "isdm_admission_cases.jl"))

const ISDM_ADM_ROWS = Dict(
    "adm_aliased"    => "isdm/ISDM-ALIASED",
    "adm_align"      => "isdm/ISDM-ALIGN",
    "adm_nooffset"   => "isdm/ISDM-NO-OFFSET",
    "adm_zeroord"    => "isdm/ISDM-ZERO-ORDINARY",
    "adm_unbalanced" => "isdm/ISDM-UNBALANCED",
)
const ISDM_MASKED_ROW = "isdm/ISDM-MASKED-ARM"
const ISDM_ADM_PATH = Dict(
    "adm_aliased"    => "an aliased candidate column (an exact multiple of access) is dropped by the QR rank rule, in both engines, leaving the same coefficient list",
    "adm_align"      => "the family list is declared survey-first while the data's source levels put gbif first, so both engines re-order the list by name",
    "adm_nooffset"   => "the formula has no offset() term, so the offset evaluates to zeros on a mixed (cloglog-admitted) declaration",
    "adm_zeroord"    => "an all-count declaration (the mixed contract is not admitted, so the cloglog offset exception is off) with an identically zero offset column",
    "adm_unbalanced" => "a latent-variable fit on a cell x trait x source grid with 12 rows removed (every trait still carries every source)",
)

function receipts_isdm_admission()
    tp = "test/parity/isdm_admission_twins.jl"
    rvp = "test/fixtures/isdm/r_values_admission_p1.toml"
    jep = "test/fixtures/isdm/julia_estimates_admission_p1.toml"
    RV = isdm_admission_r_values()
    JE = TOML.parsefile(joinpath(ROOT, jep))
    RV["gllvmtmb_sha"] == P1_SHA || fail("isdm admission r_values_admission_p1.toml is not pinned at P1")
    out = Pair{String,Receipt}[]
    function by_name_(names_from, vals, names_to)
        Set(names_from) == Set(names_to) || fail("isdm admission coefficient names do not pair: $names_from vs $names_to")
        return [vals[findfirst(==(n), names_from)] for n in names_to]
    end
    f_ll = "isdm_marginal_loglik_laplace(tab, RΛ, rb) - r[\"loglik\"]"
    f_x = "abs(ARV[\"xobj\"][name] - jll)"
    f_b = "maximum(abs.(ft.b_fix .- rb))"
    f_e = "maximum(abs.(ft.eta .- Float64.(r[\"eta\"])))"
    tol_ll = test_tolerance(tp, f_ll)
    tol_x = test_tolerance(tp, f_x)
    tol_b = test_tolerance(tp, f_b)
    tol_e = test_tolerance(tp, f_e)
    for name in ISDM_ADMISSION_CASES
        r = RV["cases"][name]; j = JE["julia"][name]
        c = isdm_admission_case(name)
        csvp = "test/fixtures/isdm/" * c.csv
        bytes2hex(open(sha256, joinpath(ROOT, csvp))) == r["fixture_sha256"] || fail("isdm admission $name fixture sha256 drifted")
        dat = read_isdm_csv(c.csv)
        length(dat.value) == r["fixture_rows"] || fail("isdm admission $name fixture row count")
        tab = isdm_table(c.formula, dat; family = c.family)
        rb = by_name_(r["b_fix_names"], Float64.(r["b_fix"]), tab.X_names)
        K = Int(r["K"])
        RΛ = K == 0 ? zeros(2, 0) : reshape(Float64.(r["Lambda_B_colmajor"]), :, K)
        ll_at_r = isdm_marginal_loglik_laplace(tab, RΛ, rb)
        jb = by_name_(j["b_fix_names"], Float64.(j["b_fix"]), tab.X_names)
        JΛ = j["K"] == 0 ? zeros(2, 0) : GMJ.unpack_lambda(Float64.(j["theta_rr_B"]), 2, Int(j["K"]))
        jll = isdm_marginal_loglik_laplace(tab, JΛ, jb)
        ft = fit_isdm_gllvm(tab)
        (ft.converged && all(ft.cell_converged)) || fail("isdm admission $name fresh fit did not converge")
        r["convergence"] == 0 || fail("isdm admission $name: R did not converge")
        pre = "P1-JULIA-ISDM-" * uppercase(replace(name, "_" => "-"))
        path = ISDM_ADM_PATH[name]
        cases = [
            mkcase("$pre-LOGLIK-AT-R-OPTIMUM", "Julia Laplace marginal at R's fitted (b_fix, Lambda) vs R's logLik",
                "$rvp [cases.$name].loglik (R nlminb optimum through gllvmTMB(family = isdm_sources(...)) at P1)",
                "GLLVModels.isdm_marginal_loglik_laplace(isdm_table(formula, data; family), Lambda_R, b_fix_R), as at $(cite(tp, f_ll))",
                r["loglik"], ll_at_r, tol_ll,
                "Path exercised: $path. Same data (sha256 checked), same parameter vector, same Laplace objective. Coefficients are paired by name, as in the test."),
            mkcase("$pre-CROSS-OBJECTIVE-AT-JULIA-OPTIMUM", "R's objective at Julia's optimum vs Julia's logLik there",
                "$rvp [xobj].$name (R TMB objective evaluated at the recorded Julia estimate, sign flipped to logLik)",
                "GLLVModels.isdm_marginal_loglik_laplace(...) at the recorded Julia estimate in $jep [julia.$name], as at $(cite(tp, f_x))",
                RV["xobj"][name], jll, tol_x,
                "Path exercised: $path. The recorded Julia estimate is the fit the test reproduces to 1e-8 on a fresh run."),
            mkcase("$pre-B-FIX", "fresh Julia fit b_fix vs R b_fix (paired by coefficient name; maximum absolute difference)",
                "$rvp [cases.$name].b_fix",
                "GLLVModels.fit_isdm_gllvm(tab).b_fix, as at $(cite(tp, f_b))",
                rb, ft.b_fix, tol_b,
                "Path exercised: $path. The test also asserts Julia's logLik is not below R's (one-sided), which is not a case here."),
            mkcase("$pre-ETA", "fresh Julia fit linear predictor vs R's (maximum absolute difference over all rows)",
                "$rvp [cases.$name].eta",
                "GLLVModels.fit_isdm_gllvm(tab).eta, as at $(cite(tp, f_e))",
                Float64.(r["eta"]), ft.eta, tol_e,
                "Path exercised: $path. Row order is the fixture's."),
        ]
        push!(out, "isdm/$name.json" => Receipt([ISDM_ADM_ROWS[name]], "itchyshin/GLLVModels.jl#661",
            [rvp, jep, csvp], [tp, "test/fixtures/isdm/isdm_fixture_io.jl", "test/fixtures/isdm/isdm_admission_cases.jl"],
            NOT_A_FIXTURE_PAIR * " The check is a fit-level logLik and estimate comparison on one fitted case built to reach this row's path; it does not restate any admission predicate.",
            cases))
    end
    # ISDM-MASKED-ARM twin: both engines drop rows whose response is NA and fit the rest.
    rp = RV["reproducers"]["adm_maskedna"]
    mcsv = "test/fixtures/isdm/" * rp["fixture"]
    bytes2hex(open(sha256, joinpath(ROOT, mcsv))) == rp["fixture_sha256"] || fail("isdm adm_maskedna fixture sha256 drifted")
    mdat = read_isdm_csv(rp["fixture"])
    count(ismissing, mdat.value) == rp["na_rows"] || fail("isdm adm_maskedna NA row count")
    mform = :(value ~ 0 + trait + trait & env + trait & src_gbif + offset(log_support))
    mfam = isdm_sources(gbif = Poisson(), survey = (Binomial(), CLogLogLink()))
    mtab = isdm_table(mform, mdat; family = mfam)   # warns: dropped 10 row(s)
    length(mtab.y) == rp["rows"] - rp["na_rows"] || fail("isdm adm_maskedna kept-row count")
    rbn = by_name_(rp["b_fix_names"], Float64.(rp["b_fix"]), mtab.X_names)
    ll_at_r = isdm_marginal_loglik_laplace(mtab, zeros(2, 0), rbn)
    mft = fit_isdm_gllvm(mtab)
    (mft.converged && all(mft.cell_converged)) || fail("isdm adm_maskedna fresh fit did not converge")
    rp["convergence"] == 0 || fail("isdm adm_maskedna: R did not converge")
    g_ll = "isdm_marginal_loglik_laplace(tab, zeros(2, 0), rbn) - rp[\"loglik\"]"
    g_fl = "abs(ft.loglik - rp[\"loglik\"])"
    g_b = "maximum(abs.(ft.b_fix .- rbn))"
    mpath = "10 of 160 rows have an NA response; both engines drop them before fitting (R: drop_missing_response_rows, response = \"drop\"; Julia: isdm_table warns and drops), leaving 150 rows"
    mpre = "P1-JULIA-ISDM-ADM-MASKEDNA"
    mcases = [
        mkcase("$mpre-LOGLIK-AT-R-OPTIMUM", "Julia Laplace marginal at R's fitted b_fix on the kept rows vs R's logLik",
            "$rvp [reproducers.adm_maskedna].loglik (R nlminb optimum through gllvmTMB(family = isdm_sources(...)) at P1, NA rows dropped by R)",
            "GLLVModels.isdm_marginal_loglik_laplace(isdm_table(formula, data_with_NA; family), zeros(2, 0), b_fix_R), as at $(cite(tp, g_ll))",
            rp["loglik"], ll_at_r, test_tolerance(tp, g_ll),
            "Path exercised: $mpath. Same file (sha256 checked), same parameter vector, same Laplace objective. Coefficients are paired by name."),
        mkcase("$mpre-FIT-LOGLIK", "fresh Julia fit logLik on the kept rows vs R's logLik",
            "$rvp [reproducers.adm_maskedna].loglik",
            "GLLVModels.fit_isdm_gllvm(isdm_table(formula, data_with_NA; family)).loglik, as at $(cite(tp, g_fl))",
            rp["loglik"], mft.loglik, test_tolerance(tp, g_fl),
            "Path exercised: $mpath. Each side's own optimum."),
        mkcase("$mpre-B-FIX", "fresh Julia fit b_fix vs R b_fix (paired by coefficient name; maximum absolute difference)",
            "$rvp [reproducers.adm_maskedna].b_fix",
            "GLLVModels.fit_isdm_gllvm(tab).b_fix, as at $(cite(tp, g_b))",
            rbn, mft.b_fix, test_tolerance(tp, g_b),
            "Path exercised: $mpath. R's linear predictor was not recorded for this fixture, so there is no ETA case; with no latent term eta = X b, which the test checks against X at R's b_fix."),
    ]
    push!(out, "isdm/adm_maskedna.json" => Receipt([ISDM_MASKED_ROW], "itchyshin/GLLVModels.jl#661",
        [rvp, mcsv], [tp, "test/fixtures/isdm/isdm_fixture_io.jl"],
        NOT_A_FIXTURE_PAIR * " The check is a fit-level logLik and estimate comparison on one fitted case built to reach this row's path; it does not restate any admission predicate.",
        mcases))
    return out
end

# =============================================================================================
# 7. select-lv/select_lv   test/test_select_lv_p1_twin.jl
#    Gaussian rank sweep K = 1:3 vs R's select_lv() at P1 (criterion = bic, d_max = 3). The test also
#    asserts npar and the selected rank EXACTLY (integers, no tolerance literal), so those have no
#    numeric case here. print.gllvmTMB_select_lv has nothing numeric to compare; section 13 binds it behaviourally.
# =============================================================================================
function _load_select_lv_csv(path::AbstractString, trait_names::Vector{String}, n_unit::Integer)
    Y = zeros(Float64, length(trait_names), n_unit)
    open(path) do io
        readline(io)
        for line in eachline(io)
            isempty(line) && continue
            parts = split(line, ",")
            unit = parse(Int, strip(parts[1], '"'))
            t = findfirst(==(strip(parts[2], '"')), trait_names)
            t === nothing && error("unrecognised trait in $path")
            Y[t, unit] = parse(Float64, parts[3])
        end
    end
    return Y
end

function receipts_select_lv()
    fxp = "test/fixtures/select_lv_p1.toml"
    tp = "test/test_select_lv_p1_twin.jl"
    fx = TOML.parsefile(joinpath(ROOT, fxp))
    fx["gllvmtmb_commit"] == P1_SHA || fail("select_lv fixture is not pinned at P1")
    datap = "test/fixtures/" * fx["data_file"]
    bytes2hex(sha256(read(joinpath(ROOT, datap)))) == fx["data_sha256"] || fail("select_lv data csv drifted")
    r = fx["r_reference"]
    (all(r["converged"]) && all(r["pd_hessian"])) || fail("select_lv fixture has a non-converged or non-PD-Hessian rank; not a valid twin (fence)")
    Y = _load_select_lv_csv(joinpath(ROOT, datap), String.(fx["trait_names"]), Int(fx["n_unit"]))
    Ks = Int.(r["d"])
    sel = select_lv(Y; family = Normal(), Kmax = maximum(Ks), criterion = :bic)       # test line cited below
    sel.K == Ks || fail("select_lv accepted ranks $(sel.K), expected $Ks")
    sel.nparams == Int.(r["npar"]) || fail("select_lv npar differs from R")
    sel.best_k == Int(r["selected_d"]) || fail("select_lv selected rank differs from R")
    callc = cite(tp, "sel = select_lv(Y; family = Normal()")
    note = "Rank sweep 1:3 on the fixture data (sha256 checked); vector case, abs_diff is the maximum over ranks. The test asserts npar and the selected rank (2, the true rank) exactly; both match R here. R reports converged and a positive-definite Hessian at every rank, so the sweep stays clear of the signed Hessian fence."
    cases = [
        mkcase("P1-JULIA-SELECT-LV-LOGLIK", "per-rank logLik, K = 1:3 (each side's own optimum)",
            "$fxp [r_reference.loglik]", "GLLVModels.select_lv(Y; family = Normal(), Kmax = 3, criterion = :bic).loglik, as called at $callc",
            Float64.(r["loglik"]), sel.loglik, test_tolerance(tp, "isapprox(sel.loglik, Float64.(r[\"loglik\"])"), note),
        mkcase("P1-JULIA-SELECT-LV-AIC", "per-rank AIC, K = 1:3",
            "$fxp [r_reference.aic]", "select_lv(...).aic, as called at $callc",
            Float64.(r["aic"]), sel.aic, test_tolerance(tp, "isapprox(sel.aic,"), note),
        mkcase("P1-JULIA-SELECT-LV-BIC", "per-rank BIC, penalty log(p*n) = log(900) (R's default criterion), K = 1:3",
            "$fxp [r_reference.bic]", "select_lv(...).bic, as called at $callc",
            Float64.(r["bic"]), sel.bic, test_tolerance(tp, "isapprox(sel.bic,"), note),
    ]
    return ["select-lv/select_lv.json" => Receipt(["select-lv/select_lv"], "itchyshin/GLLVModels.jl#518",
        [fxp, datap], [tp], NOT_A_FIXTURE_PAIR, cases)]
end

# =============================================================================================
# 8. model-comparison: AIC / BIC / anova (case-map.json) and logLik (namespace map)
#    test/test_model_comparison.jl (itchyshin/GLLVModels.jl#556), gllvmTMB P1 anova twin fixture
# =============================================================================================
function receipts_model_comparison()
    fxp = "test/fixtures/gllvmtmb_anova_fixture.toml"
    tp = "test/test_model_comparison.jl"
    fx = TOML.parsefile(joinpath(ROOT, fxp))
    fx["meta"]["gllvmtmb_pin"] == P1_SHA || fail("anova fixture is not pinned at P1")
    per_model = fx["per_model"]
    length(per_model) == 3 || fail("anova fixture does not hold 3 models")
    npar_r = Int[m["npar"] for m in per_model]
    loglik_r = Float64[m["loglik"] for m in per_model]
    d_r = Union{Missing,Int}[m["d"] for m in per_model]
    aic_r = Float64[m["aic"] for m in per_model]
    bic_r = Float64[m["bic"] for m in per_model]
    p_r = Int(fx["meta"]["p_trait"])

    # End-to-end fits, exactly as the test's "end-to-end" testset builds them.
    Yw = fx["Y_wide"]
    p = length(Yw); n = length(Yw[1])
    Y = Matrix{Float64}(undef, p, n)
    for i in 1:p, j in 1:n
        Y[i, j] = Yw[i][j]
    end
    X = zeros(p, n, p)
    for t in 1:p, s in 1:n
        X[t, s, t] = 1.0
    end
    fits = [fit_gaussian_gllvm(Y; X = X, K = K) for K in 1:3]
    fitc = cite(tp, "fits = [fit_gaussian_gllvm(Y; X = X, K = K) for K in 1:3]")
    e2e_note = "Julia fits the fixture's own response matrix (Y_wide) with fit_gaussian_gllvm(Y; X = per-species intercepts, K), K = 1, 2, 3, as in the test; R's values are the recorded P1 gllvmTMB fits of the same data and nested ranks. The test uses this looser tolerance because the two optimisers are independent."
    ref_chibar = fx["anova_chibar"]; ref_chisq = fx["anova_chisq"]
    ORIGIN = "itchyshin/GLLVModels.jl#556"

    c_aic = mkcase("P1-JULIA-MODEL-COMPARISON-AIC-E2E", "aic(fit) at each side's own optimum, ranks d = 1, 2, 3",
        "$fxp [[per_model]].aic", "GLLVModels.aic(fit_gaussian_gllvm(Y; X, K)), as at $(cite(tp, "aic(fits[i]) ≈ aic_r[i]")); fits as at $fitc",
        aic_r, [Float64(aic(f)) for f in fits], test_tolerance(tp, "aic(fits[i]) ≈ aic_r[i]"),
        e2e_note * " The test's separate formula-twin assertion on R's own logLik and df (aic_formula) is not used: it evaluates an inline expression, not a package function.")
    c_bic = mkcase("P1-JULIA-MODEL-COMPARISON-BIC-E2E", "bic(fit, nobs(fit, Y)) at each side's own optimum, ranks d = 1, 2, 3",
        "$fxp [[per_model]].bic", "GLLVModels.bic(fit, nobs(fit, Y)), as at $(cite(tp, "bic(fits[i], nobs(fits[i], Y)) ≈ bic_r[i]")); fits as at $fitc",
        bic_r, [Float64(bic(f, nobs(f, Y))) for f in fits], test_tolerance(tp, "bic(fits[i], nobs(fits[i], Y)) ≈ bic_r[i]"),
        e2e_note * " The test also asserts nobs equality and dof equality exactly (integers, no tolerance), so those have no numeric case.")
    c_ll = mkcase("P1-JULIA-MODEL-COMPARISON-LOGLIK-E2E", "loglikelihood(fit) at each side's own optimum, ranks d = 1, 2, 3",
        "$fxp [[per_model]].loglik", "GLLVModels.loglikelihood(fit_gaussian_gllvm(Y; X, K)), as at $(cite(tp, "loglikelihood(fits[i]) ≈ loglik_r[i]")); fits as at $fitc",
        loglik_r, [Float64(loglikelihood(f)) for f in fits], test_tolerance(tp, "loglikelihood(fits[i]) ≈ loglik_r[i]"),
        e2e_note)

    # anova: definition twin (_anova_core on R's recorded npar / logLik / d) and end-to-end twin.
    tabc = GLLVModels._anova_core(npar_r, loglik_r, d_r, p_r; test = :chibar)
    cc = cite(tp, "GLLVModels._anova_core(npar_r, loglik_r, d_r, p_r; test = :chibar)")
    tabq = GLLVModels._anova_core(npar_r, loglik_r, d_r, p_r; test = :chisq)
    cq = cite(tp, "GLLVModels._anova_core(npar_r, loglik_r, d_r, p_r; test = :chisq)")
    core_note(kind) = "GLLVModels._anova_core is called on R's recorded npar, logLik and rank d (no Julia fitting), so this isolates the LRT / $kind arithmetic. Rows 2 and 3 are compared (row 1 has no test statistic). The test also asserts the df column and the test-label text exactly, so those have no numeric case."
    rl(ref, k) = [Float64(ref[k][i]) for i in 2:3]
    lrt6 = "tab.LRT[i] ≈ Float64(ref[\"LRT\"][i]) atol=1e-6"
    pv6 = "tab.pvalue[i] ≈ Float64(ref[\"pvalue\"][i]) atol=1e-6"
    cases = [
        mkcase("P1-JULIA-ANOVA-CHIBAR-LRT", "anova LRT statistic, test = :chibar (definition twin)",
            "$fxp [anova_chibar].LRT[2:3]", "GLLVModels._anova_core(...; test = :chibar).LRT[2:3], as called at $cc",
            rl(ref_chibar, "LRT"), [Float64(tabc.LRT[i]) for i in 2:3], test_tolerance(tp, lrt6; nth = 1, after = "≈ Float64"), core_note("chi-bar-square p-value")),
        mkcase("P1-JULIA-ANOVA-CHIBAR-PVALUE", "anova p-value, test = :chibar (definition twin)",
            "$fxp [anova_chibar].pvalue[2:3]", "GLLVModels._anova_core(...; test = :chibar).pvalue[2:3], as called at $cc",
            rl(ref_chibar, "pvalue"), [Float64(tabc.pvalue[i]) for i in 2:3], test_tolerance(tp, pv6; nth = 1, after = "≈ Float64"), core_note("chi-bar-square p-value")),
        mkcase("P1-JULIA-ANOVA-CHISQ-LRT", "anova LRT statistic, test = :chisq (definition twin)",
            "$fxp [anova_chisq].LRT[2:3]", "GLLVModels._anova_core(...; test = :chisq).LRT[2:3], as called at $cq",
            rl(ref_chisq, "LRT"), [Float64(tabq.LRT[i]) for i in 2:3], test_tolerance(tp, lrt6; nth = 2, after = "≈ Float64"), core_note("chi-square p-value")),
        mkcase("P1-JULIA-ANOVA-CHISQ-PVALUE", "anova p-value, test = :chisq (definition twin)",
            "$fxp [anova_chisq].pvalue[2:3]", "GLLVModels._anova_core(...; test = :chisq).pvalue[2:3], as called at $cq",
            rl(ref_chisq, "pvalue"), [Float64(tabq.pvalue[i]) for i in 2:3], test_tolerance(tp, pv6; nth = 2, after = "≈ Float64"), core_note("chi-square p-value")),
    ]
    taba = gllvm_anova(fits...; test = :chibar)
    ca = cite(tp, "tab = gllvm_anova(fits...; test = :chibar)")
    push!(cases,
        mkcase("P1-JULIA-ANOVA-E2E-LRT", "gllvm_anova(fits...; test = :chibar).LRT[2:3] on the Julia fits",
            "$fxp [anova_chibar].LRT[2:3]", "GLLVModels.gllvm_anova(fits...; test = :chibar).LRT[2:3], as called at $ca; fits as at $fitc",
            rl(ref_chibar, "LRT"), [Float64(taba.LRT[i]) for i in 2:3], test_tolerance(tp, "tab.LRT[i] ≈ Float64(ref[\"LRT\"][i]) atol=1e-2"; after = "≈ Float64"), e2e_note),
        mkcase("P1-JULIA-ANOVA-E2E-PVALUE", "gllvm_anova(fits...; test = :chibar).pvalue[2:3] on the Julia fits",
            "$fxp [anova_chibar].pvalue[2:3]", "GLLVModels.gllvm_anova(fits...; test = :chibar).pvalue[2:3], as called at $ca; fits as at $fitc",
            rl(ref_chibar, "pvalue"), [Float64(taba.pvalue[i]) for i in 2:3], test_tolerance(tp, "tab.pvalue[i] ≈ Float64(ref[\"pvalue\"][i]) atol=1e-2"; after = "≈ Float64"), e2e_note))

    mk(ids, cs) = Receipt(ids, ORIGIN, [fxp], [tp], NOT_A_FIXTURE_PAIR, cs)
    return [
        "model-comparison/AIC.json" => mk(["model-comparison/AIC.gllvmTMB_multi"], [c_aic]),
        "model-comparison/BIC.json" => mk(["model-comparison/BIC.gllvmTMB_multi"], [c_bic]),
        "model-comparison/anova.json" => mk(["model-comparison/anova.gllvmTMB_multi"], cases),
        "model-comparison/logLik.json" => mk(["namespace/S3method/logLik,gllvmTMB_multi"], [c_ll]),
    ]
end


# =============================================================================================
# 9. namespace numeric twins   test/test_namespace_numeric_p1_twin.jl (itchyshin/GLLVModels.jl#652)
#    extract_loadings, extract_rotated_loadings_table (one rank-2 Gaussian fit), extract_lv_effects
#    (predictor-informed fit), extract_communality, extract_Sigma_B, extract_Sigma_W (two-level fit),
#    each against R at P1 from test/fixtures/ns_numeric_p1.toml, plus vcov (the trait-mean block of the
#    full covariance, itchyshin/GLLVModels.jl#656). The single-level communality split is NOT bound;
#    see test/fixtures/repro_namespace_twin_gaps_p1.jl.
# =============================================================================================
function _ns_load_csv(path::AbstractString, trait_names::Vector{String}, n_cols::Integer;
                      x_cols::Vector{Int} = Int[], obs_col::Union{Nothing,Int} = nothing)
    p = length(trait_names)
    Y = zeros(Float64, p, n_cols)
    X = zeros(Float64, n_cols, length(x_cols))
    ind = zeros(Int, n_cols)
    open(path) do io
        readline(io)
        for line in eachline(io)
            isempty(line) && continue
            parts = split(line, ",")
            unit = parse(Int, strip(parts[1], '"'))
            col = obs_col === nothing ? unit : parse(Int, strip(parts[obs_col], '"'))
            t = findfirst(==(strip(parts[obs_col === nothing ? 2 : 3], '"')), trait_names)
            t === nothing && error("unrecognised trait in $path")
            Y[t, col] = parse(Float64, parts[obs_col === nothing ? 3 : 4])
            ind[col] = unit
            for (j, c) in enumerate(x_cols)
                X[col, j] = parse(Float64, parts[c])
            end
        end
    end
    return Y, X, ind
end
_ns_mat(v, nrow, ncol) = permutedims(reshape(Float64.(v), ncol, nrow))

function receipts_namespace_numeric()
    fxp = "test/fixtures/ns_numeric_p1.toml"
    tp = "test/test_namespace_numeric_p1_twin.jl"
    fx = TOML.parsefile(joinpath(ROOT, fxp))
    fx["gllvmtmb_commit"] == P1_SHA || fail("namespace numeric fixture is not pinned at P1")
    dir = "test/fixtures/"
    tn = String.(fx["trait_names"]); p, n = Int(fx["p"]), Int(fx["n_unit"])
    ORIGIN = "itchyshin/GLLVModels.jl#652"
    function chk(sec)
        d = fx[sec]
        datap = dir * d["data_file"]
        bytes2hex(sha256(read(joinpath(ROOT, datap)))) == d["data_sha256"] || fail("$sec data csv drifted")
        (d["converged"] === true && d["pd_hessian"] === true) || fail("$sec R fit not converged with a PD Hessian; not a valid twin")
        return d, datap
    end
    out = Pair{String,Receipt}[]
    mk(rel, sid, fixs, cs) = push!(out, "namespace-numeric/$rel.json" => Receipt([sid], ORIGIN, fixs, [tp], NOT_A_FIXTURE_PAIR, cs))

    # ---- main fit: extract_loadings, extract_rotated_loadings_table ----
    m, datap1 = chk("main")
    Y, _, _ = _ns_load_csv(joinpath(ROOT, datap1), tn, n)
    fit = fit_gllvm(Y; family = Normal(), K = 2)
    fit.converged || fail("main Julia fit did not converge")
    abs(fit.logLik - Float64(m["loglik"])) <= 1e-6 || fail("main logLik differs from R")
    note1 = "Rank-2 Gaussian fit on the fixture data (sha256 checked), R: latent(0 + trait | unit, d = 2, unique = FALSE) converged with a positive-definite Hessian; both fits reach the same optimum (logLik within 1e-6, asserted in the test). Matrix cases are compared elementwise (maximum absolute difference)."
    fitc = cite(tp, "fit = fit_gllvm(Y; family = Normal(), K = 2)")
    L = extract_loadings(fit; rotate = false)
    mk("extract_loadings", "namespace/export/extract_loadings", [fxp, datap1], [
        mkcase("P1-JULIA-EXTRACT-LOADINGS-RAW", "raw (rotate = none) lower-triangular loading matrix, 6 x 2",
            "$fxp [main.loadings]", "GLLVModels.extract_loadings(fit; rotate = false), as called at " * cite(tp, "L = extract_loadings(fit; rotate = false)") * "; fit as at $fitc",
            _ns_mat(m["loadings"], p, 2), L, test_tolerance(tp, "_ns_mat(m[\"loadings\"], p, 2)"),
            note1 * " Both engines use the same lower-triangular, native-sign convention, so no rotation or sign alignment is applied.")])
    trr = extract_rotated_loadings_table(fit, Y; method = :varimax, loading_scale = :raw)
    trs = extract_rotated_loadings_table(fit, Y; method = :varimax, loading_scale = :standardized)
    ctab = cite(tp, "tr = extract_rotated_loadings_table(fit, Y; method = :varimax, loading_scale = :raw)")
    ctabs = cite(tp, "ts = extract_rotated_loadings_table(fit, Y; method = :varimax, loading_scale = :standardized)")
    note2 = note1 * " Varimax, order_axes = true and sign_anchor = auto on both sides; the table is axis-major (6 traits for axis 1, then axis 2) and the test asserts the axis column exactly."
    mk("extract_rotated_loadings_table", "namespace/export/extract_rotated_loadings_table", [fxp, datap1], [
        mkcase("P1-JULIA-ROTATED-LOADINGS-TABLE-RAW", "varimax-rotated raw loadings, table column `loading` (12 values)",
            "$fxp [main.rot_raw_loading]", "GLLVModels.extract_rotated_loadings_table(fit, Y; method = :varimax, loading_scale = :raw).loading, as called at $ctab",
            Float64.(m["rot_raw_loading"]), trr.loading, test_tolerance(tp, "Float64.(m[\"rot_raw_loading\"])"), note2),
        mkcase("P1-JULIA-ROTATED-LOADINGS-TABLE-AXIS-VARIANCE", "table column `axis_variance`, one value per axis (2 values)",
            "$fxp [main.rot_raw_axis_variance]", "same call as $ctab, .axis_variance at the first row of each axis",
            Float64.(m["rot_raw_axis_variance"]), trr.axis_variance[[1, p + 1]], test_tolerance(tp, "Float64.(m[\"rot_raw_axis_variance\"])"), note2),
        mkcase("P1-JULIA-ROTATED-LOADINGS-TABLE-AXIS-SHARE", "table column `axis_share`, one value per axis (2 values)",
            "$fxp [main.rot_raw_axis_share]", "same call as $ctab, .axis_share at the first row of each axis",
            Float64.(m["rot_raw_axis_share"]), trr.axis_share[[1, p + 1]], test_tolerance(tp, "Float64.(m[\"rot_raw_axis_share\"])"), note2),
        mkcase("P1-JULIA-ROTATED-LOADINGS-TABLE-STANDARDIZED", "varimax-rotated standardized loadings, `loading` with loading_scale = standardized (12 values)",
            "$fxp [main.rot_std_loading]", "GLLVModels.extract_rotated_loadings_table(fit, Y; method = :varimax, loading_scale = :standardized).loading, as called at $ctabs",
            Float64.(m["rot_std_loading"]), trs.loading, test_tolerance(tp, "Float64.(m[\"rot_std_loading\"])"), note2)])

    # ---- main fit: vcov.gllvmTMB_multi (the full-covariance fix, itchyshin/GLLVModels.jl#656) ----
    Vj = vcov(fit, Y)
    Vjb = Vj[1:p, 1:p]
    tpv = "test/test_namespace_numeric_p1_twin.jl"
    (Vj isa Matrix{Float64} && issymmetric(Vj)) || fail("vcov is not a symmetric Matrix{Float64}")
    maximum(abs, (Vjb - Diagonal(diag(Vjb)))) > 1e-3 || fail("Julia vcov trait-mean block is diagonal")
    tolv = test_tolerance(tpv, "@test isapprox(diag(Vb), diag(Vr)")
    tolv[1] == test_tolerance(tpv, "@test isapprox(offd(Vb), offd(Vr)")[1] || fail("vcov diagonal and off-diagonal tolerances differ")
    push!(out, "namespace-numeric/vcov.json" => Receipt(["namespace/S3method/vcov,gllvmTMB_multi"], "itchyshin/GLLVModels.jl#656",
        [fxp, datap1], [tp], NOT_A_FIXTURE_PAIR, [
        mkcase("P1-JULIA-VCOV-TRAIT-MEAN", "vcov(fit): covariance of the six trait means (fixed-effect block of the inverse joint Hessian), 6 x 6 row-major, off-diagonals included",
            "$fxp [main.vcov]", "GLLVModels.vcov(fit, Y)[1:p, 1:p], as called at " * cite(tp, "V = vcov(fit, Y)") * "; fit as at $fitc",
            _ns_mat(m["vcov"], p, p), Vjb, tolv,
            note1 * " Both blocks are at the joint optimum on the natural scale of the trait means (trait order t1..t6), so no reparameterisation map is needed; the test asserts the diagonal and the off-diagonal parts separately at the same tolerance and that R's block is not diagonal (largest off-diagonal above 1e-3). Julia's vcov returned only a diagonal before itchyshin/GLLVModels.jl#656.")]))

    # ---- lv fit: extract_lv_effects ----
    l, datap2 = chk("lv")
    Y2, X2, _ = _ns_load_csv(joinpath(ROOT, datap2), tn, n; x_cols = [4, 5])
    fit2 = fit_gllvm(Y2; family = Normal(), K = 2, X_lv = X2)
    fit2.converged || fail("lv Julia fit did not converge")
    abs(fit2.logLik - Float64(l["loglik"])) <= 1e-6 || fail("lv logLik differs from R")
    fit2c = cite(tp, "fit = fit_gllvm(Y; family = Normal(), K = 2, X_lv = X)")
    note3 = "Rank-2 Gaussian fit with two unit-level predictors (x1, x2) on the fixture data (sha256 checked); R: latent(0 + trait | unit, d = 2, lv = ~ x1 + x2, unique = FALSE) converged with a positive-definite Hessian; same optimum (logLik within 1e-6, asserted in the test). Point estimates only; standard errors are not compared."
    mk("extract_lv_effects", "namespace/export/extract_lv_effects", [fxp, datap2], [
        mkcase("P1-JULIA-LV-EFFECTS-TRAIT", "type = trait_effect: B_lv = Lambda alpha', 6 x 2 (trait x predictor), rotation-stable",
            "$fxp [lv.trait_effect]", "GLLVModels.extract_lv_effects(fit; type = :trait_effect), as called at " * cite(tp, "Bj = extract_lv_effects(fit; type = :trait_effect)") * "; fit as at $fit2c",
            _ns_mat(l["trait_effect"], p, 2), extract_lv_effects(fit2; type = :trait_effect), test_tolerance(tp, "_ns_mat(l[\"trait_effect\"], p, 2)"), note3),
        mkcase("P1-JULIA-LV-EFFECTS-AXIS", "type = axis_effect: alpha, 2 x 2 (predictor x latent axis)",
            "$fxp [lv.axis_effect]", "GLLVModels.extract_lv_effects(fit; type = :axis_effect), as called at " * cite(tp, "Aj = extract_lv_effects(fit; type = :axis_effect)") * "; fit as at $fit2c",
            _ns_mat(l["axis_effect"], 2, 2), extract_lv_effects(fit2; type = :axis_effect), test_tolerance(tp, "_ns_mat(l[\"axis_effect\"], 2, 2)"),
            note3 * " Axis effects are rotation dependent in general; both engines use the same lower-triangular Lambda convention here, so they are compared without alignment.")])

    # ---- two-level fit: extract_communality, extract_Sigma_B, extract_Sigma_W ----
    t, datap3 = chk("two")
    p2 = Int(t["p"])
    Y3, _, ind = _ns_load_csv(joinpath(ROOT, datap3), String.(t["trait_names"]), Int(t["n_obs"]); obs_col = 2)
    fit3 = fit_twolevel_gaussian(Y3, ind; K_B = 1, K_W = 1)
    fit3.converged || fail("two-level Julia fit did not converge")
    abs(fit3.loglik - Float64(t["loglik"])) <= 1e-6 || fail("two-level logLik differs from R")
    fit3c = cite(tp, "fit = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1)")
    note4 = "Two-level Gaussian fit, p = 5, 120 units x 4 observations (sha256 checked); R: latent(d = 1) + unique at unit and at unit_obs, converged with a positive-definite Hessian; same optimum (logLik within 1e-6, asserted in the test). R's observation-level residual sigma_eps is pinned near 0 by gllvmTMB when unique() is present, matching the Julia two-level model, which has no separate sigma_eps."
    mk("extract_communality", "namespace/export/extract_communality", [fxp, datap3], [
        mkcase("P1-JULIA-COMMUNALITY-UNIT", "per-trait communality at level = unit (between tier), 5 values",
            "$fxp [two.communality_unit]", "GLLVModels.extract_communality(fit; level = :unit), as called at " * cite(tp, "extract_communality(fit; level = :unit)") * "; fit as at $fit3c",
            Float64.(t["communality_unit"]), extract_communality(fit3; level = :unit), test_tolerance(tp, "Float64.(t[\"communality_unit\"])"), note4),
        mkcase("P1-JULIA-COMMUNALITY-UNIT-OBS", "per-trait communality at level = unit_obs (within tier), 5 values",
            "$fxp [two.communality_unit_obs]", "GLLVModels.extract_communality(fit; level = :unit_obs), as called at " * cite(tp, "extract_communality(fit; level = :unit_obs)") * "; fit as at $fit3c",
            Float64.(t["communality_unit_obs"]), extract_communality(fit3; level = :unit_obs), test_tolerance(tp, "Float64.(t[\"communality_unit_obs\"])"), note4)])
    sigB = extract_Sigma(fit3; level = :unit).Sigma
    sigW = extract_Sigma(fit3; level = :unit_obs).Sigma
    noteS = note4 * " The Julia call is extract_Sigma(fit; level = ...) on the two-level fit, the accessor that carries the legacy extract_Sigma_B / extract_Sigma_W payload (R: extract_Sigma_B(fit)\$Sigma_B, soft-deprecated at 0.7.0 in favour of extract_Sigma(level = ...)); the registered Julia symbol for these rows is the TwoLevelFit type, not a function."
    mk("extract_Sigma_B", "namespace/export/extract_Sigma_B", [fxp, datap3], [
        mkcase("P1-JULIA-SIGMA-B-TWOLEVEL", "between-tier total covariance Sigma_B, 5 x 5",
            "$fxp [two.sigma_unit]", "GLLVModels.extract_Sigma(fit; level = :unit).Sigma, as called at " * cite(tp, "extract_Sigma(fit; level = :unit).Sigma") * "; fit as at $fit3c",
            _ns_mat(t["sigma_unit"], p2, p2), sigB, test_tolerance(tp, "_ns_mat(t[\"sigma_unit\"], p2, p2)"), noteS)])
    mk("extract_Sigma_W", "namespace/export/extract_Sigma_W", [fxp, datap3], [
        mkcase("P1-JULIA-SIGMA-W-TWOLEVEL", "within-tier total covariance Sigma_W, 5 x 5",
            "$fxp [two.sigma_unit_obs]", "GLLVModels.extract_Sigma(fit; level = :unit_obs).Sigma, as called at " * cite(tp, "extract_Sigma(fit; level = :unit_obs).Sigma") * "; fit as at $fit3c",
            _ns_mat(t["sigma_unit_obs"], p2, p2), sigW, test_tolerance(tp, "_ns_mat(t[\"sigma_unit_obs\"], p2, p2)"), noteS)])
    return out
end

# =============================================================================================
# 10. postfit twins   test/test_postfit_twins_p1.jl and test/test_namespace_numeric_p1_twin.jl
#     Five postfit rows whose batch cases were NON-DISCRIMINATING (R values constant or ~1e-14),
#     PARTIAL (table-shape check only) or never executed (POST-DEVIANCE), bound to twins on
#     non-degenerate fixtures: extract_communality (two-level fit) and
#     extract_rotated_loadings_table (rank-2 fit) reuse the R values of ns_numeric_p1.toml;
#     tidy (fixed effects), coef and deviance read test/fixtures/postfit_twins_p1.toml.
# =============================================================================================
function receipts_postfit_twins()
    ORIGIN = "itchyshin/GLLVModels.jl#660"
    out = Pair{String,Receipt}[]
    dir = "test/fixtures/"
    mk(rel, sid, fixs, tests, cs) = push!(out, "postfit-twins/$rel.json" => Receipt([sid], ORIGIN, fixs, tests, NOT_A_FIXTURE_PAIR, cs))

    # ---- shared with section 9: ns_numeric_p1.toml ----
    nsp = "test/fixtures/ns_numeric_p1.toml"
    tpn = "test/test_namespace_numeric_p1_twin.jl"
    ns = TOML.parsefile(joinpath(ROOT, nsp))
    ns["gllvmtmb_commit"] == P1_SHA || fail("namespace numeric fixture is not pinned at P1")
    tn = String.(ns["trait_names"]); p, n = Int(ns["p"]), Int(ns["n_unit"])
    function chk(sec)
        d = ns[sec]
        datap = dir * d["data_file"]
        bytes2hex(sha256(read(joinpath(ROOT, datap)))) == d["data_sha256"] || fail("$sec data csv drifted")
        (d["converged"] === true && d["pd_hessian"] === true) || fail("$sec R fit not converged with a PD Hessian; not a valid twin")
        return d, datap
    end

    # ---- two-level fit: extract_communality (unit, unit_obs) ----
    t, datap3 = chk("two")
    Y3, _, ind = _ns_load_csv(joinpath(ROOT, datap3), String.(t["trait_names"]), Int(t["n_obs"]); obs_col = 2)
    fit3 = fit_twolevel_gaussian(Y3, ind; K_B = 1, K_W = 1)
    fit3.converged || fail("two-level Julia fit did not converge")
    abs(fit3.loglik - Float64(t["loglik"])) <= 1e-6 || fail("two-level logLik differs from R")
    fit3c = cite(tpn, "fit = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1)")
    noteC = "Two-level Gaussian fit, p = 5, 120 units x 4 observations (sha256 checked); R: latent(d = 1) + unique at unit and at unit_obs, converged with a positive-definite Hessian; same optimum (logLik within 1e-6, asserted in the test). Replaces the postfit batch case CORE070-ESTIMAND-REBIND-EXTRACT-COMMUNALITY, whose unique = FALSE fixture returned 1 for every trait (a constant 1.0 implementation passed): here the R communalities are five distinct values between 0.08 and 0.61 at the unit tier and between 0.27 and 0.61 at the unit_obs tier."
    mk("extract_communality", "postfit/POSTFIT-SURFACE-extract_communality", [nsp, datap3], [tpn], [
        mkcase("P1-JULIA-POSTFIT-COMMUNALITY-UNIT", "per-trait communality at level = unit (between tier), 5 non-constant values",
            "$nsp [two.communality_unit]", "GLLVModels.extract_communality(fit; level = :unit), as called at " * cite(tpn, "extract_communality(fit; level = :unit)") * "; fit as at $fit3c",
            Float64.(t["communality_unit"]), extract_communality(fit3; level = :unit), test_tolerance(tpn, "Float64.(t[\"communality_unit\"])"), noteC),
        mkcase("P1-JULIA-POSTFIT-COMMUNALITY-UNIT-OBS", "per-trait communality at level = unit_obs (within tier), 5 non-constant values",
            "$nsp [two.communality_unit_obs]", "GLLVModels.extract_communality(fit; level = :unit_obs), as called at " * cite(tpn, "extract_communality(fit; level = :unit_obs)") * "; fit as at $fit3c",
            Float64.(t["communality_unit_obs"]), extract_communality(fit3; level = :unit_obs), test_tolerance(tpn, "Float64.(t[\"communality_unit_obs\"])"), noteC)])

    # ---- main fit: extract_rotated_loadings_table ----
    m, datap1 = chk("main")
    Y, _, _ = _ns_load_csv(joinpath(ROOT, datap1), tn, n)
    fit = fit_gllvm(Y; family = Normal(), K = 2)
    fit.converged || fail("main Julia fit did not converge")
    abs(fit.logLik - Float64(m["loglik"])) <= 1e-6 || fail("main logLik differs from R")
    fitc = cite(tpn, "fit = fit_gllvm(Y; family = Normal(), K = 2)")
    trr = extract_rotated_loadings_table(fit, Y; method = :varimax, loading_scale = :raw)
    trs = extract_rotated_loadings_table(fit, Y; method = :varimax, loading_scale = :standardized)
    ctab = cite(tpn, "tr = extract_rotated_loadings_table(fit, Y; method = :varimax, loading_scale = :raw)")
    ctabs = cite(tpn, "ts = extract_rotated_loadings_table(fit, Y; method = :varimax, loading_scale = :standardized)")
    noteR = "Rank-2 Gaussian fit on the fixture data (sha256 checked), R: latent(0 + trait | unit, d = 2, unique = FALSE) converged with a positive-definite Hessian; same optimum (logLik within 1e-6, asserted in the test). Varimax, order_axes = true and sign_anchor = auto on both sides; the table is axis-major (6 traits for axis 1, then axis 2). Replaces the postfit batch case CORE070-WAVE8-EXTRACT-ROTATED-LOADINGS-TABLE-SHAPE, which compared table shape only."
    mk("extract_rotated_loadings_table", "postfit/POSTFIT-SURFACE-extract_rotated_loadings_table", [nsp, datap1], [tpn], [
        mkcase("P1-JULIA-POSTFIT-ROTATED-LOADINGS-TABLE-RAW", "varimax-rotated raw loadings, table column `loading` (12 values)",
            "$nsp [main.rot_raw_loading]", "GLLVModels.extract_rotated_loadings_table(fit, Y; method = :varimax, loading_scale = :raw).loading, as called at $ctab; fit as at $fitc",
            Float64.(m["rot_raw_loading"]), trr.loading, test_tolerance(tpn, "Float64.(m[\"rot_raw_loading\"])"), noteR),
        mkcase("P1-JULIA-POSTFIT-ROTATED-LOADINGS-TABLE-AXIS-VARIANCE", "table column `axis_variance`, one value per axis (2 values)",
            "$nsp [main.rot_raw_axis_variance]", "same call as $ctab, .axis_variance at the first row of each axis",
            Float64.(m["rot_raw_axis_variance"]), trr.axis_variance[[1, p + 1]], test_tolerance(tpn, "Float64.(m[\"rot_raw_axis_variance\"])"), noteR),
        mkcase("P1-JULIA-POSTFIT-ROTATED-LOADINGS-TABLE-AXIS-SHARE", "table column `axis_share`, one value per axis (2 values)",
            "$nsp [main.rot_raw_axis_share]", "same call as $ctab, .axis_share at the first row of each axis",
            Float64.(m["rot_raw_axis_share"]), trr.axis_share[[1, p + 1]], test_tolerance(tpn, "Float64.(m[\"rot_raw_axis_share\"])"), noteR),
        mkcase("P1-JULIA-POSTFIT-ROTATED-LOADINGS-TABLE-STANDARDIZED", "varimax-rotated standardized loadings, `loading` with loading_scale = standardized (12 values)",
            "$nsp [main.rot_std_loading]", "GLLVModels.extract_rotated_loadings_table(fit, Y; method = :varimax, loading_scale = :standardized).loading, as called at $ctabs; fit as at $fitc",
            Float64.(m["rot_std_loading"]), trs.loading, test_tolerance(tpn, "Float64.(m[\"rot_std_loading\"])"), noteR)])

    # ---- uncentred main fit: tidy (fixed), coef, deviance ----
    pfp = "test/fixtures/postfit_twins_p1.toml"
    tpp = "test/test_postfit_twins_p1.jl"
    pf = TOML.parsefile(joinpath(ROOT, pfp))
    pf["gllvmtmb_commit"] == P1_SHA || fail("postfit twin fixture is not pinned at P1")
    q = pf["main"]
    datapq = dir * q["data_file"]
    bytes2hex(sha256(read(joinpath(ROOT, datapq)))) == q["data_sha256"] || fail("postfit twin data csv drifted")
    (q["converged"] === true && q["pd_hessian"] === true) || fail("postfit twin R fit not converged with a PD Hessian; not a valid twin")
    abs(fit.logLik - Float64(q["loglik"])) <= 1e-6 || fail("postfit twin logLik differs from R")
    fitq = cite(tpp, "fit = fit_gllvm(Y; family = Normal(), K = 2)")
    noteU = "Rank-2 Gaussian fit on UNCENTRED data (trait means 0.5, -0.3, 0.2, 0.8, -0.6, 0.1; sha256 checked); R: value ~ 0 + trait + latent(0 + trait | unit, d = 2, unique = FALSE) converged with a positive-definite Hessian; same optimum (logLik within 1e-6, asserted in the test). The R values are far from zero (smallest |value| about 0.058) and pairwise distinct, so a constant or zero implementation fails. The postfit batch fixture these rows replace was row-centred (R values ~1e-14)."
    Rcoef = Float64.(q["coef"])
    rows = tidy(fit, Y)
    mk("tidy", "postfit/POSTFIT-SURFACE-tidy.gllvmTMB_multi", [pfp, datapq], [tpp], [
        mkcase("P1-JULIA-POSTFIT-TIDY-FIXED", "tidy(fit)\$estimate, fixed effects (6 trait means)",
            "$pfp [main.tidy_estimate]", "[r.estimate for r in GLLVModels.tidy(fit, Y)], as called at " * cite(tpp, "rows = tidy(fit, Y)") * "; fit as at $fitq",
            Float64.(q["tidy_estimate"]), [r.estimate for r in rows], test_tolerance(tpp, "[r.estimate for r in rows]"), noteU)])
    mk("coef", "postfit-policy/POST-COEF-NAMED", [pfp, datapq], [tpp], [
        mkcase("P1-JULIA-POSTFIT-COEF-NAMED", "coef(fit), 6 fixed-effect coefficients (trait means)",
            "$pfp [main.coef]", "StatsAPI.coef(fit), as called at " * cite(tpp, "@test isapprox(coef(fit), Float64.(m[\"coef\"])") * "; fit as at $fitq",
            Rcoef, coef(fit), test_tolerance(tpp, "@test isapprox(coef(fit), Float64.(m[\"coef\"])"), noteU * " Compared elementwise by value; the R names (traitt1, ..., traitt6) are asserted equal to \"trait\" * trait name in the test, Julia's coef is unnamed.")])
    mk("deviance", "postfit-policy/POST-DEVIANCE", [pfp, datapq], [tpp], [
        mkcase("P1-JULIA-POSTFIT-DEVIANCE", "deviance(fit), scalar",
            "$pfp [main.deviance]", "StatsAPI.deviance(fit), as called at " * cite(tpp, "@test isapprox(deviance(fit)") * "; fit as at $fitq",
            Float64(q["deviance"]), deviance(fit), test_tolerance(tpp, "@test isapprox(deviance(fit)"), noteU * " Julia's deviance is -2 logLik; R's is read from deviance(fit), so the comparison is R's own deviance against that identity, not a copy of the log-likelihood guard.")])
    return out
end

# =============================================================================================
# 11. namespace numeric twins (b)   test/test_namespace_numeric_p1_twin_b.jl
#    tidy.gllvmTMB_multi (fixed effects of the rank-2 Gaussian fit), and the Beta and nbinom2 family
#    exports (one-axis latent fits), each against R at P1 from test/fixtures/ns_numeric_p1_b.toml.
# =============================================================================================
function receipts_namespace_numeric_b()
    fxp = "test/fixtures/ns_numeric_p1_b.toml"
    tp = "test/test_namespace_numeric_p1_twin_b.jl"
    fx = TOML.parsefile(joinpath(ROOT, fxp))
    fx["gllvmtmb_commit"] == P1_SHA || fail("namespace numeric (b) fixture is not pinned at P1")
    dir = "test/fixtures/"
    p, n = Int(fx["p"]), Int(fx["n_unit"])
    ORIGIN = "itchyshin/GLLVModels.jl#663"
    function chk(sec)
        d = fx[sec]
        datap = dir * d["data_file"]
        bytes2hex(sha256(read(joinpath(ROOT, datap)))) == d["data_sha256"] || fail("$sec data csv drifted")
        (d["converged"] === true && d["pd_hessian"] === true) || fail("$sec R fit not converged with a PD Hessian; not a valid twin")
        return d, datap
    end
    out = Pair{String,Receipt}[]
    mk(rel, sid, fixs, cs) = push!(out, "namespace-numeric/$rel.json" => Receipt([sid], ORIGIN, fixs, [tp], NOT_A_FIXTURE_PAIR, cs))

    # ---- tidy ----
    t, datap = chk("tidy")
    Y, _, _ = _ns_load_csv(joinpath(ROOT, datap), String.(fx["trait_names"]), n)
    fit = fit_gllvm(Y; family = Normal(), K = 2)
    fit.converged || fail("tidy Julia fit did not converge")
    abs(fit.logLik - Float64(t["loglik"])) <= 1e-6 || fail("tidy logLik differs from R")
    tb = tidy(fit, Y)
    length(tb) == p == length(t["terms"]) || fail("tidy row count differs from R")
    fitc = cite(tp, "fit = fit_gllvm(Y; family = Normal(), K = 2)")
    tcall = cite(tp, "tb = tidy(fit, Y)")
    noteT = "Rank-2 Gaussian fit on the fixture data (sha256 checked; the same data as the main fit of the extract_loadings twin), R: latent(0 + trait | unit, d = 2, unique = FALSE) converged with a positive-definite Hessian; same optimum (logLik within 1e-6, asserted in the test). Rows are the six trait intercepts in trait order (R terms traitt1..traitt6, Julia beta[1..6]); the test asserts the row count and the identity link on both sides, and the numbers are compared elementwise."
    mk("tidy", "namespace/S3method/tidy,gllvmTMB_multi", [fxp, datap], [
        mkcase("P1-JULIA-TIDY-ESTIMATE", "tidy(fit) fixed rows, column `estimate`, 6 trait intercepts",
            "$fxp [tidy.estimate]", "GLLVModels.tidy(fit, Y), field estimate, as called at $tcall; fit as at $fitc",
            Float64.(t["estimate"]), [r.estimate for r in tb], test_tolerance(tp, "[r.estimate for r in tb]"), noteT),
        mkcase("P1-JULIA-TIDY-STD-ERROR", "tidy(fit) fixed rows, column `std.error`, 6 Wald standard errors",
            "$fxp [tidy.std_error]", "GLLVModels.tidy(fit, Y), field std_error, as called at $tcall; fit as at $fitc",
            Float64.(t["std_error"]), [r.std_error for r in tb], test_tolerance(tp, "[r.std_error for r in tb]"), noteT)])

    # ---- Beta, nbinom2 ----
    for (k, (sec, sid, fam, fld, famtxt, rfam)) in enumerate((
            ("beta", "namespace/export/Beta", GLLVModels.Beta(), :φ, "fit_gllvm(Y; family = GLLVModels.Beta(), K = 1)", "Beta()"),
            ("nb2", "namespace/export/nbinom2", NegativeBinomial(1.0, 0.5), :r_group, "fit_gllvm(Y; family = NegativeBinomial(1.0, 0.5), disp_group = :species, K = 1)", "nbinom2()")))
        b, datab = chk(sec)
        Yb, _, _ = _ns_load_csv(joinpath(ROOT, datab), String.(fx["trait_names"]), n)
        f = sec == "nb2" ? fit_gllvm(Yb; family = fam, disp_group = :species, K = 1) : fit_gllvm(Yb; family = fam, K = 1)
        f.converged || fail("$sec Julia fit did not converge")
        f.group == collect(1:p) || fail("$sec dispersion is not per trait")
        abs(f.loglik - Float64(b["loglik"])) <= 1e-6 || fail("$sec logLik differs from R")
        fc = cite(tp, "fit = fit_gllvm(Y; family = " * (k == 1 ? "GLLVModels.Beta()" : "NegativeBinomial(1.0, 0.5), disp_group = :species") * ", K = 1)")
        note = "One-axis latent fit, p = 6, n = 200 (sha256 checked); R: value ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE), family = $rfam, converged with a positive-definite Hessian; same optimum (logLik within 1e-6, asserted in the test). Dispersion is per trait on both sides. The sign of a one-axis loading is not identified, so loadings are compared through Lambda Lambda' (6 x 6)."
        L = f.Λ * f.Λ'
        mk(sec == "beta" ? "Beta" : "nbinom2", sid, [fxp, datab], [
            mkcase("P1-JULIA-$(uppercase(sec))-INTERCEPTS", "trait intercepts (6 values) of a family = $rfam latent fit",
                "$fxp [$sec.beta]", "GLLVModels.fit_gllvm(...).β, fit as at $fc",
                Float64.(b["beta"]), f.β, test_tolerance(tp, "@test isapprox(bj, Float64.(b[\"beta\"])"; nth = k), note),
            mkcase("P1-JULIA-$(uppercase(sec))-LAMBDA-LAMBDAT", "Lambda Lambda' (6 x 6) of a family = $rfam latent fit",
                "$fxp [$sec.lambda_lambdat]", "GLLVModels.fit_gllvm(...).Λ * Λ', fit as at $fc",
                _ns_mat(b["lambda_lambdat"], p, p), L, test_tolerance(tp, "@test isapprox(LLt, _nsb_mat(b[\"lambda_lambdat\"], p, p)"; nth = k), note),
            mkcase("P1-JULIA-$(uppercase(sec))-DISPERSION", "per-trait dispersion phi (6 values) of a family = $rfam latent fit",
                "$fxp [$sec.phi]", "GLLVModels.fit_gllvm(...).$(fld), fit as at $fc",
                Float64.(b["phi"]), getproperty(f, fld), test_tolerance(tp, "@test isapprox(phij, Float64.(b[\"phi\"])"; nth = k),
                note * (sec == "beta" ? " R reports phi_beta; Julia the Beta precision phi." : " R reports exp(log_phi_nbinom2) with variance mu + mu^2/phi; Julia the NB size r (the same parameter)."))])
    end
    return out
end


# =============================================================================================
# 12. data twins   test/test_data_twins_p1.jl
#     `data` rows (offset and missing-response handling) whose batch cases were R helper
#     replays with no fit number, bound to fit-level twins: R-at-P1 fits recorded in
#     test/fixtures/data_twins_p1.toml against Julia fits of the same data. Weights rows are not
#     here (Julia refuses weights= on every fitter); the legacy-fit and newdata predict-offset
#     rows have no Julia surface to fit (the stored-offset row has its own twin, section 12b; the
#     modelled-predictor rows theirs, section 12c; the all-count-families offset row its own,
#     section 12d; the mixed-family offset row its own, section 12e).
# =============================================================================================
function _dt_load(path, col, p, n)
    hdr = split(readline(path), ",")
    ci = findfirst(==("\"" * col * "\""), hdr)
    ci === nothing && fail("column $col not found in $path")
    M = Matrix{Union{Missing,Float64}}(missing, p, n)
    open(path) do io
        readline(io)
        for line in eachline(io)
            isempty(line) && continue
            a = split(line, ",")
            M[parse(Int, strip(a[2], ['"', 't'])), parse(Int, strip(a[1], '"'))] = a[ci] == "NA" ? missing : parse(Float64, a[ci])
        end
    end
    return M
end
_dt_counts(M) = any(ismissing, M) ? Matrix{Union{Missing,Int}}(M) : Int.(M)

function receipts_data_twins()
    ORIGIN = "itchyshin/GLLVModels.jl#689"
    fxp = "test/fixtures/data_twins_p1.toml"
    tp = "test/test_data_twins_p1.jl"
    fx = TOML.parsefile(joinpath(ROOT, fxp))
    fx["gllvmtmb_commit"] == P1_SHA || fail("data twins fixture is not pinned at P1")
    dir = "test/fixtures/"
    p, n = Int(fx["p"]), Int(fx["n_unit"])
    out = Pair{String,Receipt}[]
    function chk(sec)
        d = fx[sec]
        datap = dir * d["data_file"]
        bytes2hex(sha256(read(joinpath(ROOT, datap)))) == d["data_sha256"] || fail("$sec data csv drifted")
        (d["converged"] === true && d["pd_hessian"] === true) || fail("$sec R fit not converged with a PD Hessian; not a valid twin")
        return d, datap
    end
    # one receipt: logLik, intercepts, Lambda Lambda' (and dispersion where the family has one)
    function twin(rel, sid, sec, jfit, jsrc, note; phi = nothing, extra_fix = String[])
        d, datap = chk(sec)
        jfit.converged || fail("$sec Julia fit did not converge")
        ll = hasproperty(jfit, :loglik) ? jfit.loglik : jfit.logLik
        cs = Case[
            mkcase("P1-JULIA-DATA-$(uppercase(sec))-LOGLIK", "maximised logLik of the $sec fit",
                "$fxp [$sec.loglik]", "fit.loglik, fit as at $jsrc",
                Float64(d["loglik"]), ll, test_tolerance(tp, "@test isapprox(fit.loglik, Float64(d[\"loglik\"])"), note),
            mkcase("P1-JULIA-DATA-$(uppercase(sec))-INTERCEPTS", "trait intercepts (6 values) of the $sec fit; the offset is not absorbed into them",
                "$fxp [$sec.beta]", "fit.β, fit as at $jsrc",
                Float64.(d["beta"]), jfit.β, test_tolerance(tp, "@test isapprox(fit.β, Float64.(d[\"beta\"])"), note),
            mkcase("P1-JULIA-DATA-$(uppercase(sec))-LAMBDA-LAMBDAT", "Lambda Lambda' (6 x 6) of the $sec fit",
                "$fxp [$sec.lambda_lambdat]", "fit.Λ * fit.Λ', fit as at $jsrc",
                _ns_mat(d["lambda_lambdat"], p, p), jfit.Λ * jfit.Λ', test_tolerance(tp, "@test isapprox(fit.Λ * fit.Λ'"), note)]
        if phi !== nothing
            fld, frag = phi
            push!(cs, mkcase("P1-JULIA-DATA-$(uppercase(sec))-DISPERSION", "per-trait dispersion (6 values) of the $sec fit",
                "$fxp [$sec.phi]", "fit.$(fld), fit as at $jsrc",
                Float64.(d["phi"]), getproperty(jfit, fld), test_tolerance(tp, frag), note))
        end
        push!(out, "data-twins/$rel.json" => Receipt([sid], ORIGIN, [fxp, datap], [tp], NOT_A_FIXTURE_PAIR, cs))
    end
    pois = joinpath(ROOT, dir, "data_twins_pois_p1_data.csv")
    Yc = _dt_counts(_dt_load(pois, "value", p, n))
    Ona = _dt_load(pois, "value_na", p, n)
    E = Float64.(_dt_load(pois, "e", p, n))
    base = "Poisson, K = 1, p = 6, n = 150 (sha256 checked); R: value ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE), family = poisson(), converged with a positive-definite Hessian; same optimum (logLik within 1e-6, asserted in the test). The sign of a one-axis loading is not identified, so loadings are compared through Lambda Lambda'."

    f0 = fit_gllvm(Yc; family = Poisson(), K = 1)
    twin("OFF-NONE", "data/DATA-OFF-NONE", "pois_none", f0, cite(tp, "f0 = fit_gllvm(Yc; family = Poisson(), K = 1)"),
        base * " No offset on either side: replaces the helper replay that a NULL offset gives rep(0, n); here the whole fit agrees.")
    fs = fit_gllvm(Yc; family = Poisson(), K = 1, offset = log(2))
    twin("OFF-SCALAR", "data/DATA-OFF-SCALAR", "pois_scalar", fs, cite(tp, "fs = fit_gllvm(Yc; family = Poisson(), K = 1, offset = log(2))"),
        base * " R: + offset(log(2)), a constant broadcast to every row; Julia: the scalar offset = log(2), which fit_gllvm broadcasts to the 6 x 150 matrix fill(log(2), 6, 150) (a scalar offset returned logLik -Inf before that was fixed). A constant offset is absorbed by the intercepts, so the logLik equals the no-offset fit and the intercepts are shifted by -log(2) in both engines (the intercept case carries the discriminating number).")
    fe = fit_gllvm(Yc; family = Poisson(), K = 1, offset = log.(E))
    twin("OFF-EXPOSURE", "data/DATA-OFF-EXPOSURE", "pois_exposure", fe, cite(tp, "fe = fit_gllvm(Yc; family = Poisson(), K = 1, offset = log.(E))"),
        base * " R: + offset(log(e)) with e = the data column e (varies by cell, 0.5 to 3); Julia: offset = log.(E). The exposure offset moves the logLik by more than 150 against the no-offset fit.")
    Ym = _dt_counts(Ona)
    fm = fit_gllvm(Ym; family = Poisson(), K = 1)
    twin("MISS-DEFAULT", "data/DATA-MISS-DEFAULT", "pois_na_drop", fm, cite(tp, "fm = fit_gllvm(Ym; family = Poisson(), K = 1)"),
        base * " 12 response cells are NA (column value_na). R: default miss_control() (response = drop: the cell is dropped, the unit keeps its other traits); Julia: the same matrix with 12 `missing` entries.")
    fi = fit_gllvm(Yc; family = Poisson(), K = 1, mask = .!ismissing.(Ona))
    twin("MISS-INCLUDE", "data/DATA-MISS-INCLUDE", "pois_na_include", fi, cite(tp, "fi = fit_gllvm(Yc; family = Poisson(), K = 1, mask = .!ismissing.(Ona))"),
        base * " 12 response cells are NA (column value_na). R: missing = miss_control(response = \"include\") (cells kept and masked out of the likelihood); Julia: mask = the observed-cell matrix. R documents that include reaches the drop optimum (asserted in the generator and the test); the Julia mask fit equals the Julia missing-cell fit to 1e-8 (asserted in the test).")

    # The nbinom2 exposure fit of this fixture (test/test_data_twins_p1.jl, nb2_exposure) is no longer a
    # receipt: data/DATA-OFF-ALL-COUNT is bound by its three-family twin (section 12d).
    nb1 = joinpath(ROOT, dir, "data_twins_nb1_p1_data.csv")
    f1 = fit_gllvm(_dt_counts(_dt_load(nb1, "value", p, n)); family = NB1(), K = 1, offset = log.(Float64.(_dt_load(nb1, "e", p, n))))
    twin("OFF-NB1", "data/DATA-OFF-NB1", "nb1_exposure", f1, cite(tp, "f1 = fit_gllvm(_dt_counts(_dt_load(nb1"),
        "nbinom1 one-axis latent fit, p = 6, n = 150 (sha256 checked), R: family = nbinom1() + offset(log(e)), converged with a positive-definite Hessian; same optimum (logLik within 1e-6, asserted in the test). Dispersion is per trait on both sides (R phi_nbinom1, Julia NB1 phi, variance mu (1 + phi)).";
        phi = (:φ, "@test isapprox(f1.φ, Float64.(d[\"phi\"])"))

    g, gdatap = chk("gauss_zero")
    ng = Int(fx["n_unit_gauss"])
    Yg = Float64.(_dt_load(joinpath(ROOT, gdatap), "value", p, ng))
    fg = fit_gllvm(Yg; family = Normal(), K = 2, offset = zeros(p, ng))
    fg.converged || fail("gauss_zero Julia fit did not converge")
    noteG = "Rank-2 Gaussian fit on ns_gauss_p1_data.csv (p = 6, n = 200, sha256 checked), R: value ~ 0 + trait + offset(0) + latent(0 + trait | unit, d = 2, unique = FALSE), converged with a positive-definite Hessian; same optimum (logLik within 1e-6, asserted in the test); R's fit equals R's plain fit (asserted in the generator). Julia: offset = zeros(6, 200). Scope: a ZERO offset on a non-count trait, the one offset R allows there. R refuses a nonzero offset on a Gaussian trait (message recorded in the fixture); Julia accepts one (asserted in the test), so that behaviour is a difference, not a match, and is not compared."
    push!(out, "data-twins/OFF-NONCOUNT-ZERO.json" => Receipt(["data/DATA-OFF-NONCOUNT-ZERO"], ORIGIN, [fxp, gdatap], [tp], NOT_A_FIXTURE_PAIR, Case[
        mkcase("P1-JULIA-DATA-GAUSS_ZERO-LOGLIK", "maximised logLik of the Gaussian fit with a zero offset",
            "$fxp [gauss_zero.loglik]", "fg.logLik, fit as at " * cite(tp, "fg = fit_gllvm(Y; family = Normal(), K = 2, offset = zeros(p, ng))"),
            Float64(g["loglik"]), fg.logLik, test_tolerance(tp, "@test isapprox(fg.logLik, Float64(g[\"loglik\"])"), noteG),
        mkcase("P1-JULIA-DATA-GAUSS_ZERO-INTERCEPTS", "trait intercepts (6 values) of the Gaussian fit with a zero offset",
            "$fxp [gauss_zero.beta]", "coef(fg), fit as at " * cite(tp, "fg = fit_gllvm(Y; family = Normal(), K = 2, offset = zeros(p, ng))"),
            Float64.(g["beta"]), coef(fg), test_tolerance(tp, "@test isapprox(coef(fg), Float64.(g[\"beta\"])"), noteG)]))
    return out
end

# =============================================================================================
# 12b. predict-offset twin   test/test_predict_offset_twin_p1.jl
#     data/DATA-OFF-TRAIN-STORED: a fit keeps its training offset and the training-row prediction
#     uses it. R-at-P1 values (the stored .gllvmTMB_offset_vec and predict(fit, type = "link")$est
#     of the Poisson exposure fit) recorded in test/fixtures/predict_offset_twin_p1.toml, against
#     the Julia fit's stored `fit.offset` and `predict(fit, Y; type = :link)`.
# =============================================================================================
function receipts_predict_offset_twin()
    ORIGIN = "itchyshin/GLLVModels.jl branch claude/w2-predict-offset (W2-4b)"
    fxp = "test/fixtures/predict_offset_twin_p1.toml"
    tp = "test/test_predict_offset_twin_p1.jl"
    fx = TOML.parsefile(joinpath(ROOT, fxp))
    fx["gllvmtmb_commit"] == P1_SHA || fail("predict-offset twin fixture is not pinned at P1")
    p, n = Int(fx["p"]), Int(fx["n_unit"])
    sec = "pois_exposure_stored"
    d = fx[sec]
    datap = "test/fixtures/" * d["data_file"]
    bytes2hex(sha256(read(joinpath(ROOT, datap)))) == d["data_sha256"] || fail("$sec data csv drifted")
    (d["converged"] === true && d["pd_hessian"] === true) || fail("$sec R fit not converged with a PD Hessian; not a valid twin")
    csv = joinpath(ROOT, datap)
    Y = Int.(Float64.(_dt_load(csv, "value", p, n)))
    E = Float64.(_dt_load(csv, "e", p, n))
    fe = fit_gllvm(Y; family = Poisson(), K = 1, offset = log.(E))
    fe.converged || fail("$sec Julia fit did not converge")
    src = cite(tp, "fe = fit_gllvm(Y; family = Poisson(), K = 1, offset = log.(E))")
    wide(v) = reshape(Float64.(v), p, n)
    note = "Poisson, K = 1, p = 6, n = 150 (sha256 checked; the data of the DATA-OFF-EXPOSURE twin); R: value ~ 0 + trait + offset(log(e)) + latent(0 + trait | unit, d = 1, unique = FALSE), converged with a positive-definite Hessian; Julia: fit_gllvm(Y; family = Poisson(), K = 1, offset = log.(E)); same optimum (logLik within 1e-6). The R batch case read back a vector written into a mock fit object (tmb_data\$offset_vec <- c(1, 2, 3)); here the stored offset is the one a real fit kept, and the training-row link predictor shows it is used. Scope: training rows at the training offset only. R's newdata prediction on the training units (offset expression re-evaluated against newdata, training units' latent modes kept) is Julia's predict(fit, Y; offset = O_new, modes = :training), compared in the DATA-OFF-PREDICT twin, not here. Before Julia fits kept their offset, the training-row link predictor missed R's by 1.89 (the offset-free mode search and predictor)."
    cs = Case[
        mkcase("P1-JULIA-DATA-POIS_EXPOSURE_STORED-LOGLIK", "maximised logLik of the Poisson exposure fit",
            "$fxp [$sec.loglik]", "fe.loglik, fit as at $src",
            Float64(d["loglik"]), fe.loglik, test_tolerance(tp, "@test isapprox(fe.loglik, Float64(d[\"loglik\"])"), note),
        mkcase("P1-JULIA-DATA-POIS_EXPOSURE_STORED-OFFSET", "stored training offset (900 values, long order): R .gllvmTMB_offset_vec(fit), Julia fit.offset",
            "$fxp [$sec.offset_vec]", "fe.offset, fit as at $src",
            wide(d["offset_vec"]), fe.offset, test_tolerance(tp, "@test isapprox(fe.offset, R_off"), note),
        mkcase("P1-JULIA-DATA-POIS_EXPOSURE_STORED-PREDICT-LINK", "training-row link predictor at the latent modes, offset included (900 values): R predict(fit, type = \"link\")\$est, Julia predict(fit, Y; type = :link)",
            "$fxp [$sec.eta_link]", "predict(fe, Y; type = :link), fit as at $src",
            wide(d["eta_link"]), predict(fe, Y; type = :link), test_tolerance(tp, "@test isapprox(predict(fe, Y; type = :link), R_eta"), note)]
    return ["data-twins/OFF-TRAIN-STORED.json" => Receipt(["data/DATA-OFF-TRAIN-STORED"], ORIGIN, [fxp, datap], [tp], NOT_A_FIXTURE_PAIR, cs)]
end

# =============================================================================================
# 12b2. off-predict twin   test/test_off_predict_twin_p1.jl
#     data/DATA-OFF-PREDICT (maintainer ruling 2026-10-05, vault D-319, option (b)): a prediction on
#     the training units with a new offset, keeping the training units' latent modes. R-at-P1 values
#     (predict(fit, newdata = training rows with e = e_new, type = "link")$est of the Poisson exposure
#     fit) recorded in test/fixtures/off_predict_twin_p1.toml, against the Julia fit's
#     predict(fit, Y; type = :link, offset = log.(E_new), modes = :training).
# =============================================================================================
function receipts_off_predict_twin()
    ORIGIN = "itchyshin/GLLVModels.jl branch claude/rulings-c6-predict (maintainer ruling 2026-10-05, D-319)"
    fxp = "test/fixtures/off_predict_twin_p1.toml"
    tp = "test/test_off_predict_twin_p1.jl"
    fx = TOML.parsefile(joinpath(ROOT, fxp))
    fx["gllvmtmb_commit"] == P1_SHA || fail("off-predict twin fixture is not pinned at P1")
    p, n = Int(fx["p"]), Int(fx["n_unit"])
    sec = "pois_exposure_new_offset"
    d = fx[sec]
    datap = "test/fixtures/" * d["data_file"]
    newp = "test/fixtures/" * d["new_offset_file"]
    bytes2hex(sha256(read(joinpath(ROOT, datap)))) == d["data_sha256"] || fail("$sec data csv drifted")
    bytes2hex(sha256(read(joinpath(ROOT, newp)))) == d["new_offset_sha256"] || fail("$sec new-offset csv drifted")
    (d["converged"] === true && d["pd_hessian"] === true) || fail("$sec R fit not converged with a PD Hessian; not a valid twin")
    csv = joinpath(ROOT, datap)
    Y = Int.(Float64.(_dt_load(csv, "value", p, n)))
    E = Float64.(_dt_load(csv, "e", p, n))
    Enew = Float64.(_dt_load(joinpath(ROOT, newp), d["new_offset_column"], p, n))
    fe = fit_gllvm(Y; family = Poisson(), K = 1, offset = log.(E))
    fe.converged || fail("$sec Julia fit did not converge")
    src = cite(tp, "fe = fit_gllvm(Y; family = Poisson(), K = 1, offset = log.(E))")
    wide(v) = reshape(Float64.(v), p, n)
    note = "Poisson, K = 1, p = 6, n = 150 (sha256 checked; the data of the DATA-OFF-EXPOSURE and DATA-OFF-TRAIN-STORED twins); R: value ~ 0 + trait + offset(log(e)) + latent(0 + trait | unit, d = 1, unique = FALSE), converged with a positive-definite Hessian, then predict(fit, newdata = nd, type = \"link\")\$est with nd the training rows and e replaced by e_new (runif 0.5 to 3, seed 20261006; off_predict_twin_p1_data.csv, sha256 checked). R re-evaluates the stored offset expression on newdata and keeps the training units' latent modes (asserted in the generator: the new prediction minus log(e_new) equals the training prediction minus log(e) to 1e-12). Julia: fit_gllvm(Y; family = Poisson(), K = 1, offset = log.(E)), then predict(fit, Y; type = :link, offset = log.(E_new), modes = :training), the path added under maintainer ruling 2026-10-05 (D-319) option (b): eta = beta + O_new + Lambda z_train. Same optimum (logLik within 1e-6). The default modes = :refit (modes re-solved at the new offset) is a different quantity and misses R by more than 0.1 (asserted in the test). Scope: the training units only; new units with no training mode are not compared."
    cs = Case[
        mkcase("P1-JULIA-DATA-OFF-PREDICT-LOGLIK", "maximised logLik of the Poisson exposure fit",
            "$fxp [$sec.loglik]", "fe.loglik, fit as at $src",
            Float64(d["loglik"]), fe.loglik, test_tolerance(tp, "@test isapprox(fe.loglik, Float64(d[\"loglik\"])"), note),
        mkcase("P1-JULIA-DATA-OFF-PREDICT-NEW-OFFSET-LINK", "link predictor on the training units with a new offset, training modes kept (900 values): R predict(fit, newdata = nd, type = \"link\")\$est, Julia predict(fit, Y; type = :link, offset = log.(E_new), modes = :training)",
            "$fxp [$sec.eta_link_new_offset]", "predict(fe, Y; type = :link, offset = log.(Enew), modes = :training), fit as at $src",
            wide(d["eta_link_new_offset"]), predict(fe, Y; type = :link, offset = log.(Enew), modes = :training),
            test_tolerance(tp, "@test isapprox(eta_new, R_new"), note)]
    return ["data-twins/OFF-PREDICT.json" => Receipt(["data/DATA-OFF-PREDICT"], ORIGIN, [fxp, datap, newp], [tp], NOT_A_FIXTURE_PAIR, cs)]
end

# =============================================================================================
# 12c. data twins 2   test/test_data_twins_2_p1.jl
#     data/DATA-MISS-MODEL, data/DATA-MISS-BOTH and namespace S3method/imputed,gllvmTMB: a modelled
#     missing predictor (mi(x), miss_control(predictor = "model")), alone and with a response mask
#     (miss_control("include", "model")). R-at-P1 Gaussian fits recorded in
#     test/fixtures/data_twins_2_p1.toml, against fit_gaussian_mi_fiml and imputed(fit, x).
# =============================================================================================
function receipts_data_twins_2()
    ORIGIN = "itchyshin/GLLVModels.jl branch claude/w2-miss-twins (W2-4a)"
    fxp = "test/fixtures/data_twins_2_p1.toml"
    tp = "test/test_data_twins_2_p1.jl"
    fx = TOML.parsefile(joinpath(ROOT, fxp))
    fx["gllvmtmb_commit"] == P1_SHA || fail("data twins 2 fixture is not pinned at P1")
    p, n = Int(fx["p"]), Int(fx["n_unit"])
    datap = "test/fixtures/" * fx["data_file"]
    bytes2hex(sha256(read(joinpath(ROOT, datap)))) == fx["data_sha256"] || fail("data twins 2 data csv drifted")
    csv = joinpath(ROOT, datap)
    x = _dt_load(csv, "x", p, n)[1, :]
    z = reshape(Float64.(_dt_load(csv, "z", p, n)[1, :]), n, 1)
    miss_units = Int.(fx["missing_x_units"])
    findall(ismissing, x) == miss_units || fail("data twins 2: missing x units differ from the fixture")
    base = "Gaussian, p = 4, n = 120 units (sha256 checked), x NA at 18 units; R: value ~ 0 + trait + mi(x) + latent(0 + trait | unit, d = 1, unique = FALSE), impute = list(x = x ~ z), family = gaussian(), converged with a positive-definite Hessian; Julia: fit_gaussian_mi_fiml(Y, x; K = 1, Z = z), the same model (shared slope on x, covariate model x ~ N(mu_x + gamma z, sigma_x^2), one latent factor, common residual SD) with the missing x integrated out in closed form where R uses the Laplace approximation (exact for this Gaussian model). The sign of a one-axis loading is not identified, so loadings are compared through Lambda Lambda'."
    out = Pair{String,Receipt}[]
    imputed_cases = Case[]
    for (sec, col, sid, rel, v, extra) in (
            ("miss_model", "value", "data/DATA-MISS-MODEL", "MISS-MODEL", "fm",
             " Every response observed; R: missing = miss_control(predictor = \"model\") (response = \"drop\", engine = \"laplace\" by default)."),
            ("miss_both", "value_na", "data/DATA-MISS-BOTH", "MISS-BOTH", "fb",
             " 44 response cells NA (column value_na: 35 drawn at random, one cell of a unit whose x is missing, and every response of unit 5, x observed, and unit 17, x missing). R: missing = miss_control(response = \"include\", predictor = \"model\"); Julia: the same cells as `missing` entries of Y (observed-data likelihood: unit 5 contributes only its covariate density, unit 17 nothing, and its conditional mode is the covariate-model mean). R's response = \"drop\" removes units 5 and 17 altogether and is not compared here (the twin test asserts that the Julia fit without them reaches it)."))
        d = fx[sec]
        (d["converged"] === true && d["pd_hessian"] === true) || fail("$sec R fit not converged with a PD Hessian; not a valid twin")
        Yraw = _dt_load(csv, col, p, n)
        Y = any(ismissing, Yraw) ? Yraw : Float64.(Yraw)
        f = fit_gaussian_mi_fiml(Y, x; K = 1, Z = z)
        f.converged || fail("$sec Julia fit did not converge")
        src = cite(tp, "$v = fit_gaussian_mi_fiml(")
        note = base * extra
        S = uppercase(sec)
        cs = Case[
            mkcase("P1-JULIA-DATA-$S-LOGLIK", "maximised logLik of the $sec fit",
                "$fxp [$sec.loglik]", "$v.logLik, fit as at $src",
                Float64(d["loglik"]), f.logLik, test_tolerance(tp, "@test isapprox($v.logLik, Float64(d"), note),
            mkcase("P1-JULIA-DATA-$S-INTERCEPTS", "trait intercepts (4 values) of the $sec fit",
                "$fxp [$sec.intercepts]", "$v.a, fit as at $src",
                Float64.(d["intercepts"]), f.a, test_tolerance(tp, "@test isapprox($v.a, "), note),
            mkcase("P1-JULIA-DATA-$S-B-X", "slope on the modelled predictor x of the $sec fit",
                "$fxp [$sec.b_x]", "$v.b_x, fit as at $src",
                Float64(d["b_x"]), f.b_x, test_tolerance(tp, "@test isapprox($v.b_x, "), note),
            mkcase("P1-JULIA-DATA-$S-COVARIATE-MODEL", "covariate-model coefficients (mu_x, gamma on z) of the $sec fit",
                "$fxp [$sec.mu_x, $sec.gamma_z]", "vcat($v.μ_x, $v.γ), fit as at $src",
                [Float64(d["mu_x"]), Float64(d["gamma_z"])], vcat(f.μ_x, f.γ), test_tolerance(tp, "@test isapprox(vcat($v.μ_x, $v.γ)"), note),
            mkcase("P1-JULIA-DATA-$S-SDS", "covariate-model SD sigma_x and residual SD sigma_eps of the $sec fit",
                "$fxp [$sec.sigma_x, $sec.sigma_eps]", "[$v.σ_x, $v.σ_eps], fit as at $src",
                [Float64(d["sigma_x"]), Float64(d["sigma_eps"])], [f.σ_x, f.σ_eps], test_tolerance(tp, "@test isapprox([$v.σ_x, $v.σ_eps]"), note),
            mkcase("P1-JULIA-DATA-$S-LAMBDA-LAMBDAT", "Lambda Lambda' (4 x 4) of the $sec fit",
                "$fxp [$sec.LLt]", "$v.Λ * $v.Λ', fit as at $src",
                reshape(Float64.(d["LLt"]), p, p), f.Λ * f.Λ', test_tolerance(tp, "@test isapprox($v.Λ * $v.Λ'"), note)]
        push!(out, "data-twins/$rel.json" => Receipt([sid], ORIGIN, [fxp, datap], [tp], NOT_A_FIXTURE_PAIR, cs))
        im = imputed(f, x)
        iv = v == "fm" ? "im" : "ib"
        im.level[.!im.observed] == Int.(d["imputed_level_id"]) || fail("$sec imputed(): missing units differ from R's level_id")
        push!(imputed_cases, mkcase("P1-JULIA-IMPUTED-$S-ESTIMATE",
            "imputed() conditional modes of the 18 missing x values, $sec fit, in unit order (R level_id = Julia level, equal, asserted in the test)",
            "$fxp [$sec.imputed_estimate] (R imputed(fit)\$estimate, rows = \"missing\")",
            "imputed($v, x).estimate at the missing units, fit as at $src",
            Float64.(d["imputed_estimate"]), im.estimate[.!im.observed],
            test_tolerance(tp, "@test isapprox($iv.estimate[.!$iv.observed]"),
            note * " R's estimate is the conditional mode of x_mis at the joint optimum; Julia's is E[x_s | observed y_s] at its optimum, the same quantity for this Gaussian model. R's std_error (sdreport) is recorded in the fixture and not compared: Julia's imputed() reports none."))
    end
    push!(out, "namespace-numeric/imputed.json" => Receipt(["namespace/S3method/imputed,gllvmTMB"], ORIGIN, [fxp, datap], [tp], NOT_A_FIXTURE_PAIR, imputed_cases))
    return out
end

# =============================================================================================
# 12d. off-all-count twin   test/test_off_all_count_twin_p1.jl
#     data/DATA-OFF-ALL-COUNT (a family-id admission-set case): an exposure offset on each count
#     family the R batch case admits (family ids 5, 10, 11: nbinom2, truncated Poisson, truncated
#     nbinom2), one fit each. R-at-P1 fits recorded in test/fixtures/off_all_count_twin_p1.toml, against
#     fit_gllvm(Y; family, K = 1, offset = log.(E)) on the same data.
# =============================================================================================
function receipts_off_all_count()
    ORIGIN = "itchyshin/GLLVModels.jl#798"
    fxp = "test/fixtures/off_all_count_twin_p1.toml"
    tp = "test/test_off_all_count_twin_p1.jl"
    fx = TOML.parsefile(joinpath(ROOT, fxp))
    fx["gllvmtmb_commit"] == P1_SHA || fail("off-all-count twin fixture is not pinned at P1")
    p, n = Int(fx["p"]), Int(fx["n_unit"])
    datap = "test/fixtures/" * fx["data_file"]
    bytes2hex(sha256(read(joinpath(ROOT, datap)))) == fx["data_sha256"] || fail("off-all-count data csv drifted")
    csv = joinpath(ROOT, datap)
    src = cite(tp, "f = fit_gllvm(Y; family = fam, K = 1, offset = log.(E), kw...)")
    base = "p = 6, n = 150 (sha256 checked), one data set per family; R: value ~ 0 + trait + offset(log(e)) + latent(0 + trait | unit, d = 1, unique = FALSE), converged with a positive-definite Hessian; Julia: fit_gllvm(Y; family, K = 1, offset = log.(E)). The row is a family-id admission-set case: the R batch case gll_prepare_offset(quote(e), c(5L, 10L, 11L), ...) admits a nonzero offset for count family ids 5, 10, 11, and the case plan's comparand is the set of families admitted (docs/dev-log/core070/data-required-case-plan.json); each admitted family is twinned here with an exposure offset. Fitting several families with an offset in one model is DATA-OFF-MIXED's obligation. The offset varies by cell, so intercept parity within 1e-4 is the evidence it is applied on both sides; the twin test also evaluates the Julia marginal without the offset at the fitted parameters (no refit) and asserts it is lower by more than 1. The sign of a one-axis loading is not identified, so loadings are compared through Lambda Lambda'."
    cs = Case[]
    for (sec, fid, fam, kw, dfld, label) in (
            ("nb2", 5, NegativeBinomial(1.0, 0.5), (; disp_group = :species), :r_group,
             "nbinom2 (family id 5), per-trait dispersion on both sides (R exp(log_phi_nbinom2), Julia r_group with disp_group = :species)."),
            ("tpois", 10, TruncatedPoisson(), (;), nothing,
             "truncated Poisson (family id 10), y >= 1, log link on the untruncated mean on both sides."),
            ("tnb2", 11, TruncatedNegBin2(), (; disp_group = :species), :r,
             "truncated nbinom2 (family id 11), y >= 1, per-trait dispersion on both sides (R exp(log_phi_truncnb2), Julia r of fit_truncated_nbinom2_gllvm_pertrait via disp_group = :species); drawn with size 2, every R dispersion inside (1e-3, 1e3), so no trait is at the Poisson limit."))
        d = fx[sec]
        d["family_id"] == fid || fail("$sec: family id is not $fid")
        (d["converged"] === true && d["pd_hessian"] === true) || fail("$sec R fit not converged with a PD Hessian; not a valid twin")
        Y = Int.(Float64.(_dt_load(csv, d["response_column"], p, n)))
        E = Float64.(_dt_load(csv, d["exposure_column"], p, n))
        f = fit_gllvm(Y; family = fam, K = 1, offset = log.(E), kw...)
        f.converged || fail("$sec Julia fit did not converge")
        note = label * " " * base
        S = uppercase(sec)
        push!(cs, mkcase("P1-JULIA-DATA-OFF-ALL-COUNT-$S-LOGLIK", "maximised logLik of the $sec exposure-offset fit",
            "$fxp [$sec.loglik]", "f.loglik, fit as at $src",
            Float64(d["loglik"]), f.loglik, test_tolerance(tp, "@test isapprox(f.loglik, Float64(d[\"loglik\"])"), note))
        push!(cs, mkcase("P1-JULIA-DATA-OFF-ALL-COUNT-$S-INTERCEPTS", "trait intercepts (6 values) of the $sec fit; the offset is not absorbed into them",
            "$fxp [$sec.beta]", "f.β, fit as at $src",
            Float64.(d["beta"]), f.β, test_tolerance(tp, "@test isapprox(f.β, Float64.(d[\"beta\"])"), note))
        push!(cs, mkcase("P1-JULIA-DATA-OFF-ALL-COUNT-$S-LAMBDA-LAMBDAT", "Lambda Lambda' (6 x 6) of the $sec fit",
            "$fxp [$sec.lambda_lambdat]", "f.Λ * f.Λ', fit as at $src",
            _ns_mat(d["lambda_lambdat"], p, p), f.Λ * f.Λ', test_tolerance(tp, "@test isapprox(f.Λ * f.Λ'"), note))
        if dfld !== nothing
            push!(cs, mkcase("P1-JULIA-DATA-OFF-ALL-COUNT-$S-DISPERSION", "per-trait dispersion (6 values) of the $sec fit",
                "$fxp [$sec.phi]", "f.$(dfld), fit as at $src",
                Float64.(d["phi"]), getproperty(f, dfld), test_tolerance(tp, "@test isapprox(getproperty(f, dfld), Float64.(d[\"phi\"])"), note))
        end
    end
    return ["data-twins/OFF-ALL-COUNT.json" => Receipt(["data/DATA-OFF-ALL-COUNT"], ORIGIN, [fxp, datap], [tp], NOT_A_FIXTURE_PAIR, cs)]
end

# =============================================================================================
# 12e. off-mixed twin   test/test_off_mixed_twin_p1.jl
#     data/DATA-OFF-MIXED: one mixed-family fit (poisson / gaussian / nbinom2 traits, family ids 2, 0,
#     5) with an exposure offset that is zero on the gaussian trait and nonzero on the count traits.
#     R-at-P1 fit recorded in test/fixtures/off_mixed_twin_p1.toml, against
#     fit_mixed_gllvm(Y; families, K = 1, offset = log.(E)) on the same data.
# =============================================================================================
function receipts_off_mixed()
    ORIGIN = "itchyshin/GLLVModels.jl#808"
    fxp = "test/fixtures/off_mixed_twin_p1.toml"
    tp = "test/test_off_mixed_twin_p1.jl"
    fx = TOML.parsefile(joinpath(ROOT, fxp))
    fx["gllvmtmb_commit"] == P1_SHA || fail("off-mixed twin fixture is not pinned at P1")
    (fx["converged"] === true && fx["pd_hessian"] === true) || fail("off-mixed R fit not converged with a PD Hessian; not a valid twin")
    p, n = Int(fx["p"]), Int(fx["n_unit"])
    datap = "test/fixtures/" * fx["data_file"]
    bytes2hex(sha256(read(joinpath(ROOT, datap)))) == fx["data_sha256"] || fail("off-mixed data csv drifted")
    csv = joinpath(ROOT, datap)
    famnames = String.(fx["families"])
    ids = Dict("poisson" => 2, "gaussian" => 0, "nbinom2" => 5)
    [ids[k] for k in famnames] == Int.(fx["family_ids"]) || fail("off-mixed family ids do not match the family names")
    Set(fx["family_ids"]) == Set([2, 0, 5]) || fail("off-mixed fixture does not carry family ids 2, 0, 5")
    mk = Dict("poisson" => () -> Poisson(), "gaussian" => () -> Normal(), "nbinom2" => () -> NegativeBinomial(1.0, 0.5))
    fams = [mk[k]() for k in famnames]
    Y = Float64.(_dt_load(csv, fx["response_column"], p, n))
    O = log.(Float64.(_dt_load(csv, fx["exposure_column"], p, n)))
    gauss = findall(==("gaussian"), famnames)
    nb = findall(==("nbinom2"), famnames)
    (length(gauss) == 1 && all(iszero, O[gauss, :]) && all(!iszero, O[setdiff(1:p, gauss), :])) ||
        fail("off-mixed offset is not zero on the one gaussian trait and nonzero on the count traits")
    f = fit_mixed_gllvm(Y; families = fams, K = 1, offset = O)
    f.converged || fail("off-mixed Julia fit did not converge")
    f0 = fit_mixed_gllvm(Y; families = fams, K = 1)
    f0.converged || fail("off-mixed Julia no-offset fit did not converge")
    src = cite(tp, "f = fit_mixed_gllvm(Y; families = fams, K = 1, offset = O)")
    src0 = cite(tp, "f0 = fit_mixed_gllvm(Y; families = fams, K = 1)")
    note = "p = 6, n = 150 (sha256 checked), one mixed-family data set with traits poisson, gaussian, nbinom2, poisson, nbinom2, poisson (family ids 2, 0, 5); R: value ~ 0 + trait + offset(log(e)) + latent(0 + trait | unit, d = 1, unique = FALSE) with family = list(...) by trait, converged with a positive-definite Hessian; Julia: fit_mixed_gllvm(Y; families, K = 1, offset = log.(E)). The exposure e is exactly 1 on the gaussian trait (offset zero) and varies by cell on the count traits (offset nonzero), the admission the R batch case gll_prepare_offset(quote(c(1,0,4)), c(2L,0L,5L), ...) asserts row-wise. One gaussian trait only: gllvmTMB shares one sigma across the gaussian traits of a mixed fit and Julia gives each Normal trait its own, which coincide with one. The offset varies by cell, so intercept parity within 1e-4 is the evidence it is applied on both sides; the twin test also asserts that the Julia marginal without the offset at the fitted parameters is lower by more than 1, and that the offset-free refit scores lower by more than 1. The sign of a one-axis loading is not identified, so loadings are compared through Lambda Lambda'. The refusal half of the row-wise rule is asserted in the twin test, not as a case here (no number to compare, and the row is outside the behavioural tier's frozen list): R refuses the same fit with a nonzero offset on the gaussian trait (first line of its message in the fixture, [nonzero_gaussian_offset_refusal]) and fit_mixed_gllvm raises an ArgumentError naming the trait and family; a zero offset on that trait is accepted on both sides."
    startswith(get(fx, "nonzero_gaussian_offset_refusal", ""), "offsets are supported for count families") ||
        fail("off-mixed fixture does not record R's refusal of a nonzero gaussian offset")
    Obad = copy(O); Obad[only(gauss), :] .= 0.5
    refused = try
        fit_mixed_gllvm(Y; families = fams, K = 1, offset = Obad); false
    catch e
        e isa ArgumentError || rethrow()
        true
    end
    refused || fail("off-mixed: fit_mixed_gllvm accepted a nonzero offset on the gaussian trait")
    cs = Case[]
    push!(cs, mkcase("P1-JULIA-DATA-OFF-MIXED-LOGLIK", "maximised logLik of the mixed-family exposure-offset fit",
        "$fxp [loglik]", "f.loglik, fit as at $src",
        Float64(fx["loglik"]), f.loglik, test_tolerance(tp, "@test isapprox(f.loglik, Float64(fx[\"loglik\"])"), note))
    push!(cs, mkcase("P1-JULIA-DATA-OFF-MIXED-INTERCEPTS", "trait intercepts (6 values, each on its trait's link scale); the offset is not absorbed into them",
        "$fxp [beta]", "f.β, fit as at $src",
        Float64.(fx["beta"]), f.β, test_tolerance(tp, "@test isapprox(f.β, Float64.(fx[\"beta\"])"), note))
    push!(cs, mkcase("P1-JULIA-DATA-OFF-MIXED-LAMBDA-LAMBDAT", "Lambda Lambda' (6 x 6) of the mixed-family fit",
        "$fxp [lambda_lambdat]", "f.Λ * f.Λ', fit as at $src",
        _ns_mat(fx["lambda_lambdat"], p, p), f.Λ * f.Λ', test_tolerance(tp, "@test isapprox(f.Λ * f.Λ'"), note))
    push!(cs, mkcase("P1-JULIA-DATA-OFF-MIXED-NB2-DISPERSION", "per-trait nbinom2 dispersion (traits t3 and t5; R exp(log_phi_nbinom2), Julia NegativeBinomial r)",
        "$fxp [phi]", "f.dispersion[nb], fit as at $src",
        Float64.(fx["phi"]), f.dispersion[nb], test_tolerance(tp, "@test isapprox(f.dispersion[nb]"), note))
    push!(cs, mkcase("P1-JULIA-DATA-OFF-MIXED-GAUSSIAN-SIGMA", "residual sd of the gaussian trait t2 (R exp(log_sigma_eps), Julia Normal sigma)",
        "$fxp [sigma]", "f.dispersion[only(gauss)], fit as at $src",
        Float64(fx["sigma"]), f.dispersion[only(gauss)], test_tolerance(tp, "@test isapprox(f.dispersion[only(gauss)]"), note))
    push!(cs, mkcase("P1-JULIA-DATA-OFF-MIXED-NO-OFFSET-LOGLIK", "maximised logLik of the same mixed-family model without the offset (lower than the offset fit by more than 1 on both sides)",
        "$fxp [loglik_no_offset]", "f0.loglik, fit as at $src0",
        Float64(fx["loglik_no_offset"]), f0.loglik, test_tolerance(tp, "@test isapprox(f0.loglik, Float64(fx[\"loglik_no_offset\"])"), note))
    return ["data-twins/OFF-MIXED.json" => Receipt(["data/DATA-OFF-MIXED"], ORIGIN, [fxp, datap], [tp], NOT_A_FIXTURE_PAIR, cs)]
end

# =============================================================================================
# 12g. weights twins   test/test_weights_twins_p1.jl
#     The 13 data/DATA-W-* rows (observation weights). Each R batch case replays the internal
#     helper normalise_weights() with no fit number; each weight shape is twinned here by a real
#     Poisson fit. R-at-P1 fits recorded in test/fixtures/weights_twins_p1.toml, against
#     fit_gllvm(Y; family = Poisson(), K = 1, weights = ...) on the same data. One receipt per row.
# =============================================================================================
# Copy of test/test_weights_twins_p1.jl's `_wt_load` (R's write.csv long data -> p x n matrix,
# "NA" as missing).
function _wtr_load(path, col, p, n)
    hdr = split(readline(path), ",")
    ci = findfirst(==("\"" * col * "\""), hdr)
    ci === nothing && fail("column $col not found in $path")
    M = Matrix{Union{Missing, Float64}}(missing, p, n)
    open(path) do io
        readline(io)
        for line in eachline(io)
            isempty(line) && continue
            a = split(line, ",")
            M[parse(Int, strip(a[2], ['"', 't'])), parse(Int, strip(a[1], '"'))] =
                a[ci] == "NA" ? missing : parse(Float64, a[ci])
        end
    end
    return M
end

function receipts_weights_twins()
    ORIGIN = "itchyshin/GLLVModels.jl#839"
    fxp = "test/fixtures/weights_twins_p1.toml"
    tp = "test/test_weights_twins_p1.jl"
    fx = TOML.parsefile(joinpath(ROOT, fxp))
    fx["gllvmtmb_commit"] == P1_SHA || fail("weights twin fixture is not pinned at P1")
    p, n = Int(fx["p"]), Int(fx["n_unit"])
    datap = "test/fixtures/" * fx["data_file"]
    bytes2hex(sha256(read(joinpath(ROOT, datap)))) == fx["data_sha256"] || fail("weights data csv drifted")
    csv = joinpath(ROOT, datap)
    col = c -> _wtr_load(csv, c, p, n)
    # The inputs of test/test_weights_twins_p1.jl's `_wt_julia_inputs`, copied.
    Y   = Int.(col("y"))
    Yna = map(v -> ismissing(v) ? missing : Int(v), col("y_na"))
    obs = .!ismissing.(Yna)
    Yfill = Int.(coalesce.(Yna, 0))
    Wcell = Float64.(col("w_cell"))
    Wcell_na = ifelse.(obs, Wcell, NaN)
    wunit = Float64.(col("w_unit")[1, :])
    inputs = Dict(
        "null"                => (Y, nothing, (;), "weights omitted (= nothing)"),
        "long"                => (Y, Float64.(col("w_int")), (;), "weights = the p x n matrix of the long column w_int (integers 1..3)"),
        "fractional"          => (Y, Float64.(col("w_frac")), (;), "weights = the p x n matrix of the long column w_frac (0.25 to 2)"),
        "zero"                => (Y, Float64.(col("w_zero")), (;), "weights = the p x n matrix of the long column w_zero (0 on 15 cells, 1 elsewhere)"),
        "matrix_scalar"       => (Y, 2.0, (;), "weights = 2.0 (scalar, every cell)"),
        "matrix_unit"         => (Y, wunit, (;), "weights = the length-120 vector w_unit (one per unit)"),
        "matrix_cells"        => (Y, permutedims(permutedims(Wcell)), (;), "weights = permutedims of R's n x p cell matrix w_cell"),
        "matrix_mask_drop"    => (Yna, Wcell_na, (;), "Y with 14 missing cells; weights = the cell matrix with NaN at those cells"),
        "matrix_mask_include" => (Yfill, Wcell_na, (; mask = obs), "Y with a placeholder 0 at the 14 cells and mask = the observed cells; weights = the cell matrix with NaN at those cells"),
        "matrix_mask_scalar"  => (Yna, 2.0, (;), "Y with 14 missing cells; weights = 2.0"),
        "df_unit"             => (Y, wunit, (;), "weights = the length-120 vector w_unit (one per unit)"),
        "df_mask_drop"        => (Yna, wunit, (;), "Y with 14 missing cells; weights = w_unit (one per unit)"),
        "df_mask_include"     => (Yfill, wunit, (; mask = obs), "Y with a placeholder 0 at the 14 cells and mask = the observed cells; weights = w_unit"))
    route_text = Dict(
        "long" => "R long API: gllvmTMB(value ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE), family = poisson(), weights = <length nrow(data) vector>).",
        "wide_matrix" => "R wide-matrix route: gllvmTMB_wide()'s own normalise_weights(weights, \"wide_matrix\", ...) and pivot, then gllvmTMB(value ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE), family = poisson(), weights = <normalised vector>); gllvmTMB_wide() itself hardcodes latent()'s default unique = TRUE, a per-trait unique variance the Julia Poisson route does not carry, and that substitution is the only difference from it.",
        "wide_df" => "R traits() route: gllvmTMB(traits(t1, ..., t6) ~ 1 + latent(1 | unit, d = 1, unique = FALSE), family = poisson(), weights = <length-n vector>), the public route.")
    src = cite(tp, "f = fit_gllvm(Y; family = Poisson(), K = 1, weights = W, kw...)")
    base = "p = 6, n = 120 (sha256 checked), one Poisson data set, one latent factor; every R fit converged with a positive-definite Hessian. A weight multiplies its cell's conditional log-density on both sides (gllvmTMB weights_i in src/gllvmTMB.cpp; GLLVModels src/families/laplace.jl). gllvmTMB's logLik() aborts for non-unit weights, so the compared number is the maximised weighted objective (R -fit\$opt\$objective, Julia fit.loglik; logLik() for the unweighted fit). The twin test also asserts that every weighted R objective differs from the unweighted one by more than 1, so the weights are applied, not ignored. The sign of a one-axis loading is not identified, so loadings are compared through Lambda Lambda'."
    out = Pair{String,Any}[]
    for sec in ("null", "long", "fractional", "zero", "matrix_scalar", "matrix_unit", "matrix_cells",
                "matrix_mask_drop", "matrix_mask_include", "matrix_mask_scalar", "df_unit",
                "df_mask_drop", "df_mask_include")
        d = fx[sec]
        (d["converged"] === true && d["pd_hessian"] === true) || fail("$sec R fit not converged with a PD Hessian; not a valid twin")
        Yx, W, kw, jdesc = inputs[sec]
        f = fit_gllvm(Yx; family = Poisson(), K = 1, weights = W, kw...)
        f.converged || fail("$sec Julia fit did not converge")
        sid = d["source_id"]
        stem = replace(sid, "data/DATA-" => "")
        note = "R: $(d["route"]) route, $(d["description"]). $(route_text[d["route"]]) Julia: fit_gllvm(Y; family = Poisson(), K = 1, ...), $jdesc. " * base
        cs = Case[]
        push!(cs, mkcase("P1-JULIA-DATA-$stem-OBJECTIVE", "maximised weighted objective of the Poisson fit (the logLik for the unweighted fit)",
            "$fxp [$sec.objective]", "f.loglik, fit as at $src",
            Float64(d["objective"]), f.loglik, test_tolerance(tp, "@test isapprox(f.loglik, Float64(d[\"objective\"])"), note))
        push!(cs, mkcase("P1-JULIA-DATA-$stem-INTERCEPTS", "trait intercepts (6 values)",
            "$fxp [$sec.beta]", "f.β, fit as at $src",
            Float64.(d["beta"]), f.β, test_tolerance(tp, "@test isapprox(f.β, Float64.(d[\"beta\"])"), note))
        push!(cs, mkcase("P1-JULIA-DATA-$stem-LAMBDA-LAMBDAT", "Lambda Lambda' (6 x 6)",
            "$fxp [$sec.lambda_lambdat]", "f.Λ * f.Λ', fit as at $src",
            _ns_mat(d["lambda_lambdat"], p, p), f.Λ * f.Λ', test_tolerance(tp, "@test isapprox(f.Λ * f.Λ'"), note))
        push!(out, "data-twins/$stem.json" => Receipt([sid], ORIGIN, [fxp, datap], [tp], NOT_A_FIXTURE_PAIR, cs))
    end
    return out
end

# =============================================================================================
# 12f. covariance phylo twins   test/test_cov_phylo_twins_p1.jl
#     covariance/COV-PHYLO-DEP, COV-PHYLO-A-ALIAS, COV-PHYLO-FOLDED-UNIQUE: one shared Gaussian fixture
#     (120-tip coalescent tree, 4 traits, 2 observations per species) fitted at P1 with
#     phylo_dep(0 + trait | species), phylo_latent(species, A = A) and phylo_latent(species, unique = TRUE)
#     (test/fixtures/cov_phylo_twins_p1.toml), against fit_phylo_latent_gllvm with d = n_traits, A = A
#     and unique = true. One receipt per row.
# =============================================================================================
_cpr_mat(v, p) = permutedims(reshape(Float64.(v), p, p))
_cpr_objective(fit) = θ -> GMJ._precision_multivariate_nll(fit.response, fit.phy, θ;
    rank = fit.rank, mode = fit.mode, residual_mode = fit.residual_mode,
    species_id = fit.species_id, mean_design = fit.mean_design)
function _cpr_r_theta(blk)
    names = String.(blk["par_names"]); par = Float64.(blk["par"])
    pick(n) = par[names .== n]
    return vcat(pick("b_fix"), pick("theta_rr_phy"), pick("log_sd_phy_diag"), pick("log_sigma_eps"))
end
_cpr_sigma_phy(fit) = fit.phylo_unique_variance === nothing ? fit.loading * fit.loading' :
    fit.loading * fit.loading' + Diagonal(fit.phylo_unique_variance)
# Stationarity at the returned parameters, as in the twin test's _cpt_stationarity (FD gradient and FD
# Hessian, the fitter's own stencils).
function _cpr_stationarity(fit)
    f = _cpr_objective(fit)
    θ = fit.parameters
    g = similar(θ)
    GMJ._pmv_fd_gradient!(g, f, θ)
    H = Symmetric(GMJ._fd_hessian(f, θ))
    pd = isposdef(H)
    return (pd = pd, decrement = pd ? dot(g, H \ g) / 2 : Inf, gmax = maximum(abs, g))
end

function receipts_cov_phylo_twins()
    ORIGIN = "itchyshin/GLLVModels.jl#810"
    fxp = "test/fixtures/cov_phylo_twins_p1.toml"
    tp = "test/test_cov_phylo_twins_p1.jl"
    fx = TOML.parsefile(joinpath(ROOT, fxp))
    fx["gllvmtmb_commit"] == P1_SHA || fail("cov-phylo twin fixture is not pinned at P1")
    (fx["converged"] === true && fx["pd_hessian"] === true) || fail("cov-phylo R fits not converged with a PD Hessian; not a valid twin")
    T = Int(fx["n_traits"])
    tips = String.(fx["tip_labels"]); sp = String.(fx["observation_species"]); newick = fx["newick"]
    Y = permutedims(reshape(Float64.(fx["Y"]), length(sp), T))
    phy = augmented_phy(newick; correlation = true)
    C = GMJ.sigma_phy_dense(phy)
    o = [findfirst(==(t), phy.leaf_names) for t in tips]
    A = Matrix{Float64}(C[o, o])
    (isapprox(sum(A), Float64(fx["A_sum"]); rtol = 1e-10) && isapprox(norm(A), Float64(fx["A_frobenius"]); rtol = 1e-10) &&
        maximum(abs.(A[1, :] .- Float64.(fx["A_first_row"]))) <= 1e-12) || fail("cov-phylo: A rebuilt from the tree is not the matrix R fitted")
    fits = Dict(
        "dep" => fit_phylo_latent_gllvm(Y, sp; species_levels = tips, d = T, tree = newick),
        "alias" => fit_phylo_latent_gllvm(Y, sp; species_levels = tips, d = 1, A = A, tip_labels = tips),
        "unique" => fit_phylo_latent_gllvm(Y, sp; species_levels = tips, d = 1, unique = true, tree = newick))
    fitv = fit_phylo_latent_gllvm(Y, sp; species_levels = tips, d = 1, vcv = A, tip_labels = tips)
    (fitv.parameters == fits["alias"].parameters && fitv.loglik == fits["alias"].loglik) ||
        fail("cov-phylo: Julia's A = and vcv = spellings give different fits")
    Float64(fx["alias"]["objective_vcv_spelling"]) == Float64(fx["alias"]["objective"]) ||
        fail("cov-phylo: R's A = and vcv = spellings give different objectives in the fixture")
    # Stationarity, not the optimiser's flag: the flag can read not converged at the objective's rounding
    # floor on some platforms (see the twin test header), so the same bounds as the test are required here.
    for k in ("dep", "alias", "unique")
        st = _cpr_stationarity(fits[k])
        (st.pd && fits[k].hessian_positive_definite && st.decrement <= 1e-9 && st.gmax <= 1e-4) ||
            fail("cov-phylo $k: Julia fit is not stationary (PD Hessian, Newton decrement <= 1e-9, max |gradient| <= 1e-4)")
    end
    bare = fit_phylo_latent_gllvm(Y, sp; species_levels = tips, d = 1, tree = newick)
    fits["unique"].loglik - bare.loglik > 1 || fail("cov-phylo FOLDED-UNIQUE: unique companion is inert")
    common = "Shared fixture: 120-tip coalescent tree (ape::rcoal, seed 20261005), 4 traits, 2 observations per species, Gaussian, drawn from (Lambda Lambda' + diag(s^2)) (x) A + 0.4^2 I with A the unit-height tip correlation; Y and the Newick string stored to 17 digits, A rebuilt in Julia from the tree and checked against the stored sum, norm and first row of R's A. R: gllvmTMB(..., trait = 'trait', unit = 'species', cluster = 'species', family = gaussian(), REML = FALSE), nlminb rel.tol 1e-10, every fit converged with a positive-definite Hessian. The fixed-parameter case evaluates Julia's objective (GLLVModels._precision_multivariate_nll, the fitter's own objective) at R's optimum opt\$par, mapped by name onto Julia's [beta; theta_rr; log_sd_unique; log_sd_eps] (both engines pack the loadings with the gllvmTMB.cpp layout), and compares it with R's objective there; it does not depend on either optimiser. Loadings are compared through Sigma_phy because a loading column's sign is not identified."
    rows = (
        ("dep", "COV-PHYLO-DEP", "PHYLO-DEP", 1,
         "R: value ~ 0 + trait + phylo_dep(0 + trait | species, tree = tree), which gllvmTMB rewrites to phylo_rr(d = n_traits, .dep = TRUE), the phylo_latent(d = T) engine path (full unstructured Sigma_phy (x) A, T(T+1)/2 = 10 loading parameters). Julia: fit_phylo_latent_gllvm(Y, species; d = 4, tree) from its default start. Julia's LBFGS stops at the objective's rounding floor with max |FD gradient| about 4.0e-5 on the log residual-SD coordinate (the ForwardDiff gradient of a dense AD-capable copy of the likelihood, matching the sparse objective to 8e-12, agrees, so that is not finite-difference noise), curvature about 1.6e3 and Newton decrement about 3e-12, so no descent step is resolvable. Julia's optimiser flag can report not converged at the rounding floor on some platforms (this fit reads converged = false against g_tol 1e-5 on macOS and Linux); the twin asserts stationarity instead: a positive-definite Hessian, Newton decrement g' H^-1 g / 2 <= 1e-9 and max |gradient| <= 1e-4 at the returned parameters. R's own optimum has max |AD gradient| 6.1e-4. ",
         "Sigma_rr", "Lambda_phy Lambda_phy' (4 x 4), the full unstructured phylogenetic trait covariance"),
        ("alias", "COV-PHYLO-A-ALIAS", "PHYLO-A-ALIAS", 2,
         "R: value ~ 0 + trait + phylo_latent(species, A = A), which gllvmTMB rewrites to phylo_rr(vcv = A) (the dense route with R's 1e-8 ridge); the vcv = A spelling gives the identical nlminb objective (asserted in the generator, recorded as objective_vcv_spelling). Julia: fit_phylo_latent_gllvm(Y, species; d = 1, A = A, tip_labels); Julia's vcv = A spelling gives the bitwise identical fit (asserted in the twin test and here), and A together with vcv is refused on both sides. ",
         "Sigma_rr", "Lambda_phy Lambda_phy' (4 x 4) of the rank-1 fit"),
        ("unique", "COV-PHYLO-FOLDED-UNIQUE", "PHYLO-FOLDED-UNIQUE", 3,
         "R: value ~ 0 + trait + phylo_latent(species, unique = TRUE, tree = tree), which gllvmTMB parses to phylo_rr(d = 1) plus the folded phylo_rr(.phylo_unique, .auto_unique) companion; at P1 that companion is the phylo_diag block of src/gllvmTMB.cpp (g_phy_diag[, t] ~ N(0, A) with the same Ainv_phy_rr / log_det_A_phy_rr as phylo_rr, scaled by exp(log_sd_phy_diag[t])), so the model is (Lambda Lambda' + diag(sd^2)) (x) A + sigma_eps^2 I. Julia: fit_phylo_latent_gllvm(Y, species; d = 1, unique = true, tree), mode :explicitunique, the same covariance with unique variance exp(2 * log_sd), so the model is the same and R's log_sd_phy_diag maps one to one onto Julia's coordinate (the fixed-parameter case is the direct evidence that the two likelihoods agree). Julia's optimiser flag can report not converged at the rounding floor on some platforms (this fit reads converged = true on macOS and converged = false on Linux CI); the twin asserts stationarity instead: a positive-definite Hessian, Newton decrement <= 1e-9 and max |gradient| <= 1e-4 at the returned parameters. The twin test also asserts the unique companion is not inert: the fit beats phylo_latent(d = 1) alone by more than 1 in logLik. ",
         "Sigma_total", "Lambda Lambda' + diag(sd_phy_diag^2) (4 x 4), the total phylogenetic trait covariance of the folded fit"),
    )
    out = Pair{String,Any}[]
    for (key, short, stem, nth, what, smat, sdesc) in rows
        r = fx[key]; fit = fits[key]
        src = cite(tp, "_cpt_fit_$(key)(d) = fit_phylo_latent_gllvm")
        note = what * common
        id = "P1-JULIA-$(short)"
        cs = Case[]
        push!(cs, mkcase("$id-LOGLIK", "maximised logLik", "$fxp [$key] loglik", "fit.loglik, fit as at $src",
            Float64(r["loglik"]), fit.loglik,
            test_tolerance(tp, "@test abs(fit.loglik - Float64(r[\"loglik\"]))"; nth = nth), note))
        push!(cs, mkcase("$id-OBJECTIVE-AT-R-OPTIMUM", "negative log-likelihood at R's optimum: R's objective (tmb_obj\$fn(opt\$par)) vs Julia's objective at the same parameters",
            "$fxp [$key] objective, par, par_names", "Julia objective at R's opt\$par mapped by name, fit as at $src",
            Float64(r["objective"]), _cpr_objective(fit)(_cpr_r_theta(r)),
            test_tolerance(tp, "@test abs(_cpt_cross(fit, r))"; nth = nth), note))
        push!(cs, mkcase("$id-INTERCEPTS", "trait intercepts (4 values)", "$fxp [$key] beta", "fit.beta, fit as at $src",
            Float64.(r["beta"]), fit.beta,
            test_tolerance(tp, "@test maximum(abs.(fit.beta .- Float64.(r[\"beta\"])))"; nth = nth), note))
        push!(cs, mkcase("$id-SIGMA-EPS", "shared residual sd (R exp(log_sigma_eps))", "$fxp [$key] sigma_eps", "sqrt(fit.residual_variance), fit as at $src",
            Float64(r["sigma_eps"]), sqrt(only(unique(fit.residual_variance))),
            test_tolerance(tp, "@test abs(sqrt(only(unique(fit.residual_variance))) - Float64(r[\"sigma_eps\"]))"; nth = nth), note))
        if key == "unique"
            push!(cs, mkcase("$id-SD-PHY-DIAG", "per-trait phylogenetic unique sd (R sd_phy_diag = exp(log_sd_phy_diag); Julia sqrt(phylo_unique_variance))",
                "$fxp [$key] sd_phy_diag", "sqrt.(fit.phylo_unique_variance), fit as at $src",
                Float64.(r["sd_phy_diag"]), sqrt.(fit.phylo_unique_variance),
                test_tolerance(tp, "@test maximum(abs.(sqrt.(fit.phylo_unique_variance)"), note))
        end
        push!(cs, mkcase("$id-SIGMA-PHY", sdesc, "$fxp [$key] $smat", "phylogenetic trait covariance of the fit as at $src",
            _cpr_mat(r[smat], T), _cpr_sigma_phy(fit),
            test_tolerance(tp, "@test maximum(abs.(_cpt_sigma_phy(fit)"; nth = nth), note))
        push!(out, "covariance-twins/$(stem).json" => Receipt(["covariance/$(short)"], ORIGIN, [fxp], [tp], NOT_A_FIXTURE_PAIR, cs))
    end
    return out
end

# =============================================================================================
# 13. c1-behaviour: behavioural receipts for the four C1 rows (itchyshin/GLLVModels.jl#684 item 2)
#     test/test_c1_behaviour_p1.jl; raw R side under test/fixtures/c1_behaviour_p1/
#       model-comparison/print.anova.gllvmTMB_multi   printed fields
#       select-lv/print.gllvmTMB_select_lv            printed fields (column labels, marker)
#       latent-scores/extract_latent_scores.default   refusal on an object with no method
#       model-comparison/update.gllvmTMB_multi        replay, data override, two refusals
# =============================================================================================
include(joinpath(ROOT, "test", "fixtures", "c1_behaviour_p1", "helpers.jl"))   # the c1b_* helpers the twin test includes

"""A receipt for the behavioural tier: a `behaviour` block, no `comparison` block."""
struct BehaviourReceipt
    source_ids::Vector{String}
    origin_pr::String
    fixtures::Vector{String}
    tests::Vector{String}
    what_this_is_not::String
    cases::Vector{Vector{Pair{String,Any}}}
end

const C1B_ORIGIN = "itchyshin/GLLVModels.jl#684 item 2"
const C1B_FIXTURE_DIR = "test/fixtures/c1_behaviour_p1"

function receipts_c1_behaviour()
    rec = c1b_r_record()
    rec["gllvmtmb_commit"] == P1_SHA || fail("c1 behaviour fixture is not pinned at P1")
    all(p -> p["deparse_identical"] === true, rec["provenance"]) || fail("c1 behaviour fixture: an installed R function differs from the pinned source")
    tp = "test/test_c1_behaviour_p1.jl"
    fixtures = ["$C1B_FIXTURE_DIR/r_c1_behaviour.toml", "$C1B_FIXTURE_DIR/r_anova_print.txt",
                "$C1B_FIXTURE_DIR/helpers.jl", "test/fixtures/gllvmtmb_anova_fixture.toml"]

    # print.anova.gllvmTMB_multi: the header line and the section headings, read from the raw text.
    r_txt = c1b_r_anova_print(rec)
    j_txt = c1b_julia_anova_print()
    r_fields, j_fields = c1b_header_fields(r_txt), c1b_header_fields(j_txt)
    r_heads, j_heads = c1b_section_headings(r_txt), c1b_section_headings(j_txt)
    function header_line(t)
        ls = split(t, '\n')
        return String(strip(ls[1 + findfirst(l -> !isempty(strip(l)), ls[2:end])]))
    end
    anova_sid = "model-comparison/print.anova.gllvmTMB_multi"
    anova_cases = [
        Pair{String,Any}["case_id" => "CORE070-C1-PRINT-ANOVA-FIELDS", "source_id" => anova_sid, "kind" => "printed_fields",
            "r_observed" => r_fields, "julia_observed" => j_fields,
            "r_source" => "$C1B_FIXTURE_DIR/r_anova_print.txt, header line (print.anova.gllvmTMB_multi at P1 on anova() of three nested Gaussian fits, d = 1, 2, 3)",
            "julia_source" => "show(io, MIME\"text/plain\"(), gllvm_anova(fits...; test = :chibar)) on Julia fits of the same data, header line, as produced by c1b_julia_anova_print in $C1B_FIXTURE_DIR/helpers.jl",
            "r_header_line" => header_line(r_txt), "julia_header_line" => header_line(j_txt),
            "note" => "The labels are the whitespace-separated tokens of the printed header line, in order. The numbers beneath them are not compared here; the numeric anova twin (model-comparison/anova.json) owns them."],
        Pair{String,Any}["case_id" => "CORE070-C1-PRINT-ANOVA-SECTIONS", "source_id" => anova_sid, "kind" => "printed_fields",
            "r_observed" => r_heads, "julia_observed" => j_heads,
            "r_source" => "$C1B_FIXTURE_DIR/r_anova_print.txt, lines that are one capitalised word and a colon",
            "julia_source" => "the same show(...) text, same rule, as produced by c1b_julia_anova_print in $C1B_FIXTURE_DIR/helpers.jl",
            "note" => "Both printers follow the table with a Notes: section when a row carries a note (here, the chi-bar-square rank steps). The title lines differ by engine name (R: gllvmTMB fits; Julia: GLLVModels.jl fits) and the note texts are worded for each package; neither is compared."],
    ]
    anova_not = "This compares the printed column labels and section headings only. It does not claim identical title text, identical note wording, identical number formatting or identical numbers; the numbers are the numeric anova twin's. R's print method takes a digits argument; the Julia show method has none, and that is not compared."

    # extract_latent_scores.default: the refusal on four objects with no method.
    r_recs = c1b_r_refusals(rec)
    j_recs, j_exc = c1b_julia_refusals()
    length(r_recs) == length(j_recs) || fail("refusal objects differ in number")
    refusal_sid = "latent-scores/extract_latent_scores.default"
    refusal_case = Pair{String,Any}["case_id" => "CORE070-C1-EXTRACT-LATENT-SCORES-DEFAULT-REFUSAL", "source_id" => refusal_sid,
        "kind" => "refusal",
        "r_observed" => c1b_refusal_labels(r_recs), "julia_observed" => c1b_refusal_labels(j_recs),
        "r_source" => "$C1B_FIXTURE_DIR/r_c1_behaviour.toml [[refusal]] (extract_latent_scores(x, level = \"unit\") at P1 on a character, an integer vector, a list and NULL)",
        "julia_source" => "GLLVModels.extract_latent_scores(x) on a String, a Vector{Int}, a Dict and nothing, as produced by c1b_julia_refusals in $C1B_FIXTURE_DIR/helpers.jl",
        "objects_tried" => Pair{String,Any}["r" => [r.object_class for r in r_recs], "julia" => [r.object_class for r in j_recs]],
        "r_condition_classes" => [String.(r["condition_classes"]) for r in rec["refusal"]],
        "julia_exception_types" => j_exc,
        "r_messages" => [r.message for r in r_recs], "julia_messages" => [r.message for r in j_recs],
        "note" => "The three labels are derived by c1b_refusal_labels from the raw records: whether the call signalled an error and returned nothing, whether the message names the offending class, whether it states the accepted inputs. Each is true of every object tried, on both engines. The exception class names differ (R: rlang_error from cli::cli_abort; Julia: ArgumentError) and are recorded here, not compared."]
    refusal_not = "This does not claim the engines raise the same exception class (rlang_error vs ArgumentError), the same message text, or the same behaviour for a class one engine does handle. R's .gllvmTMB_site_trait_sim and .gllvmTMB_va methods are excluded from the Julia twin by the P1 case map (PR #526). Julia's own MethodError for fit types with no getLV method is a different path from this fallback and is not measured here."

    # update.gllvmTMB_multi: R replays a temporal fit's saved call; Julia's update(::TemporalGaussianFit).
    r_upd = c1b_update_r_observation(rec)
    j_upd, j_upd_types = c1b_julia_update_observation(rec)
    r_ul, j_ul = c1b_update_labels(r_upd), c1b_update_labels(j_upd)
    update_sid = "model-comparison/update.gllvmTMB_multi"
    u = rec["update"]
    panel = "a $(length(u["value"]))-row temporal panel (4 series x 5 occasions x 3 traits; seed $(u["seed"]); the [update] table of $C1B_FIXTURE_DIR/r_c1_behaviour.toml)"
    r_fit = "gllvmTMB($(u["formula"]), unit = \"series\", family = gaussian()) at P1 on $panel"
    j_fit = "fit_temporal_gllvm(tbl; formula = @formula(value ~ 0 + trait), temporal = temporal_indep(:(0 + trait | series), :occasion), unit = :series) on the same panel, as produced by c1b_julia_update_observation in $C1B_FIXTURE_DIR/helpers.jl"
    update_cases = [
        Pair{String,Any}["case_id" => "CORE070-C1-UPDATE-REPLAY", "source_id" => update_sid, "kind" => "route",
            "r_observed" => r_ul.replay, "julia_observed" => j_ul.replay,
            "r_source" => "update(fit) on $r_fit; the refit's response and log-likelihood are the recorded [update.replay] values",
            "julia_source" => "update(fit) on the Julia fit: $j_fit",
            "r_loglik_original" => r_upd.original.loglik, "r_loglik_replay" => r_upd.replay.loglik,
            "julia_loglik_original" => j_upd.original.loglik, "julia_loglik_replay" => j_upd.replay.loglik,
            "note" => "The route is the replay of the saved call with nothing replaced. The label is true when a fit comes back whose response equals the original's (to 1e-12) and whose log-likelihood equals the original's (to 1e-6, the tolerance of R's own temporal update test). The two engines' log-likelihoods are recorded here; their agreement is the temporal numeric twins' claim, not this case's."],
        Pair{String,Any}["case_id" => "CORE070-C1-UPDATE-DATA-OVERRIDE", "source_id" => update_sid, "kind" => "route",
            "r_observed" => r_ul.override, "julia_observed" => j_ul.override,
            "r_source" => "update(fit, data = changed) on $r_fit; changed\$value = value + 0.01 * (1:60)",
            "julia_source" => "update(fit; data = changed) on the Julia fit: $j_fit",
            "r_loglik_override" => r_upd.override.loglik, "julia_loglik_override" => j_upd.override.loglik,
            "note" => "The route is a refit on the supplied table: the refit's response equals the supplied column (to 1e-12), differs from the original, and the log-likelihood moves by more than 1e-6."],
        Pair{String,Any}["case_id" => "CORE070-C1-UPDATE-UNNAMED-REFUSED", "source_id" => update_sid, "kind" => "refusal",
            "r_observed" => r_ul.unnamed, "julia_observed" => j_ul.unnamed,
            "r_source" => "update(fit, changed), an unnamed override, on $r_fit (the [update.unnamed] record)",
            "julia_source" => "update(fit, changed) on the Julia fit: $j_fit; every Julia override is a keyword",
            "r_condition_classes" => String.(u["unnamed"]["condition_classes"]), "julia_exception_type" => j_upd_types.unnamed,
            "r_message" => String(u["unnamed"]["message"]),
            "note" => "Both engines refuse and return no model. R refuses on purpose (cli_abort: named overrides only). Julia has no positional method, so the refusal is a MethodError, not a message written for this case. The condition types and messages are recorded, not compared."],
        Pair{String,Any}["case_id" => "CORE070-C1-UPDATE-NO-CALL-REFUSED", "source_id" => update_sid, "kind" => "refusal",
            "r_observed" => r_ul.nocall, "julia_observed" => j_ul.nocall,
            "r_source" => "update(fit) on an ordinary fit (latent(0 + trait | site, d = 1), no temporal term) at P1, which keeps no call, so update.gllvmTMB_multi falls to stats::update.default (the [update.nocall] record)",
            "julia_source" => "update(fit) on a GllvmFit from fit_gaussian_gllvm(Y; K = 1), using the same responses as a traits x units matrix in c1b_julia_update_observation ($C1B_FIXTURE_DIR/helpers.jl); the prior replay method requires a saved replay record",
            "r_condition_classes" => String.(u["nocall"]["condition_classes"]), "julia_exception_type" => j_upd_types.nocall,
            "r_message" => String(u["nocall"]["message"]), "julia_message" => j_upd.nocall.message,
            "note" => "Both engines refuse and return no model on a fit with no saved call. At P1, R's message comes from stats::update.default. Julia raises ArgumentError with the supported replay routes. The condition types and messages are recorded, not equated."],
    ]
    update_not = "This compares four behaviours of update() on one temporal panel and one ordinary fit. It does not claim identical condition types or messages. R's evaluate = FALSE (returns the rebuilt call), R's formula override through the saved call, R's 'does not retain a public call' refusal for a temporal fit with no call, and R's variational (gllvmTMB_va) replay have no Julia counterpart here and are not compared. Julia's update also takes keyword overrides (temporal, trait, structure, unit, unit_obs, g_tol, iterations) that R reaches through the call; only data is compared. The temporal numeric fits themselves are the temporal twins' claim."

    # print.gllvmTMB_select_lv: the column labels and the marker, read from the raw printed text.
    sl = rec["select_lv"]
    sl_fixtures = ["$C1B_FIXTURE_DIR/r_c1_behaviour.toml", "$C1B_FIXTURE_DIR/r_select_lv_print.txt",
                   "$C1B_FIXTURE_DIR/helpers.jl", "test/fixtures/select_lv_p1.toml", "test/fixtures/select_lv_p1_data.csv"]
    sl_fx = TOML.parsefile(joinpath(ROOT, "test/fixtures/select_lv_p1.toml"))
    sl_fx["data_sha256"] == sl["data_sha256"] || fail("select_lv print fixture was recorded on different data from test/fixtures/select_lv_p1.toml")
    r_sl_txt = c1b_r_select_lv_print(rec)
    j_sl_txt, _ = c1b_julia_select_lv_print()
    r_st, j_st = c1b_select_lv_table(r_sl_txt), c1b_select_lv_table(j_sl_txt)
    sel_sid = "select-lv/print.gllvmTMB_select_lv"
    findline("src/model_selection.jl", "function Base.show(io::IO, ::MIME\"text/plain\", sel::LVSelection)")   # the cited method exists
    j_show = "src/model_selection.jl, Base.show(::IO, ::MIME\"text/plain\", ::LVSelection)"
    r_sel_source = "select_lv(value ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE), data, unit = \"unit\", trait = \"trait\", d_max = 3, criterion = \"bic\"), on the data of test/fixtures/select_lv_p1_data.csv"
    j_sel_source = "show(io, MIME\"text/plain\"(), select_lv(Y; Kmax = 3, criterion = :bic, pd_hessian = true)) on the same data (the show method is $j_show), as produced by c1b_julia_select_lv_print in $C1B_FIXTURE_DIR/helpers.jl"
    select_cases = [
        Pair{String,Any}["case_id" => "CORE070-C1-PRINT-SELECT-LV-FIELDS", "source_id" => sel_sid, "kind" => "printed_fields",
            "r_observed" => r_st.labels, "julia_observed" => j_st.labels,
            "r_source" => "$C1B_FIXTURE_DIR/r_select_lv_print.txt, column header line (print.gllvmTMB_select_lv at P1, R/select-lv.R:349-369, on $r_sel_source)",
            "julia_source" => "$j_sel_source, column header line",
            "r_title_line" => r_st.title, "julia_title_line" => j_st.title,
            "r_header_line" => r_st.header, "julia_header_line" => j_st.header,
            "cell_columns" => r_st.labels, "r_cells" => r_st.rows, "julia_cells" => j_st.rows,
            "note" => "The labels are the whitespace-separated tokens of the printed column header line, in order; the first column (the marker) has an empty label and is the next case. The title lines are recorded here and are not compared: both name the criterion, and the rest of the wording differs by engine. The cells beneath the labels are the printed text of each rank, recorded for reference and not compared; the numeric select_lv twin (select-lv/select_lv) owns log-likelihood, AIC and BIC."],
        Pair{String,Any}["case_id" => "CORE070-C1-PRINT-SELECT-LV-MARKER", "source_id" => sel_sid, "kind" => "printed_fields",
            "r_observed" => c1b_select_lv_marker_labels(r_st), "julia_observed" => c1b_select_lv_marker_labels(j_st),
            "r_source" => "$C1B_FIXTURE_DIR/r_select_lv_print.txt, the marker column (position 2 of each row) of print.gllvmTMB_select_lv at P1 (R/select-lv.R:349-369) on $r_sel_source",
            "julia_source" => "$j_sel_source, the marker column",
            "r_marker_cells" => [string(c) for c in r_st.markers], "julia_marker_cells" => [string(c) for c in j_st.markers],
            "note" => "Two statements derived by c1b_select_lv_marker_labels from the printed table alone: how many rows carry a marker and with what character, and whether the marked row has the smallest value in the column of the criterion the title names. On this sweep every rank converged with a positive-definite Hessian, so the two engines' selection rules cannot differ; see what_this_is_not."],
    ]
    findline("src/model_selection.jl", "function _lv_pd_hessian(fit, Y, kw)")   # the cited functions exist
    findline("src/model_selection.jl", "ibest = argmin(crit)")
    j_pd = "src/model_selection.jl, _lv_pd_hessian"
    j_best = "src/model_selection.jl, select_lv, ibest = argmin(crit)"
    select_not = "This compares the eight printed column labels (d, npar, logLik, AIC, BIC, AICc, conv, pdHess, in order) and the marker convention only. It does not claim identical title text (R: 'gllvmTMB latent-rank selection (criterion = bic, selected d = 2)'; Julia: 'GLLVModels latent-dimension selection (criterion = bic, best K = 2)'), identical numbers, or the same notes after the table. The numbers are recorded for reference; the numeric select_lv twin owns them. Known differences recorded, not compared: R excludes a rank that did not converge, or whose Hessian is confirmed non-positive-definite, from the selection and still prints its row (R/select-lv.R:297-299, :324), while Julia keeps such a rank selectable (it drops a rank only when the fit failed, ran away, or fell below a smaller rank's log-likelihood) and marks the argmin of the criterion over the ranks it kept ($j_best), so the printed marker would differ on a sweep that contains such a rank; this sweep has none. Julia fills pdHess from confint's Wald flag, and only when select_lv is called with pd_hessian = true ($j_pd); R reads fit\$sd_report\$pdHess from TMB's sdreport() (R/select-lv.R:259), which is NA when sdreport() was skipped. R's 'Failed fits:' section and Julia's 'not used' and pdHess-hint lines are not compared."

    return [
        "model-comparison/update.json" => BehaviourReceipt([update_sid], C1B_ORIGIN, fixtures, [tp], update_not, update_cases),
        "model-comparison/print.anova.json" => BehaviourReceipt([anova_sid], C1B_ORIGIN, fixtures, [tp], anova_not, anova_cases),
        "latent-scores/extract_latent_scores.default.json" => BehaviourReceipt([refusal_sid], C1B_ORIGIN, fixtures, [tp], refusal_not, [refusal_case]),
        "select-lv/print.select_lv.json" => BehaviourReceipt([sel_sid], C1B_ORIGIN, sl_fixtures, [tp], select_not, select_cases),
    ]
end

function receipt_object(r::BehaviourReceipt)
    return Pair{String,Any}[
        "schema" => "true-parity-julia-behaviour-receipt/v1",
        "source_ids" => r.source_ids,
        "verdict" => "PASS",
        "evidence_kind" => "behaviour_observed_on_both_engines",
        "pin" => "P1",
        "reference_commit" => P1_SHA,
        "origin_pr" => r.origin_pr,
        "generator" => GENERATOR,
        "julia_version" => string(VERSION),
        "gllvmodels_commit" => gllvmodels_commit(),
        "source_fixtures" => [Pair{String,Any}["path" => p, "sha256" => sha_file(p)] for p in r.fixtures],
        "source_tests" => [Pair{String,Any}["path" => p, "sha256" => sha_file(p)] for p in r.tests],
        "what_this_is_not" => r.what_this_is_not,
        "behaviour" => Pair{String,Any}["pin" => "P1", "cases" => r.cases],
    ]
end

# ---------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------
function build(only::Vector{String} = String[])
    out = Pair{String,Any}[]
    for (name, f) in (("chibar", receipts_chibar), ("ordinal", receipts_ordinal),
            ("latent-scores", receipts_latent_scores), ("temporal", receipts_temporal),
            ("aghq", receipts_aghq), ("model-comparison", receipts_model_comparison),
            ("select-lv", receipts_select_lv), ("isdm", receipts_isdm),
            ("isdm-admission", receipts_isdm_admission),
            ("namespace-numeric", receipts_namespace_numeric),
            ("postfit-twins", receipts_postfit_twins),
            ("namespace-numeric-b", receipts_namespace_numeric_b),
            ("data-twins", receipts_data_twins),
            ("predict-offset-twin", receipts_predict_offset_twin),
            ("off-predict-twin", receipts_off_predict_twin),
            ("data-twins-2", receipts_data_twins_2),
            ("off-all-count", receipts_off_all_count),
            ("off-mixed", receipts_off_mixed),
            ("weights-twins", receipts_weights_twins),
            ("cov-phylo-twins", receipts_cov_phylo_twins),
            ("c1-behaviour", receipts_c1_behaviour))
        isempty(only) || name in only || continue
        t0 = time()
        append!(out, f())
        @info "built $name receipts" seconds = round(time() - t0; digits = 1)
    end
    return out
end

function compare_receipt(rel, new::Receipt)
    path = joinpath(ROOT, OUT_DIR, rel)
    isfile(path) || return ["missing file $rel"]
    old = jparse(read(path, String))
    probs = String[]
    obj = Dict(receipt_object(new))
    for k in ("schema", "source_ids", "evidence_kind", "pin", "reference_commit", "origin_pr", "generator", "source_fixtures", "source_tests", "what_this_is_not")
        jparse(jrender(obj[k])) == old[k] || push!(probs, "$rel: field $k differs from the committed receipt")
    end
    old["julia_version"] == string(VERSION) || @info "$rel: receipt was generated on Julia $(old["julia_version"]), this run is $VERSION (informational)"
    old["gllvmodels_commit"] == gllvmodels_commit() || @info "$rel: receipt names src commit $(old["gllvmodels_commit"][1:9]), current src commit is $(gllvmodels_commit()[1:9]) (informational)"
    oc = Dict(c["case_id"] => c for c in old["comparison"]["cases"])
    nc = Dict(String(c.fields[1].second) => Dict(c.fields) for c in new.cases)
    Set(keys(oc)) == Set(keys(nc)) || push!(probs, "$rel: case ids differ ($(sort(collect(symdiff(keys(oc), keys(nc))))))")
    for (id, n) in nc
        haskey(oc, id) || continue
        o = oc[id]
        ov, nv = asvec(o["julia_value"]), asvec(n["julia_value"])
        asvec(o["r_value"]) == asvec(n["r_value"]) || push!(probs, "$id: R value differs from the fixture")
        o["tolerance"] == n["tolerance"] || push!(probs, "$id: tolerance differs ($(o["tolerance"]) vs $(n["tolerance"]))")
        o["tolerance_source"] == n["tolerance_source"] || push!(probs, "$id: tolerance_source differs")
        length(ov) == length(nv) || (push!(probs, "$id: julia_value length differs"); continue)
        allow = CHECK_FRACTION * o["tolerance"] .+ CHECK_EPS_MULT * eps(Float64) .* max.(1.0, abs.(ov))
        worst = maximum(abs.(ov .- nv) ./ allow)
        worst <= 1 || push!(probs, "$id: recomputed Julia value moved by more than the strict allowance (max |Δ| / allowance = $(round(worst; sigdigits = 3)))")
        n["abs_diff"] <= n["tolerance"] || push!(probs, "$id: abs_diff now exceeds tolerance")
    end
    return probs
end

function compare_receipt(rel, new::BehaviourReceipt)
    path = joinpath(ROOT, OUT_DIR, rel)
    isfile(path) || return ["missing file $rel"]
    old = jparse(read(path, String))
    probs = String[]
    obj = Dict(receipt_object(new))
    # Behaviour labels are strings, so --check is exact: the whole receipt (labels, raw artefacts,
    # fixture and test hashes) must equal the committed one, except the two informational fields.
    for k in ("schema", "source_ids", "verdict", "evidence_kind", "pin", "reference_commit", "origin_pr", "generator",
              "source_fixtures", "source_tests", "what_this_is_not", "behaviour")
        jparse(jrender(obj[k])) == old[k] || push!(probs, "$rel: field $k differs from the committed receipt")
    end
    old["julia_version"] == string(VERSION) || @info "$rel: receipt was generated on Julia $(old["julia_version"]), this run is $VERSION (informational)"
    old["gllvmodels_commit"] == gllvmodels_commit() || @info "$rel: receipt names src commit $(old["gllvmodels_commit"][1:9]), current src commit is $(gllvmodels_commit()[1:9]) (informational)"
    return probs
end

function main(args)
    check = "--check" in args
    only = String[a[8:end] for a in args if startswith(a, "--only=")]   # e.g. --only=c1-behaviour
    t0 = time()
    receipts = try
        build(only)
    catch e
        e isa Fail || rethrow()
        println("FAIL ", e.msg)
        return 1
    end
    if check
        probs = String[]
        for (rel, r) in receipts
            append!(probs, compare_receipt(rel, r))
        end
        if isempty(probs)
            println("OK $(length(receipts)) Julia receipts reproduce within $(CHECK_FRACTION) x tolerance ($(round(time() - t0; digits = 1)) s, Julia $VERSION)")
            return 0
        end
        foreach(p -> println("STALE ", p), probs)
        return 1
    end
    for (rel, r) in receipts
        p = joinpath(ROOT, OUT_DIR, rel)
        mkpath(dirname(p))
        write(p, jrender(receipt_object(r)))
    end
    println("wrote $(length(receipts)) receipts under $OUT_DIR ($(round(time() - t0; digits = 1)) s, Julia $VERSION)")
    return 0
end

exit(main(ARGS))
