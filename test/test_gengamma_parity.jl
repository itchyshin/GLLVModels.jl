# Prentice generalised gamma: density grid and independent-trait fit.
# Scorecard comparator: |a-b| <= 1e-6 + 1e-4*max(|a|,|b|).
# Fixtures: test/parity/fixtures/gengamma/ (R generator + CSV).

using GLLVModels, Test, Random, Statistics, Distributions
using SpecialFunctions: loggamma

const _GG_ABS = 1e-6
const _GG_REL = 1e-4

_gg_close(a, b) = abs(a - b) <= _GG_ABS + _GG_REL * max(abs(a), abs(b))

function _gg_rel(a, b)
    den = max(abs(a), abs(b))
    den == 0 ? 0.0 : abs(a - b) / den
end

function _gg_parse(s::AbstractString)
    s == "NA" && return missing
    s == "NaN" && return NaN
    return parse(Float64, s)
end

function _gg_csv(path)
    lines = readlines(path)
    hdr = split(lines[1], ',')
    rows = [split(line, ',') for line in lines[2:end] if !isempty(line)]
    return hdr, rows
end

const _GG_DIR = joinpath(@__DIR__, "parity", "fixtures", "gengamma")

@testset "gengamma constructor" begin
    fam = gengamma()
    @test fam isa GenGamma
    @test fam.link isa LogLink
    @test gengamma("log").link isa LogLink
    @test gengamma("identity").link isa IdentityLink
    @test gengamma("inverse").link isa InverseLink
    @test gengamma(IdentityLink()).link isa IdentityLink
    @test sprint(show, fam) == "gengamma(link = LogLink())"
    @test_throws ArgumentError gengamma("logit")
    @test_throws ArgumentError gengamma(LogitLink())
    @test GLLVModels.default_link(fam) isa LogLink
end

@testset "gengamma closed forms" begin
    # Q = σ is Gamma(shape = 1/σ², scale = μ σ²).
    for (μ, σ, y) in ((2.0, 0.5, 1.3), (0.4, 1.1, 0.2), (8.0, 0.35, 6.0))
        jl = gengamma_logpdf(y, μ, σ, σ)
        ora = logpdf(Gamma(1 / σ^2, μ * σ^2), y)
        @test _gg_close(jl, ora)
    end
    # Q = 0 is the lognormal limit, mean fixed.
    for (μ, σ, y) in ((2.0, 0.4, 1.5), (0.7, 0.9, 0.3))
        jl = gengamma_logpdf(y, μ, σ, 0.0)
        ora = logpdf(LogNormal(log(μ) - σ^2 / 2, σ), y)
        @test _gg_close(jl, ora)
    end
    @test isnan(gengamma_logpdf(1.0, 2.0, 0.5, -3.0)) # 1 + σ Q < 0
    @test isnan(gengamma_logpdf(0.0, 2.0, 0.5, 0.5))
    @test isnan(gengamma_logpdf(-1.0, 2.0, 0.5, 0.5))
end

@testset "gengamma R density grid" begin
    hdr, rows = _gg_csv(joinpath(_GG_DIR, "gengamma_logpdf_grid.csv"))
    @test hdr == ["y", "mean", "sigma", "Q", "logpdf", "oracle", "oracle_name"]
    max_abs = 0.0
    max_rel = 0.0
    max_oracle_abs = 0.0
    n_oracle = 0
    for row in rows
        y = _gg_parse(row[1])
        μ = _gg_parse(row[2])
        σ = _gg_parse(row[3])
        Q = _gg_parse(row[4])
        r = _gg_parse(row[5])
        ora = _gg_parse(row[6])
        name = row[7]
        jl = gengamma_logpdf(y, μ, σ, Q)
        if isnan(r)
            @test isnan(jl)
            continue
        end
        @test _gg_close(jl, r)
        max_abs = max(max_abs, abs(jl - r))
        max_rel = max(max_rel, _gg_rel(jl, r))
        if name != "none"
            @test !ismissing(ora)
            @test _gg_close(jl, ora)
            max_oracle_abs = max(max_oracle_abs, abs(jl - ora))
            n_oracle += 1
        end
    end
    @test n_oracle > 0
    println("GENGAMMA_GRID max_abs=", max_abs, " max_rel=", max_rel,
            " oracle_rows=", n_oracle, " max_oracle_abs=", max_oracle_abs)
end

@testset "gengamma independent-trait R fit" begin
    y_lines = readlines(joinpath(_GG_DIR, "gengamma_independent_Y.csv"))
    Y = reduce(vcat, [permutedims(parse.(Float64, split(line, ','))) for line in y_lines])
    hdr, rows = _gg_csv(joinpath(_GG_DIR, "gengamma_independent_fit.csv"))
    @test hdr[1] == "trait"
    ll_true = _gg_parse(rows[1][11])
    η = Float64[_gg_parse(row[5]) for row in rows]
    σ = Float64[_gg_parse(row[3]) for row in rows]
    Q = Float64[_gg_parse(row[4]) for row in rows]
    jl_true = gengamma_independent_loglik(Y, η, σ, Q; link = LogLink())
    @test _gg_close(jl_true, ll_true)
    println("GENGAMMA_LL_TRUE julia=", jl_true, " R=", ll_true,
            " abs=", abs(jl_true - ll_true), " rel=", _gg_rel(jl_true, ll_true))

    fit = fit_gengamma_independent(Y; link = LogLink())
    @test fit isa GenGammaFit
    @test fit.converged
    max_abs = abs(fit.loglik - sum(_gg_parse(row[10]) for row in rows))
    max_rel = _gg_rel(fit.loglik, sum(_gg_parse(row[10]) for row in rows))
    println("GENGAMMA_FIT loglik julia=", fit.loglik,
            " R=", sum(_gg_parse(row[10]) for row in rows),
            " abs=", max_abs, " rel=", max_rel)
    @test _gg_close(fit.loglik, sum(_gg_parse(row[10]) for row in rows))
    coef_abs = 0.0
    coef_rel = 0.0
    for (t, row) in enumerate(rows)
        for (jl, ridx) in ((fit.β[t], 9), (fit.σ[t], 7), (fit.Q[t], 8), (exp(fit.β[t]), 6))
            r = _gg_parse(row[ridx])
            @test _gg_close(jl, r)
            coef_abs = max(coef_abs, abs(jl - r))
            coef_rel = max(coef_rel, _gg_rel(jl, r))
        end
    end
    println("GENGAMMA_COEF max_abs=", coef_abs, " max_rel=", coef_rel)
end

@testset "gengamma link invariance and guards" begin
    rng = Random.Xoshiro(20261206)
    y = rand(rng, Gamma(4.0, 0.4), 1, 30) # shape, scale; mean = 1.6
    fl = fit_gengamma_independent(y; link = LogLink())
    fi = fit_gengamma_independent(y; link = InverseLink())
    fid = fit_gengamma_independent(y; link = IdentityLink())
    @test fl.converged && fi.converged && fid.converged
    @test _gg_close(exp(fl.β[1]), fi.β[1] == 0 ? Inf : inv(fi.β[1]))
    @test _gg_close(exp(fl.β[1]), fid.β[1])
    @test _gg_close(fl.σ[1], fi.σ[1])
    @test _gg_close(fl.Q[1], fi.Q[1])
    @test _gg_close(fl.loglik, fi.loglik)
    @test _gg_close(fl.loglik, fid.loglik)
    @test_throws ArgumentError fit_gengamma_independent(y; link = LogitLink())
    @test_throws ArgumentError fit_gengamma_independent([0.0 1.0; 1.0 1.0])
    @test_throws ArgumentError fit_gengamma_independent([1.0 missing; 1.0 1.0])
    @test_throws ArgumentError fit_gllvm(y; family = gengamma(), K = 0)
end

@testset "gengamma independent recovery" begin
    # One interior cell, away from the Q = σ gamma boundary and from Q = 0.
    # Not the scorecard comparator: a single-sample recovery check.
    rng = Random.Xoshiro(11)
    μ, σ, Q = 2.0, 0.4, 1.2
    k = 1 / Q^2
    location = log(μ) - loggamma(k + σ / Q) + loggamma(k) + log(k) * (σ / Q)
    u = rand(rng, Gamma(k, 1 / k), 600)
    y = reshape(exp(location) .* u .^ (σ / Q), 1, :)
    fit = fit_gengamma_independent(y)
    @test fit.converged
    @test abs(exp(fit.β[1]) - μ) < 0.15
    @test abs(fit.σ[1] - σ) < 0.08
    @test abs(fit.Q[1] - Q) < 0.25
    truth = gengamma_independent_loglik(y, log(μ), σ, Q)
    @test fit.loglik >= truth - 1e-6
end
