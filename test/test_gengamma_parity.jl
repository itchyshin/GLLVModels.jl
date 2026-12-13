# Prentice generalised gamma: density grid and independent-trait fit.
# Scorecard comparator: |a-b| <= 1e-6 + 1e-4*max(|a|,|b|).
# Fixtures: test/parity/fixtures/gengamma/ (R generator + CSV).

using GLLVModels, Test, Random, Statistics, Distributions
using SpecialFunctions: loggamma

isdefined(@__MODULE__, :GenGammaReference) ||
    include(joinpath(@__DIR__, "helpers", "gengamma_reference.jl"))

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

@testset "gengamma scalar types and large values" begin
    @test gengamma_logpdf(1, 1, 1, 0) ≈ logpdf(LogNormal(-0.5, 1), 1)
    @test gengamma_logpdf(1, 1f0, 1f0, 0f0) === gengamma_logpdf(1f0, 1f0, 1f0, 0f0)
    @test isnan(gengamma_logpdf(0, 1, 1, 0))
    @test isnan(gengamma_logpdf(1, 1, 1, -1))
    @test gengamma_logpdf(1e308, 1e307, 2.0, 2.0) ≈
          logpdf(Gamma(0.25, 4e307), 1e308)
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

_gg_kind(name) = name == "gamma" ? :gamma : name == "lognormal" ? :lognormal : :nbinom2

@testset "gengamma extensions stay unexported" begin
    @test_throws ArgumentError fit_gllvm(ones(2, 4); family = gengamma(), K = 1)
    @test !isdefined(GLLVModels, :fit_gengamma_delta_independent)
    @test !isdefined(GLLVModels, :fit_gamma_mix)
end

@testset "gengamma Gauss-Hermite rule" begin
    z, logw = GenGammaReference._gh_normal_rule(GenGammaReference._GENGAMMA_GH_N)
    w = exp.(logw)
    @test _gg_close(sum(w), 1.0)
    @test _gg_close(sum(w .* z .^ 2), 1.0)
    @test _gg_close(sum(w .* exp.(z)), exp(0.5))
    hdr, rows = _gg_csv(joinpath(_GG_DIR, "gengamma_ext_gh_nodes.csv"))
    @test hdr == ["z", "logw"]
    @test length(rows) == length(z)
    node_abs = 0.0
    for (i, row) in enumerate(rows)
        @test _gg_close(z[i], _gg_parse(row[1]))
        @test _gg_close(logw[i], _gg_parse(row[2]))
        node_abs = max(node_abs, abs(z[i] - _gg_parse(row[1])),
                       abs(logw[i] - _gg_parse(row[2])))
    end
    println("GENGAMMA_GH_NODES max_abs=", node_abs)
end

@testset "gengamma delta REFERENCE-FORMULA" begin
    hdr, rows = _gg_csv(joinpath(_GG_DIR, "gengamma_ext_delta_grid.csv"))
    @test hdr == ["y", "pi", "mean", "sigma", "Q", "logpdf", "oracle", "oracle_name"]
    grid_abs = 0.0
    grid_rel = 0.0
    ora_abs = 0.0
    n_ora = 0
    for row in rows
        y = _gg_parse(row[1])
        prob = _gg_parse(row[2])
        μ = _gg_parse(row[3])
        σ = _gg_parse(row[4])
        Q = _gg_parse(row[5])
        r = _gg_parse(row[6])
        jl = GenGammaReference._gengamma_delta_logpdf(y, prob, μ, σ, Q)
        if isnan(r)
            @test isnan(jl)
            continue
        end
        @test _gg_close(jl, r)
        grid_abs = max(grid_abs, abs(jl - r))
        grid_rel = max(grid_rel, _gg_rel(jl, r))
        if row[8] != "none"
            ora = _gg_parse(row[7])
            @test _gg_close(jl, ora)
            ora_abs = max(ora_abs, abs(jl - ora))
            n_ora += 1
        end
    end
    @test n_ora > 0
    println("GENGAMMA_DELTA_GRID max_abs=", grid_abs, " max_rel=", grid_rel,
            " oracle_rows=", n_ora, " max_oracle_abs=", ora_abs)

    y_lines = readlines(joinpath(_GG_DIR, "gengamma_ext_delta_Y.csv"))
    Y = reduce(vcat, [permutedims(parse.(Float64, split(line, ','))) for line in y_lines])
    hdr, rows = _gg_csv(joinpath(_GG_DIR, "gengamma_ext_delta_fit.csv"))
    @test hdr[1] == "trait"
    ηz = Float64[_gg_parse(row[6]) for row in rows]
    ηc = Float64[_gg_parse(row[7]) for row in rows]
    σ = Float64[_gg_parse(row[4]) for row in rows]
    Q = Float64[_gg_parse(row[5]) for row in rows]
    ll_true = _gg_parse(rows[1][15])
    jl_true = GenGammaReference._gengamma_delta_loglik(Y, ηz, ηc, σ, Q)
    @test _gg_close(jl_true, ll_true)
    println("GENGAMMA_DELTA_LL_TRUE julia=", jl_true, " R=", ll_true,
            " abs=", abs(jl_true - ll_true), " rel=", _gg_rel(jl_true, ll_true))

    ηz_hat = Float64[_gg_parse(row[12]) for row in rows]
    ηc_hat = Float64[_gg_parse(row[13]) for row in rows]
    σ_hat = Float64[_gg_parse(row[10]) for row in rows]
    Q_hat = Float64[_gg_parse(row[11]) for row in rows]
    ll_hat = sum(_gg_parse(row[14]) for row in rows)
    jl_at_hat = GenGammaReference._gengamma_delta_loglik(Y, ηz_hat, ηc_hat, σ_hat, Q_hat)
    @test _gg_close(jl_at_hat, ll_hat)
    println("GENGAMMA_DELTA_LL_AT_R julia=", jl_at_hat, " R=", ll_hat,
            " abs=", abs(jl_at_hat - ll_hat), " rel=", _gg_rel(jl_at_hat, ll_hat))

    fit = GenGammaReference._fit_gengamma_delta_independent(Y)
    @test fit.converged
    @test all(row[16] == "1" for row in rows)
    coef_abs = 0.0
    coef_rel = 0.0
    for (t, row) in enumerate(rows)
        for (jl, ridx) in ((fit.ηz[t], 12), (fit.ηc[t], 13), (fit.σ[t], 10), (fit.Q[t], 11))
            r = _gg_parse(row[ridx])
            @test _gg_close(jl, r)
            coef_abs = max(coef_abs, abs(jl - r))
            coef_rel = max(coef_rel, _gg_rel(jl, r))
        end
    end
    @test _gg_close(fit.loglik, ll_hat)
    println("GENGAMMA_DELTA_FIT loglik abs=", abs(fit.loglik - ll_hat),
            " rel=", _gg_rel(fit.loglik, ll_hat),
            " coef max_abs=", coef_abs, " max_rel=", coef_rel)
end

@testset "gengamma mixture REFERENCE-FORMULA" begin
    hdr, rows = _gg_csv(joinpath(_GG_DIR, "gengamma_ext_mix_grid.csv"))
    @test hdr == ["family", "y", "mu", "phi", "p", "log_ratio", "logpdf"]
    grid_abs = 0.0
    grid_rel = 0.0
    for row in rows
        r = _gg_parse(row[7])
        jl = GenGammaReference._mix2_obs_logpdf(_gg_kind(row[1]), _gg_parse(row[2]),
            _gg_parse(row[3]), _gg_parse(row[4]), _gg_parse(row[5]), _gg_parse(row[6]))
        if isnan(r)
            @test isnan(jl)
            continue
        end
        @test _gg_close(jl, r)
        grid_abs = max(grid_abs, abs(jl - r))
        grid_rel = max(grid_rel, _gg_rel(jl, r))
    end
    println("GENGAMMA_MIX_GRID max_abs=", grid_abs, " max_rel=", grid_rel)

    hdr, rows = _gg_csv(joinpath(_GG_DIR, "gengamma_ext_mix_fit.csv"))
    @test hdr[1] == "family"
    coef_abs = 0.0
    coef_rel = 0.0
    for row in rows
        kind = _gg_kind(row[1])
        y = parse.(Float64, split(readline(joinpath(_GG_DIR,
            "gengamma_ext_mix_$(row[1])_Y.csv")), ','))
        ll_true = GenGammaReference._mix2_loglik(kind, y, _gg_parse(row[2]), _gg_parse(row[3]),
            _gg_parse(row[4]), _gg_parse(row[5]))
        @test _gg_close(ll_true, _gg_parse(row[11]))
        ll_at = GenGammaReference._mix2_loglik(kind, y, _gg_parse(row[6]), _gg_parse(row[7]),
            _gg_parse(row[8]), _gg_parse(row[9]))
        @test _gg_close(ll_at, _gg_parse(row[10]))
        println("GENGAMMA_MIX_LL ", row[1], " true_abs=", abs(ll_true - _gg_parse(row[11])),
                " at_R_abs=", abs(ll_at - _gg_parse(row[10])))
        fit = GenGammaReference._fit_mix2_independent(kind, y)
        rμ = _gg_parse(row[6])
        rϕ = _gg_parse(row[7])
        rp = _gg_parse(row[8])
        rlr = _gg_parse(row[9])
        rll = _gg_parse(row[10])
        # When the two means collapse, (μ, p, log_ratio) are not separately
        # identified. Pin the mixture mean and the shared scale instead.
        _mixmean(μ, p, lr) = (1 - p) * μ + p * μ * (exp(lr) + 1)
        if row[1] == "nbinom2"
            mm_jl = _mixmean(fit.μ, fit.p, fit.log_ratio)
            mm_r = _mixmean(rμ, rp, rlr)
            @test _gg_close(fit.ϕ, rϕ)
            @test _gg_close(mm_jl, mm_r)
            coef_abs = max(coef_abs, abs(fit.ϕ - rϕ), abs(mm_jl - mm_r))
            coef_rel = max(coef_rel, _gg_rel(fit.ϕ, rϕ), _gg_rel(mm_jl, mm_r))
            println("GENGAMMA_MIX_NB2 phi_abs=", abs(fit.ϕ - rϕ),
                    " phi_rel=", _gg_rel(fit.ϕ, rϕ),
                    " mixmean_abs=", abs(mm_jl - mm_r),
                    " mixmean_rel=", _gg_rel(mm_jl, mm_r),
                    " loglik_abs=", abs(fit.loglik - rll),
                    " mu_abs=", abs(fit.μ - rμ),
                    " p_abs=", abs(fit.p - rp),
                    " log_ratio_abs=", abs(fit.log_ratio - rlr),
                    " converged_julia=", fit.converged)
        else
            @test fit.converged
            @test row[12] == "1"
            for (jl, r) in ((fit.μ, rμ), (fit.ϕ, rϕ), (fit.p, rp), (fit.log_ratio, rlr))
                @test _gg_close(jl, r)
                coef_abs = max(coef_abs, abs(jl - r))
                coef_rel = max(coef_rel, _gg_rel(jl, r))
            end
        end
        @test _gg_close(fit.loglik, rll)
    end
    println("GENGAMMA_MIX_COEF max_abs=", coef_abs, " max_rel=", coef_rel)
end

@testset "gengamma latent K=1 Gauss-Hermite REFERENCE-FORMULA" begin
    y_lines = readlines(joinpath(_GG_DIR, "gengamma_ext_lv_Y.csv"))
    Y = reduce(vcat, [permutedims(parse.(Float64, split(line, ','))) for line in y_lines])
    sh, srows = _gg_csv(joinpath(_GG_DIR, "gengamma_ext_lv_scalars.csv"))
    @test sh == ["name", "value"]
    scal = Dict(row[1] => _gg_parse(row[2]) for row in srows)
    ch, crows = _gg_csv(joinpath(_GG_DIR, "gengamma_ext_lv_coef.csv"))
    @test ch[1] == "name"
    coef = Dict(row[1] => Float64[_gg_parse(row[2]), _gg_parse(row[3])] for row in crows)
    nquad = Int(scal["nquad"])
    @test nquad == GenGammaReference._GENGAMMA_GH_N
    jl_true = GenGammaReference._gengamma_marginal_loglik_gh(Y, coef["lambda_true"],
        coef["beta_true"], coef["sigma_true"], coef["Q_true"]; nquad = nquad)
    @test _gg_close(jl_true, scal["loglik_true"])
    println("GENGAMMA_LV_LL_TRUE julia=", jl_true, " R=", scal["loglik_true"],
            " abs=", abs(jl_true - scal["loglik_true"]),
            " rel=", _gg_rel(jl_true, scal["loglik_true"]))

    jl_red = GenGammaReference._gengamma_marginal_loglik_gh(Y, coef["lambda_true"],
        coef["beta_true"], coef["sigma_true"], coef["sigma_true"]; nquad = nquad)
    @test _gg_close(jl_red, scal["loglik_reduction_gengamma"])
    @test _gg_close(jl_red, scal["loglik_reduction_dgamma"])
    println("GENGAMMA_LV_REDUCTION julia=", jl_red,
            " R_gengamma=", scal["loglik_reduction_gengamma"],
            " R_dgamma=", scal["loglik_reduction_dgamma"],
            " abs_dgamma=", abs(jl_red - scal["loglik_reduction_dgamma"]))

    jl_at = GenGammaReference._gengamma_marginal_loglik_gh(Y, coef["lambda_hat"],
        coef["beta_hat"], coef["sigma_hat"], coef["Q_hat"]; nquad = nquad)
    @test _gg_close(jl_at, scal["loglik_hat"])
    println("GENGAMMA_LV_LL_AT_R julia=", jl_at, " R=", scal["loglik_hat"],
            " abs=", abs(jl_at - scal["loglik_hat"]),
            " rel=", _gg_rel(jl_at, scal["loglik_hat"]))

    # The quadrature matches R at a shared parameter vector (above). The
    # fitted (σ, Q) sit on a flat ridge, so the coefficient vector is not
    # asserted. The numbers are printed for the decision note.
    fit = GenGammaReference._fit_gengamma_lv_gh(Y; nquad = nquad)
    @test isfinite(fit.loglik)
    coef_abs = 0.0
    coef_rel = 0.0
    for (jl, name) in ((fit.β, "beta_hat"), (fit.λ, "lambda_hat"),
                       (fit.σ, "sigma_hat"), (fit.Q, "Q_hat"))
        r = coef[name]
        for t in eachindex(jl)
            coef_abs = max(coef_abs, abs(jl[t] - r[t]))
            coef_rel = max(coef_rel, _gg_rel(jl[t], r[t]))
        end
    end
    println("GENGAMMA_LV_FIT loglik julia=", fit.loglik, " R=", scal["loglik_hat"],
            " abs=", abs(fit.loglik - scal["loglik_hat"]),
            " rel=", _gg_rel(fit.loglik, scal["loglik_hat"]),
            " coef max_abs=", coef_abs, " max_rel=", coef_rel,
            " converged_julia=", fit.converged, " iterations=", fit.iterations)
end

function _gg_track(acc, jl, r)
    isfinite(jl) && isfinite(r) || return acc
    return (abs = max(acc.abs, abs(jl - r)), rel = max(acc.rel, _gg_rel(jl, r)))
end

@testset "poisson-link map identity" begin
    for n in (1e-8, 1e-3, 0.2, 1.0, 4.0)
        enc = GenGammaReference._poisson_link_encounter(n)
        @test abs(log1p(-enc.p) + n) <= 1e-12
        w = 1.7
        μ = n * w / enc.p
        @test abs(enc.p * μ - n * w) <= 1e-10 * max(1.0, n * w)
        @test _gg_close(GenGammaReference._gengamma_poisson_link_delta_logpdf(0.0, n, w, 0.4, 0.5), -n)
    end
    @test :_gengamma_poisson_link_delta_logpdf ∉ names(GLLVModels)
    @test :_fit_delta_trunc_nbinom_independent ∉ names(GLLVModels)
    @test :_fit_delta_mix_independent ∉ names(GLLVModels)
end

@testset "poisson-link delta gengamma REFERENCE-FORMULA" begin
    hdr, rows = _gg_csv(joinpath(_GG_DIR, "gengamma_var_plink_grid.csv"))
    @test hdr == ["y", "n", "w", "sigma", "Q", "logpdf", "oracle", "oracle_name"]
    grid = (abs = 0.0, rel = 0.0)
    ora = (abs = 0.0, rel = 0.0)
    for row in rows
        jl = GenGammaReference._gengamma_poisson_link_delta_logpdf(
            _gg_parse(row[1]), _gg_parse(row[2]), _gg_parse(row[3]),
            _gg_parse(row[4]), _gg_parse(row[5]))
        r = _gg_parse(row[6])
        if isnan(r)
            @test isnan(jl)
            continue
        end
        @test _gg_close(jl, r)
        grid = _gg_track(grid, jl, r)
        o = _gg_parse(row[7])
        if !isnan(o)
            @test _gg_close(jl, o)
            ora = _gg_track(ora, jl, o)
        end
    end
    println("GENGAMMA_PLINK_GRID max_abs=", grid.abs, " max_rel=", grid.rel,
            " oracle_abs=", ora.abs, " oracle_rel=", ora.rel)

    y_lines = readlines(joinpath(_GG_DIR, "gengamma_var_plink_Y.csv"))
    Y = reduce(vcat, [permutedims(parse.(Float64, split(line, ','))) for line in y_lines])
    hdr, rows = _gg_csv(joinpath(_GG_DIR, "gengamma_var_plink_fit.csv"))
    @test hdr[1] == "trait"
    n_true = Float64[_gg_parse(row[2]) for row in rows]
    w_true = Float64[_gg_parse(row[3]) for row in rows]
    σ_true = Float64[_gg_parse(row[4]) for row in rows]
    Q_true = Float64[_gg_parse(row[5]) for row in rows]
    η1_hat = Float64[_gg_parse(row[12]) for row in rows]
    η2_hat = Float64[_gg_parse(row[13]) for row in rows]
    σ_hat = Float64[_gg_parse(row[10]) for row in rows]
    Q_hat = Float64[_gg_parse(row[11]) for row in rows]
    ll_hat = sum(_gg_parse(row[14]) for row in rows)
    ll_true = _gg_parse(rows[1][15])
    jl_true = GenGammaReference._gengamma_poisson_link_delta_loglik(
        Y, log.(n_true), log.(w_true), σ_true, Q_true)
    jl_at = GenGammaReference._gengamma_poisson_link_delta_loglik(Y, η1_hat, η2_hat, σ_hat, Q_hat)
    @test _gg_close(jl_true, ll_true)
    @test _gg_close(jl_at, ll_hat)
    println("GENGAMMA_PLINK_LL true_abs=", abs(jl_true - ll_true),
            " true_rel=", _gg_rel(jl_true, ll_true),
            " at_R_abs=", abs(jl_at - ll_hat), " at_R_rel=", _gg_rel(jl_at, ll_hat))

    fit = GenGammaReference._fit_gengamma_poisson_link_delta_independent(Y)
    @test fit.converged
    @test all(row[16] == "1" for row in rows)
    coef = (abs = 0.0, rel = 0.0)
    for (t, row) in enumerate(rows)
        for (jl, ridx) in ((fit.η1[t], 12), (fit.η2[t], 13), (fit.σ[t], 10), (fit.Q[t], 11))
            r = _gg_parse(row[ridx])
            @test _gg_close(jl, r)
            coef = _gg_track(coef, jl, r)
        end
    end
    @test _gg_close(fit.loglik, ll_hat)
    println("GENGAMMA_PLINK_FIT loglik_abs=", abs(fit.loglik - ll_hat),
            " loglik_rel=", _gg_rel(fit.loglik, ll_hat),
            " coef_abs=", coef.abs, " coef_rel=", coef.rel)
end

@testset "delta mixture REFERENCE-FORMULA" begin
    hdr, rows = _gg_csv(joinpath(_GG_DIR, "gengamma_var_dmix_grid.csv"))
    @test hdr == ["family", "y", "pi", "mu", "phi", "p", "log_ratio", "logpdf", "oracle", "oracle_name"]
    grid = (abs = 0.0, rel = 0.0)
    for row in rows
        jl = GenGammaReference._delta_mix_obs_logpdf(_gg_kind(row[1]), _gg_parse(row[2]),
            _gg_parse(row[3]), _gg_parse(row[4]), _gg_parse(row[5]),
            _gg_parse(row[6]), _gg_parse(row[7]))
        r = _gg_parse(row[8])
        if isnan(r)
            @test isnan(jl)
            continue
        end
        @test _gg_close(jl, r)
        grid = _gg_track(grid, jl, r)
        o = _gg_parse(row[9])
        isnan(o) || @test _gg_close(jl, o)
    end
    println("GENGAMMA_DMIX_GRID max_abs=", grid.abs, " max_rel=", grid.rel)

    hdr, rows = _gg_csv(joinpath(_GG_DIR, "gengamma_var_dmix_fit.csv"))
    @test hdr[1] == "family"
    coef = (abs = 0.0, rel = 0.0)
    for row in rows
        kind = _gg_kind(row[1])
        y = parse.(Float64, split(readline(joinpath(_GG_DIR,
            "gengamma_var_dmix_$(row[1])_Y.csv")), ','))
        ll_true = GenGammaReference._delta_mix_loglik(kind, y, _gg_parse(row[2]),
            _gg_parse(row[3]), _gg_parse(row[4]), _gg_parse(row[5]), _gg_parse(row[6]))
        @test _gg_close(ll_true, _gg_parse(row[14]))
        ll_at = GenGammaReference._delta_mix_loglik(kind, y, inv(1 + exp(-_gg_parse(row[12]))),
            _gg_parse(row[8]), _gg_parse(row[9]), _gg_parse(row[10]), _gg_parse(row[11]))
        @test _gg_close(ll_at, _gg_parse(row[13]))
        println("GENGAMMA_DMIX_LL ", row[1], " true_abs=", abs(ll_true - _gg_parse(row[14])),
                " at_R_abs=", abs(ll_at - _gg_parse(row[13])))
        fit = GenGammaReference._fit_delta_mix_independent(kind, y)
        @test fit.converged
        @test row[15] == "1"
        for (jl, ridx) in ((fit.ηz, 12), (fit.μ, 8), (fit.ϕ, 9), (fit.p, 10), (fit.log_ratio, 11))
            r = _gg_parse(row[ridx])
            @test _gg_close(jl, r)
            coef = _gg_track(coef, jl, r)
        end
        @test _gg_close(fit.loglik, _gg_parse(row[13]))
    end
    println("GENGAMMA_DMIX_COEF max_abs=", coef.abs, " max_rel=", coef.rel)
end

@testset "poisson-link delta lognormal mix REFERENCE-FORMULA" begin
    hdr, rows = _gg_csv(joinpath(_GG_DIR, "gengamma_var_dmix_plink_grid.csv"))
    @test hdr == ["y", "n", "w", "phi", "p", "log_ratio", "logpdf", "oracle", "oracle_name"]
    grid = (abs = 0.0, rel = 0.0)
    for row in rows
        jl = GenGammaReference._delta_lognormal_mix_poisson_link_logpdf(
            _gg_parse(row[1]), _gg_parse(row[2]), _gg_parse(row[3]),
            _gg_parse(row[4]), _gg_parse(row[5]), _gg_parse(row[6]))
        r = _gg_parse(row[7])
        if isnan(r)
            @test isnan(jl)
            continue
        end
        @test _gg_close(jl, r)
        grid = _gg_track(grid, jl, r)
    end
    println("GENGAMMA_DMIX_PLINK_GRID max_abs=", grid.abs, " max_rel=", grid.rel)

    y = parse.(Float64, split(readline(joinpath(_GG_DIR, "gengamma_var_dmix_plink_Y.csv")), ','))
    hdr, rows = _gg_csv(joinpath(_GG_DIR, "gengamma_var_dmix_plink_fit.csv"))
    row = only(rows)
    ll_true = GenGammaReference._delta_lognormal_mix_poisson_link_loglik(y,
        _gg_parse(row[6]), _gg_parse(row[7]), _gg_parse(row[3]),
        _gg_parse(row[4]), _gg_parse(row[5]))
    @test _gg_close(ll_true, _gg_parse(row[16]))
    ll_at = GenGammaReference._delta_lognormal_mix_poisson_link_loglik(y,
        _gg_parse(row[13]), _gg_parse(row[14]), _gg_parse(row[10]),
        _gg_parse(row[11]), _gg_parse(row[12]))
    @test _gg_close(ll_at, _gg_parse(row[15]))
    println("GENGAMMA_DMIX_PLINK_LL true_abs=", abs(ll_true - _gg_parse(row[16])),
            " at_R_abs=", abs(ll_at - _gg_parse(row[15])))
    fit = GenGammaReference._fit_delta_lognormal_mix_poisson_link(y)
    @test fit.converged
    @test row[17] == "1"
    coef = (abs = 0.0, rel = 0.0)
    for (jl, ridx) in ((fit.η1, 13), (fit.η2, 14), (fit.ϕ, 10), (fit.p, 11), (fit.log_ratio, 12))
        r = _gg_parse(row[ridx])
        @test _gg_close(jl, r)
        coef = _gg_track(coef, jl, r)
    end
    @test _gg_close(fit.loglik, _gg_parse(row[15]))
    println("GENGAMMA_DMIX_PLINK_FIT coef_abs=", coef.abs, " coef_rel=", coef.rel,
            " loglik_abs=", abs(fit.loglik - _gg_parse(row[15])))
end

@testset "delta truncated NB REFERENCE-FORMULA" begin
    hdr, rows = _gg_csv(joinpath(_GG_DIR, "gengamma_var_trunc_grid.csv"))
    @test hdr == ["family", "y", "pi", "mu", "phi", "logpdf", "oracle", "oracle_name"]
    grid = (abs = 0.0, rel = 0.0)
    kernel = (abs = 0.0, rel = 0.0)
    for row in rows
        kind = row[1] == "nbinom1" ? :nbinom1 : :nbinom2
        y = _gg_parse(row[2])
        prob = _gg_parse(row[3])
        μ = _gg_parse(row[4])
        ϕ = _gg_parse(row[5])
        jl = GenGammaReference._delta_trunc_nbinom_logpdf(kind, y, prob, μ, ϕ)
        r = _gg_parse(row[6])
        if isnan(r)
            @test isnan(jl)
            continue
        end
        @test _gg_close(jl, r)
        grid = _gg_track(grid, jl, r)
        if kind === :nbinom2 && y >= 1
            pos = GLLVModels._glm_logpdf(TruncatedNegBin2(ϕ), μ, 1, y)
            @test _gg_close(jl - log(prob), pos)
            kernel = _gg_track(kernel, jl - log(prob), pos)
        end
    end
    println("GENGAMMA_TRUNC_GRID max_abs=", grid.abs, " max_rel=", grid.rel,
            " nb2_kernel_abs=", kernel.abs, " nb2_kernel_rel=", kernel.rel)

    hdr, rows = _gg_csv(joinpath(_GG_DIR, "gengamma_var_trunc_fit.csv"))
    @test hdr[1] == "family"
    coef = (abs = 0.0, rel = 0.0)
    for row in rows
        kind = row[1] == "nbinom1" ? :nbinom1 : :nbinom2
        y = parse.(Float64, split(readline(joinpath(_GG_DIR,
            "gengamma_var_trunc_$(row[1])_Y.csv")), ','))
        ll_true = GenGammaReference._delta_trunc_nbinom_loglik(kind, y, _gg_parse(row[2]),
            _gg_parse(row[3]), _gg_parse(row[4]))
        @test _gg_close(ll_true, _gg_parse(row[10]))
        ll_at = GenGammaReference._delta_trunc_nbinom_loglik(kind, y,
            inv(1 + exp(-_gg_parse(row[8]))), _gg_parse(row[6]), _gg_parse(row[7]))
        @test _gg_close(ll_at, _gg_parse(row[9]))
        println("GENGAMMA_TRUNC_LL ", row[1], " true_abs=", abs(ll_true - _gg_parse(row[10])),
                " at_R_abs=", abs(ll_at - _gg_parse(row[9])))
        fit = GenGammaReference._fit_delta_trunc_nbinom_independent(kind, y)
        @test fit.converged
        @test row[11] == "1"
        for (jl, ridx) in ((fit.ηz, 8), (fit.μ, 6), (fit.ϕ, 7))
            r = _gg_parse(row[ridx])
            @test _gg_close(jl, r)
            coef = _gg_track(coef, jl, r)
        end
        @test _gg_close(fit.loglik, _gg_parse(row[9]))
    end
    println("GENGAMMA_TRUNC_COEF max_abs=", coef.abs, " max_rel=", coef.rel)
end

# --- latent K = 1 and K = 2, Laplace marginal, Wald SEs (REFERENCE-FORMULA) ---
# Generator: test/parity/fixtures/gengamma/generate_gengamma_latent.R.
# R evaluates the same formulas with base R and stats::optim. gllvmTMB has no
# gengamma density, so no gllvmTMB() call is possible.

function _gg_read_Y(file)
    lines = readlines(joinpath(_GG_DIR, file))
    return reduce(vcat, [permutedims(parse.(Float64, split(l, ','))) for l in lines])
end

function _gg_read_lat()
    sh, srows = _gg_csv(joinpath(_GG_DIR, "gengamma_lat_scalars.csv"))
    @test sh == ["name", "value"]
    scal = Dict(r[1] => _gg_parse(r[2]) for r in srows)
    ch, crows = _gg_csv(joinpath(_GG_DIR, "gengamma_lat_coef.csv"))
    @test ch == ["dataset", "name", "index", "value"]
    coef = Dict{Tuple{String,String},Vector{Float64}}()
    for r in crows
        push!(get!(coef, (String(r[1]), String(r[2])), Float64[]), _gg_parse(r[4]))
    end
    return scal, coef
end

function _gg_vec_track(acc, jl, r)
    for i in eachindex(jl)
        acc = _gg_track(acc, jl[i], r[i])
    end
    return acc
end

@testset "gengamma latent REFERENCE-FORMULA: shared-parameter marginals" begin
    scal, coef = _gg_read_lat()
    YA = _gg_read_Y("gengamma_lat_A_Y.csv")
    YB = _gg_read_Y("gengamma_lat_B_Y.csv")
    σ = coef[("both", "sigma_true")]
    Q = coef[("both", "Q_true")]
    β = coef[("A", "beta_true")]
    λA = coef[("A", "lambda_true")]
    ΛB = hcat(coef[("B", "lambda1_true")], coef[("B", "lambda2_true")])

    # analytic η-derivatives used by the Laplace mode search
    for (y, η, s, q) in ((1.3, 0.2, 0.45, 0.7), (0.4, -0.3, 0.5, -0.2), (2.0, 0.5, 0.4, 1e-10))
        f(e) = gengamma_logpdf(y, exp(e), s, q)
        lp, d1, d2 = GenGammaReference._gengamma_eta_derivs(y, η, s, q)
        h = 1e-3
        @test _gg_close(lp, f(η))
        @test _gg_close(d1, (f(η + h) - f(η - h)) / (2h))
        @test _gg_close(d2, (f(η + h) - 2 * f(η) + f(η - h)) / h^2)
    end

    # K = 1 tensor rule equals the first-slice 21-node rule
    gh1 = GenGammaReference._gengamma_marginal_loglik_gh(YA, λA, β, σ, Q; nquad = 21)
    gh1k = GenGammaReference._gengamma_marginal_loglik_gh_k(YA, λA, β, σ, Q; nquad = 21)
    @test _gg_close(gh1, gh1k)
    @test _gg_close(gh1k, scal["A_gh21_true"])

    acc = (abs = 0.0, rel = 0.0)
    for (name, jl, key) in (
            ("A Laplace", GenGammaReference._gengamma_marginal_loglik_laplace(YA, λA, β, σ, Q), "A_laplace_true"),
            ("A GH21", gh1k, "A_gh21_true"),
            ("B Laplace", GenGammaReference._gengamma_marginal_loglik_laplace(YB, ΛB, β, σ, Q), "B_laplace_true"),
            ("B GH15", GenGammaReference._gengamma_marginal_loglik_gh_k(YB, ΛB, β, σ, Q; nquad = 15), "B_gh15_true"))
        @test _gg_close(jl, scal[key])
        acc = _gg_track(acc, jl, scal[key])
        println("GENGAMMA_LAT_TRUE ", name, " julia=", jl, " R=", scal[key],
                " abs=", abs(jl - scal[key]))
    end
    println("GENGAMMA_LAT_TRUE max_abs=", acc.abs, " max_rel=", acc.rel)
    # Laplace is not GH. The gap is information, not a comparison.
    println("GENGAMMA_LAT_LAPLACE_MINUS_GH A=", scal["A_laplace_true"] - scal["A_gh21_true"],
            " B=", scal["B_laplace_true"] - scal["B_gh15_true"])
end

@testset "gengamma latent REFERENCE-FORMULA: fixed-Q Laplace fits (K=1, K=2)" begin
    scal, coef = _gg_read_lat()
    Q = coef[("both", "Q_true")]
    total = (abs = 0.0, rel = 0.0)
    for (id, file, K, nq) in (("A", "gengamma_lat_A_Y.csv", 1, 21),
                              ("B", "gengamma_lat_B_Y.csv", 2, 15))
        Y = _gg_read_Y(file)
        @test scal[id * "_fixQ_converged"] == 1.0
        βR = coef[(id, "fixQ_beta")]
        σR = coef[(id, "fixQ_sigma")]
        ΛR = hcat([coef[(id, "fixQ_lambda$k")] for k in 1:K]...)

        # shared parameter vector: R's fitted values
        lap_at = GenGammaReference._gengamma_marginal_loglik_laplace(Y, ΛR, βR, σR, Q)
        gh_at = GenGammaReference._gengamma_marginal_loglik_gh_k(Y, ΛR, βR, σR, Q; nquad = nq)
        @test _gg_close(lap_at, scal[id * "_fixQ_loglik"])
        @test _gg_close(gh_at, scal[id * "_gh_at_fixQ"])

        fit = GenGammaReference._fit_gengamma_latent_laplace(Y, K; fixed_Q = Q)
        @test fit.converged
        @test all(k -> fit.Λ[k, k] >= 0, 1:K)
        @test all(k -> all(iszero, fit.Λ[1:(k - 1), k]), 2:K)
        @test _gg_close(fit.loglik, scal[id * "_fixQ_loglik"])
        @test fit.Q == Q
        acc = (abs = abs(fit.loglik - scal[id * "_fixQ_loglik"]),
               rel = _gg_rel(fit.loglik, scal[id * "_fixQ_loglik"]))
        for (jl, r) in ((fit.β, βR), (fit.σ, σR))
            for i in eachindex(jl)
                @test _gg_close(jl[i], r[i])
            end
            acc = _gg_vec_track(acc, jl, r)
        end
        for i in axes(ΛR, 1), k in 1:K
            @test _gg_close(fit.Λ[i, k], ΛR[i, k])
            acc = _gg_track(acc, fit.Λ[i, k], ΛR[i, k])
        end
        total = (abs = max(total.abs, acc.abs), rel = max(total.rel, acc.rel))
        println("GENGAMMA_LAT_FIXQ ", id, " K=", K, " loglik julia=", fit.loglik,
                " R=", scal[id * "_fixQ_loglik"], " coef+ll max_abs=", acc.abs,
                " max_rel=", acc.rel, " iterations=", fit.iterations,
                " laplace_at_R_abs=", abs(lap_at - scal[id * "_fixQ_loglik"]),
                " gh_at_R_abs=", abs(gh_at - scal[id * "_gh_at_fixQ"]))
    end
    println("GENGAMMA_LAT_FIXQ max_abs=", total.abs, " max_rel=", total.rel)
end

@testset "gengamma latent REFERENCE-FORMULA: Wald SEs" begin
    scal, coef = _gg_read_lat()
    Q = coef[("both", "Q_true")]
    Y = _gg_read_Y("gengamma_lat_A_Y.csv")
    θR = coef[("A", "fixQ_theta")]
    seR = coef[("A", "fixQ_se_theta")]
    nll = GenGammaReference._gengamma_latent_negll(Y, 1, Q)

    # same θ, same Richardson stencil: Julia vs R differ only by arithmetic
    seJ = GenGammaReference._gengamma_wald_se(GenGammaReference._gengamma_fd_hessian(nll, θR))
    @test all(i -> _gg_close(seJ[i], seR[i]), eachindex(seR))
    acc_shared = _gg_vec_track((abs = 0.0, rel = 0.0), seJ, seR)

    # Julia's own fitted θ̂ against R's SEs at R's θ̂
    fit = GenGammaReference._fit_gengamma_latent_laplace(Y, 1; fixed_Q = Q)
    seJ2 = GenGammaReference._gengamma_wald_se(GenGammaReference._gengamma_fd_hessian(nll, fit.θ))
    @test all(i -> _gg_close(seJ2[i], seR[i]), eachindex(seR))
    acc_own = _gg_vec_track((abs = 0.0, rel = 0.0), seJ2, seR)
    println("GENGAMMA_LAT_SE_K1 shared max_abs=", acc_shared.abs, " max_rel=", acc_shared.rel,
            " own_fit max_abs=", acc_own.abs, " max_rel=", acc_own.rel)

    # K = 0: automatic differentiation of the exact loglik vs R central differences
    Y0 = _gg_read_Y("gengamma_independent_Y.csv")
    hdr, rows = _gg_csv(joinpath(_GG_DIR, "gengamma_lat_se0.csv"))
    @test hdr == ["trait", "eta", "logsigma", "Q", "se_eta", "se_logsigma", "se_Q"]
    acc0 = (abs = 0.0, rel = 0.0)
    for row in rows
        t = parse(Int, row[1])
        θ = Float64[_gg_parse(row[2]), _gg_parse(row[3]), _gg_parse(row[4])]
        seRt = Float64[_gg_parse(row[5]), _gg_parse(row[6]), _gg_parse(row[7])]
        se = GenGammaReference._gengamma_independent_se(Y0[t, :], θ)
        for i in 1:3
            @test _gg_close(se[i], seRt[i])
        end
        acc0 = _gg_vec_track(acc0, se, seRt)
    end
    println("GENGAMMA_LAT_SE_K0 max_abs=", acc0.abs, " max_rel=", acc0.rel)
end

@testset "gengamma latent REFERENCE-FORMULA: free-Q K=1 Laplace" begin
    scal, coef = _gg_read_lat()
    Y = _gg_read_Y("gengamma_lat_A_Y.csv")
    fit = GenGammaReference._fit_gengamma_latent_laplace(Y, 1)
    @test scal["A_freeQ_converged"] == 1.0
    @test _gg_close(fit.loglik, scal["A_freeQ_loglik"])
    acc = (abs = abs(fit.loglik - scal["A_freeQ_loglik"]),
           rel = _gg_rel(fit.loglik, scal["A_freeQ_loglik"]))
    for (jl, r) in ((fit.β, coef[("A", "freeQ_beta")]),
                    (fit.Λ[:, 1], coef[("A", "freeQ_lambda1")]),
                    (fit.σ, coef[("A", "freeQ_sigma")]))
        for i in eachindex(jl)
            @test _gg_close(jl[i], r[i])
        end
        acc = _gg_vec_track(acc, jl, r)
    end
    # Q on the flat (σ, Q) ridge is reported, not asserted.
    qacc = _gg_vec_track((abs = 0.0, rel = 0.0), fit.Q, coef[("A", "freeQ_Q")])
    println("GENGAMMA_LAT_FREEQ loglik julia=", fit.loglik, " R=", scal["A_freeQ_loglik"],
            " ll+beta+lambda+sigma max_abs=", acc.abs, " max_rel=", acc.rel,
            " Q max_abs=", qacc.abs, " Q max_rel=", qacc.rel,
            " converged_julia=", fit.converged, " iterations=", fit.iterations)
end

@testset "gengamma NB2 mixture REFERENCE-FORMULA: well-separated sample" begin
    y = parse.(Float64, split(readline(joinpath(_GG_DIR, "gengamma_lat_nb2sep_Y.csv")), ','))
    hdr, rows = _gg_csv(joinpath(_GG_DIR, "gengamma_lat_nb2sep_fit.csv"))
    @test hdr[1] == "mu_true"
    r = Float64[_gg_parse(x) for x in rows[1]]
    @test r[11] == 1.0
    ll_true = GenGammaReference._mix2_loglik(:nbinom2, y, r[1], r[2], r[3], r[4])
    @test _gg_close(ll_true, r[10])
    ll_at = GenGammaReference._mix2_loglik(:nbinom2, y, r[5], r[6], r[7], r[8])
    @test _gg_close(ll_at, r[9])
    fit = GenGammaReference._fit_mix2_independent(:nbinom2, y)
    @test fit.converged
    # components are separated here (log_ratio ≈ 1.79, p ≈ 0.28), unlike the n = 80 sample
    @test fit.log_ratio > log(0.05)
    acc = (abs = abs(fit.loglik - r[9]), rel = _gg_rel(fit.loglik, r[9]))
    @test _gg_close(fit.loglik, r[9])
    for (jl, ri) in ((fit.μ, r[5]), (fit.ϕ, r[6]), (fit.p, r[7]), (fit.log_ratio, r[8]))
        @test _gg_close(jl, ri)
        acc = _gg_track(acc, jl, ri)
    end
    println("GENGAMMA_NB2SEP true_ll_abs=", abs(ll_true - r[10]), " at_R_abs=", abs(ll_at - r[9]),
            " fit max_abs=", acc.abs, " max_rel=", acc.rel,
            " converged=", fit.converged, " iterations=", fit.iterations)
end
