# `reml = true` for `fit_temporal_gllvm` (issue #2172). The dense side writes out the covariance of
# the observed rows and the restricted log-likelihood, and shares no code with src/.
# Standalone, in an environment with the test dependencies:
#   julia --project=<env> test/auto/test_gaussian_reml_temporal.jl
using Test, GLLVModels, LinearAlgebra, Statistics
using Random: randperm
using StableRNGs

const _RT = GLLVModels
const _RT_BAR = :(0 + trait | series)
const _RT_F = @formula(value ~ 0 + trait)

# ---- data ---------------------------------------------------------------------------------

# Long data: S series, T occasions, p traits, `reps` measurements of each. An AR1 (or OU, with
# uneven times) process per series with loadings, plus variation per trait; optionally an effect of
# the series, of the measurement and of a group that cuts across series.
function _rt_data(seed; S = 8, T = 7, p = 3, reps = 1, φ = 0.7, rate = nothing, shared = 0.0,
        own = 1.0, unit = 0.0, obs = 0.0, group = 0.0, σ = 0.5)
    rng = StableRNG(seed)
    times = rate === nothing ? [collect(1.0:T) for _ in 1:S] :
        [cumsum(0.3 .+ 2 .* rand(rng, T)) for _ in 1:S]
    λ = [1.0, 0.7, -0.6, 0.5][1:p]
    a = zeros(p, T, S)
    for s in 1:S, t in 1:T
        r = t == 1 ? 0.0 : rate === nothing ? φ^1 : exp(-rate * (times[s][t] - times[s][t - 1]))
        new = shared .* λ .* randn(rng) .+ own .* randn(rng, p)
        a[:, t, s] .= t == 1 ? new : r .* a[:, t - 1, s] .+ sqrt(1 - r^2) .* new
    end
    B = unit .* randn(rng, p, S)
    G = group .* randn(rng, 5)
    rows = [(s, t, r, j) for s in 1:S for t in 1:T for r in 1:reps for j in 1:p]
    E = obs .* randn(rng, p, reps, T, S)
    value = [j + a[j, t, s] + B[j, s] + E[j, r, t, s] + G[mod1(s + 2t + r, 5)] + σ * randn(rng)
             for (s, t, r, j) in rows]
    return (series = ["s$(lpad(x[1], 2, '0'))" for x in rows], occ = [times[x[1]][x[2]] for x in rows],
        rep = [x[3] for x in rows], trait = ["t$(x[4])" for x in rows],
        obs = ["o$(x[1])_$(x[2])_$(x[3])" for x in rows],
        g = ["g$(mod1(x[1] + 2x[2] + x[3], 5))" for x in rows], value = value)
end

# ---- dense side ---------------------------------------------------------------------------

# One term of the dense model: rows with equal `key` share it, with correlation `cor(i, j)`.
# `kind` says how its trait covariance is parameterised: :diag, :lower (K columns) or :re.
_rt_part(key, kind; K = 0, cor = (i, j) -> 1.0) = (; key, kind, K, cor)

_rt_size(c, p) = c.kind === :diag ? p : c.kind === :re ? 1 : sum(p - k + 1 for k in 1:c.K)
function _rt_S(c, b, p)
    c.kind === :diag && return Matrix(Diagonal(b .^ 2))
    c.kind === :re && return fill(b[1]^2, p, p)
    L = zeros(p, c.K)
    i = 0
    for k in 1:c.K, t in k:p
        L[t, k] = b[i += 1]
    end
    return L * L'
end

# Restricted log-likelihood of the rows `keep` of the long data. `x` holds ρ, the parameters of
# each part, and log σ unless σ is fixed. The first part is the temporal one (a second :lower or
# :diag part with the temporal correlation, for latent with unique, is marked by `cor`).
function _rt_dense(x, data, parts, structure, X, keep; σ = nothing)
    p = length(unique(data.trait))
    trait = [findfirst(==(t), sort(unique(data.trait))) for t in data.trait]
    ρ = structure === :ar1 ? tanh(x[1]) : exp(x[1])
    n = length(data.value)
    V = zeros(n, n)
    o = 1
    for c in parts
        S = _rt_S(c, x[(o + 1):(o + _rt_size(c, p))], p)
        o += _rt_size(c, p)
        temporal = c.kind !== :re && c.key === data.series && c.cor === nothing
        for i in 1:n, j in 1:n
            c.key[i] == c.key[j] || continue
            k = 1.0
            if temporal
                gap = abs(data.occ[i] - data.occ[j])
                k = structure === :ar1 ? (gap == 0 ? 1.0 : ρ^Int(gap)) : exp(-ρ * gap)
            end
            V[i, j] += k * S[trait[i], trait[j]]
        end
    end
    s = σ === nothing ? exp(x[o + 1]) : σ
    V = Symmetric(V[keep, keep] + s^2 * I)
    y, X = Float64.(data.value[keep]), X[keep, :]
    F = cholesky(V; check = false)
    issuccess(F) || return (ll = -Inf, β = zeros(size(X, 2)), cov_β = zeros(0, 0))
    XVX = Symmetric(X' * (F \ X))
    β = XVX \ (X' * (F \ y))
    r = y - X * β
    ll = -((length(y) - size(X, 2)) * log(2π) + logdet(F) + logdet(XVX) + dot(r, F \ r)) / 2
    return (; ll, β, cov_β = inv(XVX))
end

_rt_chol(S, K) = (F = _rt_pivotless(S); [F[t, k] for k in 1:K for t in k:size(S, 1)])
# Lower-trapezoidal factor of a positive semidefinite S.
function _rt_pivotless(S)
    p = size(S, 1)
    L = zeros(p, p)
    for k in 1:p
        d = S[k, k] - sum(abs2, L[k, 1:(k - 1)]; init = 0.0)
        d > 1e-10 * max(1, S[k, k]) || continue
        L[k, k] = sqrt(d)
        for t in (k + 1):p
            L[t, k] = (S[t, k] - dot(L[t, 1:(k - 1)], L[k, 1:(k - 1)])) / L[k, k]
        end
    end
    return L
end

# The dense parts of a fitted temporal model and the fitted parameters, from the terms of the fit.
function _rt_parts(f, data; mode, unique_, tiers)
    parts, x = Any[], Float64[atanh_or_log(f)]
    p = length(f.row_names[1])
    function add(name, key, kind, K; temporal = false)
        k = findfirst(==(name), f.term_names)
        cor = temporal ? nothing : (i, j) -> 1.0
        if kind === :re
            push!(parts, _rt_part(key, :re; cor)); push!(x, sqrt(f.Σ[k][1, 1]))
        elseif kind === :latent
            push!(parts, _rt_part(key, :lower; K, cor)); append!(x, _rt_chol(f.Λ[k] * f.Λ[k]', K))
        elseif kind === :dep
            push!(parts, _rt_part(key, :lower; K = p, cor)); append!(x, _rt_chol(f.Σ[k], p))
        else
            push!(parts, _rt_part(key, :diag; cor)); append!(x, sqrt.(f.ψ²[k]))
        end
    end
    if mode === :latent
        add(:temporal, data.series, :latent, 1; temporal = true)
        unique_ && add(:temporal, data.series, :indep, 0; temporal = true)
    else
        add(:temporal, data.series, mode, 0; temporal = true)
    end
    for (name, key, kind, K, uq) in tiers
        if kind === :latent
            add(name, key, :latent, K)
            uq && add(name, key, :indep, 0)
        else
            add(name, key, kind, K)
        end
    end
    f.sigma_fixed || push!(x, log(f.sigma_eps))
    return parts, x
end
atanh_or_log(f) = f.relation.parameter === :phi ? atanh(f.relation.value) : log(f.relation.value)

function _rt_hessian(g, x; h = 2e-4)
    n = length(x)
    H = zeros(n, n)
    e(i) = [j == i ? h * max(1, abs(x[i])) : 0.0 for j in 1:n]
    for i in 1:n, j in i:n
        a, b = e(i), e(j)
        H[i, j] = H[j, i] = (g(x + a + b) - g(x + a - b) - g(x - a + b) + g(x - a - b)) /
            (4 * a[i] * b[j])
    end
    return H
end

# The fit reproduces the dense value and means, nothing nearby is higher, and with `se = true`
# the standard errors are those of the dense joint Hessian.
function _rt_check(f, data; mode, unique_ = false, tiers = (), structure = :ar1, se = false,
        X = Float64[t == u for t in data.trait, u in sort(unique(data.trait))])
    keep = findall(!ismissing, data.value)
    parts, x = _rt_parts(f, data; mode, unique_, tiers)
    σ = f.sigma_fixed ? f.sigma_eps : nothing
    dense(v) = _rt_dense(v, data, parts, structure, X, keep; σ)
    d = dense(x)
    @test f.reml_loglik ≈ d.ll atol = 1e-6
    @test f.β ≈ d.β rtol = 1e-6
    @test f.nobs == length(keep)
    rng = StableRNG(11)
    best = maximum(dense(x .+ step .* randn(rng, length(x)) .* max.(abs.(x), 0.3)).ll
        for step in (1e-1, 1e-2, 1e-3) for _ in 1:30)
    @test best <= f.reml_loglik + 1e-5
    se || return
    H = -_rt_hessian(v -> dense(v).ll, x)
    cov = inv(Symmetric(H))
    v = f.relation.value
    @test f.relation.se ≈ (structure === :ar1 ? 1 - v^2 : v) * sqrt(cov[1, 1]) rtol = 2e-2
    # the temporal covariance, by the delta method
    p = length(f.row_names[1])
    n1 = sum(_rt_size(c, p) for c in parts[1:(mode === :latent && unique_ ? 2 : 1)])
    function S1(z)
        S, o = zeros(p, p), 1
        for c in parts[1:(mode === :latent && unique_ ? 2 : 1)]
            S += _rt_S(c, z[(o + 1):(o + _rt_size(c, p))], p)
            o += _rt_size(c, p)
        end
        return S
    end
    J = zeros(p^2, length(x))
    for i in 2:(n1 + 1)
        h = [j == i ? 1e-6 : 0.0 for j in eachindex(x)]
        J[:, i] = vec(S1(x + h) - S1(x - h)) ./ 2e-6
    end
    se_S = reshape(sqrt.(max.(diag(J * cov * J'), 0)), p, p)
    ok = .!isnan.(f.se_Σ[1])
    @test f.se_Σ[1][ok] ≈ se_S[ok] rtol = 2e-2
    # β also carries the uncertainty of ρ
    dθ = -(H[2:end, 2:end] \ H[2:end, 1])
    move(s) = dense(vcat(x[1] + s, x[2:end] + s * dθ)).β
    slope = (move(1e-4) - move(-1e-4)) ./ 2e-4
    @test f.vcov_β ≈ d.cov_β + cov[1, 1] * slope * slope' rtol = 2e-2
    return
end

_rt_term(mode; kw...) = mode === :indep ? temporal_indep(_RT_BAR, :occ; kw...) :
    mode === :dep ? temporal_dep(_RT_BAR, :occ; kw...) : temporal_latent(_RT_BAR, :occ; kw...)
_rt_fit(data, mode; process = :ar1, unique_ = false, replicate = nothing, kw...) =
    fit_temporal_gllvm(data; formula = _RT_F, reml = true, temporal = mode === :latent ?
        _rt_term(mode; structure = process, unique = unique_, replicate) :
        _rt_term(mode; structure = process, replicate), kw...)

@testset "Gaussian REML, time series" begin
    @testset "modes and structures" begin
        for structure in (:ar1, :ou)
            rate = structure === :ou ? 0.4 : nothing
            data = _rt_data(3; rate)
            f = _rt_fit(data, :indep; process = structure)
            @test f isa _RT.GaussianREMLTermsFit
            @test f.model === :temporal && f.term_names == [:temporal]
            @test f.status === :interior && f.converged
            @test f.relation.parameter === (structure === :ar1 ? :phi : :ou_rate)
            @test f.npar == 3 + 3 + 1 + 1
            _rt_check(f, data; mode = :indep, structure, se = true)
            g = _rt_fit(data, :indep; process = structure, algorithm = :lbfgs)
            @test g.algorithm === :lbfgs
            @test g.reml_loglik ≈ f.reml_loglik atol = 1e-5
            d = _rt_fit(data, :dep; process = structure)
            _rt_check(d, data; mode = :dep, structure, se = d.status === :interior)
            data = _rt_data(4; rate, shared = 1.0, own = 0.6)
            l = _rt_fit(data, :latent; process = structure)
            @test size(l.Λ[1]) == (3, 1)
            _rt_check(l, data; mode = :latent, structure, se = l.status === :interior)
            u = _rt_fit(data, :latent; process = structure, unique_ = true)
            @test u.converged || u.status === :boundary
            _rt_check(u, data; mode = :latent, unique_ = true, structure,
                se = u.status === :interior)
        end
    end

    @testset "sigma_eps fixed by the per-row rule, all terms together" begin
        data = _rt_data(8; reps = 2, unit = 0.8, obs = 0.5, group = 0.6, σ = 0.2)
        str = [:(latent(0 + trait | series, d = 1)), :(indep(0 + trait | obs)), :(1 | g)]
        f = _rt_fit(data, :indep; replicate = :rep, structure = str, unit_obs = :obs)
        @test f.term_names == [:temporal, :unit, :unit_obs, :re_int]
        @test f.sigma_fixed && f.sigma_eps ≈ 1e-3 * std(data.value)
        tiers = ((:unit, data.series, :latent, 1, true), (:unit_obs, data.obs, :indep, 0, false),
            (:re_int, data.g, :re, 0, false))
        _rt_check(f, data; mode = :indep, tiers, se = f.status === :interior)
        @test f.row_names[4] == ["(Intercept)"]
        @test extract_Sigma(f; level = :re_int).Sigma == f.Σ[4]
        @test extract_Sigma(f; level = :unit, part = :shared).Sigma ≈ f.Λ[2] * f.Λ[2]'
        @test extract_Sigma(f; level = :residual).Sigma ≈ Matrix(f.sigma_eps^2 * I, 3, 3)
        # An unstructured unit term in place of the loadings: an interior maximum, with
        # no variance near zero, so the standard errors of the whole composition are checked too.
        data = _rt_data(8; S = 12, T = 5, reps = 2, unit = 1.2, obs = 0.5, group = 0.6, σ = 0.2)
        d = _rt_fit(data, :indep; replicate = :rep, unit_obs = :obs,
            structure = [:(dep(0 + trait | series)), :(indep(0 + trait | obs)), :(1 | g)])
        @test d.sigma_fixed && d.status === :interior
        _rt_check(d, data; mode = :indep, se = true, tiers = ((:unit, data.series, :dep, 3, false),
            (:unit_obs, data.obs, :indep, 0, false), (:re_int, data.g, :re, 0, false)))
    end

    @testset "ordinary terms with a free sigma_eps" begin
        data = _rt_data(9; reps = 2, unit = 0.8, obs = 0.6, group = 0.5)
        for (str, tiers) in (
                ([:(dep(0 + trait | series)), :(1 | g)],
                    ((:unit, data.series, :dep, 3, false), (:re_int, data.g, :re, 0, false))),
                ([:(indep(0 + trait | series)), :(latent(0 + trait | obs, d = 1, unique = false))],
                    ((:unit, data.series, :indep, 0, false),
                        (:unit_obs, data.obs, :latent, 1, false))))
            f = _rt_fit(data, :indep; replicate = :rep, structure = str, unit_obs = :obs)
            @test !f.sigma_fixed
            _rt_check(f, data; mode = :indep, tiers)
        end
        d = _rt_fit(data, :dep; replicate = :rep, structure = [:(1 | g)])
        _rt_check(d, data; mode = :dep, tiers = ((:re_int, data.g, :re, 0, false),),
            se = d.status === :interior)
    end

    @testset "missing responses and the order of the rows" begin
        data = _rt_data(3)
        f = _rt_fit(data, :indep)
        order = sortperm(rand(StableRNG(1), length(data.value)))
        s = map(v -> v[order], data)
        g = _rt_fit(s, :indep)
        @test g.reml_loglik ≈ f.reml_loglik atol = 1e-6
        @test g.β ≈ f.β rtol = 1e-6
        value = Vector{Union{Missing, Float64}}(data.value)
        value[[1, 5, 6, 40, 41, 42]] .= missing            # one whole occasion among them
        m = (; data..., value)
        h = _rt_fit(m, :indep)
        @test h.nobs == length(value) - 6
        _rt_check(h, m; mode = :indep, se = true)
        rdata = _rt_data(8; reps = 2, unit = 0.8, obs = 0.5, σ = 0.2)
        value = Vector{Union{Missing, Float64}}(rdata.value)
        value[[2, 30, 31]] .= missing
        m = (; rdata..., value)
        k = _rt_fit(m, :indep; replicate = :rep, structure = [:(indep(0 + trait | obs))],
            unit_obs = :obs)
        @test k.sigma_fixed && k.sigma_eps ≈ 1e-3 * std(skipmissing(value))
        _rt_check(k, m; mode = :indep, tiers = ((:unit_obs, m.obs, :indep, 0, false),))
    end

    @testset "a covariate far from zero" begin
        data = _rt_data(3)
        data = merge(data, (year = 2000 .+ data.occ .+ 0.3 .* (data.trait .== "t1"),))
        f = fit_temporal_gllvm(data; formula = @formula(value ~ 0 + trait + year),
            temporal = _rt_term(:indep), reml = true)
        # In the dense model the year is centred: a change of the basis with determinant 1.
        traits = Float64[t == u for t in data.trait, u in ["t1", "t2", "t3"]]
        Xc = hcat(traits, data.year .- 2004)
        # _rt_check compares β in the centred basis, so shift the intercepts of the fit to match.
        shift = 2004 * f.β[4]
        g = _RT.GaussianREMLTermsFit((name === :β ? vcat(f.β[1:3] .+ shift, f.β[4]) :
            getfield(f, name) for name in fieldnames(typeof(f)))...)
        _rt_check(g, data; mode = :indep, X = Xc)
    end

    @testset "units of y and of time" begin
        data = _rt_data(3)
        f = _rt_fit(data, :indep)
        a = _rt_fit(merge(data, (value = 1000 .* data.value .+ 7,)), :indep)
        @test a.relation.value ≈ f.relation.value rtol = 1e-5
        @test a.Σ[1] ≈ 1e6 .* f.Σ[1] rtol = 1e-4
        @test a.sigma_eps ≈ 1000 * f.sigma_eps rtol = 1e-5
        @test a.reml_loglik ≈ f.reml_loglik - (f.nobs - 3) * log(1000) atol = 1e-5
        b = _rt_fit(merge(data, (occ = data.occ .+ 1990,)), :indep)
        @test b.reml_loglik ≈ f.reml_loglik atol = 1e-8
        data = _rt_data(3; rate = 0.4)
        f = _rt_fit(data, :indep; process = :ou)
        for c in (1e-4, 3600.0)
            g = _rt_fit(merge(data, (occ = c .* data.occ,)), :indep; process = :ou)
            @test g.reml_loglik ≈ f.reml_loglik atol = 1e-6
            @test g.relation.value ≈ f.relation.value / c rtol = 1e-4
            @test g.relation.se ≈ f.relation.se / c rtol = 1e-3
        end
    end

    @testset "no temporal variance" begin
        rng = StableRNG(2)
        data = _rt_data(3; reps = 3)
        # Measurements whose mean is the same at every occasion: nothing for the temporal term.
        value = randn(rng, length(data.value))
        for s in unique(data.series), o in unique(data.occ), t in unique(data.trait)
            i = findall((data.series .== s) .& (data.occ .== o) .& (data.trait .== t))
            value[i] = value[i] .- mean(value[i]) .+ parse(Int, t[2:end])
        end
        d = (; data..., value)
        f = @test_logs (:warn,) match_mode = :any _rt_fit(d, :indep; replicate = :rep)
        @test f.status === :boundary && !f.converged
        @test isnan(f.relation.value) && isnan(f.relation.se)
        @test all(iszero, f.Σ[1]) && all(isnan, f.se_Σ[1])
        @test "ψ²[temporal] at t1" in f.boundary
        X = Float64[t == u for t in d.trait, u in ["t1", "t2", "t3"]]
        r = value - X * (X \ value)
        N = length(value)
        s² = sum(abs2, r) / (N - 3)
        @test f.sigma_eps^2 ≈ s² rtol = 1e-6
        @test f.reml_loglik ≈ -((N - 3) * log(2π * s²) + 3 * log(N / 3) + N - 3) / 2 atol = 1e-6
    end

    @testset "ends of the range" begin
        # An effect of the series that never changes: correlation 1, rate 0.
        for (structure, parameter, name) in ((:ar1, :phi, "AR1"), (:ou, :ou_rate, "OU rate"))
            data = _rt_data(6; own = 0.0, unit = 1.5)
            f = @test_logs (:warn,) match_mode = :any _rt_fit(data, :indep; process = structure)
            @test f.status === :boundary && name in f.boundary
            @test f.relation.parameter === parameter && isnan(f.relation.se)
            @test structure === :ar1 ? f.relation.value > 0.999 : f.relation.value < 1e-3
        end
        # Neighbours of opposite sign with no residual: correlation -1.
        data = _rt_data(6; S = 10, σ = 0.1, own = 0.0)
        level = randn(StableRNG(3), 3, 10)
        value = [level[parse(Int, t[2:end]), parse(Int, s[2:end])] * (-1)^Int(o)
                 for (s, o, t) in zip(data.series, data.occ, data.trait)] .+
            0.05 .* randn(StableRNG(4), length(data.value))
        f = @test_logs (:warn,) match_mode = :any _rt_fit((; data..., value), :indep)
        @test "AR1" in f.boundary && f.relation.value < -0.999
        # Gaps that are all even cannot tell φ from -φ.
        g = _rt_fit(merge(_rt_data(3), (occ = 2 .* _rt_data(3).occ,)), :indep)
        @test g.relation.value > 0
    end

    @testset "the sign of phi" begin
        # One trait seen at odd occasions and two at even ones: φ and −φ, with the sign of the
        # covariance between them changed, are the same model.
        d = _rt_data(3; S = 4, T = 20, φ = 0.8, shared = 1.0, own = 0.0, σ = 0.4)
        value = [isodd(Int(o)) == (t == "t1") ? v : missing
                 for (v, o, t) in zip(d.value, d.occ, d.trait)]
        fit(data) = fit_temporal_gllvm(data; formula = _RT_F, reml = true,
            temporal = temporal_latent(_RT_BAR, :occ; d = 1))
        f = @test_logs (:warn, r"size of the AR1 correlation but not its sign") match_mode = :any fit(
            merge(d, (; value)))
        @test f.status === :flat && !f.converged && f.boundary == ["sign of AR1"]
        @test f.relation.value > 0.3 && isnan(f.relation.se) && all(isnan, stderror(f))
        # A variance at zero is named too.
        u = fit_temporal_gllvm(merge(d, (; value)); formula = _RT_F, reml = true,
            temporal = temporal_latent(_RT_BAR, :occ; d = 1, unique = true))
        @test u.status === :flat && last(u.boundary) == "sign of AR1" && length(u.boundary) > 1
        # With complete data the sign is known.
        @test !("sign of AR1" in fit(d).boundary)
        # Occasions without data do not count: every gap is then even, and φ ≥ 0.
        value = [isodd(Int(o)) ? v : missing for (v, o) in zip(d.value, d.occ)]
        g = fit(merge(d, (; value)))
        @test g.status !== :failed && g.relation.value >= 0
    end

    @testset "messages and readers" begin
        data = _rt_data(3)
        f = _rt_fit(data, :indep)
        @test coef(f) == f.β && vcov(f) == f.vcov_β
        @test f.coefnames == ["trait: t1", "trait: t2", "trait: t3"] || length(f.coefnames) == 3
        @test (@test_logs (:warn,) match_mode = :any GLLVModels.bic(f)) isa Float64 ||
            isfinite(GLLVModels.bic(f))
        @test occursin("phi=", sprint(show, f))
        message(h) = try
            h()
            "no error"
        catch err
            sprint(showerror, err)
        end
        for (name, h) in ("extract_temporal" => () -> extract_temporal(f),
                "forecast_temporal" => () -> forecast_temporal(f, data),
                "profile_temporal" => () -> profile_temporal(f),
                "bootstrap_temporal" => () -> bootstrap_temporal(f),
                "compare_temporal" => () -> compare_temporal(a = f, b = f),
                "extract_ordination" => () -> GLLVModels.extract_ordination(f),
                "ordination_uncertainty" => () -> GLLVModels.ordination_uncertainty(f),
                "update" => () -> GLLVModels.update(f),
                "getLV" => () -> getLV(f),
                "predict" => () -> GLLVModels.predict(f),
                "simulate" => () -> GLLVModels.simulate(f),
                "bootstrap_ci" => () -> GLLVModels.bootstrap_ci(f))
            @test occursin("$name is not available for a REML fit (:temporal)", message(h))
        end
        temporal = _rt_term(:indep)
        ml = (; formula = _RT_F, temporal)
        for (kw, needle) in (((g_tol = 1e-3,), "g_tol is not used"),
                ((start = zeros(8),), "start is not used"))
            @test occursin(needle, message(() -> fit_temporal_gllvm(data; ml..., reml = true, kw...)))
        end
        @test occursin("needs reml = true",
            message(() -> fit_temporal_gllvm(data; ml..., algorithm = :lbfgs)))
        @test occursin("iterations", message(() -> _rt_fit(data, :indep; iterations = 0)))
        @test occursin("REML is the same as maximum likelihood",
            message(() -> fit_temporal_gllvm(data; formula = @formula(value ~ 0), temporal,
                reml = true)))
        @test occursin("linearly dependent", message(() -> fit_temporal_gllvm(
            merge(data, (x = ones(length(data.value)),)); formula = @formula(value ~ 0 + trait + x),
            temporal, reml = true)))
        gone = Vector{Union{Missing, Float64}}(data.value)
        gone[data.trait .== "t2"] .= missing
        @test occursin("every trait needs", message(() -> _rt_fit((; data..., value = gone), :indep)))
        bad = copy(data.value)
        bad[1] = Inf
        @test occursin("use missing", message(() -> _rt_fit((; data..., value = bad), :indep)))
        bad[1] = NaN
        @test occursin("use missing", message(() -> _rt_fit((; data..., value = bad), :indep)))
        # Maximum likelihood still refuses missing responses and returns its own type.
        @test fit_temporal_gllvm(data; ml...) isa TemporalGaussianFit
        gone = Vector{Union{Missing, Float64}}(data.value)
        gone[1] = missing
        @test occursin("complete Gaussian response",
            message(() -> fit_temporal_gllvm((; data..., value = gone); ml...)))
    end

    @testset "an open end of the OU rate is warned about" begin
        # Three series, five uneven times, loadings; 10% of the responses missing.
        rng = StableRNG(2002)
        L = cholesky(Symmetric([1.0 0.5 0.2; 0.5 1.2 0.1; 0.2 0.1 0.8])).L
        rows = []
        for s in 1:3
            T = sort(8 .* rand(rng, 5))
            r = exp.(-0.1 .* diff(T))
            u = zeros(3, 5)
            u[:, 1] = L * randn(rng, 3)
            for k in 2:5
                u[:, k] = r[k - 1] .* u[:, k - 1] .+ sqrt(1 - r[k - 1]^2) .* (L * randn(rng, 3))
            end
            for k in 1:5
                x = randn(rng)
                for t in 1:3
                    push!(rows, ("s$s", T[k], "t$t", t + 0.3x + u[t, k] + 0.3 * randn(rng)))
                end
            end
        end
        rows = rows[randperm(rng, length(rows))]
        value = [rand(rng) < 0.1 ? missing : x[4] for x in rows]
        data = (series = [x[1] for x in rows], occ = [x[2] for x in rows],
            trait = [x[3] for x in rows], value = value)
        f = @test_logs (:warn, r"no limit to the OU rate towards rates near 0") match_mode = :any _rt_fit(
            data, :latent; process = :ou)
        @test f.status === :interior && f.converged
        @test_logs min_level = Base.CoreLogging.Warn _rt_fit(_rt_data(3), :indep)
    end

    @testset "refusals of responses, covariates and the per-row rule" begin
        data = _rt_data(3)
        n = length(data.value)
        with(v) = merge(data, (; value = v))
        for bad in (NaN, Inf, nothing)
            v = Vector{Any}(data.value)
            v[1] = bad
            @test_throws "use missing" _rt_fit(with(v), :indep)
        end
        @test_throws "the data have no column valu" fit_temporal_gllvm(data;
            formula = @formula(valu ~ 0 + trait), temporal = temporal_indep(_RT_BAR, :occ),
            reml = true)
        x = randn(StableRNG(1), n)
        fx = @formula(value ~ 0 + trait + x)
        term = temporal_indep(_RT_BAR, :occ)
        for bad in (NaN, Inf)
            z = copy(x)
            z[1] = bad
            @test_throws "the covariate column x has a NaN or Inf" fit_temporal_gllvm(
                merge(data, (; x = z)); formula = fx, temporal = term, reml = true)
        end
        # Constant where the response is observed, so dependent there only.
        v = Vector{Union{Missing, Float64}}(data.value)
        v[x .> 0] .= missing
        @test_throws "rows have a missing response" fit_temporal_gllvm(
            merge(data, (; value = v, x = max.(x, 0.0))); formula = fx, temporal = term, reml = true)
        @test_throws "the means fit Y exactly" _rt_fit(
            with([parse(Float64, t[2:end]) for t in data.trait]), :indep)
        @test_throws "reml must be true or false" fit_temporal_gllvm(data; formula = _RT_F,
            temporal = term, reml = 1)
        @test_throws "got \"lbfgs\"" _rt_fit(data, :indep; algorithm = "lbfgs")

        # The per-row rule: sigma_eps = 1e-3 sd(y), and one trait mean 10,000 above the others.
        d = _rt_data(3; reps = 2, obs = 0.5)
        far = merge(d, (; value = d.value .+ 1e4 .* (d.trait .== "t1")))
        str = [:(indep(0 + trait | obs))]
        fit(d) = _rt_fit(d, :indep; replicate = :rep, structure = str, unit_obs = :obs)
        @test_throws "subtract a constant from each trait" fit(far)
        g = fit(merge(far, (; value = far.value .- 1e4 .* (far.trait .== "t1"))))
        @test g.sigma_fixed && g.status !== :failed
        f = fit(d)
        @test f.sigma_fixed && f.status !== :failed
    end
end
