# Unexported REFERENCE-FORMULA checks for the remaining names on scorecard
# row miss_family_gengamma.
#
# gllvmTMB main 79f276a exports the constructors and rejects them in the
# multivariate template (FAM-19; src/gllvmTMB.cpp has no case). Nothing
# here is exported. fit_gllvm still refuses gengamma().
#
# Poisson-link delta (Thorson 2018, CJFAS 75:1369–1382), area swept = 1.
# n = exp(η1) is the expected number of groups and w = exp(η2) is the
# expected biomass per group. Encounter probability p = 1 - exp(-n).
# The positive-component mean is μ = n * w / p, so the unconditional mean
# is n * w. A zero contributes -n. A positive y contributes log(p) plus
# the positive log-density at mean μ. This is the poisson-link
# reparameterisation, not an exact compound-Poisson sum.
#
# Delta mixtures are standard hurdles. A zero contributes log(1-π) with
# π = logistic(ηz). A positive y contributes log(π) plus the two-component
# mixture already used for gamma_mix and lognormal_mix. There is no
# delta_nbinom2_mix constructor, so :nbinom2 is refused here.
# delta_lognormal_mix also has type = "poisson-link": the mixture mean,
# not the smaller component, is the positive-component mean μ above.
# The smaller mean is μ / (1 + p_extreme * exp(log_ratio)).
#
# Delta-truncated NB1 and NB2 are standard hurdles. The count linear
# predictor is the log of the untruncated mean, which is the mu inside
# truncated_nbinom1/2's linkinv. The positive density is
# log f_NB(y; μ, φ) - log(1 - P(Y = 0)). NB2 uses size φ. NB1 uses
# size μ/φ, so Var(Y) = μ (1 + φ). Zeros come only from the binomial part.

function _poisson_link_encounter(n::Real)
    n > 0 || return (p = NaN, logp = NaN)
    p = -expm1(-n)
    (0 < p < 1) || return (p = NaN, logp = NaN)
    return (p = p, logp = log(p))
end

function _gengamma_poisson_link_delta_logpdf(y::Real, n::Real, w::Real,
        sigma::Real, Q::Real)
    enc = _poisson_link_encounter(n)
    isfinite(enc.p) && w > 0 || return oftype(float(y), NaN)
    if y == 0
        return -float(n)
    elseif y > 0
        μ = n * w / enc.p
        lp = gengamma_logpdf(y, μ, sigma, Q)
        isfinite(lp) || return oftype(float(y), lp)
        return enc.logp + lp
    else
        return oftype(float(y), NaN)
    end
end

function _gengamma_poisson_link_delta_loglik(Y::AbstractMatrix{<:Real}, η1, η2, σ, Q)
    p, n = size(Y)
    η1v = _gengamma_per_trait(η1, p, "η1")
    η2v = _gengamma_per_trait(η2, p, "η2")
    σv = _gengamma_per_trait(σ, p, "σ")
    Qv = _gengamma_per_trait(Q, p, "Q")
    s = 0.0
    @inbounds for t in 1:p
        nt = exp(η1v[t])
        wt = exp(η2v[t])
        for i in 1:n
            lp = _gengamma_poisson_link_delta_logpdf(Y[t, i], nt, wt, σv[t], Qv[t])
            isfinite(lp) || return oftype(s, NaN)
            s += lp
        end
    end
    return s
end

function _delta_variant_response(y::AbstractVector{<:Real}, caller::AbstractString;
        counts::Bool)
    yy = collect(Float64.(y))
    isempty(yy) && throw(ArgumentError("$caller: y is empty"))
    all(isfinite, yy) || throw(ArgumentError("$caller: responses must be finite"))
    if counts
        all(yi -> yi >= 0 && yi == round(yi), yy) || throw(ArgumentError(
            "$caller: responses must be non-negative integers"))
    else
        all(yi -> yi >= 0, yy) || throw(ArgumentError(
            "$caller: responses must be >= 0"))
    end
    npos = count(>(0), yy)
    (0 < npos < length(yy)) || throw(ArgumentError(
        "$caller: the series needs both a zero and a positive value"))
    return yy
end

function _fit_gengamma_poisson_link_delta_independent(Y::AbstractMatrix{<:Real};
        g_tol::Real = 1e-6, iterations::Integer = 300)
    p, n = size(Y)
    (p >= 1 && n >= 1) || throw(ArgumentError(
        "_fit_gengamma_poisson_link_delta_independent: Y must have at least one trait and one site"))
    η1 = Vector{Float64}(undef, p)
    η2 = Vector{Float64}(undef, p)
    σ = Vector{Float64}(undef, p)
    Q = Vector{Float64}(undef, p)
    loglik = 0.0
    converged = true
    iters = 0
    for t in 1:p
        y = _delta_variant_response(@view(Y[t, :]),
            "_fit_gengamma_poisson_link_delta_independent"; counts = false)
        phat = count(>(0), y) / length(y)
        n0 = -log(1 - phat)
        mpos = mean(y[y .> 0])
        w0 = mpos * (-expm1(-n0)) / n0
        θ0 = [log(n0), log(w0), log(0.5), 0.5]
        function negll(θ)
            lp = 0.0
            nt = exp(θ[1])
            wt = exp(θ[2])
            sig = exp(θ[3])
            @inbounds for yi in y
                one = _gengamma_poisson_link_delta_logpdf(yi, nt, wt, sig, θ[4])
                isfinite(one) || return _NLL_SENTINEL
                lp += one
            end
            return -lp
        end
        res = Optim.optimize(negll, θ0, Optim.BFGS(),
            Optim.Options(g_tol = g_tol, iterations = iterations,
                          x_abstol = 1e-12, f_reltol = 1e-14);
            autodiff = :finite)
        θ̂ = Optim.minimizer(res)
        on_edge = !(1 + exp(θ̂[3]) * θ̂[4] > 1e-4)
        ll, conv, it = _fit_objective_verdict(res, negll;
            relative_gradient_tol = g_tol,
            boundary_check_available = true,
            boundary_params = on_edge ? String["Q"] : String[])
        η1[t] = θ̂[1]
        η2[t] = θ̂[2]
        σ[t] = exp(θ̂[3])
        Q[t] = θ̂[4]
        loglik += ll
        converged &= conv
        iters += it
    end
    return (η1 = η1, η2 = η2, σ = σ, Q = Q, loglik = loglik,
            converged = converged, iterations = iters)
end

function _delta_mix_kind(kind::Symbol, caller::AbstractString)
    (kind === :gamma || kind === :lognormal) || throw(ArgumentError(
        "$caller: kind must be :gamma or :lognormal"))
    return kind
end

function _delta_mix_obs_logpdf(kind::Symbol, y::Real, prob::Real, mean::Real,
        phi::Real, p_extreme::Real, log_ratio::Real)
    _delta_mix_kind(kind, "_delta_mix_obs_logpdf")
    (0 < prob < 1) || return oftype(float(y), NaN)
    if y == 0
        return log1p(-prob)
    elseif y > 0
        lp = _mix2_obs_logpdf(kind, y, mean, phi, p_extreme, log_ratio)
        isfinite(lp) || return oftype(float(y), lp)
        return log(prob) + lp
    else
        return oftype(float(y), NaN)
    end
end

function _delta_mix_loglik(kind::Symbol, y::AbstractVector{<:Real}, prob::Real,
        mean::Real, phi::Real, p_extreme::Real, log_ratio::Real)
    s = 0.0
    @inbounds for yi in y
        lp = _delta_mix_obs_logpdf(kind, yi, prob, mean, phi, p_extreme, log_ratio)
        isfinite(lp) || return oftype(s, NaN)
        s += lp
    end
    return s
end

function _fit_delta_mix_independent(kind::Symbol, y::AbstractVector{<:Real};
        g_tol::Real = 1e-6, iterations::Integer = 300)
    _delta_mix_kind(kind, "_fit_delta_mix_independent")
    yy = _delta_variant_response(y, "_fit_delta_mix_independent"; counts = false)
    phat = count(>(0), yy) / length(yy)
    mpos = mean(yy[yy .> 0])
    μ0 = mpos / 1.25
    μ0 > 0 || throw(ArgumentError("_fit_delta_mix_independent: the start mean is not positive"))
    θ0 = [log(phat / (1 - phat)), log(μ0), _mix_start_logphi(kind), log(0.25 / 0.75), 0.0]
    function negll(θ)
        pr = inv(1 + exp(-θ[1]))
        lp = _delta_mix_loglik(kind, yy, pr, exp(θ[2]), exp(θ[3]),
            inv(1 + exp(-θ[4])), θ[5])
        isfinite(lp) || return _NLL_SENTINEL
        return -lp
    end
    res = Optim.optimize(negll, θ0, Optim.BFGS(),
        Optim.Options(g_tol = g_tol, iterations = iterations,
                      x_abstol = 1e-12, f_reltol = 1e-14);
        autodiff = :finite)
    θ̂ = Optim.minimizer(res)
    prob_ext = inv(1 + exp(-θ̂[4]))
    separated = θ̂[5] > log(0.05) && 0.02 < prob_ext < 0.98
    ll, conv, it = _fit_objective_verdict(res, negll;
        relative_gradient_tol = g_tol,
        boundary_check_available = true,
        boundary_params = separated ? String[] : String["log_ratio"])
    return (ηz = θ̂[1], μ = exp(θ̂[2]), ϕ = exp(θ̂[3]), p = prob_ext,
            log_ratio = θ̂[5], loglik = ll, converged = conv, iterations = it)
end

# Mixture mean = μ_small * (1 + p_extreme * exp(log_ratio)).
function _mix_regular_from_mean(mix_mean::Real, p_extreme::Real, log_ratio::Real)
    (mix_mean > 0 && 0 < p_extreme < 1 && isfinite(log_ratio)) || return NaN
    denom = 1 + p_extreme * exp(log_ratio)
    denom > 0 || return NaN
    return mix_mean / denom
end

function _delta_lognormal_mix_poisson_link_logpdf(y::Real, n::Real, w::Real,
        phi::Real, p_extreme::Real, log_ratio::Real)
    enc = _poisson_link_encounter(n)
    isfinite(enc.p) && w > 0 || return oftype(float(y), NaN)
    if y == 0
        return -float(n)
    elseif y > 0
        μ = _mix_regular_from_mean(n * w / enc.p, p_extreme, log_ratio)
        isfinite(μ) || return oftype(float(y), NaN)
        lp = _mix2_obs_logpdf(:lognormal, y, μ, phi, p_extreme, log_ratio)
        isfinite(lp) || return oftype(float(y), lp)
        return enc.logp + lp
    else
        return oftype(float(y), NaN)
    end
end

function _delta_lognormal_mix_poisson_link_loglik(y::AbstractVector{<:Real}, η1::Real,
        η2::Real, phi::Real, p_extreme::Real, log_ratio::Real)
    nt = exp(η1)
    wt = exp(η2)
    s = 0.0
    @inbounds for yi in y
        lp = _delta_lognormal_mix_poisson_link_logpdf(yi, nt, wt, phi, p_extreme, log_ratio)
        isfinite(lp) || return oftype(s, NaN)
        s += lp
    end
    return s
end

function _fit_delta_lognormal_mix_poisson_link(y::AbstractVector{<:Real};
        g_tol::Real = 1e-6, iterations::Integer = 300)
    yy = _delta_variant_response(y, "_fit_delta_lognormal_mix_poisson_link"; counts = false)
    phat = count(>(0), yy) / length(yy)
    n0 = -log(1 - phat)
    mpos = mean(yy[yy .> 0])
    w0 = mpos * (-expm1(-n0)) / n0
    θ0 = [log(n0), log(w0), _mix_start_logphi(:lognormal), log(0.25 / 0.75), 0.0]
    function negll(θ)
        lp = _delta_lognormal_mix_poisson_link_loglik(yy, θ[1], θ[2], exp(θ[3]),
            inv(1 + exp(-θ[4])), θ[5])
        isfinite(lp) || return _NLL_SENTINEL
        return -lp
    end
    res = Optim.optimize(negll, θ0, Optim.BFGS(),
        Optim.Options(g_tol = g_tol, iterations = iterations,
                      x_abstol = 1e-12, f_reltol = 1e-14);
        autodiff = :finite)
    θ̂ = Optim.minimizer(res)
    prob_ext = inv(1 + exp(-θ̂[4]))
    separated = θ̂[5] > log(0.05) && 0.02 < prob_ext < 0.98
    ll, conv, it = _fit_objective_verdict(res, negll;
        relative_gradient_tol = g_tol,
        boundary_check_available = true,
        boundary_params = separated ? String[] : String["log_ratio"])
    return (η1 = θ̂[1], η2 = θ̂[2], ϕ = exp(θ̂[3]), p = prob_ext,
            log_ratio = θ̂[5], loglik = ll, converged = conv, iterations = it)
end

function _delta_trunc_kind(kind::Symbol, caller::AbstractString)
    (kind === :nbinom1 || kind === :nbinom2) || throw(ArgumentError(
        "$caller: kind must be :nbinom1 or :nbinom2"))
    return kind
end

function _untruncated_nbinom_logpdf(kind::Symbol, y::Real, mean::Real, phi::Real)
    _delta_trunc_kind(kind, "_untruncated_nbinom_logpdf")
    (mean > 0 && phi > 0 && y >= 0 && y == round(y) && isfinite(y)) || return NaN
    yi = Int(y)
    if kind === :nbinom2
        return logpdf(NegativeBinomial(phi, phi / (phi + mean)), yi)
    else
        return logpdf(NegativeBinomial(mean / phi, inv(1 + phi)), yi)
    end
end

function _trunc_nbinom_logpdf(kind::Symbol, y::Real, mean::Real, phi::Real)
    y >= 1 || return oftype(float(y), NaN)
    lp = _untruncated_nbinom_logpdf(kind, y, mean, phi)
    isfinite(lp) || return oftype(float(y), NaN)
    logp0 = kind === :nbinom2 ? -phi * log1p(mean / phi) : -(mean / phi) * log1p(phi)
    log_nz = log(-expm1(logp0))
    isfinite(log_nz) || return oftype(float(y), NaN)
    return lp - log_nz
end

function _delta_trunc_nbinom_logpdf(kind::Symbol, y::Real, prob::Real, mean::Real, phi::Real)
    _delta_trunc_kind(kind, "_delta_trunc_nbinom_logpdf")
    (0 < prob < 1) || return oftype(float(y), NaN)
    if y == 0
        return log1p(-prob)
    end
    lp = _trunc_nbinom_logpdf(kind, y, mean, phi)
    isfinite(lp) || return oftype(float(y), NaN)
    return log(prob) + lp
end

function _delta_trunc_nbinom_loglik(kind::Symbol, y::AbstractVector{<:Real},
        prob::Real, mean::Real, phi::Real)
    s = 0.0
    @inbounds for yi in y
        lp = _delta_trunc_nbinom_logpdf(kind, yi, prob, mean, phi)
        isfinite(lp) || return oftype(s, NaN)
        s += lp
    end
    return s
end

function _fit_delta_trunc_nbinom_independent(kind::Symbol, y::AbstractVector{<:Real};
        g_tol::Real = 1e-6, iterations::Integer = 300)
    _delta_trunc_kind(kind, "_fit_delta_trunc_nbinom_independent")
    yy = _delta_variant_response(y, "_fit_delta_trunc_nbinom_independent"; counts = true)
    phat = count(>(0), yy) / length(yy)
    mpos = mean(yy[yy .> 0])
    μ0 = mpos * 0.7
    μ0 > 0 || throw(ArgumentError(
        "_fit_delta_trunc_nbinom_independent: the start mean is not positive"))
    θ0 = [log(phat / (1 - phat)), log(μ0), log(1.5)]
    function negll(θ)
        lp = _delta_trunc_nbinom_loglik(kind, yy, inv(1 + exp(-θ[1])), exp(θ[2]), exp(θ[3]))
        isfinite(lp) || return _NLL_SENTINEL
        return -lp
    end
    res = Optim.optimize(negll, θ0, Optim.BFGS(),
        Optim.Options(g_tol = g_tol, iterations = iterations,
                      x_abstol = 1e-12, f_reltol = 1e-14);
        autodiff = :finite)
    θ̂ = Optim.minimizer(res)
    ll, conv, it = _fit_objective_verdict(res, negll;
        relative_gradient_tol = g_tol,
        boundary_check_available = true,
        boundary_params = String[])
    return (ηz = θ̂[1], μ = exp(θ̂[2]), ϕ = exp(θ̂[3]), loglik = ll,
            converged = conv, iterations = it)
end
