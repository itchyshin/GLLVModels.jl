# Discrete (unordered / ordered) missing predictor, exact K-state marginalisation.
#
# ONE missing unit-level discrete predictor x_u in {1, ..., K}, K >= 3, with a
# Gaussian response (traits x units), no latent variables:
#
#   y[t,u] ~ Normal(eta[t,u], sigma^2),
#   eta[t,u] = a_t + sum_j B[t,j] Z[u,j] + gamma[x_u],   gamma[1] = 0 (treatment contrasts,
#                                                          first level baseline, shared across traits)
#
# Predictor model p(x_u = k | Xx_u):
#   :categorical       baseline-category softmax, eta_k = Xx_u . beta_x[:, k-1] (k >= 2), eta_1 = 0,
#                      beta_x packed as K-1 blocks of the predictor design width.
#   :cumulative_logit  Pr(x = k) = F(c_k - eta_x) - F(c_{k-1} - eta_x), F the logistic cdf,
#                      eta_x = Xx_u . beta_x (no intercept), increasing cutpoints c_1 < ... < c_{K-1}.
#
# Observed-x unit:  ll_u = sum_t log p(y[t,u] | x_u) + log p(x_u | Xx_u).
# Missing-x unit:   ll_u = logsumexp_k( log p(x = k | Xx_u) + sum_t log p(y[t,u] | x = k) ),
# the product over the unit's trait rows inside the log-sum and the prior counted once per unit.
# Mirrors gllvmTMB's mi(x) with impute_model(x ~ z, family = categorical() | cumulative_logit())
# (R/missing-predictor.R, K-state accumulator in src/gllvmTMB.cpp; pinned c6a2bce).

"""
    MiDiscreteFit

Result of [`fit_mi_discrete_gllvm`](@ref). Fields: `loglik`, `converged`, `iterations`,
`predictor`, `levels`, `traits`, `intercepts` (length `T`), `slopes` (`T x q`), `gamma`
(`K-1` contrasts against the first level), `sigma`, `beta_x` (`p x (K-1)` for
`:categorical`, length `p` for `:cumulative_logit`), `cutpoints` (empty for
`:categorical`), `coefficients` (named `Dict{String,Float64}`), `missing_units` (indices of
units with missing `x`) and `state_probs` (`length(missing_units) x K`, posterior
`Pr(x_u = k | y_u, Xx_u)`; rows follow `missing_units`, columns follow `levels`).
`nobs(fit)` counts observed response cells. `coef(fit)` returns a copy of the named
coefficients. Use `GLLVModels.isconverged(fit)` for the optimizer verdict.
`imputed(fit; rows = :missing)` returns the modal category index (categorical)
or expected category index (ordered), with no standard error. Use `rows = :all`
to include observed category indices in the original unit order.
"""
struct MiDiscreteFit
    loglik::Float64
    converged::Bool
    iterations::Int
    predictor::Symbol
    levels::Vector{Any}
    traits::Vector{String}
    intercepts::Vector{Float64}
    slopes::Matrix{Float64}
    gamma::Vector{Float64}
    sigma::Float64
    beta_x::Union{Matrix{Float64},Vector{Float64}}
    cutpoints::Vector{Float64}
    coefficients::Dict{String,Float64}
    missing_units::Vector{Int}
    state_probs::Matrix{Float64}
    observed_cells::Union{Nothing,Int}
    unit_codes::Union{Nothing,Vector{Int}}
end

# Older positional constructors carry neither the response mask nor the observed codes.
MiDiscreteFit(loglik, converged, iterations, predictor, levels, traits, intercepts,
              slopes, gamma, sigma, beta_x, cutpoints, coefficients, missing_units, state_probs) =
    MiDiscreteFit(loglik, converged, iterations, predictor, levels, traits, intercepts,
                  slopes, gamma, sigma, beta_x, cutpoints, coefficients, missing_units,
                  state_probs, nothing, nothing)

loglikelihood(f::MiDiscreteFit) = f.loglik
coef(f::MiDiscreteFit) = copy(f.coefficients)
dof(f::MiDiscreteFit) = length(f.intercepts) + length(f.slopes) + length(f.gamma) +
                        1 + length(f.beta_x) + length(f.cutpoints)
function nobs(f::MiDiscreteFit)
    isnothing(f.observed_cells) && throw(ArgumentError("observed response count unavailable; refit the model."))
    return f.observed_cells
end
aic(f::MiDiscreteFit) = -2 * loglikelihood(f) + 2 * dof(f)
bic(f::MiDiscreteFit) = -2 * loglikelihood(f) + log(nobs(f)) * dof(f)
isconverged(f::MiDiscreteFit) = f.converged

function Base.show(io::IO, f::MiDiscreteFit)
    print(io, "MiDiscreteFit(predictor=:", f.predictor, ", levels=", length(f.levels),
          ", missing_units=", length(f.missing_units), ", loglik=", f.loglik,
          ", converged=", f.converged, ")")
end

# R/missing-predictor.R: gll_finalize_mi and imputed.gllvmTMB.
function imputed(f::MiDiscreteFit; rows = :missing)
    rows in (:missing, "missing", :all, "all") ||
        throw(ArgumentError("rows must be :missing or :all."))
    include_all = rows in (:all, "all")
    codes = f.unit_codes
    include_all && isnothing(codes) &&
        throw(ArgumentError("observed category codes unavailable; refit the model."))
    units = include_all ? collect(eachindex(codes)) : copy(f.missing_units)
    n = length(units)
    estimate = include_all ? Float64.(codes) : zeros(n)
    observed = include_all ? codes .!= 0 : falses(n)
    source = fill(:observed, n)
    for (r, u) in enumerate(f.missing_units)
        i = include_all ? u : r
        probs = view(f.state_probs, r, :)
        if f.predictor === :categorical
            estimate[i] = argmax(probs)
            source[i] = :conditional_modal_category
        else
            estimate[i] = dot(eachindex(probs), probs)
            source[i] = :conditional_expected_score
        end
    end
    return (variable = fill(:x, n), level = units, estimate = estimate, observed = observed,
            std_error = fill(NaN, n), source = source, uncertainty_status = fill(:discrete_no_se, n))
end

# Duck-typed check for an ordered categorical vector (CategoricalArrays.jl `isordered`), so no
# dependency is needed: the type's parent module must define `isordered`.
function _mi_discrete_is_ordered(x)
    m = parentmodule(typeof(x))
    return isdefined(m, :isordered) && Base.invokelatest(getfield(m, :isordered), x) === true
end

_mi_discrete_ismissing(v) = ismissing(v) || (v isa AbstractFloat && isnan(v))

# log of the K cell probabilities for every unit, (n x K), element type follows the parameters.
function _mi_discrete_logprior(predictor::Symbol, Xx, K, βx, cuts)
    n = size(Xx, 1)
    if predictor === :categorical
        B = reshape(βx, size(Xx, 2), K - 1)
        η = hcat(zeros(eltype(B), n), Xx * B)               # n x K, column 1 baseline
        mx = maximum(η, dims = 2)
        lse = mx .+ log.(sum(exp.(η .- mx), dims = 2))
        return η .- lse
    else
        ηx = size(Xx, 2) == 0 ? zeros(eltype(cuts), n) : Xx * βx
        T = promote_type(eltype(ηx), eltype(cuts))
        out = Matrix{T}(undef, n, K)
        # Stable log of F(b) - F(a), a < b the two cutpoint arguments: a difference of logistic
        # cdfs rounds to 0 once both sit within eps of 1 (|c - eta| > ~37), which made the tail
        # log-probability a constant with zero gradient. In log form
        #   log(F(b) - F(a)) = a + log(expm1(b - a)) - log1pexp(a) - log1pexp(b),
        # with the end categories log F(b) = -log1pexp(-b) and log(1 - F(a)) = -log1pexp(a).
        l1pe(v) = v > 0 ? v + log1p(exp(-v)) : log1p(exp(v))
        for u in 1:n
            for k in 1:K
                if k == 1
                    out[u, k] = -l1pe(-(cuts[1] - ηx[u]))
                elseif k == K
                    out[u, k] = -l1pe(cuts[K-1] - ηx[u])
                else
                    a = cuts[k-1] - ηx[u]; b = cuts[k] - ηx[u]
                    out[u, k] = b + _ob_log1mexp(a - b) - l1pe(a) - l1pe(b)
                end
            end
        end
        return out
    end
end

# Unit-level log-likelihood contributions at natural parameters (the K-state marginal).
# `Y` is T x n with a Bool mask `yobs`; `xi` holds the observed level index or 0 (missing).
function _mi_discrete_unit_ll(Y, yobs, xi, Z, Xx, K, predictor, a, B, γ, σ, βx, cuts)
    T, n = size(Y)
    logprior = _mi_discrete_logprior(predictor, Xx, K, βx, cuts)
    R = promote_type(eltype(a), eltype(B), eltype(γ), typeof(σ), eltype(logprior))
    γfull = vcat(zero(eltype(γ)), γ)
    lls = Vector{R}(undef, n)
    logσ = log(σ)
    c0 = -0.5 * log(2π) - logσ
    for u in 1:n
        # per-state response log-likelihood, summed over the unit's observed trait rows
        resp = zeros(R, K)
        for t in 1:T
            yobs[t, u] || continue
            m = a[t]
            for j in 1:size(Z, 2)
                m += B[t, j] * Z[u, j]
            end
            for k in 1:K
                (xi[u] == 0 || xi[u] == k) || continue
                r = (Y[t, u] - m - γfull[k]) / σ
                resp[k] += c0 - 0.5 * r^2
            end
        end
        if xi[u] != 0
            lls[u] = resp[xi[u]] + logprior[u, xi[u]]
        else
            terms = [logprior[u, k] + resp[k] for k in 1:K]
            mx = maximum(terms)
            lls[u] = mx + log(sum(exp.(terms .- mx)))
        end
    end
    return lls
end

function _mi_discrete_unpack(θ, T, q, K, p, predictor)
    i = 0
    a = θ[i+1:i+T]; i += T
    B = reshape(θ[i+1:i+T*q], T, q); i += T * q
    γ = θ[i+1:i+K-1]; i += K - 1
    σ = exp(θ[i+1]); i += 1
    if predictor === :categorical
        βx = θ[i+1:i+p*(K-1)]; i += p * (K - 1)
        cuts = similar(θ, 0)
    else
        βx = θ[i+1:i+p]; i += p
        c1 = θ[i+1]; i += 1
        cuts = [c1]
        for k in 2:K-1
            push!(cuts, cuts[end] + exp(θ[i+1])); i += 1
        end
        cuts = convert(Vector{eltype(θ)}, cuts)
    end
    return a, B, γ, σ, βx, cuts
end

"""
    fit_mi_discrete_gllvm(Y, x, Z, Xx; family = Normal(), predictor = :categorical,
                          levels = nothing, traits = nothing, latent = 0, g_tol = 1e-8, iterations = 2000)

Maximum-likelihood fit with ONE missing discrete (`K >= 3` level) unit-level predictor `x`,
summed out exactly over its `K` states (gllvmTMB's `mi(x)` with
`impute_model(x ~ ..., family = categorical())` or `cumulative_logit()`).

- `Y`: `traits x units` response matrix; `NaN`/`missing` cells are unobserved. Every trait needs
  at least one observed cell.
- `x`: length-`units` vector of levels (any sortable labels or integers), `missing` where unobserved.
- `Z`: `units x q` covariates with trait-specific slopes in the response (`nothing` for none).
- `Xx`: `units x p` design of the predictor model. Include an intercept column for
  `:categorical`; `:cumulative_logit` has no intercept (the cutpoints carry the location;
  `Xx = nothing` gives `p = 0`).
- `family`: `Normal()` (one residual sd shared by all traits). Other families are not implemented.
- `predictor`: `:categorical` (baseline-category softmax, first level baseline) or
  `:cumulative_logit` (ordered levels, increasing cutpoints).
- `latent`: must be `0` (latent axes are refused; R's own anchor fits have none either).
- `levels`: level order (first is the baseline); default `sort(unique(observed x))`.
- `traits`: trait names used in the `coefficients` keys (default `t1, t2, ...`), a vector or
  tuple of strings or symbols; must have length `T`.
- `g_tol`, `iterations`: gradient tolerance and iteration cap passed to the LBFGS optimiser (defaults `1e-8`, `2000`).

The response mean is `a_t + Z[u,:] . B[t,:] + gamma[x_u]`, with treatment contrasts `gamma`
(first level 0) shared across traits. A unit with missing `x` contributes
`logsumexp_k(log p(x = k | Xx_u) + sum_t log p(y[t,u] | x = k))`. Returns a
[`MiDiscreteFit`](@ref), including posterior state probabilities for the missing units.
Not covered: latent variables / random effects, grouped or structured predictor models,
more than one missing predictor, non-Gaussian responses.
"""
function fit_mi_discrete_gllvm(Y::AbstractMatrix, x::AbstractVector,
                               Z::Union{Nothing,AbstractMatrix} = nothing,
                               Xx::Union{Nothing,AbstractMatrix} = nothing;
                               family = Normal(), predictor::Symbol = :categorical,
                               levels = nothing, traits = nothing, latent::Integer = 0,
                               g_tol::Real = 1e-8, iterations::Integer = 2000)
    latent == 0 ||
        throw(ArgumentError("latent variables are not implemented for a missing discrete predictor (latent must be 0)."))
    family isa Normal ||
        throw(ArgumentError("only family = Normal() is implemented for a missing discrete predictor."))
    predictor in (:categorical, :cumulative_logit) ||
        throw(ArgumentError("predictor must be :categorical or :cumulative_logit; got :$predictor."))
    iterations >= 0 || throw(ArgumentError("iterations must be nonnegative."))
    isfinite(g_tol) && g_tol >= 0 || throw(ArgumentError("g_tol must be finite and nonnegative."))
    T, n = size(Y)
    T > 0 || throw(ArgumentError("Y must contain at least one trait."))
    length(x) == n || throw(ArgumentError("length(x) = $(length(x)) must equal the number of units $n."))
    if predictor === :categorical && _mi_discrete_is_ordered(x)
        throw(ArgumentError("x is an ordered factor: use predictor = :cumulative_logit; :categorical is the unordered baseline-softmax model."))
    end
    for (name, design) in (("Z", Z), ("Xx", Xx))
        isnothing(design) && continue
        any(ismissing, design) && throw(ArgumentError("$name must be fully observed."))
    end
    Zm = Z === nothing ? zeros(n, 0) : Matrix{Float64}(Z)
    size(Zm, 1) == n || throw(ArgumentError("Z must have $n rows; got $(size(Zm, 1))."))
    Xm = Xx === nothing ? (predictor === :categorical ? ones(n, 1) : zeros(n, 0)) : Matrix{Float64}(Xx)
    size(Xm, 1) == n || throw(ArgumentError("Xx must have $n rows; got $(size(Xm, 1))."))
    all(isfinite, Zm) && all(isfinite, Xm) ||
        throw(ArgumentError("Z and Xx must be fully observed and finite."))
    q, p = size(Zm, 2), size(Xm, 2)

    xobs_vals = [v for v in x if !_mi_discrete_ismissing(v)]
    isempty(xobs_vals) && throw(ArgumentError("x has no observed values."))
    any(v -> v isa Real && !isfinite(v), xobs_vals) &&
        throw(ArgumentError("observed numeric x categories must be finite."))
    lev = levels === nothing ? sort(unique(xobs_vals)) : collect(levels)
    allunique(lev) || throw(ArgumentError("levels must be distinct."))
    any(_mi_discrete_ismissing, lev) && throw(ArgumentError("levels cannot contain missing or NaN."))
    K = length(lev)
    K ≥ 3 || throw(ArgumentError("a discrete predictor needs at least three levels (K ≥ 3); got K = $K. Use the binary missing-predictor route for two levels."))
    xi = zeros(Int, n)
    for u in 1:n
        _mi_discrete_ismissing(x[u]) && continue
        k = findfirst(isequal(x[u]), lev)
        k === nothing && throw(ArgumentError("x[$u] = $(x[u]) is not among the levels $(lev)."))
        xi[u] = k
    end
    absent = [lev[k] for k in 1:K if !any(==(k), xi)]
    isempty(absent) ||
        throw(ArgumentError("every predictor level must appear at least once among the observed x; absent: $(absent)."))

    yobs = [!(ismissing(v) || (v isa AbstractFloat && isnan(v))) for v in Y]
    Yf = [yobs[t, u] ? Float64(Y[t, u]) : 0.0 for t in 1:T, u in 1:n]
    all(isfinite, Yf) || throw(ArgumentError("observed Y values must be finite."))
    tnames = traits === nothing ? ["t$t" for t in 1:T] : String[string(v) for v in traits]
    length(tnames) == T || throw(ArgumentError("traits must have length $T."))
    for t in 1:T
        any(view(yobs, t, :)) ||
            throw(ArgumentError("trait $(tnames[t]) has no observed values, so its intercept and slopes are not identified. Drop the trait."))
    end

    # starting values: least squares on observed-x cells; flat predictor model
    cells = [(t, u) for u in 1:n if xi[u] != 0 for t in 1:T if yobs[t, u]]
    ncol = T + T * q + (K - 1)
    D = zeros(length(cells), ncol); yy = zeros(length(cells))
    for (r, (t, u)) in enumerate(cells)
        D[r, t] = 1
        for j in 1:q
            D[r, T + (j - 1) * T + t] = Zm[u, j]
        end
        xi[u] > 1 && (D[r, T + T * q + xi[u] - 1] = 1)
        yy[r] = Yf[t, u]
    end
    coef0 = D \ yy
    σ0 = max(sqrt(sum(abs2, yy .- D * coef0) / max(length(yy), 1)), 1e-2)
    a0 = coef0[1:T]
    B0 = reshape(coef0[T+1:T+T*q], T, q)
    γ0 = coef0[T+T*q+1:end]
    θ0 = vcat(a0, vec(B0), γ0, log(σ0))
    if predictor === :categorical
        θ0 = vcat(θ0, zeros(p * (K - 1)))
    else
        cum = cumsum([count(==(k), xi) for k in 1:K-1]) ./ count(!=(0), xi)
        c0 = log.(cum ./ (1 .- cum))
        δ0 = [log(max(c0[k] - c0[k-1], 0.2)) for k in 2:K-1]
        θ0 = vcat(θ0, zeros(p), c0[1], δ0)
    end

    nll(θ) = -sum(_mi_discrete_unit_ll(Yf, yobs, xi, Zm, Xm, K, predictor,
                                       _mi_discrete_unpack(θ, T, q, K, p, predictor)...))
    res = Optim.optimize(nll, θ0, Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking()),
                         Optim.Options(g_tol = g_tol, iterations = iterations); autodiff = :forward)
    θ = Optim.minimizer(res)
    a, B, γ, σ, βx, cuts = _mi_discrete_unpack(θ, T, q, K, p, predictor)
    _ll, _cv, _it = _fit_verdict(res)

    # posterior state probabilities for the missing units
    mis = findall(==(0), xi)
    probs = zeros(length(mis), K)
    if !isempty(mis)
        logprior = _mi_discrete_logprior(predictor, Xm, K, βx, cuts)
        γfull = vcat(0.0, γ)
        for (r, u) in enumerate(mis)
            lp = [logprior[u, k] for k in 1:K]
            for t in 1:T
                yobs[t, u] || continue
                m = a[t] + sum(B[t, j] * Zm[u, j] for j in 1:q; init = 0.0)
                for k in 1:K
                    lp[k] += -0.5 * ((Yf[t, u] - m - γfull[k]) / σ)^2
                end
            end
            w = exp.(lp .- maximum(lp))
            probs[r, :] = w ./ sum(w)
        end
    end

    βshape = predictor === :categorical ? reshape(βx, p, K - 1) : βx
    coefs = Dict{String,Float64}()
    for t in 1:T
        coefs["b.$(tnames[t])"] = a[t]
        for j in 1:q
            coefs["g.$(tnames[t]):z$j"] = B[t, j]
        end
    end
    for k in 2:K
        coefs["x.$(lev[k])"] = γ[k-1]
    end
    coefs["sigma"] = σ
    if predictor === :categorical
        for k in 2:K, j in 1:p
            coefs["beta_x.$(lev[k]).$j"] = βshape[j, k-1]
        end
    else
        for j in 1:p
            coefs["beta_x.$j"] = βshape[j]
        end
        for k in 1:K-1
            coefs["cutpoint.$k"] = cuts[k]
        end
    end
    return MiDiscreteFit(_ll, _cv, _it, predictor, collect(Any, lev), tnames, Vector{Float64}(a),
                         Matrix{Float64}(B), Vector{Float64}(γ), Float64(σ), βshape,
                         Vector{Float64}(cuts), coefs, mis, probs, count(yobs), xi)
end
