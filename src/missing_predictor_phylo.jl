# Phylogenetic missing-predictor FIML for the Gaussian GLLVM — the mi() axis,
# design Phase 3 (the high-value evolutionary feature).
#
# A species-level continuous predictor x (length p, one value per species/row,
# possibly `missing`) carries a phylogenetic prior x ~ N(α 1, σ_x² A) (A the
# p×p phylo correlation) and enters the response with a single slope b_x and a
# global intercept a:
#   y[t,s] = a + b_x x_t + (Λ η_s + ε_s)_t,   η_s ~ N(0,I_K), ε_s ~ N(0,σ_eps²I)
# (A *global* intercept, not per-species: a per-species intercept would confound
# with the per-species predictor x_t and leave b_x unidentified. The species
# predictor + phylo prior are what explain species-level means.)
#
# Missing x_t are integrated out in CLOSED FORM. Because x is a latent p-vector
# shared across all n sites, the marginal factorises as
#   log p(Y, x_o) = log N(x_o; α1_o, σ_x² A_oo)              (the observed prior)
#                 + log N(vec Y; mean, I_n⊗Σ_R + J_n⊗(b_x² Ṽ))
# with Σ_R = Λ Λᵀ + σ_eps² I, x̃ = x_o on observed coords and the conditional
# mean m_{m|o} on missing coords, Ṽ embedding V_{m|o} = σ_x²(A_mm −
# A_mo A_oo⁻¹ A_om) on the missing coords. The J_n⊗B block uses the rank
# identity logdet = (n−1) logdet Σ_R + logdet(Σ_R + nB), quad = Σ_s r_sᵀΣ_R⁻¹r_s
# − n r̄ᵀΣ_R⁻¹r̄ + n r̄ᵀ(Σ_R+nB)⁻¹r̄. (Validated vs a brute-force joint Gaussian
# to machine precision.)
#
# Borrows phylogenetic information across related species — model-based FIML,
# NOT impute-then-analyse. b_x and σ_x are identified by the observed species.
# Reference: gllvmTMB mi() Phase 3; the design's phylo-covariate model.

using LinearAlgebra

function _mi_phylo_precompute(A::AbstractMatrix, obs::AbstractVector{<:Integer},
                             mis::AbstractVector{<:Integer})
    Aoo = A[obs, obs]
    # Cholesky solves, not a raw inv(Aoo): on an ill-conditioned phylogenetic A the
    # explicit inverse loses positive semi-definiteness of the conditional Acond.
    cholAoo = cholesky(Symmetric(Aoo); check = false)
    issuccess(cholAoo) || throw(ArgumentError(
        "fit_gaussian_mi_phylo: the observed-species block of A is not positive definite."))
    AooInv = Matrix(Symmetric(cholAoo \ Matrix{Float64}(I, length(obs), length(obs))))
    logdetAoo = logdet(cholAoo)
    if isempty(mis)
        Creg = zeros(0, length(obs))
        Acond = zeros(0, 0)
    else
        Amo = A[mis, obs]
        Aom = A[obs, mis]
        Amm = A[mis, mis]
        Creg = Matrix(transpose(cholAoo \ Aom))   # Amo * Aoo⁻¹ (A symmetric)
        Acond = Matrix(Symmetric(Amm - Creg * Aom))
        # Clamp tiny negative rounding eigenvalues to 0 so Acond is positive semi-definite.
        E = eigen(Symmetric(Acond))
        if minimum(E.values) < 0
            Acond = Matrix(Symmetric(E.vectors * Diagonal(max.(E.values, 0.0)) * E.vectors'))
        end
    end
    return (AooInv = AooInv, logdetAoo = logdetAoo, Creg = Creg, Acond = Acond)
end

# Param layout: [a (1), b_x (1), α (1), log_σx (1), log_σeps (1), vec(Λ) (p*K)]
function _mi_phylo_nll(params, y, xo, obs, mis, pc, p::Int, n::Int, K::Int)
    T = eltype(params)
    a = params[1]
    b_x = params[2]
    α = params[3]
    log_σx = params[4]
    σx2 = exp(2 * log_σx)
    σe2 = exp(2 * params[5])
    Λ = reshape(@view(params[6:(5 + p * K)]), p, K)

    rxo = xo .- α
    po = length(obs)
    lpxo = -0.5 * (po * log(2π) + po * 2 * log_σx + pc.logdetAoo +
                   dot(rxo, pc.AooInv * rxo) / σx2)

    xtil = Vector{T}(undef, p)
    xtil[obs] = xo
    B = zeros(T, p, p)
    if !isempty(mis)
        xtil[mis] = α .+ pc.Creg * rxo
        @views B[mis, mis] = (b_x^2 * σx2) .* pc.Acond
    end

    mean_s = a .+ b_x .* xtil
    Σ_R = Λ * Λ' + (σe2 + 1e-8) * I   # tiny floor guards cholesky if σ_eps underflows
    R = y .- mean_s
    rbar = vec(sum(R, dims = 2)) ./ n
    # check = false: a non-PD trial point returns +Inf so the line search backs off,
    # not a raw PosDefException out of the fit.
    cholA = cholesky(Symmetric(Σ_R); check = false)
    issuccess(cholA) || return convert(T, Inf)
    cholAnB = cholesky(Symmetric(Σ_R .+ n .* B); check = false)
    issuccess(cholAnB) || return convert(T, Inf)
    logdetC = (n - 1) * logdet(cholA) + logdet(cholAnB)

    quad = zero(T)
    @inbounds for s in 1:n
        rs = @view R[:, s]
        quad += dot(rs, cholA \ rs)
    end
    quad += -n * dot(rbar, cholA \ rbar) + n * dot(rbar, cholAnB \ rbar)
    lpY = -0.5 * (p * n * log(2π) + logdetC + quad)
    return -(lpxo + lpY)
end

# Posterior mean of x_m given Y and x_o: (Vmo⁻¹ + H)⁻¹ (Vmo⁻¹ m + g) rewritten as
# (I + Vmo H)⁻¹ (m + Vmo g), so a singular (clamped) conditional Vmo is not inverted.
function _mi_phylo_eblup_missing(Vmo, m_mo, Σ_Rinv, Su, mis, n::Int, b_x)
    H = n * b_x^2 .* Σ_Rinv[mis, mis]
    g = b_x .* (Σ_Rinv * Su)[mis]
    return (I + Vmo * H) \ (m_mo .+ Vmo * g)
end

"""
    fit_gaussian_mi_phylo(y, x, A; K, nugget=false, variable="x", g_tol=1e-8, iterations=1000) -> NamedTuple

Fit a Gaussian GLLVM with a **species-level** continuous predictor `x` (length
`p`, one value per species/row of `y`, may contain `missing`/`NaN`) under a
phylogenetic covariate model `x ~ N(α 1, σ_x² A)`, where `A` is the `p × p`
phylogenetic correlation matrix. The missing `x_t` are integrated out by
full-information maximum likelihood, borrowing phylogenetic information across
related species (model-based, not impute-then-analyse).

`y` is `p × n` (species × sites). `x` enters the response mean with a global
intercept and a single slope: `y[t,s] = a + b_x x_t + Λ η_s + ε_s`.

Returns a NamedTuple with `b_x`, global intercept `a`, covariate-model params
`α`, `σ_x`, residual `σ_eps`, loadings `Λ` (`p × K`), the EBLUPs `eblup_x`
(length `p`; observed values at observed species, `E[x_t | Y, x_obs]` at missing
species), `logLik`, `converged`, and `n_missing`.

Faithful to gllvmTMB's `mi()` phylogenetic predictor (design Phase 3). Closed
form, exact for the all-Gaussian case — no Laplace.

`nugget = true` fits gllvmTMB's full covariate model, the Pagel partition
`x = α + sd_x g_x + e` with `g_x ~ N(0, A)` and an independent residual
`e ~ N(0, σ_mi² I)`, so `x ~ N(α 1, sd_x² A + σ_mi² I)`. The result then also
carries `sd_x` (the phylogenetic SD; `σ_x` holds the same value), `sigma_mi`
(the residual SD), `nugget = true` and `variable` (the predictor name used by
[`phylo_signal_mi`](@ref)). The default `nugget = false` keeps the
one-variance model `x ~ N(α 1, σ_x² A)` (the `σ_mi → 0` limit) and its result
unchanged.
"""
function fit_gaussian_mi_phylo(y::AbstractMatrix, x::AbstractVector,
                               A::AbstractMatrix; K::Integer,
                               nugget::Bool = false, variable::AbstractString = "x",
                               g_tol::Real = 1e-8, iterations::Integer = 1000)
    p, n = size(y)
    length(x) == p ||
        throw(ArgumentError("length(x) = $(length(x)) must equal p = $p (x is species-level)."))
    (size(A, 1) == p && size(A, 2) == p) ||
        throw(ArgumentError("A must be p × p = $p × $p; got $(size(A))."))
    K ≥ 1 || throw(ArgumentError("K must be ≥ 1."))
    # The warm start takes the K leading eigenvectors of a p × p matrix, and a p × K
    # loading matrix has rank at most p: K > p used to end in a raw `BoundsError`.
    K ≤ p || throw(ArgumentError(
        "fit_gaussian_mi_phylo: K must be at most the number of traits p (got K = $K, p = $p)."))

    isobs = [!(ismissing(xi) || (xi isa Real && isnan(xi))) for xi in x]
    obs = findall(isobs)
    mis = findall(!, isobs)
    length(obs) ≥ 1 || throw(ArgumentError("x has no observed values."))
    _check_mi_x_values("fit_gaussian_mi_phylo", x, t -> "x[$t]")
    bady = findfirst(v -> !(v isa Real && isfinite(v)), y)
    bady === nothing || throw(ArgumentError(
        "fit_gaussian_mi_phylo: y[$(bady[1]), $(bady[2])] = $(y[bady]) is missing or not finite; " *
        "this fitter has no response mask, so pass a complete y."))
    Af = Float64.(A)
    # an asymmetry up to 1e-5 of the largest entry is accepted as rounding
    maximum(abs, Af .- Af') <= 1e-5 * maximum(abs, Af) || throw(ArgumentError(
        "fit_gaussian_mi_phylo: A must be symmetric (a phylogenetic correlation matrix)."))
    xo = Float64[Float64(x[i]) for i in obs]
    pc = _mi_phylo_precompute(Float64.(A), obs, mis)

    # warm start
    ȳ = vec(Statistics.mean(y, dims = 2))
    α0 = Statistics.mean(xo)
    σx0 = max(Statistics.std(xo), 1e-2)
    xfill = fill(α0, p)
    xfill[obs] = xo
    xc = xo .- α0
    b_x0 = sum(xc .* (ȳ[obs] .- Statistics.mean(ȳ[obs]))) / max(sum(abs2, xc), 1e-8)
    a0 = Statistics.mean(ȳ) - b_x0 * Statistics.mean(xfill)
    Yc = y .- (a0 .+ b_x0 .* xfill)
    C = Symmetric((Yc * Yc') ./ n)
    E = eigen(C)
    idx = sortperm(E.values, rev = true)[1:K]
    Λ0 = E.vectors[:, idx] .* sqrt.(max.(E.values[idx] .- 1e-2, 1e-2))'
    σe0 = sqrt(max(Statistics.mean(E.values[1:max(1, p - K)]), 1e-2))

    if nugget
        return _fit_gaussian_mi_phylo_nugget(y, xo, obs, mis, Float64.(A), p, n, K,
                                             a0, b_x0, α0, σx0, σe0, Λ0, g_tol,
                                             iterations, variable)
    end

    params0 = vcat(a0, b_x0, α0, log(σx0), log(σe0), vec(Λ0))
    nll(θ) = _mi_phylo_nll(θ, y, xo, obs, mis, pc, p, n, K)

    opts = Optim.Options(g_tol = g_tol, iterations = iterations)
    res = Optim.optimize(nll, params0, Optim.LBFGS(), opts; autodiff = :forward)
    θ = Optim.minimizer(res)

    a = θ[1]
    b_x = θ[2]
    α = θ[3]
    σ_x = exp(θ[4])
    σ_eps = exp(θ[5])
    Λ = reshape(θ[6:(5 + p * K)], p, K)

    # EBLUPs: posterior of the missing x given Y and the observed x.
    eblup = Vector{Float64}(undef, p)
    eblup[obs] = xo
    if !isempty(mis)
        Σ_R = Λ * Λ' + σ_eps^2 * I
        Σ_Rinv = inv(Symmetric(Σ_R))
        xtil_o = zeros(p)
        xtil_o[obs] = xo
        U = y .- (a .+ b_x .* xtil_o)
        Su = vec(sum(U, dims = 2))
        Vmo = σ_x^2 .* pc.Acond
        m_mo = α .+ pc.Creg * (xo .- α)
        eblup[mis] = _mi_phylo_eblup_missing(Vmo, m_mo, Σ_Rinv, Su, mis, n, b_x)
    end

    return (b_x = b_x, a = a, α = α, σ_x = σ_x, σ_eps = σ_eps, Λ = Λ,
            eblup_x = eblup, logLik = _fit_verdict(res)[1],
            converged = _fit_verdict(res)[2], n_missing = length(mis))
end

# ---- Residual (nugget) covariate model and phylo_signal_mi ------------------
#
# gllvmTMB's phylogenetic covariate model is the Pagel partition
#   x = α + sd_x g_x + e,   g_x ~ N(0, A),   e ~ N(0, σ_mi² I),
# so x ~ N(α 1, V) with V = sd_x² A + σ_mi² I. With nugget = true,
# fit_gaussian_mi_phylo fits this model; the marginal is the same closed form
# as above with σ_x² A replaced by V (V is rebuilt per evaluation because it
# now depends on two parameters). As σ_mi → 0 it reduces to the one-variance
# model above, which stays the default.

# Conditional pieces of x_m given x_o under x ~ N(α1, V).
function _mi_phylo_cond(V::AbstractMatrix, obs::AbstractVector{<:Integer},
                        mis::AbstractVector{<:Integer})
    cholVoo = cholesky(Symmetric(V[obs, obs]); check = false)
    # non-PD V (a trial point in the line search): callers return +Inf
    issuccess(cholVoo) || return cholVoo, nothing, nothing
    if isempty(mis)
        T = eltype(V)
        return cholVoo, zeros(T, 0, length(obs)), zeros(T, 0, 0)
    end
    Creg = Matrix(transpose(cholVoo \ Matrix(transpose(V[mis, obs]))))
    Vc = V[mis, mis] .- Creg * V[obs, mis]
    Vcond = (Vc .+ transpose(Vc)) ./ 2
    return cholVoo, Creg, Vcond
end

# Param layout: [a, b_x, α, log_sd_x, log_σeps, vec(Λ) (p*K), log_σ_mi]
function _mi_phylo_nugget_nll(params, y, xo, obs, mis, A, p::Int, n::Int, K::Int)
    T = eltype(params)
    a = params[1]
    b_x = params[2]
    α = params[3]
    sdx2 = exp(2 * params[4])
    σe2 = exp(2 * params[5])
    Λ = reshape(@view(params[6:(5 + p * K)]), p, K)
    σm2 = exp(2 * params[6 + p * K])
    V = sdx2 .* A .+ σm2 .* Matrix{Float64}(I, p, p)
    cholVoo, Creg, Vcond = _mi_phylo_cond(V, obs, mis)
    Creg === nothing && return convert(T, Inf)

    rxo = xo .- α
    po = length(obs)
    lpxo = -0.5 * (po * log(2π) + logdet(cholVoo) + dot(rxo, cholVoo \ rxo))

    xtil = Vector{T}(undef, p)
    xtil[obs] = xo
    B = zeros(T, p, p)
    if !isempty(mis)
        xtil[mis] = α .+ Creg * rxo
        @views B[mis, mis] = (b_x^2) .* Vcond
    end

    mean_s = a .+ b_x .* xtil
    Σ_R = Λ * Λ' + (σe2 + 1e-8) * I
    R = y .- mean_s
    rbar = vec(sum(R, dims = 2)) ./ n
    cholA = cholesky(Symmetric(Σ_R); check = false)
    issuccess(cholA) || return convert(T, Inf)
    cholAnB = cholesky(Symmetric(Σ_R .+ n .* B); check = false)
    issuccess(cholAnB) || return convert(T, Inf)
    logdetC = (n - 1) * logdet(cholA) + logdet(cholAnB)

    quad = zero(T)
    @inbounds for s in 1:n
        rs = @view R[:, s]
        quad += dot(rs, cholA \ rs)
    end
    quad += -n * dot(rbar, cholA \ rbar) + n * dot(rbar, cholAnB \ rbar)
    lpY = -0.5 * (p * n * log(2π) + logdetC + quad)
    return -(lpxo + lpY)
end

function _fit_gaussian_mi_phylo_nugget(y, xo, obs, mis, A, p, n, K, a0, b_x0, α0,
                                       σx0, σe0, Λ0, g_tol, iterations, variable)
    # Start with the variance of x split between the phylogenetic field and the
    # residual, both strictly inside the parameter space.
    params0 = vcat(a0, b_x0, α0, log(0.8 * σx0), log(σe0), vec(Λ0), log(0.6 * σx0))
    nllN = θ -> _mi_phylo_nugget_nll(θ, y, xo, obs, mis, A, p, n, K)
    opts = Optim.Options(g_tol = g_tol, iterations = iterations)
    res = Optim.optimize(nllN, params0, Optim.LBFGS(), opts; autodiff = :forward)
    θ = Optim.minimizer(res)

    a = θ[1]
    b_x = θ[2]
    α = θ[3]
    sd_x = exp(θ[4])
    σ_eps = exp(θ[5])
    Λ = reshape(θ[6:(5 + p * K)], p, K)
    sigma_mi = exp(θ[6 + p * K])

    eblup = Vector{Float64}(undef, p)
    eblup[obs] = xo
    if !isempty(mis)
        V = sd_x^2 .* A .+ sigma_mi^2 .* Matrix{Float64}(I, p, p)
        _, Creg, Vmo = _mi_phylo_cond(V, obs, mis)
        Σ_R = Λ * Λ' + σ_eps^2 * I
        Σ_Rinv = inv(Symmetric(Σ_R))
        xtil_o = zeros(p)
        xtil_o[obs] = xo
        U = y .- (a .+ b_x .* xtil_o)
        Su = vec(sum(U, dims = 2))
        m_mo = α .+ Creg * (xo .- α)
        eblup[mis] = _mi_phylo_eblup_missing(Vmo, m_mo, Σ_Rinv, Su, mis, n, b_x)
    end

    ll, conv = _fit_verdict(res)
    return (b_x = b_x, a = a, α = α, σ_x = sd_x, sd_x = sd_x, sigma_mi = sigma_mi,
            σ_eps = σ_eps, Λ = Λ, eblup_x = eblup, logLik = ll, converged = conv,
            n_missing = length(mis), nugget = true, variable = String(variable))
end

"""
    phylo_signal_mi(object; variable = nothing, threshold = 0.1, warn = false) -> NamedTuple

Phylogenetic-signal diagnostic for a modelled missing predictor, the Julia
counterpart of gllvmTMB's `phylo_signal_mi()`.

`object` is a fit from [`fit_gaussian_mi_phylo`](@ref) with `nugget = true`,
whose covariate model is the Pagel partition `x = α + sd_x g_x + e`,
`g_x ~ N(0, A)`, `e ~ N(0, σ_mi² I)`. The statistic is an effective Pagel's
lambda for the covariate,

    lambda = sd_x² / (sd_x² + sigma_x²),

the share of species-level variance in `x` carried by the phylogenetic field
(`sigma_x` is the residual SD `σ_mi`, named as in gllvmTMB). `lambda` near 1
means strong signal (informative borrowing); near 0 means the covariate model
is close to an independent model. It is an interpretation aid and does not
change the fit.

- `variable`: the missing-predictor name; defaults to the only modelled
  missing predictor (the fit's `variable` field, `"x"` by default).
- `threshold`: lambda below this is flagged as weak (default `0.1`).
- `warn`: when `true` and the signal is weak, emit a warning against
  over-interpreting the conditional modes (`eblup_x`).

Returns `(variable, lambda, sd_x, sigma_x, weak, threshold)`. `lambda` is `NaN`
when `sd_x² + sigma_x²` is not finite and positive.

A fit made with the default `nugget = false` has no residual SD and throws an
`ArgumentError` asking for a refit with `nugget = true`.
"""
function phylo_signal_mi(object; variable = nothing, threshold::Real = 0.1,
                         warn::Bool = false)
    is_mi = object isa NamedTuple &&
            (haskey(object, :eblup_x) || haskey(object, :μ_x) || haskey(object, :Σx))
    is_mi || throw(ArgumentError(
        "This fit has no modelled missing predictors. " *
        "`phylo_signal_mi` needs a fitted phylogenetic missing-predictor model " *
        "(`fit_gaussian_mi_phylo`)."))
    predictor_names = [haskey(object, :variable) ? String(object.variable) : "x"]
    if variable === nothing
        variable = predictor_names[1]
    end
    variable = String(variable)
    variable in predictor_names || throw(ArgumentError(
        "Unknown modelled missing predictor \"$variable\". Available modelled " *
        "missing predictor: \"$(predictor_names[1])\"."))
    (haskey(object, :α) && haskey(object, :eblup_x)) || throw(ArgumentError(
        "\"$variable\" does not have a phylogenetic covariate model. " *
        "`phylo_signal_mi` applies to `fit_gaussian_mi_phylo` fits only."))
    (haskey(object, :sd_x) && haskey(object, :sigma_mi)) || throw(ArgumentError(
        "Phylogenetic-signal statistics are unavailable for \"$variable\". " *
        "Refit with `fit_gaussian_mi_phylo(...; nugget = true)`, which fits the " *
        "residual SD of the covariate model."))
    sd_x = Float64(object.sd_x)
    sigma_x = Float64(object.sigma_mi)
    denom = sd_x^2 + sigma_x^2
    lambda = (isfinite(denom) && denom > 0) ? sd_x^2 / denom : NaN
    weak = isfinite(lambda) && lambda < threshold
    if warn && weak
        @warn "Phylogenetic signal in \"$variable\" is weak (effective lambda ~ $(round(lambda, digits = 3))). " *
              "The phylogenetic covariate model is approximately equivalent to an independent model; " *
              "the borrowed imputation should not be over-interpreted. " *
              "Do not feed a weak-signal imputed value into a downstream phylogenetic analysis as if it were observed."
    end
    return (variable = variable, lambda = lambda, sd_x = sd_x, sigma_x = sigma_x,
            weak = weak, threshold = threshold)
end
