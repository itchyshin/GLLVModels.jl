# Missing-predictor FIML for the Gaussian GLLVM — the mi() axis, Phase-2a slice.
#
# A single site-level continuous predictor x (one value per site, possibly
# `missing`) enters the response mean with a slope b_x broadcast across all
# traits (gllvmTMB's mi() unit-level semantic). x is given a covariate model
# x_s ~ N(μ_x + Z_s·γ, σ_x²) — an optional matrix Z of auxiliary site-level
# predictors (the design's "explicit covariate model"; Z = nothing gives the
# intercept-only model x_s ~ N(μ_x, σ_x²)). The missing x_s are integrated out
# in CLOSED FORM, because (y_s, x_s) is jointly Gaussian — full-information
# maximum likelihood, NOT impute-then-analyse.
#
# Per site s, with η_s ~ N(0, I_K), ε_s ~ N(0, σ_eps² I_p), m_x = μ_x + Z_s·γ:
#   x_s = m_x + e_x,           e_x ~ N(0, σ_x²)
#   y_s = a + b_x x_s 1_p + Λ_B η_s + ε_s
# so the joint of (y_s, x_s) is Gaussian. FIML over observed cells:
#   • x_s observed → log N(y_s | x_s) + log N(x_s)         (condition on x)
#       with Cov(y_s | x_s) = Λ_B Λ_Bᵀ + σ_eps² I
#   • x_s missing  → log N(y_s) marginal                   (integrate out x)
#       with Cov(y_s) = Λ_B Λ_Bᵀ + σ_eps² I + b_x² σ_x² 11ᵀ
#                     = Λ_aug Λ_augᵀ + σ_eps² I,  Λ_aug = [Λ_B | b_x σ_x 1_p]
# Both per-site densities are `low-rank + σ²I`, so one Woodbury kernel serves
# both (rank K observed, rank K+1 missing). No Laplace, no formula parser.
#
# Closed form is exact for Gaussian y + Gaussian x; b_x and σ_x are jointly
# identified because x is observed at the non-missing sites. Non-Gaussian
# responses or discrete/structured missing predictors need the Laplace
# augmented-latent path (out of scope for this slice).
#
# Reference: gllvmTMB mi() Phase 2a (continuous site-level predictor);
# Little & Rubin 2002 (FIML for missing data).

using LinearAlgebra

# 0.5 (p log 2π + logdet Σ + rᵀ Σ⁻¹ r) for Σ = L Lᵀ + s2 I_p, L is p×m, via the
# matrix-determinant lemma + Woodbury (only an m×m factorisation; m = K or K+1).
function _mi_lowrank_halfnll(r::AbstractVector, L::AbstractMatrix, s2::Real)
    p, m = size(L)
    # With m ≥ p (as many factors as traits) nothing is low-rank, and the Woodbury form
    # subtracts nearly equal numbers and divides by s2: the value and gradient are lost as
    # s2 → 0, and the line search stops with an AssertionError. Factorise Σ (p×p) itself.
    if m ≥ p
        cholΣ = cholesky(Symmetric(L * L' + s2 * I); check = false)
        issuccess(cholΣ) || return convert(promote_type(eltype(r), eltype(L), typeof(s2)), Inf)
        return 0.5 * (p * log(2π) + logdet(cholΣ) + dot(r, cholΣ \ r))
    end
    M = (L' * L) ./ s2 + I            # m×m
    cholM = cholesky(Symmetric(M); check = false)
    # an extreme line-search trial point can make M numerically indefinite: report +Inf so the
    # line search backs off, instead of throwing PosDefException out of the fit
    issuccess(cholM) || return convert(promote_type(eltype(r), eltype(L), typeof(s2)), Inf)
    logdetΣ = p * log(s2) + logdet(cholM)
    Ltr = L' * r
    w = cholM \ (Ltr ./ s2)           # M⁻¹ (Lᵀ r / s2)
    Σinv_r = (r .- L * w) ./ s2
    return 0.5 * (p * log(2π) + logdetΣ + dot(r, Σinv_r))
end

# Σ⁻¹ r for Σ = L Lᵀ + s2 I (concrete post-fit use, e.g. EBLUPs).
function _mi_lowrank_solve(r::AbstractVector, L::AbstractMatrix, s2::Real)
    size(L, 2) ≥ size(L, 1) && return cholesky(Symmetric(L * L' + s2 * I)) \ r   # as above
    M = (L' * L) ./ s2 + I
    w = cholesky(Symmetric(M)) \ (L' * r ./ s2)
    return (r .- L * w) ./ s2
end

# Param layout: [a (p), b_x (1), μ_x (1), γ (q_z), log_σx (1), log_σeps (1), vec(Λ) (p*K)]
# `oidx` is `nothing` (every response observed) or, per site, the indices of the observed traits;
# a site's unobserved responses then contribute nothing (gllvmTMB's response = "include").
function _mi_fiml_nll(params, y, xobs, isobs, Z, p::Int, n::Int, K::Int, q_z::Int,
                      oidx::Union{Nothing,Vector{Vector{Int}}} = nothing)
    T = eltype(params)
    a = @view params[1:p]
    b_x = params[p + 1]
    μ_x = params[p + 2]
    γ = q_z > 0 ? (@view params[(p + 3):(p + 2 + q_z)]) : nothing
    base = p + 2 + q_z
    log_σx = params[base + 1]
    σ_x2 = exp(2 * log_σx)
    σ_eps2 = exp(2 * params[base + 2])
    Λ = reshape(@view(params[(base + 3):(base + 2 + p * K)]), p, K)
    Λ_aug = hcat(Λ, (b_x * exp(log_σx)) .* ones(T, p))

    nll = zero(T)
    @inbounds for s in 1:n
        m_x = q_z > 0 ? (μ_x + dot(@view(Z[s, :]), γ)) : μ_x
        if oidx === nothing || length(oidx[s]) == p
            ys = @view y[:, s]
            if isobs[s]
                r = ys .- (a .+ b_x * xobs[s])
                nll += _mi_lowrank_halfnll(r, Λ, σ_eps2)
            else
                r = ys .- (a .+ b_x * m_x)
                nll += _mi_lowrank_halfnll(r, Λ_aug, σ_eps2)
            end
        elseif !isempty(oidx[s])
            o = oidx[s]
            ys = @view y[o, s]
            ao = @view a[o]
            if isobs[s]
                r = ys .- (ao .+ b_x * xobs[s])
                nll += _mi_lowrank_halfnll(r, Λ[o, :], σ_eps2)
            else
                r = ys .- (ao .+ b_x * m_x)
                nll += _mi_lowrank_halfnll(r, Λ_aug[o, :], σ_eps2)
            end
        end
        if isobs[s]
            nll += 0.5 * (log(2π) + 2 * log_σx + (xobs[s] - m_x)^2 / σ_x2)
        end
    end
    return nll
end

# Backward-compatible intercept-only form (no Z); same param layout as q_z = 0.
_mi_fiml_nll(params, y, xobs, isobs, p::Int, n::Int, K::Int) =
    _mi_fiml_nll(params, y, xobs, isobs, nothing, p, n, K, 0)

# Centre and scale used to standardise a predictor inside the missing-predictor fitters: the
# mean and SD of its observed values. The scale is 1 when the SD is zero or cannot be computed
# (one observed value, a constant column, non-finite entries), so the predictor is then only
# centred, or left as given. An SD no larger than the rounding error of the mean counts as zero:
# a constant column such as fill(0.1, n) has a computed SD near 1e-17, not 0.
function _mi_center_scale(xo::AbstractVector{<:Real})
    m = Statistics.mean(xo)
    isfinite(m) || return (0.0, 1.0)
    s = length(xo) > 1 ? Statistics.std(xo) : 1.0
    return (isfinite(s) && s > 64 * eps(Float64) * maximum(abs, xo)) ? (m, s) : (m, 1.0)
end

# Data in standard units, so that the start values, the first step and the stopping rule of the
# optimiser do not depend on the units of y, x or Z (docs/dev-log/decisions/mi-fiml-units.md).
# x and each column of Z are centred and scaled by `_mi_center_scale`. y is centred by trait over
# its observed cells and divided by one common scale, because b_x and σ_eps are shared by the
# traits. That scale is the root mean square of y about per-trait least-squares lines on x with one
# slope, over the cells whose x is observed: with a strong slope the total spread of y is far
# larger than its residual spread, and scaling by the total made the optimiser slower and, at
# very strong slopes, less reliable (measured in that note). The total spread is used when the
# residual one is zero or at rounding level. Masked cells of y and missing x are stored as 0. The
# packed parameters map back as θ = A θs + k, a missing x as x = x_m + x_s xs, and the
# log-likelihood as loglik = loglik_s - ll_shift.
function _mi_fiml_standardise(y::AbstractMatrix, yobs::AbstractMatrix{Bool},
                              xobs::Vector{Float64}, isobs::Vector{Bool},
                              Z::Union{Nothing,Matrix{Float64}}, K::Integer)
    p, n = size(y)
    q = Z === nothing ? 0 : size(Z, 2)
    x_m, x_s = _mi_center_scale(xobs[isobs])
    xs = [isobs[s] ? (xobs[s] - x_m) / x_s : 0.0 for s in 1:n]
    y_m = [Statistics.mean(Float64(y[t, s]) for s in 1:n if yobs[t, s]) for t in 1:p]
    ys = [yobs[t, s] ? Float64(y[t, s]) - y_m[t] : 0.0 for t in 1:p, s in 1:n]
    W = yobs .& isobs'                              # the cells with y and x both observed
    nw = max.(vec(sum(W, dims = 2)), 1)
    xd = (xs' .- (W * xs) ./ nw) .* W               # x and y centred by trait over those cells
    yd = (ys .- vec(sum(ys .* W, dims = 2)) ./ nw) .* W
    sxx = sum(abs2, xd)
    b0 = sxx > 0 ? dot(xd, yd) / sxx : 0.0
    y_res = sqrt(sum(abs2, yd .- b0 .* xd) / max(count(W), 1))
    y_tot = sqrt(sum(abs2, ys) / count(yobs))
    tiny = 64 * eps(Float64) * max(maximum(abs, y_m), y_tot)
    y_s = (isfinite(y_res) && y_res > tiny) ? y_res : (isfinite(y_tot) && y_tot > tiny) ? y_tot : 1.0
    ys ./= y_s
    z_m, z_s, Zs = zeros(q), ones(q), Z
    if q > 0
        for j in 1:q
            z_m[j], z_s[j] = _mi_center_scale(view(Z, :, j))
        end
        Zs = (Z .- z_m') ./ z_s'
    end
    base = p + 2 + q
    npar = base + 2 + p * K
    A = Matrix{Float64}(I, npar, npar)          # the two log SDs keep their unit entry
    k = zeros(npar)
    for t in 1:p                                # a_t = ȳ_t + y_s a_s,t - b_x x_m
        A[t, t] = y_s
        A[t, p + 1] = -(y_s / x_s) * x_m
        k[t] = y_m[t]
    end
    A[p + 1, p + 1] = y_s / x_s                 # b_x
    A[p + 2, p + 2] = x_s                       # μ_x = x_m + x_s μ_s - Σ_j z_m[j] γ_j
    k[p + 2] = x_m
    for j in 1:q
        A[p + 2 + j, p + 2 + j] = x_s / z_s[j]  # γ_j
        A[p + 2, p + 2 + j] = -x_s * z_m[j] / z_s[j]
    end
    k[base + 1] = log(x_s)                      # log σ_x
    k[base + 2] = log(y_s)                      # log σ_eps
    for i in (base + 3):npar                    # Λ
        A[i, i] = y_s
    end
    ll_shift = count(isobs) * log(x_s) + count(yobs) * log(y_s)
    return (y = ys, x = xs, Z = Zs, A = A, k = k, x_m = x_m, x_s = x_s, ll_shift = ll_shift)
end

"""
    fit_gaussian_mi_fiml(y, x; K, Z=nothing, g_tol=1e-8, iterations=1000,
                         missing=nothing, impute=nothing) -> NamedTuple

Fit a Gaussian GLLVM with one site-level continuous predictor `x` whose missing
entries are integrated out by full-information maximum likelihood. `y` is `p × n`
(traits × sites); `x` is length `n` (one value per site) and may contain
`missing` or `NaN`. `y` may also contain `missing` or `NaN` cells: those responses contribute
nothing and the rest of each site enters the observed-data likelihood, as gllvmTMB's
`miss_control(response = "include", predictor = "model")` (a site with no observed response
contributes only its covariate density when `x` is observed there, and nothing otherwise). Every
trait needs at least one observed response. The predictor enters the response mean with a single slope
`b_x` broadcast across all traits, and is modelled as `x ~ N(μ_x + Z·γ, σ_x²)`,
where `Z` is an optional `n × q` matrix of auxiliary site-level predictors for
the covariate (imputation) model (`Z = nothing` ⇒ intercept-only).

`missing` and `impute` are the gllvmTMB front end. Omit both to keep the
historical call. Pass `missing = miss_control(predictor = "model")` and,
optionally, `impute = impute_model(@formula(x ~ z))` (or the bare formula, which
is Gaussian sugar). `Z` then has one column per right-hand-side covariate, in
that order, and no intercept column. `predictor = "fail"` raises `ArgumentError`.
With `response = "drop"` (the `miss_control` default), a site with no observed response is
removed first, with its `x` and `Z` rows, as gllvmTMB drops NA-response rows before building
the unit; `eblup_x` then has one entry per retained site. `response = "include"` keeps it.

Returns a NamedTuple with `b_x`, the per-trait intercepts `a`, covariate-model
params `μ_x`, `γ` (length `q`), `σ_x`, residual `σ_eps`, loadings `Λ` (`p × K`),
the conditional modes `eblup_x` (one entry per retained site; observed values at observed sites,
`E[x_s | y_s]` at missing sites, given the site's observed responses), `kept_sites`
(the original site indices of those entries; every input site when `response = "include"`
or when `missing` is omitted), `logLik`, `converged`,
`n_missing` (missing `x` entries) and `n_missing_y` (missing response cells).

The optimiser works in standard units: `x` and each column of `Z` are centred and divided by
their SD, and `y` is centred by trait and divided by one common scale. The estimates, the
conditional modes and the log-likelihood are mapped back to the units of the data. A change of
units or origin of `x`, of a column of `Z`, or of `y` (one factor for all traits, any shift per
trait) therefore changes the fit only through rounding. `g_tol` applies on that scale.

Rounding can still decide the result in five cases: the likelihood has several local maxima; the
run stops at `iterations`, which traits on very different scales or a very strong slope can cause;
`K = p - 1` and only 1 to `p + 1` sites have `x` and every response observed, where the likelihood
has no maximum (`σ_eps` runs to 0); the observed `x` are constant or an exact linear function of
`Z`, where it has none either (`σ_x` runs to 0); and `K = p`, always so with one trait, where the
data determine `Λ Λ' + σ_eps² I` but not `σ_eps` and `Λ` separately.

Faithful to gllvmTMB's `mi()` Phase 2a (continuous site-level predictor). The
closed-form FIML is exact for the all-Gaussian case — no imputation, no Laplace.
"""
function fit_gaussian_mi_fiml(y::AbstractMatrix, x::AbstractVector; K::Integer,
                              Z::Union{Nothing,AbstractMatrix} = nothing,
                              g_tol::Real = 1e-8, iterations::Integer = 1000,
                              missing::Union{Nothing,MissControl} = nothing,
                              impute = nothing)
    imp = _standardize_impute(impute)
    _check_mi_front_end(missing, imp, x, Z)
    p, n = size(y)
    yobs = [!(ismissing(v) || (v isa Real && isnan(v))) for v in y]
    kept_sites = collect(1:n)
    if missing !== nothing && missing.response == "drop"
        keep = [s for s in 1:n if any(view(yobs, :, s))]
        kept_sites = keep
        if length(keep) < n
            @info "response = \"drop\": dropped $(n - length(keep)) site(s) with no observed response, " *
                  "including their x and Z rows." maxlog = 1
            length(x) == n ||
                throw(ArgumentError("length(x) = $(length(x)) must equal n_sites = $n."))
            Z === nothing || size(Z, 1) == n ||
                throw(ArgumentError("Z must have n_sites = $n rows; got $(size(Z, 1))."))
            y, x, yobs = y[:, keep], x[keep], yobs[:, keep]
            Z === nothing || (Z = Z[keep, :])
            n = length(keep)
        end
    end
    all(any(view(yobs, t, :)) for t in 1:p) ||
        throw(ArgumentError("every trait (row of y) needs at least one observed response."))
    n_missing_y = count(!, yobs)
    oidx = n_missing_y == 0 ? nothing : [findall(view(yobs, :, s)) for s in 1:n]
    length(x) == n ||
        throw(ArgumentError("length(x) = $(length(x)) must equal n_sites = $n."))
    K ≥ 1 || throw(ArgumentError("K must be ≥ 1."))
    # The warm start takes the K leading eigenvectors of a p × p matrix, and a p × K
    # loading matrix has rank at most p: K > p used to end in a raw `BoundsError`.
    K ≤ p || throw(ArgumentError(
        "fit_gaussian_mi_fiml: K must be at most the number of traits p (got K = $K, p = $p)."))
    q_z = Z === nothing ? 0 : size(Z, 2)
    if Z !== nothing
        size(Z, 1) == n ||
            throw(ArgumentError("Z must have n_sites = $n rows; got $(size(Z, 1))."))
        any(ismissing, Z) && throw(ArgumentError("Z must be fully observed."))
    end
    Zraw = Z === nothing ? nothing : Matrix{Float64}(Z)

    isobs = [!(ismissing(xi) || (xi isa Real && isnan(xi))) for xi in x]
    any(isobs) || throw(ArgumentError("x has no observed values."))
    _check_mi_x_values("fit_gaussian_mi_fiml", x, s -> "x[$(kept_sites[s])]")
    if Z !== nothing
        bad = findfirst(!isfinite, Zraw)
        bad === nothing || throw(ArgumentError(
            "fit_gaussian_mi_fiml: Z[$(kept_sites[bad[1]]), $(bad[2])] = $(Zraw[bad]) is not finite."))
    end
    xraw = [isobs[s] ? Float64(x[s]) : 0.0 for s in 1:n]
    n_missing = count(!, isobs)

    # The optimiser works in standard units and the estimates are mapped back at the end. The
    # model is equivariant under a change of units of y, x and Z, so the maximum is the same one.
    u = _mi_fiml_standardise(y, yobs, xraw, isobs, Zraw, K)
    y, xobs, Zf = u.y, u.x, u.Z

    # warm start
    a0 = n_missing_y == 0 ? vec(Statistics.mean(y, dims = 2)) :
         vec(sum(y, dims = 2)) ./ vec(sum(yobs, dims = 2))   # observed means (masked cells are 0)
    obs = findall(isobs)
    xo = xobs[obs]
    if q_z > 0
        D = hcat(ones(length(obs)), Zf[obs, :])
        coef = D \ xo
        μ_x0 = coef[1]
        γ0 = coef[2:end]
        σ_x0 = max(Statistics.std(xo .- D * coef), 1e-3)
    else
        μ_x0 = Statistics.mean(xo)
        γ0 = Float64[]
        σ_x0 = max(Statistics.std(xo), 1e-3)
    end
    if n_missing_y == 0
        ybar = vec(Statistics.mean(y .- a0, dims = 1))
        Yc = y .- a0
    else
        Yc = (y .- a0) .* yobs                                  # masked cells at the trait mean
        ybar = vec(sum(Yc, dims = 1)) ./ max.(vec(sum(yobs, dims = 1)), 1)
    end
    b_x0 = let xc = xo .- Statistics.mean(xo)
        sum(xc .* ybar[obs]) / max(sum(abs2, xc), 1e-8)
    end
    C = Symmetric((Yc * Yc') ./ n)
    E = eigen(C)
    idx = sortperm(E.values, rev = true)[1:K]
    Λ0 = E.vectors[:, idx] .* sqrt.(max.(E.values[idx] .- 1e-2, 1e-2))'
    σ_eps0 = sqrt(max(Statistics.mean(E.values[1:max(1, p - K)]), 1e-2))

    params0 = vcat(a0, b_x0, μ_x0, γ0, log(σ_x0), log(σ_eps0), vec(Λ0))
    nll(θ) = _mi_fiml_nll(θ, y, xobs, isobs, Zf, p, n, K, q_z, oidx)

    opts = Optim.Options(g_tol = g_tol, iterations = iterations)
    # With missing responses the default HagerZhang first step can land at an extreme point
    # (log σ_eps near -100); a backtracking line search starts from the full step and only
    # shrinks it. The complete-y path keeps the default line search.
    method = n_missing_y == 0 ? Optim.LBFGS() :
             Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking())
    res = Optim.optimize(nll, params0, method, opts; autodiff = :forward)
    θs = Optim.minimizer(res)

    base = p + 2 + q_z
    unpack(θ) = (θ[1:p], θ[p + 1], θ[p + 2], θ[(p + 3):base], exp(θ[base + 1]),
                 exp(θ[base + 2]), reshape(θ[(base + 3):(base + 2 + p * K)], p, K))
    a, b_x, μ_x, γ, σ_x, σ_eps, Λ = unpack(θs)             # standard units

    # EBLUPs: observed value, or E[x_s | y_s] at missing sites (standard units here).
    Λ_aug = hcat(Λ, (b_x * σ_x) .* ones(p))
    eblup = Vector{Float64}(undef, n)
    for s in 1:n
        if isobs[s]
            eblup[s] = xobs[s]
        else
            m_x = q_z > 0 ? (μ_x + dot(view(Zf, s, :), γ)) : μ_x
            o = oidx === nothing ? (1:p) : oidx[s]
            if isempty(o)
                eblup[s] = m_x          # no observed response: the covariate-model mean
            else
                r = y[o, s] .- (a[o] .+ b_x * m_x)
                eblup[s] = m_x + b_x * σ_x^2 * sum(_mi_lowrank_solve(r, Λ_aug[o, :], σ_eps^2))
            end
        end
    end

    # Back to the units of the data: θ = A θs + k, a missing x is x_m + x_s times its value in
    # standard units, an observed x is returned as given, and the log-likelihood loses ll_shift.
    a, b_x, μ_x, γ, σ_x, σ_eps, Λ = unpack(u.A * θs .+ u.k)
    for s in 1:n
        eblup[s] = isobs[s] ? xraw[s] : u.x_m + u.x_s * eblup[s]
    end

    _ll, _cv, _it = _fit_verdict(res)
    return (b_x = b_x, a = a, μ_x = μ_x, γ = γ, σ_x = σ_x, σ_eps = σ_eps, Λ = Λ,
            eblup_x = eblup, kept_sites = kept_sites, logLik = _ll - u.ll_shift,
            converged = _cv, n_missing = n_missing, n_missing_y = n_missing_y)
end
