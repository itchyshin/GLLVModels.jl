# Two-level (between- vs within-individual) reduced-rank Gaussian GLLVM —
# the behavioural-syndromes decomposition (paper Eq 11).
#
# Model, per trait t of observation j on individual i:
#   y_ijt = μ_t + (Λ_B z_B,i)[t] + s_B,it + (Λ_W z_W,ij)[t] + s_W,ijt
# with z_B,i ~ N(0, I_{K_B}), z_W,ij ~ N(0, I_{K_W}),
#      s_B,i ~ N(0, diag(σ²_B)), s_W,ij ~ N(0, diag(σ²_W)).
#
# The between block is SHARED across all observations of an individual (the
# syndrome): cov contribution Σ_B = Λ_B Λ_Bᵀ + diag(σ²_B), p×p, common to every
# observation of i. The within block + observation residual are INDEPENDENT per
# observation (the state): Σ_W = Λ_W Λ_Wᵀ + diag(σ²_W), p×p, per observation.
#
# Stacking the n_i observations of individual i (n_i·p vector, observation-major)
# gives covariance
#   Σ_i = I_{n_i} ⊗ Σ_W + J_{n_i} ⊗ Σ_B,   J_{n_i} = 1 1ᵀ (rank 1).
# This is the SAME rotation-trick structure as the grouped-intercept / phylo
# paths: J_{n_i} has eigenvalue n_i (eigenvector 1/√n_i) and n_i−1 zeros, so in a
# basis whose first row is 1/√n_i the block is block-diagonal
# diag(Σ_W + n_i Σ_B, Σ_W, …, Σ_W). Hence per individual
#   logdet Σ_i = logdet(Σ_W + n_i Σ_B) + (n_i − 1)·logdet(Σ_W)
#   yᵢ' Σ_i⁻¹ yᵢ = n_i·m_i'(Σ_W + n_i Σ_B)⁻¹ m_i + tr(Y_ic' Σ_W⁻¹ Y_ic)
# with m_i the per-trait mean over i's observations and Y_ic the centred
# residuals. Individuals are independent ⇒ ℓ = Σ_i ℓ_i. Both p×p covariances
# (Σ_W and Σ_W + n_i Σ_B) are factored by a dense p×p Cholesky; p is small in the
# two-level regime. A Woodbury solve on the K×K core is deliberately NOT used for
# Σ_W: its subtractive form loses the quadratic form when a σ²_W[t] is tiny
# relative to Λ_W[t,:]² (overstating ℓ by up to hundreds of nats; GATE 1b in
# test/test_twolevel.jl). AD-clean (verified against a central FD gradient).
#
# μ_t (per-trait grand mean) is profiled out analytically as the GLS mean
#   μ̂(θ) = (Σ_i n_i M_i⁻¹)⁻¹ Σ_i n_i M_i⁻¹ m_i,   M_i = Σ_W + n_i Σ_B,
# (`profile_mean = true`). With equal group sizes μ̂ is the plain mean of all
# observations for every θ, so centring y once is the same thing; with unequal
# group sizes it is not (the plain mean over-weights large groups), and μ̂ moves
# with θ. For the recovery test the data are centred so μ = 0.

# Build Σ = Λ Λᵀ + diag(σ²_diag) DENSELY (for Σ_W, Σ_B and the Σ_W + n_i Σ_B sum;
# a direct dense p×p chol is simplest, stays accurate when a diagonal entry is
# tiny, and p is small in the two-level regime). Symmetrised before factoring.
function _dense_sigma(Λ::AbstractMatrix, σ²_diag::AbstractVector)
    p = size(Λ, 1)
    T = promote_type(eltype(Λ), eltype(σ²_diag))
    A = Matrix{T}(Λ * Λ')
    @inbounds for t in 1:p
        A[t, t] += σ²_diag[t]
    end
    return (A + A') ./ 2
end

# ---------------------------------------------------------------------------
# Two-level marginal log-likelihood. `ind_idx` is a vector of column-index
# vectors, one per individual. `profile_mean = false` (default) takes y as
# already centred (μ = 0); `profile_mean = true` evaluates at the GLS mean
# μ̂(θ) of the header, i.e. the likelihood maximised over the per-trait mean.
# ---------------------------------------------------------------------------
function _twolevel_loglik(y::AbstractMatrix, ind_idx::Vector{Vector{Int}},
        Λ_B::AbstractMatrix, σ²_B::AbstractVector,
        Λ_W::AbstractMatrix, σ²_W::AbstractVector; profile_mean::Bool = false)
    p, ntot = size(y)
    T = promote_type(eltype(y), eltype(Λ_B), eltype(σ²_B), eltype(Λ_W), eltype(σ²_W))

    # Within block Σ_W = Λ_W Λ_Wᵀ + diag(σ²_W): used for EVERY individual's
    # centred part, so factor once. A dense p×p Cholesky, not a Woodbury
    # solve: the subtractive Woodbury form D⁻¹V − D⁻¹Λ(I + ΛᵀD⁻¹Λ)⁻¹ΛᵀD⁻¹V
    # cancels terms of size Λ²/σ²_W[t] and loses the quadratic form when a
    # σ²_W[t] is tiny relative to Λ_W[t,:]² (see GATE 1b in
    # test/test_twolevel.jl; same choice as src/families/gaussian_pervar.jl).
    # A failed factorisation is reported as a failed evaluation (-Inf).
    ΣW = _dense_sigma(Λ_W, σ²_W)
    cW = cholesky(Symmetric(ΣW); check = false)
    issuccess(cW) || return convert(T, -Inf)
    logdetΣW = logdet(cW)

    # Between block Σ_B = Λ_B Λ_Bᵀ + diag(σ²_B): only ever enters as
    # Σ_W + n_i Σ_B, which we factor per distinct n_i. Cache by group size.
    ΣB = _dense_sigma(Λ_B, σ²_B)
    mean_cache = Dict{Int, Any}()        # n_i -> (cholesky(Σ_W + n_i Σ_B), logdet)
    function mean_factor(ni::Int)
        return get!(mean_cache, ni) do
            M = ΣW .+ ni .* ΣB
            cM = cholesky(Symmetric((M + M') ./ 2); check = false)
            (cM, issuccess(cM) ? logdet(cM) : zero(T))
        end
    end

    # GLS mean μ̂ = (Σ_i n_i M_i⁻¹)⁻¹ Σ_i n_i M_i⁻¹ m_i. M_i depends on i only
    # through n_i, so the sums are accumulated per distinct group size: one
    # p×p solve per size, not per individual. The centred residuals Y_ic do
    # not involve μ, so only the mean part of the quadratic form sees μ̂.
    μ = zeros(T, p)
    if profile_mean
        size_sum = Dict{Int, Vector{eltype(y)}}()   # n -> Σ_{i: n_i = n} m_i
        size_count = Dict{Int, Int}()
        for idx in ind_idx
            ni = length(idx)
            mi = vec(sum(@view(y[:, idx]), dims = 2)) ./ ni
            acc = get!(() -> zeros(eltype(y), p), size_sum, ni)
            acc .+= mi
            size_count[ni] = get(size_count, ni, 0) + 1
        end
        A = zeros(T, p, p)
        rhs = zeros(T, p)
        Ip = Matrix{T}(I, p, p)
        for (ni, msum) in size_sum
            cM, _ = mean_factor(ni)
            issuccess(cM) || return convert(T, -Inf)
            A .+= (size_count[ni] * ni) .* (cM \ Ip)
            rhs .+= ni .* (cM \ msum)
        end
        cA = cholesky(Symmetric((A + A') ./ 2); check = false)
        issuccess(cA) || return convert(T, -Inf)
        μ = cA \ rhs
    end

    twopi = convert(T, 2π)
    ll = zero(T)
    for idx in ind_idx
        ni = length(idx)
        Yi = Matrix{T}(@view y[:, idx])             # p × n_i
        mi = vec(sum(Yi, dims = 2)) ./ ni           # per-trait mean over obs
        Yic = Yi .- reshape(mi, p, 1)               # centred residuals
        di = mi .- μ                                # group mean about μ̂ (μ = 0 unless profiled)

        # Centred part: tr(Y_ic' Σ_W⁻¹ Y_ic) = ‖L⁻¹ Y_ic‖², Σ_W = L Lᵀ
        quad_centered = sum(abs2, cW.L \ Yic)

        # Mean part: n_i · (m_i − μ)' (Σ_W + n_i Σ_B)⁻¹ (m_i − μ)
        cMean, logdetMean = mean_factor(ni)
        issuccess(cMean) || return convert(T, -Inf)
        quad_mean = ni * dot(di, cMean \ di)

        # Both quadratic forms are ≥ 0 for PD Σ_W / Σ_W + n_i Σ_B. A negative
        # value would mean a solve lost all precision, and the formula would
        # then return a huge spurious POSITIVE log-likelihood that the optimiser
        # happily "converges" to. Kept as a belt-and-braces check after the
        # dense Σ_W factorisation above: report the evaluation as failed.
        (quad_centered < 0 || quad_mean < 0) && return convert(T, -Inf)

        logdet_i = logdetMean + (ni - 1) * logdetΣW
        quad_i = quad_mean + quad_centered
        ll += -convert(T, 0.5) * (ni * p * log(twopi) + logdet_i + quad_i)
    end
    return ll
end

"""
    twolevel_marginal_loglik(y, individual, Λ_B, σ²_B, Λ_W, σ²_W) -> Real

Marginal log-likelihood of the Gaussian two-level reduced-rank GLLVM
(behavioural-syndromes decomposition, paper Eq 11). `y` is `p × n_obs` (each
column one observation, observation-major); `individual` a length-`n_obs` vector
assigning each observation to an individual. The between-individual block
`Σ_B = Λ_B Λ_Bᵀ + diag(σ²_B)` is shared across all observations of an individual;
the within-individual block `Σ_W = Λ_W Λ_Wᵀ + diag(σ²_W)` is independent per
observation. `y` is assumed centred (per-trait grand mean removed). Solved per
individual by the rotation trick on `Σ_i = I_{n_i} ⊗ Σ_W + J_{n_i} ⊗ Σ_B`.
"""
function twolevel_marginal_loglik(y::AbstractMatrix, individual::AbstractVector,
        Λ_B::AbstractMatrix, σ²_B::AbstractVector,
        Λ_W::AbstractMatrix, σ²_W::AbstractVector)
    p, ntot = size(y)
    # `ind_idx` below indexes the columns of `y` by position in `individual`, so a
    # shorter `individual` would silently leave the remaining columns out of the
    # likelihood (and a longer one index past the end).
    length(individual) == ntot ||
        throw(DimensionMismatch("individual length must equal n_obs = $ntot"))
    size(Λ_B, 1) == p && size(Λ_W, 1) == p ||
        throw(DimensionMismatch("Λ_B and Λ_W must have one row per trait (p = $p)"))
    length(σ²_B) == p && length(σ²_W) == p ||
        throw(DimensionMismatch("σ²_B and σ²_W must have one entry per trait (p = $p)"))
    all(>=(0), σ²_B) && all(>=(0), σ²_W) ||
        throw(ArgumentError("σ²_B and σ²_W are variances and must be non-negative"))
    codes, _ = _code_grouping(individual)
    L = maximum(codes)
    ind_idx = [findall(==(g), codes) for g in 1:L]
    return _twolevel_loglik(y, ind_idx, Λ_B, σ²_B, Λ_W, σ²_W)
end

# ---------------------------------------------------------------------------
# Packed parameter layout (all variances on the log scale; loadings via the
# reduced-rank lower-triangular packing):
#   [ θ_rr_B (rr_theta_len(p,K_B))
#     log σ²_B  (p)
#     θ_rr_W (rr_theta_len(p,K_W))
#     log σ²_W  (p) ]
# ---------------------------------------------------------------------------
function _twolevel_unpack(θ::AbstractVector, p::Integer, K_B::Integer, K_W::Integer)
    rrB = rr_theta_len(p, K_B)
    rrW = rr_theta_len(p, K_W)
    c = 0
    Λ_B = unpack_lambda(@view(θ[(c + 1):(c + rrB)]), p, K_B); c += rrB
    σ²_B = exp.(@view θ[(c + 1):(c + p)]);                    c += p
    Λ_W = unpack_lambda(@view(θ[(c + 1):(c + rrW)]), p, K_W); c += rrW
    σ²_W = exp.(@view θ[(c + 1):(c + p)]);                    c += p
    return Λ_B, σ²_B, Λ_W, σ²_W
end
_twolevel_npar(p, K_B, K_W) = rr_theta_len(p, K_B) + p + rr_theta_len(p, K_W) + p

# Packed index of Λ[i, k] inside one tier's `pack_lambda` block, or `nothing`
# when (i, k) is a structural upper-triangle zero (not a parameter).
function _twolevel_loading_index(p::Integer, K::Integer, i::Integer, k::Integer)
    k > i && return nothing
    return i == k ? Int(k) : _lower_index(p, K, i, k)
end

# Numeric pins on the between (`M_B`) and within (`M_W`) loadings, as
# `(θ_index, value)` pairs in the two-level packed layout. `NaN` is free.
# A structural upper-triangle `0` is already held by the packing; a nonzero
# pin there is an error.
function _twolevel_pin_pairs(p::Integer, K_B::Integer, K_W::Integer, M_B, M_W)
    pins = Tuple{Int, Float64}[]
    function add!(M, K::Integer, offset::Integer, which::AbstractString)
        M === nothing && return nothing
        M isa AbstractMatrix{<:Real} || throw(ArgumentError(
            "lambda_constraint$(which) must be a $(p) × $(K) matrix (NaN = free, finite = pin)"))
        size(M) == (p, K) || throw(ArgumentError(
            "lambda_constraint$(which) must be $(p)×$(K); got $(size(M))"))
        for k in 1:K, i in 1:p
            v = M[i, k]
            v isa Real && isnan(v) && continue
            isfinite(v) || throw(ArgumentError(
                "lambda_constraint$(which)[$i, $k] must be NaN or finite; got $v"))
            idx = _twolevel_loading_index(p, K, i, k)
            if idx === nothing
                v == 0 || throw(ArgumentError(
                    "lambda_constraint$(which)[$i, $k] = $v is in the strict upper triangle, which the packing already holds at 0"))
                continue
            end
            push!(pins, (offset + idx, Float64(v)))
        end
        return nothing
    end
    add!(M_B, K_B, 0, "")
    add!(M_W, K_W, rr_theta_len(p, K_B) + p, "_W")
    return pins
end

"""
    TwoLevelFit

Result of [`fit_twolevel_gaussian`](@ref): between-individual loadings `Λ_B`
(p×`K_B`) and per-trait between variances `σ²_B`; within-individual loadings `Λ_W`
(p×`K_W`) and per-trait within variances `σ²_W`; the assembled per-level covariances
`Σ_B = Λ_B Λ_Bᵀ + diag(σ²_B)` and `Σ_W = Λ_W Λ_Wᵀ + diag(σ²_W)`; number of
individuals `nindiv`; maximised `loglik`; `converged`; `iterations`; and the pin
matrices `lambda_constraint` (between) and `lambda_constraint_W` (within) the fit was
made with, each `nothing` when that level had none. Pinned loadings are not parameters:
`aic`/`bic` do not count them, the Wald routes leave them out of the information matrix,
and the bootstrap routes refit with the same pins.
"""
struct TwoLevelFit
    Λ_B::Matrix{Float64}
    σ²_B::Vector{Float64}
    Λ_W::Matrix{Float64}
    σ²_W::Vector{Float64}
    Σ_B::Matrix{Float64}
    Σ_W::Matrix{Float64}
    nindiv::Int
    loglik::Float64
    converged::Bool
    iterations::Int
    lambda_constraint::Union{Nothing, Matrix{Float64}}
    lambda_constraint_W::Union{Nothing, Matrix{Float64}}
end

# A fit without pins.
TwoLevelFit(Λ_B, σ²_B, Λ_W, σ²_W, Σ_B, Σ_W, nindiv, loglik, converged, iterations) =
    TwoLevelFit(Λ_B, σ²_B, Λ_W, σ²_W, Σ_B, Σ_W, nindiv, loglik, converged, iterations,
                nothing, nothing)

# Packed-θ indices of the loadings the fit held fixed (empty without pins; a 0 above the
# diagonal is structural, not a pin).
_twolevel_pinned_indices(f::TwoLevelFit) = Int[first(q) for q in _twolevel_pin_pairs(
    size(f.Λ_B, 1), size(f.Λ_B, 2), size(f.Λ_W, 2), f.lambda_constraint, f.lambda_constraint_W)]

# Keywords that make a refit the same model as `f`: its pins, or nothing at all.
_twolevel_refit_pins(f::TwoLevelFit) = isempty(_twolevel_pinned_indices(f)) ? (;) :
    (; lambda_constraint = f.lambda_constraint, lambda_constraint_W = f.lambda_constraint_W)

function Base.show(io::IO, f::TwoLevelFit)
    p, K_B = size(f.Λ_B)
    K_W = size(f.Λ_W, 2)
    print(io, "TwoLevelFit(p=", p, ", K_B=", K_B, ", K_W=", K_W,
          ", nindiv=", f.nindiv, ", loglik=", round(f.loglik; sigdigits = 7),
          f.converged ? "" : ", NOT CONVERGED", ")")
end

# Extra starts. LBFGS can stop at a worse local optimum (often one with a unique variance at
# the boundary) and still report converged = true. The fit therefore also runs from these
# three (σ²_B, σ²_W) starting values. The extra runs are made on traits divided by their root
# mean square, so each value is a share of that trait's mean square and the runs do not
# depend on the units of any trait; their estimates are mapped back to the data's units. The
# run from the caller's start is made in the data's units, so it is returned bit for bit
# unless another run replaces it (`_twolevel_replaces`). No random numbers are used. This is a
# bounded search, not a proof of a global maximum.
const _TWOLEVEL_EXTRA_STARTS = ((0.5, 0.5), (0.01, 0.3), (0.3, 0.01))
const _TWOLEVEL_START_GAIN = 1e-6
const _TWOLEVEL_ITERATIONS = 1000

# Does the run `new = (loglik, converged)` replace the run `old`?
function _twolevel_replaces(new, old, iterations)
    gain = new[1] - old[1]
    if new[2]
        return gain > _TWOLEVEL_START_GAIN || (!old[2] && gain >= -_TWOLEVEL_START_GAIN)
    end
    return !old[2] && iterations >= _TWOLEVEL_ITERATIONS && gain > _TWOLEVEL_START_GAIN
end

# Packed start: loadings from PPCA on the full data (total variance split roughly between
# the two levels) and one value per tier for the unique variances. The PPCA loadings give a
# sane scale; the optimiser refines the between/within split.
_twolevel_start(Λ0, vB, vW, p, K_B, K_W) =
    vcat(pack_lambda(Λ0[:, 1:K_B] ./ sqrt(2)), fill(log(float(vB)), p),
         pack_lambda(Λ0[:, 1:K_W] ./ sqrt(2)), fill(log(float(vW)), p))

# Root mean square of each trait (1 for a trait that is all zero).
_twolevel_rms(y) = [m > 0 ? sqrt(m) : 1.0 for m in vec(sum(abs2, y; dims = 2)) ./ size(y, 2)]

# Packed θ of a fit to the traits divided by `s` -> packed θ in the data's units.
function _twolevel_rescale(θ, s, p, K_B, K_W)
    Λ_B, σ²_B, Λ_W, σ²_W = _twolevel_unpack(θ, p, K_B, K_W)
    return vcat(pack_lambda(s .* Λ_B), log.(σ²_B) .+ 2 .* log.(s),
                pack_lambda(s .* Λ_W), log.(σ²_W) .+ 2 .* log.(s))
end

# Boundary restart. The unique variances are optimised on the log scale, so a variance that
# collapses towards 0 has a vanishing gradient (d/d log σ² = σ² · d/dσ²): LBFGS can report
# convergence there although the likelihood still rises for a positive value. Seen on a
# balanced 60 x 4 two-level data set, where every σ²_B ended near 1e-16 at logLik -986.999
# while the maximum (-986.895, gllvmTMB's value) has σ²_B[2] = 0.011. Any unique variance
# below 1e-6 times its trait's mean square is reset to 5% of that mean square and the fit is
# rerun from there; the rerun is kept only if its log-likelihood is higher, for at most
# three rounds. So the result is never worse than the first run, and a fit with no collapsed
# variance is returned unchanged. `var_idx` gives the positions of log σ²_B then log σ²_W in
# the optimised vector; a pinned fit optimises a shorter vector and passes its own.
function _twolevel_boundary_restart(nll, res, ls, yf, p, rrB, rrW, g_tol, iterations;
        var_idx = vcat(rrB .+ (1:p), (rrB + p + rrW) .+ (1:p)))
    ms = vec(sum(abs2, yf; dims = 2)) ./ size(yf, 2)
    for _ in 1:3
        th = copy(Optim.minimizer(res))
        hit = false
        for (k, i) in enumerate(var_idx)
            t = (k - 1) % p + 1
            if ms[t] > 0 && exp(th[i]) < 1e-6 * ms[t]
                th[i] = log(0.05 * ms[t]); hit = true
            end
        end
        hit || break
        res2 = Optim.optimize(nll, th, ls,
                              Optim.Options(g_tol = g_tol, iterations = iterations);
                              autodiff = :forward)
        Optim.minimum(res2) < Optim.minimum(res) - 1e-10 || break
        res = res2
    end
    return res
end

"""
    fit_twolevel_gaussian(y, individual; K_B, K_W, center=true, reml=false, …) -> TwoLevelFit

Fit the Gaussian two-level reduced-rank GLLVM (behavioural-syndromes
decomposition). `y` is `p × n_obs` (observation-major columns); `individual` a
length-`n_obs` grouping vector. `K_B` / `K_W` are the between- / within-individual
reduced-rank dimensions. By default (`center=true`) the per-trait mean μ is
profiled out, so the fit is the joint maximum likelihood fit over μ and the
covariance parameters: μ is the generalised least squares mean, which is the
plain mean of all observations when every individual has the same number of
observations and differs from it otherwise. Pass `center=false` if `y` is
already centred (μ is then held at 0). Optimises `[θ_rr_B; logσ²_B; θ_rr_W; logσ²_W]` on the per-individual
rotation-trick marginal (direct ForwardDiff; guarded BackTracking line search).
A unique variance that collapses to 0 on the log scale is reset and the fit rerun
(kept only if the log-likelihood rises), so a fit is not left at that boundary when
an interior maximum exists; `iterations` then counts the last run only.

Because one start can stop at a worse local optimum and still report convergence, the
fit is also run from three fixed starting values, on traits divided by their root mean
square, so these runs do not depend on the units of the traits (`g_tol` applies to them
on that scale). The run from your start (`σ²_B_init`, `σ²_W_init`) is replaced only by a
converged run that is higher by more than 1e-6 (or ties it within 1e-6 when yours did
not converge) or, when neither converged and `iterations` is at least the default 1000,
by a higher run. So a converged fit is never traded for an unconverged one, and
`iterations`, which limits each run, cannot make an unconverged run replace yours when
set below 1000. `converged` and `iterations` describe the run that is returned. This
costs up to four runs instead of one and does not prove a global maximum.

If no individual is observed more than once, `Σ_B` and `Σ_W` are not separately
identified (only their sum is): the fit keeps its numbers, returns
`converged = false` and warns once.

Recovers `Σ_B = Λ_B Λ_Bᵀ + diag(σ²_B)` and `Σ_W = Λ_W Λ_Wᵀ + diag(σ²_W)`; pass
the result to [`repeatability`](@ref), [`communality_B`](@ref) /
[`communality_W`](@ref), and [`correlation_B`](@ref) / [`correlation_W`](@ref).

`lambda_constraint` and `lambda_constraint_W` are optional `p × K_B` and
`p × K_W` pin matrices (`NaN` = free, a finite number = held at that raw
loading). Omitted, the fit is the unconstrained exploratory model. This is
the two-level counterpart of `fit_gaussian_gllvm(...; lambda_constraint)` and
of gllvmTMB's `lambda_constraint = list(unit = M, unit_obs = M_W)`.
A pinned fit uses the same three further starts and the same rule for which run is
returned; pins keep their raw values.

With `reml = true` (experimental) the variances are estimated by restricted maximum likelihood,
and the result is a [`GaussianREMLModelFit`](@ref). `algorithm` is then `:ai_reml` (the default) or `:lbfgs`.
Missing responses are allowed there. The starting values, `g_tol`, the loading
constraints and `center = false` are not available there.
"""
function fit_twolevel_gaussian(y::AbstractMatrix, individual::AbstractVector;
        K_B::Integer, K_W::Integer, center::Bool = true,
        σ²_B_init::Real = 0.5, σ²_W_init::Real = 0.5,
        g_tol::Real = 1e-8, iterations::Integer = _TWOLEVEL_ITERATIONS,
        lambda_constraint = nothing, lambda_constraint_W = nothing,
        reml::Bool = false, algorithm::Union{Nothing, Symbol} = nothing)
    search = _reml_controls("fit_twolevel_gaussian", reml, algorithm, (;
        σ²_B_init = (σ²_B_init, 0.5), σ²_W_init = (σ²_W_init, 0.5), g_tol = (g_tol, 1e-8),
        lambda_constraint = (lambda_constraint, nothing),
        lambda_constraint_W = (lambda_constraint_W, nothing)))
    if reml
        center || throw(ArgumentError("fit_twolevel_gaussian: with center = false there is no " *
            "mean to estimate, and REML is the same as maximum likelihood."))
        return _fit_twolevel_reml(y, individual; K_B = K_B, K_W = K_W, algorithm = search,
            iterations = iterations)
    end
    _refuse_na_response("fit_twolevel_gaussian", y; nan = true)
    p, ntot = size(y)
    length(individual) == ntot ||
        throw(DimensionMismatch("individual length must equal n_obs = $ntot"))
    K_B ≥ 1 && K_W ≥ 1 || throw(ArgumentError("K_B and K_W must be ≥ 1"))

    yf = Matrix{Float64}(y)
    if center
        μ = vec(sum(yf, dims = 2)) ./ ntot
        yf = yf .- reshape(μ, p, 1)
    end

    codes, _ = _code_grouping(individual)
    L = maximum(codes)
    ind_idx = [findall(==(g), codes) for g in 1:L]

    # No individual observed twice: the within-individual covariance is then not
    # separately identified from the between-individual one (only Σ_B + Σ_W enters the
    # likelihood), so the reported split, and the repeatability, is the starting value.
    # Keep the numbers, report converged = false, and say what is not identified.
    unidentified_split = all(length(ix) == 1 for ix in ind_idx)
    unidentified_split && @warn "fit_twolevel_gaussian: every individual is observed once, so the between- and within-individual covariances (Σ_B and Σ_W) are not separately identified, only their sum is; the reported repeatability reflects the starting values, not the data. Returning converged = false."

    rrB = rr_theta_len(p, K_B)
    rrW = rr_theta_len(p, K_W)

    pin_pairs = _twolevel_pin_pairs(p, K_B, K_W, lambda_constraint, lambda_constraint_W)
    if !isempty(pin_pairs)
        return _twolevel_optimize_pinned(yf, ind_idx, p, K_B, K_W, L, pin_pairs;
            σ²_B_init = σ²_B_init, σ²_W_init = σ²_W_init,
            g_tol = g_tol, iterations = iterations, center = center,
            identified = !unidentified_split,
            lambda_constraint = lambda_constraint, lambda_constraint_W = lambda_constraint_W)
    end

    negloglik(z) = θ -> begin
        v = try
            Λ_B, σ²_B, Λ_W, σ²_W = _twolevel_unpack(θ, p, K_B, K_W)
            -_twolevel_loglik(z, ind_idx, Λ_B, σ²_B, Λ_W, σ²_W;
                              profile_mean = center)
        catch e
            e isa InterruptException && rethrow()
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))

    function run_from(z, f, Λ0, vB, vW)
        θ0 = _twolevel_start(Λ0, vB, vW, p, K_B, K_W)
        res = Optim.optimize(f, θ0, ls,
                             Optim.Options(g_tol = g_tol, iterations = iterations);
                             autodiff = :forward)
        return _twolevel_boundary_restart(f, res, ls, z, p, rrB, rrW, g_tol, iterations)
    end

    nll = negloglik(yf)
    res = run_from(yf, nll, first(ppca_init(yf, max(K_B, K_W))), σ²_B_init, σ²_W_init)
    th = Optim.minimizer(res)
    ll_hat, conv_hat, iters_hat = _fit_verdict(res)

    # Extra runs on unit-free traits (see `_TWOLEVEL_EXTRA_STARTS`). Not made when the
    # split is not identified.
    if !unidentified_split
        s = _twolevel_rms(yf)
        z = yf ./ s
        nllz = negloglik(z)
        Λz = first(ppca_init(z, max(K_B, K_W)))
        for (vB, vW) in _TWOLEVEL_EXTRA_STARTS
            θ, conv, iters = try
                r = run_from(z, nllz, Λz, vB, vW)
                (_twolevel_rescale(Optim.minimizer(r), s, p, K_B, K_W),
                 _fit_verdict(r)[2], Optim.iterations(r))
            catch e
                e isa InterruptException && rethrow()
                continue
            end
            # the log-likelihood in the data's units, evaluated there
            new = _fit_verdict(nll(θ), conv, iters)
            if _twolevel_replaces(new, (ll_hat, conv_hat), iterations)
                th = θ
                ll_hat, conv_hat, iters_hat = new
            end
        end
    end
    Λ_B, σ²_B, Λ_W, σ²_W = _twolevel_unpack(th, p, K_B, K_W)
    Λ_Bf = Matrix{Float64}(Λ_B); σ²_Bf = Vector{Float64}(σ²_B)
    Λ_Wf = Matrix{Float64}(Λ_W); σ²_Wf = Vector{Float64}(σ²_W)
    Σ_B = Matrix{Float64}(_dense_sigma(Λ_Bf, σ²_Bf))
    Σ_W = Matrix{Float64}(_dense_sigma(Λ_Wf, σ²_Wf))
    return TwoLevelFit(Λ_Bf, σ²_Bf, Λ_Wf, σ²_Wf, Σ_B, Σ_W, L,
                       ll_hat, conv_hat && !unidentified_split, iters_hat)
end

# Same marginal as `fit_twolevel_gaussian`, with the listed packed entries held
# fixed. The free block is the only thing L-BFGS moves. The starts and the rule for which
# run is returned are those of the unconstrained fit (`_TWOLEVEL_EXTRA_STARTS`,
# `_twolevel_replaces`), with the pins written in: the caller's start in the data's units,
# then the extra starts on traits divided by their root mean square.
function _twolevel_optimize_pinned(yf, ind_idx, p, K_B, K_W, L, pins;
        σ²_B_init::Real, σ²_W_init::Real, g_tol::Real, iterations::Integer, center::Bool, identified::Bool,
        lambda_constraint, lambda_constraint_W)
    θ0 = _twolevel_start(first(ppca_init(yf, max(K_B, K_W))), σ²_B_init, σ²_W_init, p, K_B, K_W)
    N = length(θ0)
    fixed = Dict{Int, Float64}()
    for (idx, v) in pins
        1 <= idx <= N || throw(ArgumentError("pin index $idx is outside 1:$N"))
        fixed[idx] = v
    end
    free_idx = [j for j in 1:N if !haskey(fixed, j)]
    θ_red0 = θ0[free_idx]
    function full_from_red(θ_red)
        T = eltype(θ_red)
        θ = Vector{T}(undef, N)
        for (idx, v) in pins
            θ[idx] = convert(T, v)
        end
        for (r, j) in enumerate(free_idx)
            θ[j] = θ_red[r]
        end
        return θ
    end
    nll = θ_red -> begin
        v = try
            Λ_B, σ²_B, Λ_W, σ²_W = _twolevel_unpack(full_from_red(θ_red), p, K_B, K_W)
            -_twolevel_loglik(yf, ind_idx, Λ_B, σ²_B, Λ_W, σ²_W;
                              profile_mean = center)
        catch e
            e isa InterruptException && rethrow()
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    # The free fit's boundary restart, on the reduced vector (only loadings are ever pinned,
    # so every log-variance is in `free_idx`, which is sorted).
    rrB = rr_theta_len(p, K_B); rrW = rr_theta_len(p, K_W)
    var_idx = [searchsortedfirst(free_idx, j)
               for j in vcat(rrB .+ (1:p), (rrB + p + rrW) .+ (1:p))]
    run_start(θ_red) = _twolevel_boundary_restart(
        nll, Optim.optimize(nll, θ_red, ls,
                            Optim.Options(g_tol = g_tol, iterations = iterations);
                            autodiff = :forward),
        ls, yf, p, rrB, rrW, g_tol, iterations; var_idx = var_idx)
    res = run_start(θ_red0)
    θ_red_hat = Optim.minimizer(res)
    verdict = _fit_verdict(res)
    if identified
        # Standardised coordinates x = θ_red .* mul .+ add: a loading of trait t over s_t,
        # a log variance of trait t minus 2 log s_t.
        s = _twolevel_rms(yf)
        mul_full = ones(N); add_full = zeros(N)
        for (K, off) in ((K_B, 0), (K_W, rrB + p)), k in 1:K, i in k:p
            mul_full[off + _twolevel_loading_index(p, K, i, k)] = 1 / s[i]
        end
        for off in (rrB, rrB + p + rrW), t in 1:p
            add_full[off + t] = -2 * log(s[t])
        end
        mul = mul_full[free_idx]; add = add_full[free_idx]
        from_std(x) = (x .- add) ./ mul
        nll_std = x -> nll(from_std(x))
        z = yf ./ s
        Λz = first(ppca_init(z, max(K_B, K_W)))
        for (vB, vW) in _TWOLEVEL_EXTRA_STARTS
            x0 = _twolevel_start(Λz, vB, vW, p, K_B, K_W)[free_idx]
            new, θ_new = try
                r = _twolevel_boundary_restart(
                    nll_std, Optim.optimize(nll_std, x0, ls,
                                            Optim.Options(g_tol = g_tol, iterations = iterations);
                                            autodiff = :forward),
                    ls, z, p, rrB, rrW, g_tol, iterations; var_idx = var_idx)
                (_fit_verdict(r), from_std(Optim.minimizer(r)))
            catch e
                e isa InterruptException && rethrow()
                continue
            end
            if _twolevel_replaces(new, verdict, iterations)
                verdict = new
                θ_red_hat = θ_new
            end
        end
    end
    th = full_from_red(θ_red_hat)
    Λ_B, σ²_B, Λ_W, σ²_W = _twolevel_unpack(th, p, K_B, K_W)
    Λ_Bf = Matrix{Float64}(Λ_B); σ²_Bf = Vector{Float64}(σ²_B)
    Λ_Wf = Matrix{Float64}(Λ_W); σ²_Wf = Vector{Float64}(σ²_W)
    Σ_B = Matrix{Float64}(_dense_sigma(Λ_Bf, σ²_Bf))
    Σ_W = Matrix{Float64}(_dense_sigma(Λ_Wf, σ²_Wf))
    ll_hat, conv_hat, iters_hat = verdict
    keep(M) = M === nothing ? nothing : Matrix{Float64}(M)
    return TwoLevelFit(Λ_Bf, σ²_Bf, Λ_Wf, σ²_Wf, Σ_B, Σ_W, L,
                       ll_hat, conv_hat && identified, iters_hat,
                       keep(lambda_constraint), keep(lambda_constraint_W))
end

# ---------------------------------------------------------------------------
# Two-level extractors.
# ---------------------------------------------------------------------------

"""
    repeatability(fit::TwoLevelFit) -> Vector

Per-trait repeatability `R_t = Σ_B[t,t] / (Σ_B[t,t] + Σ_W[t,t])` — the share of
the total per-trait variance attributable to stable between-individual
differences (the among-individual / total partition). Values in [0, 1].
"""
function repeatability(fit::TwoLevelFit)
    p = size(fit.Σ_B, 1)
    return [fit.Σ_B[t, t] / (fit.Σ_B[t, t] + fit.Σ_W[t, t]) for t in 1:p]
end

"""
    communality_B(fit::TwoLevelFit) -> Vector

Per-trait between-level communality `c²_B,t = (Λ_B Λ_Bᵀ)[t,t] / Σ_B[t,t]` — the
share of the between-individual trait variance carried by the shared between
loadings (vs the per-trait residual σ²_B). Values in [0, 1].
"""
function communality_B(fit::TwoLevelFit)
    ΛΛt = fit.Λ_B * fit.Λ_B'
    p = size(fit.Σ_B, 1)
    return [ΛΛt[t, t] / fit.Σ_B[t, t] for t in 1:p]
end

"""
    communality_W(fit::TwoLevelFit) -> Vector

Per-trait within-level communality `c²_W,t = (Λ_W Λ_Wᵀ)[t,t] / Σ_W[t,t]` — the
share of the within-individual (observation-level) trait variance carried by the
shared within loadings (vs the per-trait residual σ²_W). Values in [0, 1].
"""
function communality_W(fit::TwoLevelFit)
    ΛΛt = fit.Λ_W * fit.Λ_W'
    p = size(fit.Σ_W, 1)
    return [ΛΛt[t, t] / fit.Σ_W[t, t] for t in 1:p]
end

# Standardise a covariance to a correlation (diagonal exactly 1; NaN on Σ_tt ≤ 0).
function _to_correlation(Σ::AbstractMatrix)
    p = size(Σ, 1)
    R = Matrix{Float64}(undef, p, p)
    @inbounds for j in 1:p, i in 1:p
        d = Σ[i, i] * Σ[j, j]
        R[i, j] = (Σ[i, i] > 0 && Σ[j, j] > 0) ? Σ[i, j] / sqrt(d) : NaN
    end
    return R
end

"""
    correlation_B(fit::TwoLevelFit) -> Matrix

Between-individual cross-trait correlation `C_B = D_B^{-1/2} Σ_B D_B^{-1/2}` (the
behavioural-syndrome correlation matrix), `Σ_B = Λ_B Λ_Bᵀ + diag(σ²_B)`.
"""
correlation_B(fit::TwoLevelFit) = _to_correlation(fit.Σ_B)

"""
    correlation_W(fit::TwoLevelFit) -> Matrix

Within-individual cross-trait correlation `C_W = D_W^{-1/2} Σ_W D_W^{-1/2}` (the
observation-level / state correlation matrix), `Σ_W = Λ_W Λ_Wᵀ + diag(σ²_W)`.
"""
correlation_W(fit::TwoLevelFit) = _to_correlation(fit.Σ_W)

# ---------------------------------------------------------------------------
# Confidence intervals for the two-level repeatability / ICC
#   R_t = Σ_B[t,t] / (Σ_B[t,t] + Σ_W[t,t]),
# mirroring R gllvmTMB's `extract_repeatability()`
# (.unlazy/core070-aghq/oracle-source/readback/R/extract-repeatability.R).
#
# R's Wald route runs the delta method on `log_v[t] = log(vB[t]) - log(vW[t])`
# and back-transforms with `plogis`; since `plogis(log(a) - log(b)) ==
# a / (a + b)`, that is EXACTLY this repo's established logit-transformed-Wald
# convention for [0,1] ICC-type quantities (src/confint_derived_wald.jl
# header). We reuse `_tw_link(:logit)` and the same delta-method shape, built
# on the packed-θ closure `g(θ) = log(Σ_B[t,t](θ)) - log(Σ_W[t,t](θ))`.
#
# R's `method = "profile"` is a WITHDRAWN feature: it aborts with class
# `gllvmTMB_repeatability_profile_withdrawn` rather than silently falling
# back to a different estimand or method. `repeatability_ci(method =
# :profile)` mirrors that refusal with a named Julia exception instead of
# inventing a profile route.
# ---------------------------------------------------------------------------

"""
    TwoLevelRepeatabilityProfileWithdrawn

Thrown by [`repeatability_ci`](@ref) when `method = :profile` is requested.
Mirrors R gllvmTMB's `extract_repeatability(method = "profile")`, which
aborts with class `gllvmTMB_repeatability_profile_withdrawn`: a defensible
profile interval for canonical full-covariance repeatability is not
available (the former profile route estimated only a diagonal-companion
ratio and omitted the shared-latent variance). Request `method = :wald` or
`method = :bootstrap` instead.
"""
struct TwoLevelRepeatabilityProfileWithdrawn <: Exception
    msg::String
end
TwoLevelRepeatabilityProfileWithdrawn() = TwoLevelRepeatabilityProfileWithdrawn(
    "A profile interval for canonical full-covariance two-level " *
    "repeatability is not currently available. The former profile route " *
    "estimated only a diagonal-companion ratio and omitted shared latent " *
    "variance. Request method = :wald or method = :bootstrap instead.")
Base.showerror(io::IO, e::TwoLevelRepeatabilityProfileWithdrawn) = print(io, e.msg)

# Repack fit's (Λ_B, σ²_B, Λ_W, σ²_W) into the same packed-θ layout
# fit_twolevel_gaussian optimises: [θ_rr_B; log σ²_B; θ_rr_W; log σ²_W].
function _twolevel_theta_at_mle(fit::TwoLevelFit)
    return vcat(pack_lambda(fit.Λ_B), log.(fit.σ²_B),
                pack_lambda(fit.Λ_W), log.(fit.σ²_W))
end

# log(Σ_B[t,t]) - log(Σ_W[t,t]) from the packed θ. AD-friendly (unpack_lambda,
# exp, and _dense_sigma all propagate ForwardDiff Duals).
function _repeatability_log_odds_packed(θ::AbstractVector, p::Integer,
                                        K_B::Integer, K_W::Integer, t::Integer)
    Λ_B, σ²_B, Λ_W, σ²_W = _twolevel_unpack(θ, p, K_B, K_W)
    Σ_B = _dense_sigma(Λ_B, σ²_B)
    Σ_W = _dense_sigma(Λ_W, σ²_W)
    return log(Σ_B[t, t]) - log(Σ_W[t, t])
end

"""
    repeatability_wald_ci(fit::TwoLevelFit, y, individual; level=0.95,
                          center=true) -> Vector{NamedTuple}

Logit transformed-Wald CI for the per-trait two-level repeatability `R_t =
Σ_B[t,t] / (Σ_B[t,t] + Σ_W[t,t])`, mirroring R's
`extract_repeatability(method = "wald")`. Delta method on `log_v[t] =
log(Σ_B[t,t]) - log(Σ_W[t,t])`, back-transformed with the logistic — bounds
are guaranteed to lie in `(0, 1)`. The observed information is the
ForwardDiff Hessian of the packed two-level NLL reconstructed from `y` and
`individual`, evaluated at `fit`'s converged `[θ_rr_B; log σ²_B; θ_rr_W;
log σ²_W]` — the same objective `fit_twolevel_gaussian` optimised.

`y`, `individual` must be the arrays passed to `fit_twolevel_gaussian`
(this struct does not retain them), and `center` must match the `center`
flag used at fit time.

Returns a `NamedTuple` per trait with fields `estimate` (`R_t`), `lower`,
`upper`, `se_transformed` (SE on the log-odds scale), `transform = :logit`,
`pd_hessian`, `method`.
"""
function repeatability_wald_ci(fit::TwoLevelFit, y::AbstractMatrix,
                               individual::AbstractVector;
                               level::Real = 0.95, center::Bool = true)
    0 < level < 1 || throw(ArgumentError("level must be in (0, 1); got $level"))
    p, ntot = size(y)
    K_B = size(fit.Λ_B, 2)
    K_W = size(fit.Λ_W, 2)
    length(individual) == ntot ||
        throw(DimensionMismatch("individual length must equal n_obs = $ntot"))

    yf = Matrix{Float64}(y)
    if center
        μ = vec(sum(yf, dims = 2)) ./ ntot
        yf = yf .- reshape(μ, p, 1)
    end
    codes, _ = _code_grouping(individual)
    L = maximum(codes)
    ind_idx = [findall(==(g), codes) for g in 1:L]

    θ̂ = _twolevel_theta_at_mle(fit)
    nll = θ -> begin
        Λ_B, σ²_B, Λ_W, σ²_W = _twolevel_unpack(θ, p, K_B, K_W)
        -_twolevel_loglik(yf, ind_idx, Λ_B, σ²_B, Λ_W, σ²_W;
                          profile_mean = center)
    end
    H = try
        ForwardDiff.hessian(nll, θ̂)
    catch e
        e isa InterruptException && rethrow()
        nothing
    end
    # `pd` is the positive-definiteness of the observed information, as in
    # `_tw_sigma_from_hessian_matrix` (src/confint_derived_wald.jl). An
    # indefinite Hessian is still invertible, so "inv did not throw" is not
    # that test: its inverse is not a covariance and can give a positive
    # delta-method variance, i.e. a finite interval with no meaning.
    Σcov, pd = if H !== nothing && all(isfinite, H)
        # Pinned loadings are not parameters: test and invert the free block only.
        pinned = _twolevel_pinned_indices(fit)
        free = setdiff(axes(H, 1), pinned)
        Hs = (H .+ H') ./ 2
        if isposdef(Symmetric(Hs[free, free]))
            try
                (_inv_free_block(Hs, pinned), true)
            catch e
                e isa InterruptException && rethrow()
                (nothing, false)
            end
        else
            (nothing, false)
        end
    else
        (nothing, false)
    end

    h, back, _ = _tw_link(:logit)
    z = quantile(Normal(), 0.5 + level / 2)
    R = repeatability(fit)
    out = Vector{NamedTuple}(undef, p)
    for t in 1:p
        g = θ -> _repeatability_log_odds_packed(θ, p, K_B, K_W, t)
        failed = (; estimate = R[t], lower = NaN, upper = NaN,
                  se_transformed = NaN, transform = :logit,
                  pd_hessian = false, method = :failed)
        if Σcov === nothing || !pd
            out[t] = failed
            continue
        end
        grad = try
            ForwardDiff.gradient(g, θ̂)
        catch e
            e isa InterruptException && rethrow()
            nothing
        end
        if grad === nothing || !all(isfinite, grad)
            out[t] = merge(failed, (; pd_hessian = true))
            continue
        end
        var_h = dot(grad, Σcov * grad)
        if !isfinite(var_h) || var_h < 0
            out[t] = merge(failed, (; pd_hessian = true))
            continue
        end
        se_h = sqrt(var_h)
        h_hat = g(θ̂)
        out[t] = (; estimate = back(h_hat), lower = back(h_hat - z * se_h),
                  upper = back(h_hat + z * se_h), se_transformed = se_h,
                  transform = :logit, pd_hessian = true, method = :transformed_wald)
    end
    return out
end

"""
    _psd_sqrt_factor(Σ::AbstractMatrix) -> Matrix

A PSD-safe square-root factor `L` with `L*L' ≈ Σ`, for simulating
`N(0, Σ)` draws (`L * randn(size(Σ,1))`) when `Σ` is only positive
SEMI-definite (e.g. a boundary two-level fit with `σ²_B == 0` and
`K_B < p`, where `Σ_B = Λ_B Λ_Bᵀ + diag(σ²_B)` is rank-deficient and
plain `cholesky` throws `PosDefException`). Uses the eigendecomposition
of the symmetrized `Σ` with tiny/negative eigenvalues clamped to `0`
(never a jitter term added to the diagonal) — any orthonormal-basis
square root works for simulation, `L` need not be lower-triangular.
"""
function _psd_sqrt_factor(Σ::AbstractMatrix)
    Σs = Symmetric((Σ .+ Σ') ./ 2)
    ev = eigen(Σs)
    λ = clamp.(ev.values, 0.0, Inf)
    return Matrix(ev.vectors) * Diagonal(sqrt.(λ))
end

"""
    repeatability_bootstrap_ci(fit::TwoLevelFit, individual; nsim=200,
                               level=0.95, seed=nothing, center=true)
        -> Vector{NamedTuple}

Parametric-bootstrap CI for the per-trait two-level repeatability `R_t`,
mirroring R's `extract_repeatability(method = "bootstrap")` /
`bootstrap_Sigma(what = "ICC")`. Simulates `nsim` two-level datasets from
`fit`'s fitted `(Λ_B, σ²_B, Λ_W, σ²_W)` — same per-individual group sizes as
`individual` — refits [`fit_twolevel_gaussian`](@ref) at each replicate
(warm-started at `fit`'s own converged `K_B`/`K_W`), computes
[`repeatability`](@ref) on each successful refit, and takes the
`(1-level)/2`, `1-(1-level)/2` empirical percentiles (linear-interpolation,
matching `_derived_percentile` / R `type = 7`).

Returns a `NamedTuple` per trait with fields `estimate` (`R_t` on the
ORIGINAL fit), `lower`, `upper`, `n_boot` (successful replicates), `method
= :bootstrap`.

`Σ_B = Λ_B Λ_Bᵀ + diag(σ²_B)` is only positive SEMI-definite at a boundary
fit (e.g. `σ²_B == 0` with `K_B < p`); this simulates from it via the
PSD-safe [`_psd_sqrt_factor`](@ref) (eigendecomposition, tiny/negative
eigenvalues clamped to `0` — never a jitter term) rather than a plain
`cholesky`, which throws `PosDefException` and would otherwise abort the
whole call. If even that safe factorisation is not possible (non-finite
`Σ_B`/`Σ_W`), every trait's row falls back to the standard NaN-row
convention used elsewhere in this file (`lower = upper = NaN`, `n_boot =
0`) instead of raising.
"""
function repeatability_bootstrap_ci(fit::TwoLevelFit, individual::AbstractVector;
                                    nsim::Integer = 200, level::Real = 0.95,
                                    seed::Union{Nothing, Integer} = nothing,
                                    center::Bool = true)
    0 < level < 1 || throw(ArgumentError("level must be in (0, 1); got $level"))
    p = size(fit.Λ_B, 1)
    K_B = size(fit.Λ_B, 2)
    K_W = size(fit.Λ_W, 2)
    codes, _ = _code_grouping(individual)
    L = maximum(codes)
    ind_idx = [findall(==(g), codes) for g in 1:L]
    ntot = length(individual)

    rng = seed === nothing ? Random.default_rng() : Random.MersenneTwister(seed)
    R_hat = repeatability(fit)
    LB, LW = try
        (_psd_sqrt_factor(fit.Σ_B), _psd_sqrt_factor(fit.Σ_W))
    catch e
        e isa InterruptException && rethrow()
        # Σ_B / Σ_W is boundary-degenerate in a way even the PSD-safe
        # eigendecomposition cannot simulate from (e.g. non-finite entries).
        # Never abort the whole call — report the standard NaN-row convention.
        return [(; estimate = R_hat[t], lower = NaN, upper = NaN,
                 n_boot = 0, method = :bootstrap) for t in 1:p]
    end

    R_reps = [Float64[] for _ in 1:p]
    n_boot = 0
    for _ in 1:nsim
        y_sim = Matrix{Float64}(undef, p, ntot)
        for idx in ind_idx
            b_i = LB * randn(rng, p)
            for j in idx
                y_sim[:, j] = b_i .+ LW * randn(rng, p)
            end
        end
        rep = try
            fit_twolevel_gaussian(y_sim, individual; K_B = K_B, K_W = K_W,
                                  center = center, _twolevel_refit_pins(fit)...)
        catch e
            e isa InterruptException && rethrow()
            nothing
        end
        (rep === nothing || !rep.converged) && continue
        n_boot += 1
        Rrep = repeatability(rep)
        for t in 1:p
            push!(R_reps[t], Rrep[t])
        end
    end

    α = 1 - level
    out = Vector{NamedTuple}(undef, p)
    for t in 1:p
        if length(R_reps[t]) < 2
            out[t] = (; estimate = R_hat[t], lower = NaN, upper = NaN,
                      n_boot = length(R_reps[t]), method = :bootstrap)
        else
            out[t] = (; estimate = R_hat[t],
                      lower = _derived_percentile(R_reps[t], α / 2),
                      upper = _derived_percentile(R_reps[t], 1 - α / 2),
                      n_boot = length(R_reps[t]), method = :bootstrap)
        end
    end
    return out
end

"""
    repeatability_ci(fit::TwoLevelFit, y, individual; method=:wald,
                     level=0.95, kwargs...)

Dispatcher over the two-level repeatability CI routes, matching R's
`extract_repeatability(method = ...)` argument surface:

  - `:wald` (default) — [`repeatability_wald_ci`](@ref); forwards
    `center` via `kwargs`.
  - `:bootstrap` — [`repeatability_bootstrap_ci`](@ref); forwards `nsim`,
    `seed`, `center` via `kwargs` (`y` is accepted but unused — the
    bootstrap simulates its own data from `fit`).
  - `:profile` — throws [`TwoLevelRepeatabilityProfileWithdrawn`](@ref),
    mirroring R's withdrawn-feature abort
    (`gllvmTMB_repeatability_profile_withdrawn`); it does NOT fall back to
    a different method or estimand.
"""
function repeatability_ci(fit::TwoLevelFit, y::AbstractMatrix, individual::AbstractVector;
                          method::Symbol = :wald, level::Real = 0.95, kwargs...)
    if method === :wald
        return repeatability_wald_ci(fit, y, individual; level = level, kwargs...)
    elseif method === :bootstrap
        return repeatability_bootstrap_ci(fit, individual; level = level, kwargs...)
    elseif method === :profile
        throw(TwoLevelRepeatabilityProfileWithdrawn())
    else
        throw(ArgumentError("method must be :wald, :bootstrap, or :profile; got $(method)"))
    end
end
