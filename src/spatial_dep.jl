# spatial × dep — Arc 1 Gaussian separable SPDE.
#
# Twin estimand (Identity 2026-09-14; pin gllvmTMB spatial_dep roxygen b4d5fee6):
# full unstructured cross-trait covariance on an SPDE field (mesh required).
#
# Arc 1 model, traits × sites (Y is p × n):
#
#     Y[:, i] = μ[:, i] + (A U)[i, :] + ε[:, i]
#     vec(U) ~ N(0, Σ_spatial ⊗ Q(κ, τ = 1)⁻¹)     # U is N × p, columns are traits
#     ε[:, i] ~ N(0, diag(σ²)) independent of U and across sites
#
# Q is the P1 Matérn precision from spde_precision with the precision scale fixed
# at τ = 1, so the unstructured Σ_spatial = L L' (log-Cholesky) carries the
# cross-trait scale. The marginal covariance of the trait-major vector
# vec(Y') is Σ_spatial ⊗ (A Q⁻¹ A') + diag(σ²) ⊗ I_n. The log-likelihood uses
# the matrix-determinant lemma and Woodbury identity on the joint precision
# Σ_spatial⁻¹ ⊗ Q + diag(σ⁻²) ⊗ (A'A), and does not form Q⁻¹ or the pn × pn
# covariance. `spatial_dep(...)` is a different route (full-rank spatial_latent)
# and is not changed here.

"""
    spatial_dep_gaussian_marginal_loglik(Y, A, Q, Σ, σ2; μ = nothing) -> Float64

Exact Gaussian marginal log-likelihood of the separable SPDE `spatial_dep` model

    vec(Y') ~ N(vec(μ'), Σ ⊗ (A Q⁻¹ A') + diag(σ²) ⊗ I_n),

with `Y` a `p × n` response, `A` the `n × N` site projector, `Q` the `N × N`
Matérn precision on the mesh, `Σ` the `p × p` spatial cross-trait covariance,
and `σ2` the length-`p` residual variances.

`μ` is a length-`p` intercept or a `p × n` mean matrix. Omitted, the mean is
zero. The determinant and quadratic form are the Woodbury reduction of
`spde_gaussian_marginal_loglik` to a shared precision `Q` and a full `Σ`
(τ is not a separate parameter: it is absorbed in `Σ`). A covariance that is
not positive definite returns `-Inf`.
"""
function spatial_dep_gaussian_marginal_loglik(Y::AbstractMatrix, A::AbstractMatrix,
        Q::AbstractMatrix, Σ::AbstractMatrix, σ2::AbstractVector; μ = nothing)
    p, n = size(Y)
    μmat = _spatial_dep_mean_matrix(μ, p, n)
    try
        ll, _ = _spatial_dep_gaussian_core(Y, A, Q, Σ, σ2, μmat)
        return Float64(ll)
    catch err
        _spde_infeasible(err) || rethrow()
        return -Inf
    end
end

# Marginal log-likelihood and site-level BLUP fitted values (p × n).
# Throws PosDefException / DomainError when the covariance is not SPD.
# Comment only; a docstring would trip missing_docs.
function _spatial_dep_gaussian_core(Y::AbstractMatrix, A::AbstractMatrix,
        Q::AbstractMatrix, Σ::AbstractMatrix, σ2::AbstractVector, μ::AbstractMatrix)
    p, n = size(Y)
    N = size(Q, 1)
    (size(A, 1) == n && size(A, 2) == N) || throw(DimensionMismatch(
        "spatial_dep: A must be n × N = $n × $N; got $(size(A))"))
    size(Σ) == (p, p) || throw(DimensionMismatch(
        "spatial_dep: Σ must be $p × $p; got $(size(Σ))"))
    length(σ2) == p || throw(DimensionMismatch(
        "spatial_dep: σ2 must have length $p; got $(length(σ2))"))
    size(μ) == (p, n) || throw(DimensionMismatch(
        "spatial_dep: μ must be $p × $n; got $(size(μ))"))
    all(s -> isfinite(s) && s > 0, σ2) || throw(DomainError(σ2,
        "spatial_dep: residual variances must be finite and positive"))

    T = promote_type(eltype(Y), eltype(A), eltype(Q), eltype(Σ), eltype(σ2), eltype(μ))
    Qd = Matrix{T}(Q)
    Ad = Matrix{T}(A)
    cholQ = cholesky(Symmetric(Qd))
    cholΣ = cholesky(Symmetric(Matrix{T}(Σ)))
    Σinv = cholΣ \ Matrix{T}(I, p, p)
    AtA = Ad' * Ad

    H = Matrix{T}(undef, p * N, p * N)
    @inbounds for j in 1:p
        cols = (j - 1) * N + 1 : j * N
        for i in 1:p
            rows = (i - 1) * N + 1 : i * N
            block = Σinv[i, j] .* Qd
            if i == j
                block = block .+ AtA ./ σ2[i]
            end
            H[rows, cols] = block
        end
    end
    cholH = cholesky(Symmetric(H))

    # logdet V = logdet(R_ε) - logdet(Σ⁻¹ ⊗ Q) + logdet(H).
    logdetV = n * sum(log, σ2) + N * logdet(cholΣ) - p * logdet(cholQ) + logdet(cholH)

    rhs = Vector{T}(undef, p * N)
    quad = zero(T)
    @inbounds for t in 1:p
        rt = @view(Y[t, :]) .- @view(μ[t, :])
        quad += dot(rt, rt) / σ2[t]
        rhs[(t - 1) * N + 1 : t * N] = Ad' * (rt ./ σ2[t])
    end
    uhat = cholH \ rhs
    quad -= dot(rhs, uhat)
    ll = -T(0.5) * ((p * n) * log(T(2π)) + logdetV + quad)

    U = reshape(uhat, N, p)
    fitted = μ .+ transpose(Ad * U)
    return ll, fitted
end

function _spatial_dep_mean_matrix(μ, p::Int, n::Int)
    μ === nothing && return zeros(Float64, p, n)
    if μ isa AbstractVector
        length(μ) == p || throw(ArgumentError(
            "spatial_dep: μ must have length p = $p; got $(length(μ))"))
        out = Matrix{eltype(μ)}(undef, p, n)
        @inbounds for t in 1:p
            out[t, :] .= μ[t]
        end
        return out
    elseif μ isa AbstractMatrix
        size(μ) == (p, n) || throw(ArgumentError(
            "spatial_dep: μ must be $p × $n; got $(size(μ))"))
        return μ
    else
        throw(ArgumentError(
            "spatial_dep: μ must be a length-p vector or a p × n matrix; got $(typeof(μ))"))
    end
end

"""
    SpatialDepGaussianFit

!!! warning "Experimental"
    This export is experimental.

Gaussian separable SPDE fit from [`fit_spatial_dep_gllvm`](@ref).

`β` is `p × nβ` (an intercept column, then one column per site covariate).
`Σ` is the unstructured spatial cross-trait covariance (`L` its lower
Cholesky factor). `κ` is the shared Matérn inverse range. The SPDE precision
scale `τ` is fixed at 1. `σ2` is the per-trait residual variance. `loglik` is
the marginal Gaussian log-likelihood, `θ` the unconstrained maximizer
`[vec(β); log-Cholesky(Σ); log κ; log σ²]`, and `vcov_θ` its inverse observed
information (NaN when that Hessian is not positive definite). `fitted_values`
is the site BLUP `μ + A û`.
"""
struct SpatialDepGaussianFit
    β::Matrix{Float64}
    Σ::Matrix{Float64}
    L::Matrix{Float64}
    κ::Float64
    σ2::Vector{Float64}
    loglik::Float64
    converged::Bool
    iterations::Int
    α::Int
    θ::Vector{Float64}
    terms::Vector{String}
    vcov_θ::Matrix{Float64}
    fitted_values::Matrix{Float64}
    Y::Matrix{Float64}
    X::Union{Nothing, Matrix{Float64}}
    A::SparseMatrixCSC{Float64, Int}
    Cdiag::Vector{Float64}
    G::SparseMatrixCSC{Float64, Int}
    nodes::Matrix{Float64}
    tris::Matrix{Int}
end

function Base.show(io::IO, f::SpatialDepGaussianFit)
    print(io, "SpatialDepGaussianFit(p=", size(f.β, 1),
          ", n=", size(f.Y, 2),
          ", κ=", round(f.κ; sigdigits = 4),
          ", loglik=", round(f.loglik; sigdigits = 7),
          f.converged ? "" : ", NOT CONVERGED", ")")
end

"""
    fit_spatial_dep_gllvm(Y, mesh::GllvmTMBMesh; family=Normal(), X=nothing,
                          α=2, κ_init=nothing, g_tol=1e-5, iterations=500, rho=1)
    fit_spatial_dep_gllvm(Y, coords; mesh, kwargs...)
    fit_spatial_dep_gllvm(Y; mesh, kwargs...)

!!! warning "Experimental"
    This export is experimental.

Gaussian **spatial × dep** fit: a Matérn SPDE field on `mesh`, one shared
inverse range `κ`, an unstructured cross-trait covariance `Σ`, and a diagonal
residual variance. `Y` is traits × sites (`p × n`).

`mesh` is a [`GllvmTMBMesh`](@ref) or a `(nodes, tris)` pair. `coords` is
`n × 2` site coordinates (one row per column of `Y`). A [`GllvmTMBMesh`](@ref)
passed as the second argument uses its stored locations. Calling the fitter
with no mesh raises `ArgumentError` (there is no dense trait-kernel fallback).

`X`, when given, is an `n × q` matrix of site covariates, or a length-`n`
vector. Every trait has its own intercept and its own slopes. `family` must
be `Normal()`; the residual variances are estimated and are not read from
`Normal(μ, σ)`. `rho` other than 1, a non-Gaussian family, and engine knobs
such as `K` or `d` are refused. `τ` is fixed at 1.

The marginal log-likelihood is [`spatial_dep_gaussian_marginal_loglik`](@ref).
`κ_init` left out starts `κ` at `1 / extent` of the mesh and site coordinates, so
the search does not depend on the coordinate unit; the search is confined to
`1e-4 < κ * extent < 100`. The fit is reported `converged = false` when `κ` ends
at a limit of that interval, or when `κ` never left its start and the field does
not change the likelihood.

`coef` returns `vec(β)`. `vcov`, `stderror`, and `confint` are Wald summaries
of the unconstrained parameter vector.

```julia
locs = [0.2 0.2; 0.2 0.8; 0.8 0.2; 0.8 0.8]
nodes, tris = spde_mesh_grid(locs; nx = 3, ny = 3)
Y = randn(2, size(locs, 1))
fit = fit_spatial_dep_gllvm(Y, locs; mesh = (nodes, tris))
```
"""
function fit_spatial_dep_gllvm(Y::AbstractMatrix; mesh = nothing, kwargs...)
    if mesh === nothing
        p, n = size(Y)
        _spatial_dep_arc0_not_implemented(p, n, :matrix)
    end
    coords = mesh isa GllvmTMBMesh ? mesh.loc_xy : nothing
    return _fit_spatial_dep_gaussian(Y, coords, mesh; kwargs...)
end

function fit_spatial_dep_gllvm(Y::AbstractMatrix, coords::AbstractMatrix;
        mesh = nothing, kwargs...)
    if mesh === nothing
        p, n = size(Y)
        _spatial_dep_arc0_not_implemented(p, n, :coords)
    end
    return _fit_spatial_dep_gaussian(Y, coords, mesh; kwargs...)
end

function fit_spatial_dep_gllvm(Y::AbstractMatrix, mesh::GllvmTMBMesh; kwargs...)
    return _fit_spatial_dep_gaussian(Y, mesh.loc_xy, mesh; kwargs...)
end

function fit_spatial_dep_gllvm(Y::AbstractMatrix, mesh::Tuple; kwargs...)
    length(mesh) == 2 || throw(ArgumentError(
        "fit_spatial_dep_gllvm: a mesh tuple must be (nodes, tris); got $(length(mesh)) elements"))
    throw(ArgumentError(
        "fit_spatial_dep_gllvm(Y, (nodes, tris)) needs site coordinates. " *
        "Call fit_spatial_dep_gllvm(Y, coords; mesh = (nodes, tris)), " *
        "or pass a GllvmTMBMesh."))
end

function _spatial_dep_arc0_not_implemented(p::Int, n::Int, _variant::Symbol)
    throw(ArgumentError(
        "fit_spatial_dep_gllvm: spatial × dep is not implemented yet " *
        "(p = $p traits, n = $n sites). The twin route needs " *
        "spatial_dep(0 + trait | coords, mesh = mesh) with an SPDE mesh and " *
        "projected site-level precision — not a dense trait-kernel Σ_phy shortcut."))
end

# ---------------------------------------------------------------------------
# Fit driver.
# ---------------------------------------------------------------------------

function _fit_spatial_dep_gaussian(Y::AbstractMatrix, coords, mesh; kwargs...)
    spec = _spatial_dep_keywords(; kwargs...)
    Yv = _spatial_dep_response(Y)
    p, n = size(Yv)
    (p >= 1 && n >= 2) || throw(ArgumentError(
        "fit_spatial_dep_gllvm: needs at least one trait and two sites; got p = $p, n = $n"))
    nodes, tris, Cdiag, G, A, locs = _spatial_dep_resolve_mesh(mesh, coords, n)
    D, X = _spatial_dep_design(n, spec.X)
    ext = max(_spde_domain_extent(nodes), _spde_domain_extent(locs))
    (isfinite(ext) && ext > 0) || (ext = 1.0)
    κ_init = _spde_default_start(nodes, locs, spec.α, spec.κ_init, nothing)[1]

    nβ = size(D, 2)
    starts = _spatial_dep_starts(Yv, D, A, Cdiag, G, spec.α, κ_init)
    best_θ = nothing
    best_val = Inf
    best_res = nothing
    best_θ0 = nothing
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    opts = Optim.Options(g_tol = spec.g_tol, iterations = spec.iterations)
    for θ0 in starts
        # Search in unit-free coordinates φ, θ = θ0 + w .* φ, so that the steps and
        # the gradient test do not depend on the units of Y, X or the coordinates.
        w = _spatial_dep_param_scale(θ0, D, p)
        res = Optim.optimize(φ -> _spatial_dep_negll(θ0 .+ w .* φ, Yv, D, A, Cdiag, G,
                                                     spec.α, ext),
                             zero(θ0), ls, opts; autodiff = :finite)
        val = Optim.minimum(res)
        if isfinite(val) && val < best_val
            best_val = val
            best_θ = θ0 .+ w .* Optim.minimizer(res)
            best_res = res
            best_θ0 = θ0
        end
    end
    best_θ === nothing && throw(ArgumentError(
        "fit_spatial_dep_gllvm: the optimizer did not find a finite likelihood. " *
        "Check the mesh, the site coordinates, and κ_init."))

    β, Σ, L, κ, σ2 = _spatial_dep_unpack(best_θ, p, nβ)
    Q = spde_precision(Cdiag, G, κ, 1.0; α = spec.α)
    μ = β * D'
    ll, fitted = _spatial_dep_gaussian_core(Yv, A, Q, Σ, σ2, μ)
    # The optimiser's start is φ = 0.
    _, conv, it = _spde_kappa_ridge_verdict(best_res, zero(best_θ0), κ, nodes, tris,
                                            "fit_spatial_dep_gllvm")
    ll = Float64(ll)
    # κ at a limit of the search interval is not an estimate.
    (κ * ext <= 1.01e-4 || κ * ext >= 99.0) && (conv = false)
    iκ = p * nβ + _chol_cov_npar(p) + 1
    ll_iid = sum(t -> _spde_iid_loglik(view(Yv, t, :) .- view(μ, t, :),
                                       mean(abs2, view(Yv, t, :) .- view(μ, t, :))), 1:p)
    conv && _spde_no_field_at_start(best_θ, best_θ0, iκ:iκ, ll, ll_iid) && (conv = false)
    terms = _spatial_dep_terms(p, nβ)
    V = _spatial_dep_information(θ -> _spatial_dep_negll_ad(θ, Yv, D, A, Cdiag, G, spec.α, ext), best_θ)
    return SpatialDepGaussianFit(
        Matrix{Float64}(β), Matrix{Float64}(Σ), Matrix{Float64}(L),
        Float64(κ), Vector{Float64}(σ2), ll, conv, it, spec.α,
        best_θ, terms, V, Matrix{Float64}(fitted), Yv, X,
        SparseMatrixCSC{Float64, Int}(A), Vector{Float64}(Cdiag),
        SparseMatrixCSC{Float64, Int}(G), Matrix{Float64}(nodes), Matrix{Int}(tris))
end

function _spatial_dep_keywords(; family = Normal(), X = nothing, α = 2,
        κ_init = nothing, g_tol = 1e-5, iterations = 500, rho = 1, kwargs...)
    isempty(kwargs) || throw(ArgumentError(
        "fit_spatial_dep_gllvm does not accept keyword(s) " *
        join(sort!(collect(String.(keys(kwargs)))), ", ")))
    family isa Normal || throw(ArgumentError(
        "fit_spatial_dep_gllvm is the Gaussian SPDE marginal (Arc 1). " *
        "Got family $(nameof(typeof(family))). Non-Gaussian families are not implemented."))
    (rho isa Real && !(rho isa Bool) && rho == 1) || throw(ArgumentError(
        "fit_spatial_dep_gllvm: rho = $(rho) is outside this slice; only rho = 1 is accepted."))
    (α isa Integer && !(α isa Bool) && α in (1, 2)) || throw(ArgumentError(
        "fit_spatial_dep_gllvm: α must be 1 or 2; got $α"))
    (κ_init === nothing ||
        (κ_init isa Real && !(κ_init isa Bool) && isfinite(κ_init) && κ_init > 0)) ||
        throw(ArgumentError("fit_spatial_dep_gllvm: κ_init must be positive and finite; got $κ_init"))
    (g_tol isa Real && !(g_tol isa Bool) && isfinite(g_tol) && g_tol > 0) ||
        throw(ArgumentError("fit_spatial_dep_gllvm: g_tol must be positive and finite; got $g_tol"))
    (iterations isa Integer && !(iterations isa Bool) && iterations >= 1) ||
        throw(ArgumentError("fit_spatial_dep_gllvm: iterations must be a positive integer; got $iterations"))
    return (family = family, X = X, α = Int(α), κ_init = κ_init === nothing ? nothing : Float64(κ_init),
            g_tol = Float64(g_tol), iterations = Int(iterations))
end

function _spatial_dep_response(Y::AbstractMatrix)
    if any(ismissing, Y)
        throw(ArgumentError(
            "fit_spatial_dep_gllvm: Y contains missing values; this fitter takes complete finite responses"))
    end
    Yv = try
        Matrix{Float64}(Y)
    catch
        throw(ArgumentError(
            "fit_spatial_dep_gllvm: Y must be a real matrix; got eltype $(eltype(Y))"))
    end
    if !all(isfinite, Yv)
        throw(ArgumentError(
            "fit_spatial_dep_gllvm: Y contains non-finite values at indices " *
            "$(findall(!isfinite, Yv)); this fitter takes complete finite responses"))
    end
    return Yv
end

function _spatial_dep_resolve_mesh(mesh, coords, n::Int)
    if mesh isa GllvmTMBMesh
        nodes, tris = mesh.nodes, mesh.tris
        _spatial_dep_check_mesh(nodes, tris)
        Cdiag, G = mesh.Cdiag, mesh.G
        if coords === nothing
            locs = mesh.loc_xy
        else
            locs = coords
        end
        _spatial_dep_check_coords(locs, n)
        if coords === nothing || coords === mesh.loc_xy
            A = mesh.A_st
            size(A, 1) == n || throw(ArgumentError(
                "fit_spatial_dep_gllvm: mesh projector has $(size(A, 1)) rows; Y has n = $n sites"))
        else
            A = spde_projector(nodes, tris, locs)
        end
        return nodes, tris, Cdiag, G, A, locs
    elseif mesh isa Tuple && length(mesh) == 2
        nodes, tris = mesh
        _spatial_dep_check_mesh(nodes, tris)
        coords === nothing && throw(ArgumentError(
            "fit_spatial_dep_gllvm: a (nodes, tris) mesh needs site coordinates " *
            "(fit_spatial_dep_gllvm(Y, coords; mesh = (nodes, tris)))"))
        _spatial_dep_check_coords(coords, n)
        Cdiag, G = spde_fem(nodes, tris)
        A = spde_projector(nodes, tris, coords)
        return nodes, tris, Cdiag, G, A, coords
    else
        throw(ArgumentError(
            "fit_spatial_dep_gllvm: mesh must be a GllvmTMBMesh or a (nodes, tris) pair; " *
            "got $(typeof(mesh))"))
    end
end

function _spatial_dep_check_mesh(nodes, tris)
    nodes isa AbstractMatrix || throw(ArgumentError(
        "fit_spatial_dep_gllvm: mesh nodes must be an N × 2 matrix; got $(typeof(nodes))"))
    tris isa AbstractMatrix{<:Integer} || throw(ArgumentError(
        "fit_spatial_dep_gllvm: mesh tris must be a T × 3 integer matrix; got $(typeof(tris))"))
    size(nodes, 2) == 2 || throw(ArgumentError(
        "fit_spatial_dep_gllvm: mesh nodes must be N × 2; got $(size(nodes))"))
    size(tris, 2) == 3 || throw(ArgumentError(
        "fit_spatial_dep_gllvm: mesh tris must be T × 3; got $(size(tris))"))
    N = size(nodes, 1)
    N >= 3 || throw(ArgumentError(
        "fit_spatial_dep_gllvm: mesh needs at least 3 nodes; got $N"))
    all(t -> 1 <= t <= N, tris) || throw(ArgumentError(
        "fit_spatial_dep_gllvm: triangle indices must lie in 1:$N"))
    all(isfinite, nodes) || throw(ArgumentError(
        "fit_spatial_dep_gllvm: mesh nodes must be finite"))
    return nothing
end

function _spatial_dep_check_coords(coords, n::Int)
    coords isa AbstractMatrix || throw(ArgumentError(
        "fit_spatial_dep_gllvm: coords must be an n × 2 matrix; got $(typeof(coords))"))
    size(coords, 2) == 2 || throw(ArgumentError(
        "fit_spatial_dep_gllvm: coords must be n × 2; got $(size(coords))"))
    size(coords, 1) == n || throw(ArgumentError(
        "fit_spatial_dep_gllvm: coords must have one row per site (n = $n); got $(size(coords, 1)) rows"))
    return nothing
end

function _spatial_dep_design(n::Int, X)
    if X === nothing
        return ones(Float64, n, 1), nothing
    end
    Xv = if X isa AbstractVector
        length(X) == n || throw(ArgumentError(
            "fit_spatial_dep_gllvm: a covariate vector must have length n = $n; got $(length(X))"))
        reshape(collect(X), n, 1)
    elseif X isa AbstractMatrix
        size(X, 1) == n || throw(ArgumentError(
            "fit_spatial_dep_gllvm: X must have one row per site (n = $n); got $(size(X))"))
        Matrix(X)
    else
        throw(ArgumentError(
            "fit_spatial_dep_gllvm: X must be an n × q matrix or a length-n vector; got $(typeof(X))"))
    end
    all(isfinite, Xv) || throw(ArgumentError(
        "fit_spatial_dep_gllvm: X contains non-finite values"))
    size(Xv, 2) >= 1 || throw(ArgumentError(
        "fit_spatial_dep_gllvm: X has no columns"))
    D = [ones(Float64, n) Xv]
    rank(D) == size(D, 2) || throw(ArgumentError(
        "fit_spatial_dep_gllvm: the intercept-plus-covariate design is rank deficient"))
    return D, Matrix{Float64}(Xv)
end

function _spatial_dep_starts(Y, D, A, Cdiag, G, α, κ_init)
    starts = Vector{Vector{Float64}}()
    for scale in (0.5, 1.0, 2.0)
        θ = _spatial_dep_theta0(Y, D, A, Cdiag, G, α, κ_init * scale)
        push!(starts, θ)
    end
    return starts
end

function _spatial_dep_theta0(Y, D, A, Cdiag, G, α, κ)
    p = size(Y, 1)
    nβ = size(D, 2)
    β = _spatial_dep_beta_ols(Y, D)
    resid = Y - β * D'
    S = Hermitian(cov(Matrix(resid')))
    Q = spde_precision(Cdiag, G, κ, 1.0; α = α)
    c = _spatial_dep_mean_spatial_variance(A, Q)
    # Floors are relative to the response variance, so the start has no unit.
    m = mean(diag(S))
    (isfinite(m) && m > 0) || (m = 1.0)
    nugget = max.(0.25 .* diag(S), 1e-3 * m)
    Σ0 = Matrix((S - Diagonal(nugget)) ./ c)
    Σ0 = _spatial_dep_pd(Σ0, 1e-3 * m / c)
    θ = vcat(vec(β), _pack_chol_cov(Σ0, p), log(float(κ)), log.(nugget))
    return θ
end

# Size of one unit of each entry of θ: a residual SD for β (per RMS of its design
# column), the start SD of trait i for the off-diagonal log-Cholesky entries of
# row i, and 1 for the entries that are already logarithms.
function _spatial_dep_param_scale(θ0, D, p::Int)
    nβ = size(D, 2)
    β0, Σ0, _, _, σ2 = _spatial_dep_unpack(θ0, p, nβ)
    w = ones(Float64, length(θ0))
    sd = sqrt.(σ2)
    for j in 1:nβ, t in 1:p
        w[(j - 1) * p + t] = sd[t] / sqrt(mean(abs2, view(D, :, j)))
    end
    k = p * nβ
    for j in 1:p
        k += 1
        for i in (j + 1):p
            k += 1
            w[k] = sqrt(Σ0[i, i])
        end
    end
    return w
end

function _spatial_dep_beta_ols(Y, D)
    # β is p × nβ, least squares of each trait on the site design D (n × nβ).
    return transpose(D \ transpose(Y))
end

function _spatial_dep_mean_spatial_variance(A, Q)
    R = Matrix(A) * (Matrix(Q) \ Matrix(A'))
    c = mean(diag(R))
    c > 0 && isfinite(c) || throw(ArgumentError(
        "fit_spatial_dep_gllvm: the projected SPDE variance is not positive. Check the mesh."))
    return c
end

function _spatial_dep_pd(Σ::AbstractMatrix, floor::Real)
    S = Symmetric((Matrix(Σ) .+ transpose(Σ)) ./ 2)
    F = eigen(S)
    evals = max.(F.values, floor)
    out = F.vectors * Diagonal(evals) * F.vectors'
    return (out .+ transpose(out)) ./ 2
end

function _spatial_dep_unpack(θ, p::Int, nβ::Int)
    nchol = _chol_cov_npar(p)
    need = p * nβ + nchol + 1 + p
    length(θ) == need || throw(ArgumentError(
        "fit_spatial_dep_gllvm: parameter vector has length $(length(θ)); expected $need"))
    β = reshape(@view(θ[1:(p * nβ)]), p, nβ)
    Σ, L = _unpack_chol_cov(@view(θ[(p * nβ + 1):(p * nβ + nchol)]), p)
    κ = exp(θ[p * nβ + nchol + 1])
    σ2 = exp.(@view(θ[(p * nβ + nchol + 2):end]))
    return β, Σ, L, κ, σ2
end

function _spatial_dep_negll(θ, Y, D, A, Cdiag, G, α, ext)
    try
        v = _spatial_dep_negll_ad(θ, Y, D, A, Cdiag, G, α, ext)
        return isfinite(v) ? float(v) : Inf
    catch err
        _spde_infeasible(err) || rethrow()
        return Inf
    end
end

function _spatial_dep_negll_ad(θ, Y, D, A, Cdiag, G, α, ext)
    p = size(Y, 1)
    nβ = size(D, 2)
    β, Σ, _, κ, σ2 = _spatial_dep_unpack(θ, p, nβ)
    # κ is bounded relative to the domain extent; the variances carry the units of the
    # response (and, through κ, of the coordinates), so they get no absolute bound.
    (isfinite(κ) && 1e-4 < κ * ext < 100 && all(s -> isfinite(s) && s > 0, σ2) &&
        all(d -> isfinite(d) && d > 0, diag(Σ))) ||
        throw(DomainError(κ, "spatial_dep scale left the stable positive range"))
    Q = spde_precision(Cdiag, G, κ, one(κ); α = α)
    ll, _ = _spatial_dep_gaussian_core(Y, A, Q, Σ, σ2, β * D')
    return -ll
end

function _spatial_dep_terms(p::Int, nβ::Int)
    terms = String[]
    for j in 1:nβ
        for t in 1:p
            name = nβ == 1 ? "beta[$t]" : "beta[$t,$j]"
            push!(terms, name)
        end
    end
    nchol = _chol_cov_npar(p)
    for k in 1:nchol
        push!(terms, "logchol[$k]")
    end
    push!(terms, "log_kappa")
    for t in 1:p
        push!(terms, "log_sigma2[$t]")
    end
    return terms
end

function _spatial_dep_information(nll, θ)
    k = length(θ)
    local H
    try
        H = ForwardDiff.hessian(nll, θ)
    catch err
        _spde_infeasible(err) || rethrow()
        return fill(NaN, k, k)
    end
    all(isfinite, H) || return fill(NaN, k, k)
    Hs = Symmetric((H .+ transpose(H)) ./ 2)
    F = cholesky(Hs; check = false)
    issuccess(F) || return fill(NaN, k, k)
    return Matrix(inv(F))
end

function _spatial_dep_select(parm, terms::Vector{String})
    parm === nothing && return collect(1:length(terms))
    names = parm isa AbstractVector ? string.(parm) : [string(parm)]
    sel = Int[]
    for name in names
        hits = findall(t -> t == name || occursin(name, t), terms)
        isempty(hits) && throw(ArgumentError(
            "fit_spatial_dep_gllvm: parm $(name) matched no parameters"))
        append!(sel, hits)
    end
    return unique(sel)
end

# ---------------------------------------------------------------------------
# Accessors. Wald summaries are on the unconstrained θ scale.
# ---------------------------------------------------------------------------

StatsAPI.loglikelihood(fit::SpatialDepGaussianFit) = (_warn_ic_not_converged!(fit); fit.loglik)
StatsAPI.dof(fit::SpatialDepGaussianFit) = length(fit.θ)
StatsAPI.nobs(fit::SpatialDepGaussianFit) = length(fit.Y)
StatsAPI.aic(fit::SpatialDepGaussianFit) = 2 * StatsAPI.dof(fit) - 2 * StatsAPI.loglikelihood(fit)
StatsAPI.bic(fit::SpatialDepGaussianFit) = StatsAPI.bic(fit, StatsAPI.nobs(fit))
StatsAPI.bic(fit::SpatialDepGaussianFit, n::Integer) =
    StatsAPI.dof(fit) * log(n) - 2 * StatsAPI.loglikelihood(fit)
StatsAPI.bic(fit::SpatialDepGaussianFit, Y::AbstractMatrix) =
    (_spatial_dep_check_response(fit, Y); StatsAPI.bic(fit, length(Y)))

StatsAPI.coef(fit::SpatialDepGaussianFit) = vec(fit.β)

function StatsAPI.vcov(fit::SpatialDepGaussianFit; parm = nothing)
    sel = _spatial_dep_select(parm, fit.terms)
    return fit.vcov_θ[sel, sel]
end
function StatsAPI.vcov(fit::SpatialDepGaussianFit, Y::AbstractMatrix; kwargs...)
    _spatial_dep_check_response(fit, Y)
    return StatsAPI.vcov(fit; kwargs...)
end

function StatsAPI.stderror(fit::SpatialDepGaussianFit; parm = nothing)
    V = StatsAPI.vcov(fit; parm = parm)
    se = Vector{Float64}(undef, size(V, 1))
    @inbounds for i in eachindex(se)
        v = V[i, i]
        se[i] = (isfinite(v) && v > 0) ? sqrt(v) : NaN
    end
    return se
end
function StatsAPI.stderror(fit::SpatialDepGaussianFit, Y::AbstractMatrix; kwargs...)
    _spatial_dep_check_response(fit, Y)
    return StatsAPI.stderror(fit; kwargs...)
end

function confint(fit::SpatialDepGaussianFit; level::Real = 0.95, parm = nothing,
        method = :wald)
    0 < level < 1 || throw(ArgumentError(
        "fit_spatial_dep_gllvm: level must be in (0, 1); got $level"))
    method === :wald || throw(ArgumentError(
        "fit_spatial_dep_gllvm: confint method = :$method is not available; only :wald is implemented"))
    sel = _spatial_dep_select(parm, fit.terms)
    est = fit.θ[sel]
    se = StatsAPI.stderror(fit)[sel]
    z = quantile(Normal(), (1 + level) / 2)
    lo = [isfinite(se[i]) ? est[i] - z * se[i] : NaN for i in eachindex(sel)]
    hi = [isfinite(se[i]) ? est[i] + z * se[i] : NaN for i in eachindex(sel)]
    return (term = fit.terms[sel], estimate = est, se = se, lower = lo, upper = hi,
            level = level, method = :wald,
            pd_hessian = all(isfinite, fit.vcov_θ))
end

StatsAPI.fitted(fit::SpatialDepGaussianFit) = copy(fit.fitted_values)
function StatsAPI.fitted(fit::SpatialDepGaussianFit, Y::AbstractMatrix)
    Yv = _spatial_dep_same_shape(fit, Y)
    return _spatial_dep_refit_mean(fit, Yv)
end

StatsAPI.residuals(fit::SpatialDepGaussianFit) = fit.Y .- fit.fitted_values
function StatsAPI.residuals(fit::SpatialDepGaussianFit, Y::AbstractMatrix)
    Yv = _spatial_dep_same_shape(fit, Y)
    return Yv .- _spatial_dep_refit_mean(fit, Yv)
end

function _spatial_dep_check_response(fit::SpatialDepGaussianFit, Y::AbstractMatrix)
    size(Y) == size(fit.Y) || throw(ArgumentError(
        "fit_spatial_dep_gllvm: Y must be $(size(fit.Y, 1)) × $(size(fit.Y, 2)); got $(size(Y))"))
    return nothing
end

function _spatial_dep_same_shape(fit::SpatialDepGaussianFit, Y::AbstractMatrix)
    _spatial_dep_check_response(fit, Y)
    any(ismissing, Y) && throw(ArgumentError(
        "fit_spatial_dep_gllvm: Y contains missing values"))
    Yv = Matrix{Float64}(Y)
    all(isfinite, Yv) || throw(ArgumentError(
        "fit_spatial_dep_gllvm: Y contains non-finite values"))
    return Yv
end

function _spatial_dep_refit_mean(fit::SpatialDepGaussianFit, Y::AbstractMatrix)
    D = fit.X === nothing ? ones(size(Y, 2), 1) : [ones(size(Y, 2)) fit.X]
    Q = spde_precision(fit.Cdiag, fit.G, fit.κ, 1.0; α = fit.α)
    _, fitted = _spatial_dep_gaussian_core(Y, fit.A, Q, fit.Σ, fit.σ2, fit.β * D')
    return Matrix{Float64}(fitted)
end

"""
    extract_Sigma(fit::SpatialDepGaussianFit; level=:spatial, part=:dep)

Spatial cross-trait covariance of a [`SpatialDepGaussianFit`](@ref).

`level` must be `:spatial` and `part` must be `:dep`. `Sigma` is `Σ_spatial`
(the unstructured factor of the separable Matérn field, with SPDE scale `τ`
fixed at 1). `R` is the corresponding correlation. Residual variances are
`sigma2` and are not added into `Sigma`.
"""
function extract_Sigma(fit::SpatialDepGaussianFit; level::Symbol = :spatial, part::Symbol = :dep)
    level === :spatial || throw(ArgumentError(
        "SpatialDepGaussianFit has no `$level` tier. Use level = :spatial."))
    part === :dep || throw(ArgumentError(
        "SpatialDepGaussianFit extract_Sigma is the spatial factor (part = :dep); got $part"))
    Σ = copy(fit.Σ)
    return (
        Sigma = Σ,
        R = _cov2cor(Σ),
        level = :spatial,
        part = :dep,
        kappa = fit.κ,
        sigma2 = copy(fit.σ2),
    )
end
