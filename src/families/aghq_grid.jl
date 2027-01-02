# Stage-1a AGHQ grid on the live twin pin `.gllvmTMB_aghq_grid`
# (gllvmTMB R/fit-multi.R). Probabilists' (standard-normal) Gauss–Hermite.
# This is NOT VA `_gauss_hermite` (physicists' e^{-t²} rule for ELBO E_q).
# Provenance: docs/dev-log/decisions/2026-08-17-aghq-stage1a-grid.md
# Identity lock: docs/dev-log/decisions/2026-08-17-aghq-identity.md (#248).
# No public aghq= knob. Ledger rows stay missing.

"""
    AGHQGrid

Tensor Gauss–Hermite grid on the live `.gllvmTMB_aghq_grid` convention.
`nodes` is `k^d × d` (one row per tensor node); `logw` is length `k^d` with

```
logw_j = Σ_m log w_{j_m} + (d/2) log(2π) + ½ u_j'u_j
```

Internal. Not a public estimator surface.
"""
struct AGHQGrid
    nodes::Matrix{Float64}
    logw::Vector{Float64}
    d::Int
    k::Int
end

"""
    _aghq_gh_normal(k) -> (nodes, weights)

One-dimensional Gauss–Hermite rule for the standard-normal measure
(probabilists' scaling): `Σ w = 1` and `Σ w x² = 1` for `k ≥ 2`, so
`E[g(Z)] ≈ Σ_j w_j g(x_j)` for `Z ~ N(0, 1)`. Golub–Welsch Jacobi matrix
has zero diagonal and off-diagonals `√(1:(k-1))`; weights are the squared
first eigenvector components. `k = 1` is the Laplace point rule
`(nodes, weights) = ([0], [1])`.

Must not call [`_gauss_hermite`](@ref): that is the physicists' `e^{-t²}`
rule (`Σ w = √π`) used by VA.
"""
function _aghq_gh_normal(k::Integer)
    k ≥ 1 || throw(ArgumentError("_aghq_gh_normal: k must be ≥ 1, got $k"))
    k == 1 && return ([0.0], [1.0])
    off = [sqrt(Float64(j)) for j in 1:(k - 1)]
    E = eigen(SymTridiagonal(zeros(k), off))
    ord = sortperm(E.values)
    return (E.values[ord], E.vectors[1, ord] .^ 2)
end

function _aghq_positive_int(x, name)
    x isa Integer && !(x isa Bool) && 1 ≤ x ≤ typemax(Int) ||
        throw(ArgumentError("AGHQ: $name must be a positive integer representable as Int, got $x"))
    return Int(x)
end

_aghq_finite(x) = x isa Real && isfinite(x)

function _aghq_check_tol(tol)
    _aghq_finite(tol) && tol ≥ 0 ||
        throw(ArgumentError("AGHQ: tol must be finite and nonnegative, got $tol"))
end

# Return zero for invalid metadata or a tensor too large to index safely.
function _aghq_rows(d::Int, k::Int)
    d > 0 && k > 0 || return 0
    limit = typemax(Int) ÷ sizeof(Float64) ÷ d
    limit > 0 || return 0
    k == 1 && return 1
    rows = 1
    for _ in 1:d
        rows > limit ÷ k && return 0
        rows *= k
    end
    return rows
end

# From a few dozen nodes on, the outermost Gauss-Hermite weights underflow to
# zero (`logw = -Inf`) and add nothing to the sum. NaN or +Inf is not a weight.
_aghq_logw_ok(logw) = all(l -> l < Inf, logw) && any(isfinite, logw)

function _aghq_grid_valid(grid::AGHQGrid)
    rows = _aghq_rows(grid.d, grid.k)
    return rows > 0 && size(grid.nodes) == (rows, grid.d) &&
        length(grid.logw) == rows && all(isfinite, grid.nodes) &&
        _aghq_logw_ok(grid.logw) && (grid.k != 1 || all(iszero, grid.nodes))
end

"""
    aghq_grid(d, k) -> AGHQGrid

`d`-dimensional tensor product of the [`_aghq_gh_normal`](@ref) rule with
`k` nodes per axis, on the live `.gllvmTMB_aghq_grid` convention. First
axis varies fastest (R `expand.grid` order).
"""
function aghq_grid(d, k)
    d = _aghq_positive_int(d, "d")
    k = _aghq_positive_int(k, "k")
    ngrid = _aghq_rows(d, k)
    ngrid > 0 && k ≤ isqrt(typemax(Int) ÷ sizeof(Float64)) ||
        throw(ArgumentError("aghq_grid: k^d grid or eigensystem too large for d=$d, k=$k"))
    k == 1 && return AGHQGrid(zeros(1, d), [(d / 2) * log(2π)], d, k)
    nodes1, w1 = _aghq_gh_normal(k)
    logw1 = log.(w1)
    _aghq_logw_ok(logw1) || throw(ArgumentError("aghq_grid: invalid log weights for k=$k"))
    nodes = Matrix{Float64}(undef, ngrid, d)
    logw = Vector{Float64}(undef, ngrid)
    half_log2π = (d / 2) * log(2π)
    idx = 0
    for I in Iterators.product(ntuple(_ -> 1:k, d)...)
        idx += 1
        s2 = 0.0
        lw = 0.0
        @inbounds for m in 1:d
            u = nodes1[I[m]]
            nodes[idx, m] = u
            lw += logw1[I[m]]
            s2 += u * u
        end
        logw[idx] = lw + half_log2π + 0.5 * s2
    end
    return AGHQGrid(nodes, logw, Int(d), Int(k))
end

"""
    aghq_grid_ok(grid; tol=1e-8) -> Bool

Live-pin sanity check: `Σ_j exp(logw_j) φ_d(u_j) = 1`. For `k > 1` also
requires the second-moment identity `Σ_j w_j u_j u_j' = I`. The `k = 1`
rule is the Laplace point (single node at 0) and carries no second moment.
"""
function aghq_grid_ok(grid::AGHQGrid; tol = 1e-8)
    _aghq_check_tol(tol)
    _aghq_grid_valid(grid) || return false
    d = grid.d
    log_phi = -0.5 .* sum(abs2, grid.nodes; dims = 2) .- (d / 2) * log(2π)
    w = exp.(grid.logw .+ vec(log_phi))
    abs(sum(w) - 1) ≤ tol || return false
    size(grid.nodes, 1) == 1 && return true
    M = zeros(d, d)
    @inbounds for j in axes(grid.nodes, 1)
        u = view(grid.nodes, j, :)
        M .+= w[j] .* (u * u')
    end
    return isapprox(M, Matrix{Float64}(I, d, d); atol = 1e-6)
end

function _aghq_stage1a_reject_extra(family, row_effects, phylo, mi,
        unique_latent, s_B, use_lv_B, multinomial)
    row_effects === nothing ||
        throw(ArgumentError("AGHQ Stage 1a: row effects are not a loadings-only z_B block"))
    phylo === nothing ||
        throw(ArgumentError("AGHQ Stage 1a: phylogenetic structure is not a loadings-only z_B block"))
    mi === nothing ||
        throw(ArgumentError("AGHQ Stage 1a: mi() is not a loadings-only z_B block"))
    unique_latent === nothing || unique_latent === false ||
        throw(ArgumentError("AGHQ Stage 1a: unique / free s_B latents are ineligible"))
    s_B === nothing ||
        throw(ArgumentError("AGHQ Stage 1a: free s_B is ineligible (loadings-only z_B)"))
    use_lv_B === nothing || use_lv_B === false ||
        throw(ArgumentError("AGHQ Stage 1a: use_lv_B is ineligible (loadings-only z_B)"))
    multinomial === nothing || multinomial === false ||
        throw(ArgumentError("AGHQ Stage 1a: multinomial is ineligible"))
    occursin("Multinomial", string(nameof(typeof(family)))) &&
        throw(ArgumentError("AGHQ Stage 1a: multinomial is ineligible"))
    return nothing
end

"""
    _aghq_kd_bound(d, k) -> Nothing

Cheap tensor-cost bound on a dense loadings-only `z_B` block of latent
dimension `d` (size `k^d`). Hopper pin: analogue of twin `tw ≤ 4` is
`d ≤ 5` on this complete block — not a treewidth measurement, not
`.aghq_gate`. `_aghq_d_bound` and `aghq_gate` stay undefined.

Throws `ArgumentError` iff `k > 1` and `d > 5`. Returns `nothing`
otherwise, including at `k = 1` for every `d` (the site evaluator
stays the `u = 0` Laplace template; A4.4 unpaid — do not skip to a
different function). `k < 1` is the site-evaluator check;
`aghq_grid` already checks `d ≥ 1` / `k ≥ 1`. This helper may assume
`k ≥ 1`. Error text names tensor `k^d` / `d`, never treewidth.
"""
function _aghq_kd_bound(d::Integer, k::Integer)
    if k > 1 && d > 5
        throw(ArgumentError(
            "AGHQ Stage 1a: tensor cost k^d with d=$d, k=$k exceeds d ≤ 5; " *
            "k = 1 remains Laplace"))
    end
    return nothing
end

# Second certificate for a conditional mode, used by the checked-mode adapters when the absolute
# test `max|∇ logjoint| <= mode_gradient_tol` fails. That test cannot be met in Float64 once the
# site curvature is large: the gradient is a difference of terms of the size of the curvature, so
# it stalls near eps * curvature with the mode correct to the last bit (Poisson counts near 1e7
# under a log-exposure offset: 1.4e-7 against the 1e-7 default). A mode is located when the Newton
# step it still implies, H \ ∇ with H the observed precision, is at most 1e-12 * max(1, |z|).
function _aghq_mode_step_negligible(logjoint, z::AbstractVector)
    all(isfinite, z) || return false
    gradient = ForwardDiff.gradient(logjoint, z)
    H = -ForwardDiff.hessian(logjoint, z)
    all(isfinite, gradient) && all(isfinite, H) || return false
    F = cholesky(Symmetric(H); check = false)
    issuccess(F) || return false
    step = F \ gradient
    return all(isfinite, step) && maximum(abs, step) <= 1e-12 * max(1.0, maximum(abs, z))
end

@inline function _aghq_logsumexp(x::AbstractVector)
    m = maximum(x)
    isfinite(m) || return m
    s = 0.0
    @inbounds for xi in x
        s += exp(xi - m)
    end
    return m + log(s)
end

function _aghq_check_layout(y, n, Λ, β, mask, offset)
    p = size(y, 1)
    size(n) == size(y) || throw(ArgumentError("AGHQ: trials must match response dimensions"))
    size(Λ, 1) == p && size(Λ, 2) > 0 ||
        throw(ArgumentError("AGHQ: Λ needs $p rows and at least one latent dimension"))
    length(β) == p || throw(ArgumentError("AGHQ: β must have length $p"))
    Base.require_one_based_indexing(y, n, Λ, β)
    if mask !== nothing
        mask isa AbstractArray && size(mask) == size(y) && all(m -> m isa Bool, mask) ||
            throw(ArgumentError("AGHQ: mask must be Boolean and match response dimensions"))
        Base.require_one_based_indexing(mask)
    end
    if offset isa Number
        y isa AbstractVector && (_aghq_finite(offset) || (isequal(offset, -Inf) &&
            all(t -> (mask !== nothing && !mask[t]) || isequal(y[t], 0), eachindex(y)))) ||
            throw(ArgumentError("AGHQ: a scalar offset must be finite, one site at a time"))
    elseif offset !== nothing
        offset isa AbstractArray && size(offset) == size(y) ||
            throw(ArgumentError("AGHQ: offset must match response dimensions"))
        Base.require_one_based_indexing(offset)
    end
end

# The Newton kernel broadcasts before applying the mask. Supply numeric
# placeholders there so even a masked missing value cannot enter arithmetic.
# `zero_count` is the response when `x` is an offset: `-Inf` (zero exposure) is
# accepted where the response is zero.
function _aghq_site_values(x, mask, name, placeholder; zero_count = nothing)
    for t in eachindex(x)
        mask === nothing || mask[t] || continue
        _aghq_finite(x[t]) ||
            (zero_count !== nothing && isequal(x[t], -Inf) && iszero(zero_count[t])) ||
            throw(ArgumentError("AGHQ: $name[$t] must be finite and real"))
    end
    mask === nothing && return x
    T = Base.nonmissingtype(eltype(x))
    fillvalue = isconcretetype(T) && T <: Real ? convert(T, placeholder) : placeholder
    return [mask[t] ? x[t] : fillvalue for t in eachindex(x)]
end

"""
    aghq_stage1a_loglik_site(family, y, n, Λ, β, link; k=1, hessian=_default_hessian(family, link), ...) -> Float64

Stage-1a/1b site evaluator on a single loadings-only `z_B` block. Liu–Pierce
adaptation at the existing Laplace mode (Hopper A4(2) pin; no `√2`):

```
z_ij = ẑᵢ + Lᵢ^{-T} uⱼ
log Lᵢ = −½ logdet Aᵢ + logsumexpⱼ(logwⱼ + inner_ll(i,j))
```

`Aᵢ = Λ'WΛ + I` is the adaptation curvature cache at `ẑᵢ`; `L^{-T}` is
`R^{-1}` from `cholesky(Aᵢ)`. `inner_ll` is the Stage-1a joint
`ℓ − ½ z′z − (d/2) log(2π)` at each mapped node. At `k = 1` the single
node is `u = 0`, so this **is** the existing Laplace golden — the template
is evaluated, not skipped (twin fit-time `k = 1` → Laplace routing is A4.4).

`hessian` follows the SAME role-separation contract as `laplace_loglik_site`
(`families/laplace.jl`) and its sibling kernels (`covariates.jl`,
`quadratic.jl`, `mixed.jl`): the Newton MODE SEARCH (`_laplace_mode`) is
always Fisher-scored — that solves the same score equation regardless of
`hessian`, so the mode `ẑ` is unchanged — and only the adaptation curvature
`Aᵢ` (the log-det AND the Cholesky reused across every quadrature node) is
selectable. Default is `_default_hessian(family, link)`, matching that
family's own default Laplace fitter, so at `k = 1` this function is
bit-for-bit `laplace_loglik_site` under the SAME default for every family —
not just the families whose default happens to be `:fisher`.

Fails loud if the random part is not loadings-only `z_B`
(`unique`/`s_B`, `use_lv_B`, `mi()`, multinomial, row effects, phylo).
At `k > 1`, also fails loud when `d > 5` ([`_aghq_kd_bound`](@ref);
tensor cost `k^d` / `d ≤ 5`). `k = 1` is still the Laplace template.
Not a public `aghq=` surface. Not a capability claim.
"""
function aghq_stage1a_loglik_site(family, y::AbstractVector, n::AbstractVector,
        Λ::AbstractMatrix, β::AbstractVector, link::Link;
        k = 1, mask = nothing, offset = nothing,
        hessian::Symbol = _default_hessian(family, link),
        row_effects = nothing, phylo = nothing, mi = nothing,
        unique_latent = nothing, s_B = nothing,
        use_lv_B = nothing, multinomial = nothing,
        maxiter = 100, tol = 1e-9)
    k = _aghq_positive_int(k, "k")
    maxiter = _aghq_positive_int(maxiter, "maxiter")
    _aghq_check_tol(tol)
    (hessian === :fisher || hessian === :observed) || throw(ArgumentError(
        "hessian must be :fisher or :observed; got :$hessian"))
    _aghq_stage1a_reject_extra(family, row_effects, phylo, mi, unique_latent,
                              s_B, use_lv_B, multinomial)
    d = size(Λ, 2)
    _aghq_kd_bound(d, k)
    _aghq_check_layout(y, n, Λ, β, mask, offset)
    all(_aghq_finite, Λ) || throw(ArgumentError("AGHQ: Λ must be finite and real"))
    all(_aghq_finite, β) || throw(ArgumentError("AGHQ: β must be finite and real"))
    y = _aghq_site_values(y, mask, "y", 0)
    # Only the binomial reads `n`; other families ignore it, so it is not checked.
    if family isa Binomial
        n = _aghq_site_values(n, mask, "n", 1)
    elseif mask !== nothing
        n = [mask[t] ? n[t] : 1 for t in eachindex(n)]
    end
    if offset isa AbstractArray
        offset = _aghq_site_values(offset, mask, "offset", 0.0; zero_count = y)
    end
    p = size(Λ, 1)
    # Both count kernels convert to Int in _glm_logpdf, after mode finding.
    if family isa Union{Poisson, Binomial}
        for t in 1:p
            mask === nothing || mask[t] || continue
            isinteger(y[t]) && 0 ≤ y[t] ≤ typemax(Int) ||
                throw(ArgumentError("AGHQ: y[$t] must be a nonnegative integer count"))
            if family isa Binomial
                isinteger(n[t]) && y[t] ≤ n[t] ≤ typemax(Int) ||
                    throw(ArgumentError("AGHQ: n[$t] must be an integer trial count ≥ y[$t]"))
            end
        end
    end
    grid = aghq_grid(d, k)
    off = offset === nothing ? false : offset
    z = _laplace_mode(family, y, n, Λ, β, link;
                      mask = mask, offset = offset, maxiter = maxiter, tol = tol)
    all(isfinite, z) || throw(ArgumentError("AGHQ: nonfinite site mode"))
    Λz = Λ * z
    η = _clamp_eta.(Ref(link), β .+ off .+ Λz)
    μ = _clamp_mu.(Ref(family), linkinv.(Ref(link), η), Ref(link))
    me = mu_eta.(Ref(link), η)
    # Role separation (2026-08-25 contract, extended here): (a) the mode search
    # above stays Fisher-scored via `_laplace_mode`; (b) only this adaptation
    # curvature — the log-det AND the Cholesky reused across every quadrature
    # node — takes the selector. Masked cells carry a placeholder response, so
    # (as in `laplace.jl`/`covariates.jl`) the observed branch must not read
    # `y` there.
    W = if hessian === :fisher || _glm_weight_matches_observed(family, link)
        _glm_weight.(Ref(family), μ, n, me)
    else
        [(mask === nothing || mask[t]) ?
            _glm_obs_weight(family, μ[t], n[t], me[t], y[t], link, η[t]) : 0.0
         for t in 1:p]
    end
    if mask !== nothing
        W = ifelse.(mask, W, 0.0)
    end
    Amat = Λ' * (W .* Λ)
    @inbounds for i in 1:d
        Amat[i, i] += 1.0
    end
    all(isfinite, Amat) || throw(ArgumentError("AGHQ: nonfinite site curvature"))
    A = Symmetric(Amat)
    # PD guard, keyed on the weight's sign — same reasoning as `laplace.jl`:
    # observed curvature is genuinely negative for Beta, Student-t and GP-1,
    # and `Aᵢ = Λ'WΛ + I` is SPD by construction only when every `W ≥ 0`.
    if any(w -> w < zero(w), W)
        F = cholesky(A; check = false)
        issuccess(F) || return -Inf
    end
    logdet_i = -0.5 * logdet(A)
    # A = R'R; L = R' so L^{-T} = R^{-1}. No √2; no twin ridge / 1e-8 floor.
    R = cholesky(A).U
    ngrid = size(grid.nodes, 1)
    terms = Vector{Float64}(undef, ngrid)
    half_log2π = (d / 2) * log(2π)
    @inbounds for j in 1:ngrid
        zj = z + (R \ view(grid.nodes, j, :))
        Λzj = Λ * zj
        ηj = _clamp_eta.(Ref(link), β .+ off .+ Λzj)
        μj = _clamp_mu.(Ref(family), linkinv.(Ref(link), ηj), Ref(link))
        ℓj = 0.0
        for t in 1:p
            (mask === nothing || mask[t]) || continue
            ℓj += _glm_logpdf_eta(family, μj[t], n[t], y[t], link, ηj[t])
        end
        inner_ll = ℓj - 0.5 * dot(zj, zj) - half_log2π
        terms[j] = grid.logw[j] + inner_ll
    end
    return logdet_i + _aghq_logsumexp(terms)
end

"""
    aghq_stage1a_marginal_loglik(family, Y, N, Λ, β, link; k=1, ...) -> Float64

Sum of [`aghq_stage1a_loglik_site`](@ref) over sites. Loadings-only `z_B`.
`k = 1` remains the Laplace template golden; `k > 1` is Stage-1b adaptation.
"""
function aghq_stage1a_marginal_loglik(family, Y::AbstractMatrix, N::AbstractMatrix,
        Λ::AbstractMatrix, β::AbstractVector, link::Link;
        k = 1, mask = nothing, offset = nothing, kwargs...)
    _aghq_check_layout(Y, N, Λ, β, mask, offset)
    acc = 0.0
    for i in axes(Y, 2)
        mi = mask === nothing ? nothing : view(mask, :, i)
        oi = offset === nothing ? nothing : view(offset, :, i)
        acc += aghq_stage1a_loglik_site(family, view(Y, :, i), view(N, :, i),
                                        Λ, β, link; k = k, mask = mi, offset = oi,
                                        kwargs...)
    end
    return acc
end

"""
    AGHQAdaptation

Internal, fixed site-adaptation cache. `mode` is the supplied conditional mode;
`inverse_root = inv(R)` for observed precision `H = R'R`, and `logjac` is
`-sum(log, diag(R))`. `curvature_repaired` records the frozen R compatibility
branch; `minimum_eigenvalue` describes the original symmetrized precision.
The cache does not find or certify a conditional mode. Its buffers are owned
copies, but callers must treat them as read-only while evaluating an objective.
"""
struct AGHQAdaptation
    mode::Vector{Float64}
    inverse_root::Matrix{Float64}
    logjac::Float64
    curvature_repaired::Bool
    minimum_eigenvalue::Float64
end

"""
    aghq_adaptation(mode, observed_hessian) -> AGHQAdaptation

Construct a fixed, Float64 adaptation from a supplied mode and its **observed**
negative log-joint Hessian. Symmetrize as in the frozen R Stage 1a adapter.
Only when Cholesky fails, floor eigenvalues at `1e-8` and record the repair.
A positive-definite Hessian, including one with smaller positive eigenvalues,
is left unchanged. Nonfinite inputs fail; no loading penalty is introduced.

This constructor is outside differentiation of the frozen-node surrogate.
It neither certifies stationarity nor replaces the outer adaptation algorithm.
"""
function aghq_adaptation(mode, observed_hessian)
    mode isa AbstractVector || throw(ArgumentError("AGHQ mode must be a vector"))
    observed_hessian isa AbstractMatrix || throw(ArgumentError("AGHQ observed_hessian must be a matrix"))
    d = length(mode)
    d > 0 || throw(ArgumentError("AGHQ adaptation needs a nonempty latent mode"))
    size(observed_hessian, 1) == size(observed_hessian, 2) ||
        throw(ArgumentError("AGHQ observed_hessian must be square"))
    size(observed_hessian) == (d, d) || throw(DimensionMismatch(
        "AGHQ observed Hessian must match the latent mode dimension"))
    all(_aghq_finite, mode) || throw(ArgumentError("AGHQ mode must be finite and real"))
    all(_aghq_finite, observed_hessian) ||
        throw(ArgumentError("AGHQ observed_hessian must be finite and real"))
    m = Vector{Float64}(mode)
    H = Matrix{Float64}(observed_hessian)
    H = (H + H') / 2
    all(isfinite, m) && all(isfinite, H) ||
        throw(ArgumentError("AGHQ adaptation is not finite in Float64"))
    A = Symmetric(H)
    minimum_eigenvalue = eigmin(A)
    F = cholesky(A; check=false)
    repaired = !issuccess(F)
    if repaired
        E = eigen(A)
        A = Symmetric(E.vectors * Diagonal(max.(E.values, 1e-8)) * E.vectors')
        F = cholesky(A; check=false)
        issuccess(F) || throw(ArgumentError("AGHQ repaired Hessian is not positive definite"))
    end
    inverse_root = Matrix(F.U \ Matrix{Float64}(I, d, d))
    logjac = -sum(log, diag(F.U))
    all(isfinite, inverse_root) && isfinite(logjac) && isfinite(minimum_eigenvalue) ||
        throw(ArgumentError("AGHQ Hessian produced a nonfinite adaptation"))
    return AGHQAdaptation(m, inverse_root, logjac, repaired, minimum_eigenvalue)
end

"""
    aghq_frozen_logintegral(logjoint, adaptation, grid)

Internal fixed-adaptation quadrature. `logjoint(z)` must include the normalized
latent prior as well as the conditional response density. Grid weights already
contain the normal-measure correction; no extra normalizing factor is applied.

AD through parameters captured by `logjoint` differentiates the **frozen-node
surrogate** only. It does not differentiate the mode or observed curvature and
must not be reported as the derivative of the re-adapted objective. New node
vectors leave the supplied cache unchanged. No public estimator is exposed.
"""
function aghq_frozen_logintegral(logjoint, adaptation::AGHQAdaptation, grid::AGHQGrid)
    _aghq_grid_valid(grid) ||
        throw(ArgumentError("AGHQ grid needs k^d finite nodes of dimension d and finite log weights"))
    grid.d == length(adaptation.mode) || throw(DimensionMismatch(
        "AGHQ grid and adaptation dimensions differ"))
    size(adaptation.inverse_root) == (grid.d, grid.d) ||
        throw(ArgumentError("AGHQ inverse_root must be d × d"))
    all(isfinite, adaptation.mode) && all(isfinite, adaptation.inverse_root) &&
        isfinite(adaptation.logjac) && isfinite(adaptation.minimum_eigenvalue) ||
        throw(ArgumentError("AGHQ adaptation must contain only finite values"))
    # Comprehension preserves the callback's scalar type, including ForwardDiff
    # Dual values. A nonfinite `logjoint` is passed on, not thrown: the outer
    # line search backtracks on a nonfinite objective.
    terms = [grid.logw[j] + logjoint(adaptation.mode +
        adaptation.inverse_root * view(grid.nodes, j, :)) for j in axes(grid.nodes, 1)]
    return adaptation.logjac + _aghq_logsumexp(terms)
end
