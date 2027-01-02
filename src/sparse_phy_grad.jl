# Analytic gradient of the augmented-state sparse phylogenetic Gaussian
# marginal log-likelihood (`gaussian_marginal_loglik_sparse_phy`).
#
# WHY THIS FILE EXISTS
# --------------------
# The fast O(p) sparse phylo path in `likelihood_sparse_phy.jl` is built on
# CHOLMOD's sparse Cholesky, which is Float64-only: `ForwardDiff.Dual` cannot
# flow through it, so that path is evaluation-only and a gradient-based
# optimiser cannot drive it. This file supplies a HAND-CODED ANALYTIC gradient
# — the same capability TMB (Kristensen et al. 2016) gives its sparse Cholesky
# — so the sparse path becomes both fast AND fittable.
#
# THE MATH (adjoint / reverse-mode of the closed-form marginal likelihood)
# ------------------------------------------------------------------------
# The rotation-trick marginal log-likelihood (identical to the dense path in
# `likelihood.jl`) is, with A = Λ_B Λ_B' + diag(d_total), B = (Λ_aug Λ_aug') ∘
# Σ_phy, C := A + n·B, m = mean_s y, Y_c = y − m:
#
#   2ℓ = −[ n p log 2π + logdet(C) + (n−1)logdet(A)
#           + n m'C⁻¹m + tr(Y_c'A⁻¹Y_c) ]
#
# Differentiating w.r.t. the entries of A and B (matrix calculus:
# d logdet M = tr(M⁻¹ dM), d(b'M⁻¹b) = −(M⁻¹b)'dM(M⁻¹b)) and using dC = dA+n dB
# gives the two symmetric adjoint matrices
#
#   P_A = −C⁻¹ + n (C⁻¹m)(C⁻¹m)' − (n−1)A⁻¹ + (A⁻¹Y_c)(A⁻¹Y_c)'      (∂2ℓ/∂A)
#   P_B = n ( −C⁻¹ + n (C⁻¹m)(C⁻¹m)' )                                (∂2ℓ/∂B)
#
# so that ∂ℓ/∂θ = ½[ tr(P_A · dA/dθ) + tr(P_B · dB/dθ) ]. Pushing these through
# the parameter maps (A = Λ_BΛ_B' + diag, B = σ²_phy (Λ_augΛ_aug') ∘ G_phy with
# G_phy = S Q_cond⁻¹ S' the FIXED tree covariance):
#
#   ∂ℓ/∂Λ_B   = P_A Λ_B
#   ∂ℓ/∂σ²_eps= ½ tr(P_A)                          (standard model: dA = I)
#   ∂ℓ/∂σ²_phy= ½ ⟨P_B, B⟩ / σ²_phy
#   ∂ℓ/∂Λ_phy = (P_B ∘ Σ_phy) Λ_aug[:, 1:K_phy]
#   ∂ℓ/∂σ_phy = (P_B ∘ Σ_phy) Λ_aug[:, end]        (the phylo-unique column)
#
# CRUCIAL IDENTITY (lets us avoid the dense p×p C and forming Σ_y):
#   n·B = α · D_K Q_full_cond⁻¹ D_K'   with α = n σ²_phy
# (D_K selects+scales leaves per axis; Q_full_cond = blockdiag(Q_cond)^{K_aug}).
# Hence C = A + α D_K Q_full_cond⁻¹ D_K' and the matrix-inversion lemma gives a
# Woodbury form for C⁻¹ in terms of A⁻¹ (rank-K_B, cheap) and the augmented
# sparse solve M_sad (CHOLMOD, O(p) on a tree). Every C⁻¹·v is therefore O(p).
#
#   C⁻¹ v = A⁻¹v − A⁻¹ D_K (M̃⁻¹ (D_K' A⁻¹ v)),   M̃⁻¹ = α M_sad⁻¹,
#   M̃ = Q_full_cond/α + D_K'A⁻¹D_K,  M_sad = Q_eff − α G cap⁻¹ G'  (the file's).
#
# All log-determinant and quadratic-form pieces reuse the exact decomposition
# already derived in `likelihood_sparse_phy.jl`; we never re-factorise anything
# the value pass did not.
#
# COST / SCALING (reported honestly by bench/sparse_phy_grad_bench.jl)
# --------------------------------------------------------------------
# `sparse_phy_grad` is now a small dispatcher:
#
# * phylo-unique (`K_aug == 1`, no `Λ_phy`, with per-trait `σ_phy`):
#   routes to `node_grad(st)`, whose trace terms use Takahashi node diagonals
#   and rank-K_B Woodbury corrections. This is the verified O(p) route.
#
# * all other augmented shapes (`Λ_phy`, mixed `Λ_phy + σ_phy`, or K_aug > 1):
#   routes to `_sparse_phy_grad_leafblock(st)`, the exact O(p²) fallback below.
#   Those derivatives need the dense (K_aug·p) × (K_aug·p) leaf-leaf block of
#   M_sad⁻¹ (= cross-leaf entries of the augmented inverse). On a tree-augmented
#   Q_eff, the L+Lᵀ pattern covers the same-leaf axis-coupling block, but not
#   the dense cross-leaf entries. Takahashi selected inverse alone therefore
#   cannot make the general leaf-block fallback O(p).
#
# This boundary is intentional: the public wrapper takes the O(p) shortcut only
# where the independent node-frame tests prove equality to dense ForwardDiff and
# to the preserved leaf-block reference. Unsupported shapes remain on the exact
# reference path rather than taking an unverified shortcut.

using SparseArrays
using LinearAlgebra

# Takahashi (1973) / Erisman–Tinney (1975) selected inverse — used to obtain
# the same-leaf-axis-pair entries of `Q_eff⁻¹` in `O(K_aug·p)`. Combined with
# the rank-K_B Woodbury correction (`α · X_G · S_K⁻¹ · X_G'`, with X_G stored
# in `SparsePhyState`), this lets us assemble `leaf_block_inv` without the
# per-column batched CHOLMOD solve. The contraction-dominated downstream work
# (dense Hadamard with Σ_phy_leaf, BLAS3 leaf-block reductions) remains
# O(p²) — see header note above — but the SOLVE cost drops from
# `O(K_aug² · p²)` batched CHOLMOD to `O(K_aug · p)` Takahashi.
include(joinpath(@__DIR__, "takahashi_selinv.jl"))

# ---------------------------------------------------------------------------
# State container: everything the value AND gradient need, built once.
# ---------------------------------------------------------------------------
struct SparsePhyState{TF}
    p::Int
    n::Int
    K_B::Int
    K_aug::Int
    K_phy::Int
    has_unique::Bool
    σ_eps::Float64
    σ²_phy::Float64
    d_total::Vector{Float64}
    d_inv::Vector{Float64}
    Λ_B::Matrix{Float64}
    Λ_aug::Matrix{Float64}        # p × K_aug = [Λ_phy | σ_phy]
    m::Vector{Float64}
    Y_c::Matrix{Float64}
    DinvΛB::Matrix{Float64}
    cap::Matrix{Float64}
    chol_cap::Cholesky{Float64,Matrix{Float64}}
    Q_cond::SparseMatrixCSC{Float64,Int}
    nb::Int
    leaf_pos::Vector{Int}
    chol_Qcond::TF
    α::Float64
    total::Int
    Q_eff::SparseMatrixCSC{Float64,Int}
    chol_Q_eff::TF
    G::Matrix{Float64}
    X_G::Matrix{Float64}                          # = chol_Q_eff \ G ; (K_aug·nb) × K_B
    S_K::Matrix{Float64}
    chol_S_K::Cholesky{Float64,Matrix{Float64}}
    phy::AugmentedPhy{Float64}
end

"""
    build_sparse_phy_state(y, Λ_B, σ_eps; Λ_phy, σ_phy, phy, σ²_phy)

Assemble the augmented-state sparse machinery for the STANDARD phylogenetic
GLLVM (no W tier, no per-trait diagonal REs, scalar `σ²_phy`). Mirrors the
construction in `likelihood_sparse_phy.jl` and is shared between the value
(`sparse_phy_value`) and the analytic gradient (`sparse_phy_grad`).
"""
function build_sparse_phy_state(y::AbstractMatrix,
                                Λ_B::AbstractMatrix,
                                σ_eps::Real;
                                Λ_phy::Union{Nothing,AbstractMatrix} = nothing,
                                σ_phy::Union{Nothing,AbstractVector} = nothing,
                                phy::AugmentedPhy,
                                σ²_phy::Real = 1.0)
    _sparse_phy_reject_dual("build_sparse_phy_state", y, Λ_B, σ_eps, Λ_phy, σ_phy, σ²_phy)
    p, n = size(y)
    K_B = size(Λ_B, 2)
    p == phy.n_leaves ||
        throw(ArgumentError("y first dim ($p) must equal phy.n_leaves ($(phy.n_leaves))"))
    n > 0 ||
        throw(ArgumentError("y must have at least one site (size(y, 2) == 0)"))
    σ²_phy >= 0 ||
        throw(ArgumentError("σ²_phy must be non-negative and not NaN; got $σ²_phy"))
    (Λ_phy === nothing && σ_phy === nothing) &&
        throw(ArgumentError("supply Λ_phy and/or σ_phy"))
    # Dimension checks, as in the dense `gaussian_marginal_loglik`. `Λ_aug` is
    # indexed by `t in 1:p` under `@inbounds` below, so a `Λ_phy` with too few
    # rows was read out of bounds and one with too many was truncated.
    size(Λ_B, 1) == p ||
        throw(ArgumentError("Λ_B first dim ($(size(Λ_B, 1))) must equal p ($p)"))
    Λ_phy === nothing || size(Λ_phy, 1) == p ||
        throw(ArgumentError("Λ_phy first dim ($(size(Λ_phy, 1))) must equal p ($p)"))
    σ_phy === nothing || length(σ_phy) == p ||
        throw(ArgumentError("σ_phy length ($(length(σ_phy))) must equal p ($p)"))

    σ² = float(σ_eps)^2
    d_total = fill(σ², p)
    d_inv = 1.0 ./ d_total

    K_phy = Λ_phy === nothing ? 0 : size(Λ_phy, 2)
    has_unique = σ_phy !== nothing
    Λ_aug = if Λ_phy !== nothing && σ_phy !== nothing
        hcat(Matrix{Float64}(Λ_phy), Vector{Float64}(σ_phy))
    elseif Λ_phy !== nothing
        Matrix{Float64}(Λ_phy)
    else
        reshape(Vector{Float64}(σ_phy), p, 1)
    end
    K_aug = size(Λ_aug, 2)
    Λ_B64 = Matrix{Float64}(Λ_B)

    m = vec(sum(y, dims = 2)) ./ n
    Y_c = Matrix{Float64}(y) .- reshape(m, p, 1)

    DinvΛB = d_inv .* Λ_B64
    cap = Matrix(I + Λ_B64' * DinvΛB)
    chol_cap = cholesky(Symmetric((cap + cap') ./ 2))

    keep = filter(i -> i != phy.root_index, 1:phy.n_total)
    Q_cond = phy.Q_topology[keep, keep]
    nb = size(Q_cond, 1)
    leaf_pos = Vector{Int}(undef, p)
    @inbounds for t in 1:p
        lp = phy.leaf_indices[t]
        leaf_pos[t] = phy.root_index < lp ? lp - 1 : lp
    end
    chol_Qcond = cholesky(Symmetric(Q_cond))

    α = n * float(σ²_phy)
    total = K_aug * nb

    I_q = Int[]; J_q = Int[]; V_q = Float64[]
    sizehint!(I_q, K_aug * nnz(Q_cond) + K_aug * K_aug * p)
    sizehint!(J_q, K_aug * nnz(Q_cond) + K_aug * K_aug * p)
    sizehint!(V_q, K_aug * nnz(Q_cond) + K_aug * K_aug * p)
    rows = rowvals(Q_cond); vals = nonzeros(Q_cond)
    for k_blk in 1:K_aug
        offset = (k_blk - 1) * nb
        for j in 1:nb, idx in nzrange(Q_cond, j)
            push!(I_q, rows[idx] + offset); push!(J_q, j + offset); push!(V_q, vals[idx])
        end
    end
    @inbounds for k_blk in 1:K_aug, l_blk in 1:K_aug
        off_k = (k_blk - 1) * nb; off_l = (l_blk - 1) * nb
        for t in 1:p
            v = α * Λ_aug[t, k_blk] * Λ_aug[t, l_blk] / d_total[t]
            push!(I_q, leaf_pos[t] + off_k); push!(J_q, leaf_pos[t] + off_l); push!(V_q, v)
        end
    end
    Q_eff = sparse(I_q, J_q, V_q, total, total)
    chol_Q_eff = cholesky(Symmetric(Q_eff))

    G = zeros(Float64, total, K_B)
    @inbounds for k_blk in 1:K_aug
        offset = (k_blk - 1) * nb
        for t in 1:p
            base = offset + leaf_pos[t]
            factor = Λ_aug[t, k_blk] * d_inv[t]
            for j in 1:K_B
                G[base, j] = factor * Λ_B64[t, j]
            end
        end
    end
    X_G = chol_Q_eff \ G
    M_K = G' * X_G
    S_K = cap .- α .* M_K
    chol_S_K = cholesky(Symmetric((S_K + S_K') ./ 2))

    return SparsePhyState{typeof(chol_Q_eff)}(
        p, n, K_B, K_aug, K_phy, has_unique, float(σ_eps), float(σ²_phy),
        d_total, d_inv, Λ_B64, Λ_aug, m, Y_c, DinvΛB, cap, chol_cap,
        Q_cond, nb, leaf_pos, chol_Qcond, α, total, Q_eff, chol_Q_eff,
        G, X_G, S_K, chol_S_K, phy)
end

# ---------------------------------------------------------------------------
# Linear-operator helpers (all O(p) per application).
# ---------------------------------------------------------------------------
# A⁻¹ via Woodbury: A⁻¹ b = D⁻¹b − DinvΛB (cap \ (Λ_B' D⁻¹ b)).
function _Ainv(st::SparsePhyState, b::AbstractVector)
    Dinv_b = st.d_inv .* b
    Dinv_b .- st.DinvΛB * (st.chol_cap \ (st.Λ_B' * Dinv_b))
end
function _AinvM(st::SparsePhyState, B::AbstractMatrix)
    Dinv_B = st.d_inv .* B
    Dinv_B .- st.DinvΛB * (st.chol_cap \ (st.Λ_B' * Dinv_B))
end

# M_sad⁻¹ via Woodbury on M_sad = Q_eff − α G cap⁻¹ G' with S_K = cap − α M_K:
#   M_sad⁻¹ b = Q_eff⁻¹ b + α Q_eff⁻¹ G (S_K \ (G' Q_eff⁻¹ b)).
function _Msad(st::SparsePhyState, b::AbstractVector)
    x0 = st.chol_Q_eff \ b
    x0 .+ st.α .* (st.chol_Q_eff \ (st.G * (st.chol_S_K \ (st.G' * x0))))
end
function _MsadM(st::SparsePhyState, B::AbstractMatrix)
    X0 = st.chol_Q_eff \ B
    X0 .+ st.α .* (st.chol_Q_eff \ (st.G * (st.chol_S_K \ (st.G' * X0))))
end

# D_K' : p-vector v ↦ total-vector (place λ_aug[t,k] v[t] at off_k+leaf_pos[t]).
function _DKt(st::SparsePhyState, v::AbstractVector)
    z = zeros(eltype(v), st.total)
    @inbounds for k in 1:st.K_aug
        off = (k - 1) * st.nb
        for t in 1:st.p
            z[off + st.leaf_pos[t]] += st.Λ_aug[t, k] * v[t]
        end
    end
    z
end
# D_K  : total-vector z ↦ p-vector (out[t] = Σ_k λ_aug[t,k] z[off_k+leaf_pos[t]]).
function _DK(st::SparsePhyState, z::AbstractVector)
    out = zeros(eltype(z), st.p)
    @inbounds for k in 1:st.K_aug
        off = (k - 1) * st.nb
        for t in 1:st.p
            out[t] += st.Λ_aug[t, k] * z[off + st.leaf_pos[t]]
        end
    end
    out
end

# C⁻¹ v via the Woodbury form (all O(p)).
function _Cinv(st::SparsePhyState, v::AbstractVector)
    Av = _Ainv(st, v)
    w = _DKt(st, Av)
    Mw = st.α .* _Msad(st, w)
    Av .- _Ainv(st, _DK(st, Mw))
end
function _CinvM(st::SparsePhyState, B::AbstractMatrix)
    # Filled column by column: `reduce(hcat, …)` over zero columns throws, which
    # made the gradient fail for a model with no unit-tier loadings (K_B = 0).
    out = Matrix{Float64}(undef, st.p, size(B, 2))
    for j in 1:size(B, 2)
        out[:, j] = _Cinv(st, @view B[:, j])
    end
    return out
end

# tr(A⁻¹) closed form (Woodbury): tr(D⁻¹) − tr(cap⁻¹ DinvΛB' DinvΛB).
_trAinv(st::SparsePhyState) = sum(st.d_inv) - tr(st.chol_cap \ (st.DinvΛB' * st.DinvΛB))

# ---------------------------------------------------------------------------
# Selected inverse: leaf-row × leaf-col block of `M_sad⁻¹`.
#
# Downstream gradient terms only consume the `(K_aug·p) × (K_aug·p)`
# leaf-leaf block of `M_sad⁻¹`; the OLD implementation built the full
# `total × (K_aug·p)` matrix and immediately sliced the leaf rows. The new
# implementation returns ONLY the dense leaf-leaf block, computed via the
# Woodbury decomposition
#
#   M_sad⁻¹ = Q_eff⁻¹ + α · X_G · S_K⁻¹ · X_G'
#
# with `X_G = chol_Q_eff \ G` (pre-computed in the state build, no
# additional solve here). The leaf-block of Q_eff⁻¹ is obtained via a single
# batched CHOLMOD solve against leaf unit columns (cost `O(K_aug² · p²)`).
# This is the EXACT same matrix value as the old `_MsadM(st, E)` would have
# returned at leaf rows; the savings come from never allocating the
# `total × ncol` rows we then discard.
#
# Notes on Takahashi (1973) / Erisman–Tinney (1975):
# ---------------------------------------------------
# A genuinely linear `O(K_aug · p)` selected inverse of `Q_eff` is available
# (see `src/takahashi_selinv.jl`), but its sparsity coverage is restricted to
# the `L + Lᵀ` pattern. That is enough for the phylo-unique node shortcut in
# `node_grad(st)`, where only node diagonals and same-leaf trace pieces are
# needed. It is not enough for this general fallback, which needs the full
# dense leaf-row × leaf-column block and therefore keeps the exact batched
# solve. This is the boundary between the O(p) shortcut and the O(p²) reference.
# ---------------------------------------------------------------------------
function _leaf_unit_columns(st::SparsePhyState)
    cols = Vector{Int}(undef, st.K_aug * st.p)
    c = 0
    @inbounds for k in 1:st.K_aug
        off = (k - 1) * st.nb
        for t in 1:st.p
            c += 1
            cols[c] = off + st.leaf_pos[t]
        end
    end
    cols
end

"""
    leaf_block_inv(st::SparsePhyState) -> (LB_leaf, cols)

Dense (`K_aug`·p) × (`K_aug`·p) leaf-row × leaf-col block of `M_sad⁻¹`. `cols`
are the augmented-state column indices corresponding to each column of
`LB_leaf` (= the leaf positions, axis-stacked). Computed via the Woodbury
form `M_sad⁻¹ = Q_eff⁻¹ + α · X_G · S_K⁻¹ · X_G'`, restricted to leaf rows
and columns. The leaf-block of `Q_eff⁻¹` is obtained from a single batched
CHOLMOD solve against the leaf unit columns (the dominant cost).
"""
function leaf_block_inv(st::SparsePhyState)
    cols = _leaf_unit_columns(st)
    ncol = length(cols)
    # Q_eff⁻¹ at (leaf, leaf): batched solve against the leaf unit columns,
    # then slice the leaf rows out. Same cost as the old `_MsadM` solve, but
    # we skip the rank-K_B Woodbury correction inside the solve and apply
    # it once at the dense-block level below.
    E = zeros(Float64, st.total, ncol)
    @inbounds for (c, idx) in enumerate(cols)
        E[idx, c] = 1.0
    end
    QinvE = st.chol_Q_eff \ E                        # total × ncol  (= Q_eff⁻¹ at leaf cols)
    Qinv_leafblock = QinvE[cols, :]                   # ncol × ncol
    # Rank-K_B Woodbury correction at leaf rows and cols:
    X_G_leaf = st.X_G[cols, :]                       # ncol × K_B
    LB_leaf = Qinv_leafblock .+ st.α .* (X_G_leaf * (st.chol_S_K \ X_G_leaf'))
    return LB_leaf, cols
end

# ---------------------------------------------------------------------------
# Value (re-derived from the state; matches gaussian_marginal_loglik_sparse_phy).
# ---------------------------------------------------------------------------
function sparse_phy_value(st::SparsePhyState)
    logdet_A = sum(log, st.d_total) + logdet(st.chol_cap)
    logdet_Q_eff = logdet(st.chol_Q_eff)
    logdet_Qcond = logdet(st.chol_Qcond)
    logdet_M_sad = logdet_Q_eff + logdet(st.chol_S_K) - logdet(st.chol_cap)
    logdet_AnB = logdet_A + logdet_M_sad - st.K_aug * logdet_Qcond
    Cinv_m = _Cinv(st, st.m)
    quad_mean = st.n * dot(st.m, Cinv_m)
    Ainv_Yc = _AinvM(st, st.Y_c)
    quad_centered = sum(st.Y_c .* Ainv_Yc)
    logdet_full = logdet_AnB + (st.n - 1) * logdet_A
    return -0.5 * (st.n * st.p * log(2π) + logdet_full + quad_mean + quad_centered)
end

# ---------------------------------------------------------------------------
# Analytic gradient. Returns a NamedTuple of derivatives w.r.t. the natural
# parameters present in the standard model:
#   dΛ_B    :: p × K_B
#   dσ²_eps :: Float64
#   dσ²_phy :: Float64
#   dΛ_phy  :: p × K_phy   (present iff Λ_phy was supplied)
#   dσ_phy  :: Vector{p}   (present iff σ_phy was supplied)
# `dΛ_phy`/`dσ_phy` are `nothing` when the corresponding block is absent.
# ---------------------------------------------------------------------------
function sparse_phy_grad(st::SparsePhyState; want_σ²_eps::Bool = true)
    # Verified O(p) route: phylo-unique only. Other augmented shapes need the
    # dense leaf-block reference below.
    if st.K_aug == 1 && st.K_phy == 0 && st.has_unique
        g = node_grad(st)
        return (; dΛ_B = g.dΛ_B,
                 dσ²_eps = want_σ²_eps ? g.dσ²_eps : 0.0,
                 dσ²_phy = g.dσ²_phy,
                 dΛ_phy = nothing,
                 dσ_phy = g.dσ_phy)
    end
    return _sparse_phy_grad_leafblock(st; want_σ²_eps = want_σ²_eps)
end

function _sparse_phy_grad_leafblock(st::SparsePhyState; want_σ²_eps::Bool = true)
    p, n, K_B = st.p, st.n, st.K_B
    cc = _Cinv(st, st.m)                 # C⁻¹ m
    Ainv_Yc = _AinvM(st, st.Y_c)         # p × n

    # ---- ∂ℓ/∂Λ_B = P_A Λ_B  (O(p K_B)) ------------------------------------
    Cinv_LB = _CinvM(st, st.Λ_B)
    Ainv_LB = _AinvM(st, st.Λ_B)
    ccLB  = cc * (cc' * st.Λ_B)
    AYcLB = Ainv_Yc * (Ainv_Yc' * st.Λ_B)
    dΛ_B = (-Cinv_LB) .+ n .* ccLB .- (n - 1) .* Ainv_LB .+ AYcLB

    # Build the leaf-row × leaf-col block of M_sad⁻¹ once (drives the
    # tree-coupled derivatives). `LB` :: (K_aug·p) × (K_aug·p), with both
    # rows and columns indexed by (axis, leaf) — stride is `p` not `nb`,
    # i.e. row/col `(k - 1) * p + t` corresponds to axis k, leaf t.
    LB, _ = leaf_block_inv(st)

    # ---- ∂ℓ/∂σ²_phy = ½ ⟨P_B, B⟩ / σ²_phy  --------------------------------
    # ⟨P_B, B⟩ = n[ −tr(C⁻¹ B) + n (cc' B cc) ]
    # tr(C⁻¹ B) = σ²_phy · tr(M_sad⁻¹ H),  H = D_K' A⁻¹ D_K = D_K'D⁻¹D_K − G cap⁻¹ G'
    #   tr(M_sad⁻¹ D_K'D⁻¹D_K) : diagonal-in-leaf-across-axes  → leaf-block of M_sad⁻¹
    #   tr(M_sad⁻¹ G cap⁻¹ G') = tr(cap⁻¹ G' M_sad⁻¹ G)        → O(p K_B)
    # cc'Bcc: B cc via B = σ²_phy (Λ_augΛ_aug') ∘ Σ_phy = (Λ_aug Λ_aug') ∘ (σ²_phy G_phy);
    #   (R ∘ Σ_phy) w with R = u u' is diag(u) Σ_phy diag(u) w  → sparse solves.
    # leaf-diag-across-axes contraction of D_K'D⁻¹D_K with M_sad⁻¹:
    tr_Msad_DtDinvD = 0.0
    @inbounds begin
        # For axis pair (k,l) and leaf t: entry (D_K'D⁻¹D_K)[(k,t),(l,t)] =
        # λ_k[t] λ_l[t] d_inv[t]; contracted with M_sad⁻¹[(k,t),(l,t)].
        # `LB` row/col for (axis a, leaf t) = (a - 1) * p + t.
        for k in 1:st.K_aug
            for t in 1:p
                row_k = (k - 1) * p + t
                for l in 1:st.K_aug
                    row_l = (l - 1) * p + t
                    tr_Msad_DtDinvD += LB[row_l, row_k] *
                        (st.Λ_aug[t, k] * st.Λ_aug[t, l] * st.d_inv[t])
                end
            end
        end
    end
    Msad_G = _MsadM(st, st.G)                       # total × K_B
    tr_Msad_GcapG = tr(st.chol_cap \ (st.G' * Msad_G))
    tr_Msad_H = tr_Msad_DtDinvD - tr_Msad_GcapG
    # B is linear in σ²_phy, so ⟨P_B, B⟩ / σ²_phy = ⟨P_B, B₁⟩ with B₁ = B at
    # σ²_phy = 1. Forming B and dividing by σ²_phy afterwards gave 0/0 = NaN at
    # σ²_phy = 0, where the derivative is finite.
    B1cc = _Bphy_unit_apply(st, cc)
    ccB1cc = dot(cc, B1cc)
    dσ²_phy = 0.5 * (n * (-tr_Msad_H + n * ccB1cc))

    # ---- ∂ℓ/∂σ²_eps = ½ tr(P_A) ------------------------------------------
    dσ²_eps = 0.0
    if want_σ²_eps
        trAinv = _trAinv(st)
        # tr(C⁻¹) = tr(A⁻¹) − tr(M̃⁻¹ Z),  Z = D_K' A⁻² D_K,  M̃⁻¹ = α M_sad⁻¹.
        # Z[(k,t),(l,u)] = λ_k[t] λ_l[u] (A⁻²)[t,u]. Using A⁻¹ = D⁻¹ + low-rank,
        # contract Z with M_sad⁻¹ leaf-block exactly (leaf×leaf, O(p²)).
        # Form AinvE_leaf := A⁻¹ applied to leaf-unit p-columns scaled by λ.
        # Simpler/robust: assemble U = A⁻¹ D_K explicitly on leaves then
        # Z = U'U; contract α tr(M_sad⁻¹ Z) using LB leaf rows.
        # U columns indexed like LB columns: U[:, c=(k,t)] = A⁻¹ (λ_k[t] e_{leaf t}).
        ncol = st.K_aug * p
        U = zeros(Float64, p, ncol)
        c = 0
        @inbounds for k in 1:st.K_aug
            for t in 1:p
                c += 1
                e = zeros(Float64, p); e[t] = st.Λ_aug[t, k]
                U[:, c] = _Ainv(st, e)
            end
        end
        Z = U' * U                                  # ncol × ncol = D_K' A⁻² D_K
        # tr(M̃⁻¹ Z) = α tr(M_sad⁻¹ Z); `LB` IS the leaf-leaf block already.
        trCinv = trAinv - st.α * sum(LB .* Z')
        trPA = -trCinv + n * dot(cc, cc) - (n - 1) * trAinv + sum(Ainv_Yc .^ 2)
        dσ²_eps = 0.5 * trPA
    end

    # ---- ∂ℓ/∂Λ_phy and ∂ℓ/∂σ_phy = (P_B ∘ Σ_phy) Λ_aug -------------------
    # P_B = n(−C⁻¹ + n cc cc'). The trace part (C⁻¹ ∘ Σ_phy) Λ_aug comes from
    # `_Cinv_had_Sigma_Laug` (same-leaf entries of M_sad⁻¹, no dense C⁻¹); the
    # data part is (cc cc' ∘ Σ_phy) Λ_aug = diag(cc) Σ_phy diag(cc) Λ_aug.
    trace_part = _Cinv_had_Sigma_Laug(st, LB)       # p × K_aug
    Σ_phy_leaf = _Sigma_phy_leaf(st)                # p × p
    data_part = cc .* (Σ_phy_leaf * (cc .* st.Λ_aug))
    dΛ_aug = n .* (n .* data_part .- trace_part)    # p × K_aug

    dΛ_phy = st.K_phy > 0 ? dΛ_aug[:, 1:st.K_phy] : nothing
    dσ_phy = st.has_unique ? dΛ_aug[:, end] : nothing

    return (; dΛ_B, dσ²_eps, dσ²_phy, dΛ_phy, dσ_phy)
end

# B₁ · w  with B₁ = (Λ_aug Λ_aug') ∘ G_phy, G_phy = S Q_cond⁻¹ S' (the phylogenetic
# block B = σ²_phy · B₁ at σ²_phy = 1). Applied as Σ_k diag(λ_k) G_phy diag(λ_k) w,
# with G_phy z = S Q_cond⁻¹ (S' z)  — an O(p) sparse solve per axis. Kept free of
# σ²_phy so that ∂ℓ/∂σ²_phy = ½⟨P_B, B₁⟩ stays finite at σ²_phy = 0.
function _Bphy_unit_apply(st::SparsePhyState, w::AbstractVector)
    out = zeros(Float64, st.p)
    @inbounds for k in 1:st.K_aug
        wz = st.Λ_aug[:, k] .* w
        # lift to nb-space at leaves, solve Q_cond, project back, scale
        rhs = zeros(Float64, st.nb)
        for t in 1:st.p
            rhs[st.leaf_pos[t]] = wz[t]
        end
        sol = st.chol_Qcond \ rhs
        for t in 1:st.p
            out[t] += st.Λ_aug[t, k] * sol[st.leaf_pos[t]]
        end
    end
    out
end

# Dense leaf×leaf Σ_phy = σ²_phy · (S Q_cond⁻¹ S'). O(p²); used only for the
# Λ_phy/σ_phy Hadamard gradient term.
function _Sigma_phy_leaf(st::SparsePhyState)
    E = zeros(Float64, st.nb, st.p)
    @inbounds for t in 1:st.p
        E[st.leaf_pos[t], t] = 1.0
    end
    Sol = st.chol_Qcond \ E                          # nb × p
    G_phy = Sol[st.leaf_pos, :]                       # p × p  (= S Q_cond⁻¹ S')
    return st.σ²_phy .* G_phy
end

# (C⁻¹ ∘ Σ_phy) Λ_aug (p × K_aug), the trace part of ∂ℓ/∂Λ_aug, without forming C⁻¹.
#
# With n·B = α D_K Q_full_cond⁻¹ D_K' and the push-through identity
#   Q_full_cond⁻¹ D_K' C⁻¹ = M_sad⁻¹ D_K' A⁻¹     (M_sad = Q_full_cond + α D_K'A⁻¹D_K),
# entry (t, k) is σ²_phy · [M_sad⁻¹ D_K' A⁻¹]_{(k,t), t}. Writing
# A⁻¹ = D⁻¹ − DinvΛB cap⁻¹ DinvΛB', this is
#   σ²_phy · ( d_inv[t] Σ_l LB[(k,t),(l,t)] λ_l[t]  −  [LB V cap⁻¹ DinvΛB']_{(k,t), t} ),
# with V[(l,u), :] = λ_l[u] · DinvΛB[u, :] and `LB` the leaf-leaf block of M_sad⁻¹.
#
# This replaces the dense leaf block C⁻¹ = A⁻¹ − α W·LB·W' followed by a Hadamard
# product with Σ_phy. That difference cancels: A⁻¹ is O(1/σ²_eps) while C⁻¹ is
# O(1/(n σ²_phy λ²)), so at a small σ_eps (or a large n·σ²_phy) the gradient lost
# most of its digits (relative error 3e-3 at σ_eps = 1e-3, n = 5). The form here has
# no such difference and reduces to `node_dσ_phy`'s trace term for K_aug = 1.
function _Cinv_had_Sigma_Laug(st::SparsePhyState, LB::AbstractMatrix)
    p, K_aug, K_B = st.p, st.K_aug, st.K_B
    V = Matrix{Float64}(undef, K_aug * p, K_B)
    @inbounds for l in 1:K_aug, u in 1:p, a in 1:K_B
        V[(l - 1) * p + u, a] = st.Λ_aug[u, l] * st.DinvΛB[u, a]
    end
    LBV = LB * V                                     # (K_aug·p) × K_B
    R = st.chol_cap \ Matrix(st.DinvΛB')             # K_B × p  (= cap⁻¹ DinvΛB')
    out = Matrix{Float64}(undef, p, K_aug)
    @inbounds for k in 1:K_aug, t in 1:p
        row = (k - 1) * p + t
        same_leaf = 0.0
        for l in 1:K_aug
            same_leaf += LB[row, (l - 1) * p + t] * st.Λ_aug[t, l]
        end
        low_rank = 0.0
        for a in 1:K_B
            low_rank += LBV[row, a] * R[a, t]
        end
        out[t, k] = st.σ²_phy * (st.d_inv[t] * same_leaf - low_rank)
    end
    return out
end
