# General Gaussian REML: value, gradient, an L-BFGS reference fit and a "can REML see
# it?" test (issue #2172). Internal; nothing here is exported.
#
# For N observed cells, y = X b + Σ_k Z_k u_k + e. Term k has a level g(i) and a weight
# vector w(i) (length m) per row, and Cov(u_k) = C_k ⊗ S_k with S_k = L_k L_kᵀ. So term k
# adds C[g(i), g(j)] · w(i)ᵀ S w(j) to V[i, j]. The residual is independent with variance
# known[i] + σ[resid[i]]² (known[i] alone where resid[i] = 0, a fixed residual). A known
# sampling covariance between rows, D + F Fᵀ with D diagonal, adds D to `known` and F to M.
# θ = (packed L of term 1, term 2, …, log σ of each residual group).
#
# Mixed-model form, never an N×N matrix: with C = F Fᵀ, u = (F ⊗ L) v and v ~ N(0, I),
# V = R + M Mᵀ, M = [Zt_k (I ⊗ L_k)  F], H = I + Mᵀ R⁻¹ M. Neither S nor C is inverted, so
# zero loadings, zero SDs and a singular C are ordinary points.
#
# Limits of this form:
# - loadings cannot be pinned (`lambda_constraint`) (PR 4 of the #2172 plan);
# - C is given as a covariance matrix or as a sparse factor F, not as a precision. For a
#   tree or pedigree precision, `_reml_precision_factor` makes the factor.
#
# Also: a dense C is not summed by level first, so its cost grows with N; a sparse M
# of more than 10 000 columns has H always factored sparse, which is slow for crossed groupings; and a fixed
# residual variance below 1e-10 of a row's random-effect variance gives `Inf`.

#    _REMLTerm(name, level, W; C = nothing, factor = nothing, K = size(W, 1), shape = :lower)
#
# One random term: `level[i]` and the weights `W[:, i]` (m×N) for each row `i`. `C` is the
# covariance between levels (`nothing` for independent levels; it may be singular). In place
# of C a term may carry `factor`, a sparse F (levels × r) with C = F Fᵀ.
# `shape` gives `L` in `S = L Lᵀ`: `:lower` (m×K lower-trapezoidal, packed as
# `pack_lambda`), `:diag` (m signed SDs) or `:common` (one signed SD for all m).
# `K` is used by `:lower` only.
struct _REMLTerm
    name::String
    level::Vector{Int}
    W::Matrix{Float64}
    C::Union{Nothing, Matrix{Float64}}
    factor::Union{Nothing, SparseMatrixCSC{Float64, Int}}
    K::Int
    shape::Symbol
end

function _REMLTerm(name::AbstractString, level::AbstractVector{<:Integer}, W::AbstractMatrix{<:Real};
        C = nothing, factor = nothing, K::Integer = size(W, 1), shape::Symbol = :lower)
    label = "term \"$name\""
    m, N = size(W)
    m >= 1 || throw(ArgumentError("$label: W needs at least one row"))
    length(level) == N || throw(ArgumentError(
        "$label: level has $(length(level)) entries but W has $N columns"))
    all(>=(1), level) || throw(ArgumentError("$label: levels must be 1, 2, …"))
    all(isfinite, W) || throw(ArgumentError("$label: W must be finite"))
    shape in (:lower, :diag, :common) || throw(ArgumentError(
        "$label: shape must be :lower, :diag or :common; got :$shape"))
    shape === :lower && !(1 <= K <= m) && throw(ArgumentError(
        "$label: K must lie in 1:$m; got $K"))
    Cm = nothing
    if C !== nothing
        size(C, 1) == size(C, 2) || throw(ArgumentError("$label: C must be square"))
        Cm = Matrix{Float64}(_symmetric_admit(C, "$label: C"))
        isempty(level) || maximum(level) <= size(Cm, 1) || throw(ArgumentError(
            "$label: C has $(size(Cm, 1)) levels but level goes up to $(maximum(level))"))
    end
    Fm = nothing
    if factor !== nothing
        C === nothing || throw(ArgumentError("$label: give C or factor, not both"))
        Fm = SparseMatrixCSC{Float64, Int}(factor)
        all(isfinite, nonzeros(Fm)) || throw(ArgumentError("$label: factor must be finite"))
        isempty(level) || maximum(level) <= size(Fm, 1) || throw(ArgumentError(
            "$label: factor has $(size(Fm, 1)) levels but level goes up to $(maximum(level))"))
    end
    return _REMLTerm(String(name), Vector{Int}(level), Matrix{Float64}(W), Cm, Fm,
        shape === :lower ? Int(K) : m, shape)
end

struct _REMLModel
    y::Vector{Float64}
    X::Matrix{Float64}                              # N×q
    terms::Vector{_REMLTerm}
    resid::Vector{Int}
    known::Vector{Float64}
    fixed::SparseMatrixCSC{Float64, Int}            # F, N×r (r = 0 without a known covariance)
    nresid::Int
    Zt::Vector{SparseMatrixCSC{Float64, Int}}       # Z_k (F_k ⊗ I_m), N×(r_k m_k)
    cdiag::Vector{Vector{Float64}}                  # C_k[g(i), g(i)] for each row
    dense::Bool                                     # M is stored dense
    denseH::Bool                                    # H is factored dense
end

# The sets of indices that nonzero entries of C connect.
function _reml_blocks(C::Matrix{Float64})
    n = size(C, 1)
    parent = collect(1:n)
    root(i) = (while parent[i] != i; parent[i] = parent[parent[i]]; i = parent[i]; end; i)
    for j in 1:n, i in (j + 1):n
        C[i, j] == 0 || (parent[root(i)] = root(j))
    end
    blocks = Dict{Int, Vector{Int}}()
    for i in 1:n
        push!(get!(blocks, root(i), Int[]), i)
    end
    return [blocks[key] for key in sort!(collect(keys(blocks)))]
end

# C = F Fᵀ with F n×rank. Blocks of C are factored separately, so F keeps their zeros.
function _reml_factor(C::Matrix{Float64}, label::String)
    n = size(C, 1)
    I_, J_, V_ = Int[], Int[], Float64[]
    r = 0
    for idx in _reml_blocks(C)
        B = C[idx, idx]
        top = maximum(abs, B)
        top == 0 && continue
        eigmin(Symmetric(B)) >= -1e-8 * top || throw(ArgumentError(
            "$label: C must be positive semi-definite"))
        # Factor the correlation form, so that one large variance does not set the rank
        # tolerance for the others. Kept as is where rounding makes that form indefinite.
        D = [B[i, i] > 0 ? sqrt(B[i, i]) : 1.0 for i in axes(B, 1)]
        R = B ./ (D .* D')
        # The test above is blind to a part that is small beside the largest variance.
        big = [i for i in axes(B, 1) if B[i, i] > 1e-12 * top]
        isempty(big) || eigmin(Symmetric(R[big, big])) >= -1e-8 || throw(ArgumentError(
            "$label: C must be positive semi-definite"))
        maximum(abs, R) <= 1 + 1e-8 || (D .= 1; R = B)
        c = cholesky(Symmetric(R, :L), RowMaximum(); check = false,
            tol = 10 * length(idx) * eps() * maximum(diag(R)))
        F = D .* c.L[invperm(c.p), 1:c.rank]
        for a in 1:c.rank, i in eachindex(idx)
            F[i, a] == 0 && continue
            push!(I_, idx[i])
            push!(J_, r + a)
            push!(V_, F[i, a])
        end
        r += c.rank
    end
    return sparse(I_, J_, V_, n, r)
end

# An elimination order that keeps the Cholesky factor of a forest-shaped Q sparse whatever the
# shape (a comb tree fills in under the default order): the centroid of each piece is
# eliminated after the rest of the piece. `nothing` if the graph of Q has a cycle.
function _reml_centroid_order(Q::SparseMatrixCSC)
    n = size(Q, 1)
    rows = rowvals(Q)
    removed = falses(n)
    parent, sizes = zeros(Int, n), zeros(Int, n)
    function piece(s)                                       # breadth first from s
        found = [s]
        parent[s] = 0
        h = 0
        while h < length(found)
            v = found[h += 1]
            for q in nzrange(Q, v)
                w = rows[q]
                (w == v || removed[w] || w == parent[v]) && continue
                parent[w] = v
                push!(found, w)
            end
        end
        return found
    end
    # A forest has one edge less than nodes in every piece; check before walking the pieces.
    root = collect(1:n)
    top(i) = (while root[i] != i; root[i] = root[root[i]]; i = root[i]; end; i)
    for j in 1:n, q in nzrange(Q, j)
        i = rows[q]
        i > j || continue
        a, b = top(i), top(j)
        a == b && return nothing
        root[a] = b
    end
    queue = [s for s in 1:n if top(s) == s]
    order = Int[]
    k = 0
    while k < length(queue)
        found = piece(queue[k += 1])
        for v in found
            sizes[v] = 1
        end
        for v in Iterators.reverse(found)
            parent[v] > 0 && (sizes[parent[v]] += sizes[v])
        end
        c = first(found)
        for v in found
            big = length(found) - sizes[v]
            for q in nzrange(Q, v)
                w = rows[q]
                (w == v || removed[w] || w == parent[v]) || (big = max(big, sizes[w]))
            end
            if big <= length(found) ÷ 2
                c = v
                break
            end
        end
        removed[c] = true
        push!(order, c)
        for q in nzrange(Q, c)
            w = rows[q]
            (w == c || removed[w]) || push!(queue, w)
        end
    end
    return reverse!(order)
end

# A sparse F with F Fᵀ = (Q⁻¹)[keep, keep], for a sparse precision Q (a tree, with unobserved
# nodes, or a pedigree). With P Q Pᵀ = L Lᵀ, row j of F is (L⁻¹ P e_keep[j])ᵀ; each solve
# visits only the columns of L it can reach. Columns of F that no row uses are dropped.
function _reml_precision_factor(Q::SparseMatrixCSC, keep::AbstractVector{<:Integer})
    A = dropzeros!(SparseMatrixCSC{Float64, Int}(Q))
    n = size(A, 1)
    order = _reml_centroid_order(A)
    c = order === nothing ? cholesky(Symmetric(A); check = false) :
        cholesky(Symmetric(A); perm = order, check = false)
    issuccess(c) || throw(ArgumentError("the precision matrix must be positive definite"))
    L = dropzeros!(sparse(c.L))
    iperm = invperm(Vector{Int}(c.p))
    rows, vals = rowvals(L), nonzeros(L)
    I_, J_, V_ = Int[], Int[], Float64[]
    x = zeros(n)
    mark = falses(n)
    reach = Int[]
    for (j, node) in enumerate(keep)
        s = iperm[node]
        x[s] = 1
        mark[s] = true
        push!(reach, s)
        h = 0
        while h < length(reach)
            for q in nzrange(L, reach[h += 1])
                i = rows[q]
                mark[i] || (mark[i] = true; push!(reach, i))
            end
        end
        sort!(reach)
        for col in reach
            s1 = L.colptr[col]                          # the diagonal is stored first
            v = x[col] / vals[s1]
            for q in (s1 + 1):(L.colptr[col + 1] - 1)
                x[rows[q]] -= vals[q] * v
            end
            push!(I_, j)
            push!(J_, col)
            push!(V_, v)
            x[col] = 0
            mark[col] = false
        end
        empty!(reach)
    end
    F = sparse(I_, J_, V_, length(keep), n)
    return F[:, findall(>(0), diff(F.colptr))]
end

# A known sampling covariance as Diagonal(d) + F Fᵀ. Almost all of the smallest eigenvalue of
# each block goes into d, which keeps H well conditioned; a row on its own is all in d.
function _reml_known(V::AbstractMatrix{<:Real}, N::Int)
    size(V) == (N, N) || throw(ArgumentError("known needs one row and column per response"))
    A = Matrix{Float64}(_symmetric_admit(V, "known"))
    d = zeros(N)
    for idx in _reml_blocks(A)
        low = length(idx) == 1 ? A[idx[1], idx[1]] : 0.999 * eigmin(Symmetric(A[idx, idx]))
        length(idx) > 1 && (low = max(low, 0.0))
        d[idx] .= low
        for i in idx
            A[i, i] -= low
        end
    end
    return d, _reml_factor(A, "known")
end
_reml_known(v::AbstractVector{<:Real}, N::Int) = Vector{Float64}(v), spzeros(N, 0)

# Z (F ⊗ I_m): row i is kron(F[g(i), :], w(i)). Also the diagonal of C by row, and the term, with
# F Fᵀ for a dense C that F does not reproduce (C slightly indefinite, or its rank cut): the
# value uses F and the gradient C.
function _reml_design(t::_REMLTerm)
    m, N = size(t.W)
    F = if t.factor !== nothing
        t.factor
    elseif t.C === nothing
        n = maximum(t.level; init = 0)
        sparse(1.0I, n, n)
    else
        _reml_factor(t.C, "term \"$(t.name)\"")
    end
    if t.C !== nothing
        A = Matrix(F)
        A = A * A'
        d = sqrt.(max.(diag(t.C), 0))                  # by entry: C can have blocks of very different size
        all(abs(A[i, j] - t.C[i, j]) <= 1e-13 * d[i] * d[j] for j in axes(A, 2) for i in axes(A, 1)) ||
            (t = _REMLTerm(t.name, t.level, t.W, A, nothing, t.K, t.shape))
    end
    Ft = sparse(F')
    I_, J_, V_ = Int[], Int[], Float64[]
    cdiag = zeros(N)
    for i in 1:N, s in nzrange(Ft, t.level[i])
        a, f = rowvals(Ft)[s], nonzeros(Ft)[s]
        cdiag[i] += f^2
        for j in 1:m
            t.W[j, i] == 0 && continue
            push!(I_, i)
            push!(J_, (a - 1) * m + j)
            push!(V_, f * t.W[j, i])
        end
    end
    return sparse(I_, J_, V_, N, size(F, 2) * m), cdiag, t
end

# L as a sparse matrix whose stored pattern does not depend on θ.
function _reml_sparse_L(t::_REMLTerm, θ::AbstractVector)
    m = size(t.W, 1)
    t.shape === :diag && return sparse(1:m, 1:m, Vector{Float64}(θ), m, m)
    t.shape === :common && return sparse(1:m, 1:m, fill(Float64(θ[1]), m), m, m)
    Λ = unpack_lambda(Vector{Float64}(θ), m, t.K)
    I_ = [i for k in 1:t.K for i in k:m]
    J_ = [k for k in 1:t.K for i in k:m]
    return sparse(I_, J_, [Λ[i, k] for (i, k) in zip(I_, J_)], m, t.K)
end

_reml_term_npar(t::_REMLTerm) =
    t.shape === :lower ? rr_theta_len(size(t.W, 1), t.K) : t.shape === :diag ? size(t.W, 1) : 1

# Positions of each term's parameters in θ; the residual log SDs follow.
function _reml_ranges(terms::Vector{_REMLTerm})
    o = 0
    out = UnitRange{Int}[]
    for t in terms
        push!(out, (o + 1):(o + _reml_term_npar(t)))
        o += _reml_term_npar(t)
    end
    return out
end

function _reml_assemble(terms, Zt, Ls, fixed)
    Ms = SparseMatrixCSC{Float64, Int}[]
    for k in eachindex(terms)
        r = size(Zt[k], 2) ÷ size(terms[k].W, 1)
        push!(Ms, Zt[k] * kron(sparse(1.0I, r, r), Ls[k]))
    end
    push!(Ms, fixed)
    return reduce(hcat, Ms)
end

# (M dense?, H factored dense?). M is dense when it is small or mostly filled. A sparse M
# can still give an H whose sparse Cholesky factor is nearly full (crossed groupings); the
# selected inverse is then far slower than dense linear algebra. Σ (column counts of L)²
# measures the sparse work, h³ the dense work. A dense H costs memory: value and gradient for
# two crossed groupings of 3000 levels peak at 1.4 GB.
function _reml_use_dense(terms, Zt, fixed)
    Ls = [_reml_sparse_L(t, ones(_reml_term_npar(t))) for t in terms]
    M = _reml_assemble(terms, Zt, Ls, fixed)
    N, h = size(M)
    (h <= 64 || nnz(M) > 0.2 * N * h) && return true, true
    h <= 10_000 || return false, false                  # a dense H would pass 800 MB
    A = copy(M)
    nonzeros(A) .= 1
    L = sparse(cholesky(Symmetric(A' * A + I)).L)
    return false, sum(j -> length(nzrange(L, j))^2, 1:h) > h^3 / 200
end

#    _REMLModel(y, X, terms; resid = ones(Int, N), known = zeros(N))
#
# Data of one Gaussian REML problem: responses `y`, fixed-effect design `X` (N×q, q may be
# 0; then the criterion is ML), random `terms`, residual group `resid[i]` and known sampling
# variance `known[i]`, or the N×N sampling covariance `known`. `resid[i] = 0` estimates no
# residual SD for row i; `known[i]` must then be positive (and a covariance not singular there).
function _REMLModel(y::AbstractVector{<:Real}, X::AbstractMatrix{<:Real},
        terms::AbstractVector{_REMLTerm};
        resid::AbstractVector{<:Integer} = ones(Int, length(y)),
        known::AbstractVecOrMat{<:Real} = zeros(length(y)))
    N = length(y)
    q = size(X, 2)
    size(X, 1) == N || throw(ArgumentError("X has $(size(X, 1)) rows but y has $N"))
    length(resid) == N || throw(ArgumentError("resid needs one group per response"))
    size(known, 1) == N || throw(ArgumentError("known needs one variance per response"))
    all(isfinite, y) || throw(ArgumentError("y must be finite (leave missing cells out)"))
    all(isfinite, X) || throw(ArgumentError("X must be finite"))
    all(>=(0), resid) || throw(ArgumentError("resid groups must be 0, 1, 2, …"))
    all(isfinite, known) || throw(ArgumentError("known variances must be finite and not negative"))
    known, fixed = _reml_known(known, N)
    all(>=(0), known) || throw(ArgumentError("known variances must be finite and not negative"))
    all(i -> resid[i] > 0 || known[i] > 0, 1:N) || throw(ArgumentError(
        "a row with resid = 0 needs a positive known variance"))
    for t in terms
        length(t.level) == N || throw(ArgumentError(
            "term \"$(t.name)\" has $(length(t.level)) rows but y has $N"))
    end
    N > q || throw(ArgumentError(
        "REML needs more responses than fixed-effect coefficients (N = $N, q = $q)"))
    Xm = Matrix{Float64}(X)
    if q > 0
        # Unit columns, so the rank does not depend on the units of the covariates.
        len = [norm(view(Xm, :, j)) for j in 1:q]
        # Past a condition number of 1e10, fewer than about six digits of the value hold.
        (all(>(0), len) && rank(Xm ./ len'; rtol = 1e-10) == q) || throw(ArgumentError(
            "X must have full column rank; drop zero, duplicated or collinear columns, " *
            "and centre covariates that are far from zero"))
    end
    designs = [_reml_design(t) for t in terms]
    Zt = SparseMatrixCSC{Float64, Int}[d[1] for d in designs]
    ts = _REMLTerm[d[3] for d in designs]
    return _REMLModel(Vector{Float64}(y), Xm, ts, Vector{Int}(resid), known, fixed,
        maximum(resid), Zt, Vector{Float64}[d[2] for d in designs], _reml_use_dense(ts, Zt, fixed)...)
end

# The known variance of each row, with its part in F.
_reml_known_variance(M::_REMLModel) = M.known .+ _reml_row_ss(M.fixed)

_reml_npar(M::_REMLModel) = sum(_reml_term_npar, M.terms; init = 0) + M.nresid

# ---------------------------------------------------------------------------
# Value
# ---------------------------------------------------------------------------

# H = L Lᵀ after the permutation `perm` (`nothing` when dense).
struct _REMLFactor{T}
    L::T
    perm::Union{Nothing, Vector{Int}}
end

_reml_fsolve(c::_REMLFactor, B) =
    LowerTriangular(c.L) \ (c.perm === nothing ? B : _reml_rows(B, c.perm))
function _reml_bsolve(c::_REMLFactor, Y)
    Z = LowerTriangular(c.L)' \ Y
    return c.perm === nothing ? Z : _reml_rows(Z, invperm(c.perm))
end
_reml_rows(B::AbstractVector, p) = B[p]
_reml_rows(B::AbstractMatrix, p) = B[p, :]

function _reml_factor_H(M::Matrix{Float64}, d::Vector{Float64}, ::Bool = true)
    Ms = M ./ sqrt.(d)
    H = Ms' * Ms
    H[diagind(H)] .+= 1
    return _reml_cholesky_dense(H)
end

# Factors H in place: L is its lower triangle, and the upper one is never read.
function _reml_cholesky_dense(H::Matrix{Float64})
    all(isfinite, H) || return nothing
    c = cholesky!(Symmetric(H, :L); check = false)
    issuccess(c) || return nothing
    return _REMLFactor(H, nothing), logdet(c)
end

function _reml_factor_H(M::SparseMatrixCSC{Float64, Int}, d::Vector{Float64},
        denseH::Bool = false)
    # H = I + MᵀR⁻¹M as one product. A sparse `+` drops entries that cancel to exactly zero,
    # and the selected inverse in `_reml_leverage` needs every pair that shares a row of M.
    Ms = vcat(spdiagm(1 ./ sqrt.(d)) * M, sparse(1.0I, size(M, 2), size(M, 2)))
    H = Ms' * Ms
    denseH && return _reml_cholesky_dense(Matrix(H))
    all(isfinite, nonzeros(H)) || return nothing
    c = cholesky(Symmetric(H); check = false)
    issuccess(c) || return nothing
    ld = logdet(c)
    perm = Vector{Int}(c.p)
    return _REMLFactor(sparse(c.L)::SparseMatrixCSC{Float64, Int}, perm), ld
end

# Σ_j M[i, j]² for each row: the variance the random terms give that cell.
_reml_row_ss(M::Matrix) = vec(sum(abs2, M; dims = 2))
function _reml_row_ss(M::SparseMatrixCSC)
    out = zeros(size(M, 1))
    for (i, v) in zip(rowvals(M), nonzeros(M))
        out[i] += v^2
    end
    return out
end

# Everything the value needs, or `nothing` when θ cannot be evaluated.
function _reml_state(θ::AbstractVector, M::_REMLModel)
    length(θ) == _reml_npar(M) || throw(DimensionMismatch(
        "theta has length $(length(θ)); expected $(_reml_npar(M))"))
    all(isfinite, θ) || return nothing
    N, q = size(M.X)
    σ² = exp.(2 .* θ[(end - M.nresid + 1):end])
    d = [M.known[i] + (M.resid[i] == 0 ? 0.0 : σ²[M.resid[i]]) for i in 1:N]
    all(v -> 0 < v < Inf && 1 / v < Inf, d) || return nothing
    ranges = _reml_ranges(M.terms)
    Ls = [_reml_sparse_L(M.terms[k], θ[ranges[k]]) for k in eachindex(M.terms)]
    Msp = _reml_assemble(M.terms, M.Zt, Ls, M.fixed)
    Mm = M.dense ? Matrix(Msp) : Msp
    # Below this residual share of a cell's variance, H is too ill-conditioned to trust.
    all(d .>= 1e-10 .* _reml_row_ss(Msp)) || return nothing
    fac = _reml_factor_H(Mm, d, M.denseH)
    fac === nothing && return nothing
    c, logdet_H = fac
    Xd = M.X ./ d
    yd = M.y ./ d
    T = _reml_fsolve(c, Matrix(Mm' * Xd))
    t = _reml_fsolve(c, Vector(Mm' * yd))
    # GLS as the least-squares problem [E; U] β ≈ [e₀; v₀], solved by QR. Then
    # RᵀR = XᵀV⁻¹X, without squaring the condition number of X, and the squared residual is
    # (y − Xβ)ᵀV⁻¹(y − Xβ).
    U = _reml_bsolve(c, T)
    v0 = _reml_bsolve(c, t)
    E = (M.X .- Mm * U) ./ sqrt.(d)
    A = vcat(E, U)
    b = vcat((M.y .- Mm * v0) ./ sqrt.(d), v0)
    all(isfinite, A) || return nothing
    F = qr(A)
    R = UpperTriangular(Matrix(F.R))
    all(!iszero, diag(R)) || return nothing
    β = q == 0 ? zeros(0) : R \ (F.Q' * b)[1:q]
    v = v0 .- U * β
    α = (M.y .- M.X * β .- Mm * v) ./ d                     # V⁻¹(y − Xβ)
    quad = sum(abs2, b .- A * β)
    logdet_S = 2 * sum(j -> log(abs(R[j, j])), 1:q; init = 0.0)
    f = 0.5 * ((N - q) * log(2π) + sum(log, d) + logdet_H + logdet_S + quad)
    isfinite(f) || return nothing
    return (; f, σ², d, Ls, Mm, c, E, R, β, α)
end

#    _reml_value(theta, M::_REMLModel) -> Float64
#
# Minus the restricted log-likelihood (the convention of `gaussian_reml_loglik`); the ML
# value when `X` has no columns; `Inf` where it cannot be computed.
function _reml_value(θ::AbstractVector, M::_REMLModel)
    st = _reml_state(θ, M)
    return st === nothing ? Inf : st.f
end

# ---------------------------------------------------------------------------
# Gradient
# ---------------------------------------------------------------------------

# mᵢᵀ H⁻¹ mᵢ for every row mᵢ of M.
function _reml_leverage(M::Matrix{Float64}, c::_REMLFactor)
    Y = _reml_fsolve(c, Matrix(M'))
    return Float64[sum(abs2, view(Y, :, i)) for i in axes(Y, 2)]
end

# Takahashi's selected inverse covers every pair of columns that share a row of M.
function _reml_leverage(M::SparseMatrixCSC{Float64, Int}, c::_REMLFactor)
    size(M, 2) == 0 && return zeros(size(M, 1))
    # A dense factor gives the whole inverse.
    Z = c.perm === nothing ? Symmetric(LAPACK.potri!('L', copy(c.L)), :L) :
        _takahashi_selinv(c.L, c.perm)
    Mt = sparse(M')
    h = zeros(size(M, 1))
    rows, vals = rowvals(Mt), nonzeros(Mt)
    for i in axes(Mt, 2), s in nzrange(Mt, i), t in nzrange(Mt, i)
        h[i] += vals[s] * vals[t] * Z[rows[s], rows[t]]
    end
    return h
end

# Σ_a B_aᵀ H⁻¹ B_a, where B_a is the a-th block of m columns of B.
# Writes the columns `cols` of B into the first columns of Y, and zero into the rest.
function _reml_columns!(Y::Matrix{Float64}, B::Matrix{Float64}, cols)
    fill!(Y, 0.0)
    return copyto!(Y, view(B, :, cols))
end
function _reml_columns!(Y::Matrix{Float64}, B::SparseMatrixCSC{Float64, Int}, cols)
    fill!(Y, 0.0)
    for (j, col) in enumerate(cols), s in nzrange(B, col)
        Y[rowvals(B)[s], j] = nonzeros(B)[s]
    end
    return Y
end

# B may be sparse with far more columns than rows, so it is solved a few columns at a time.
function _reml_block_gram(c::_REMLFactor{Matrix{Float64}}, B::AbstractMatrix{Float64}, m::Int)
    h, n = size(B)
    G = zeros(m, m)
    step = m * max(1, 64 ÷ m)
    Y, T = zeros(h, step), zeros(m, h * (step ÷ m))
    for first in 1:step:n
        _reml_columns!(Y, B, first:min(first + step - 1, n))
        ldiv!(LowerTriangular(c.L), Y)
        permutedims!(reshape(T, m, h, :), reshape(Y, h, m, :), (2, 1, 3))
        mul!(G, T, T', 1.0, 1.0)
    end
    return G
end

# The same with a sparse factor: each block only visits the columns of L it can reach.
function _reml_block_gram(c::_REMLFactor{SparseMatrixCSC{Float64, Int}},
        B::SparseMatrixCSC{Float64, Int}, m::Int)
    L = c.L
    h = size(L, 1)
    iperm = invperm(c.perm)
    rows, vals = rowvals(L), nonzeros(L)
    G = zeros(m, m)
    x = zeros(m, h)
    mark = falses(h)
    reach = Int[]
    for a in 1:(size(B, 2) ÷ m)
        for j in 1:m, s in nzrange(B, (a - 1) * m + j)
            i = iperm[rowvals(B)[s]]
            x[j, i] = nonzeros(B)[s]
            mark[i] || (mark[i] = true; push!(reach, i))
        end
        n = 0
        while n < length(reach)
            n += 1
            for s in nzrange(L, reach[n])
                i = rows[s]
                mark[i] || (mark[i] = true; push!(reach, i))
            end
        end
        sort!(reach)
        @inbounds for col in reach
            s1 = L.colptr[col]                      # the diagonal is stored first
            for j in 1:m
                x[j, col] /= vals[s1]
            end
            for s in (s1 + 1):(L.colptr[col + 1] - 1), j in 1:m
                x[j, rows[s]] -= vals[s] * x[j, col]
            end
            for k in 1:m, j in 1:m
                G[j, k] += x[j, col] * x[k, col]
            end
            for j in 1:m
                x[j, col] = 0.0
            end
            mark[col] = false
        end
        empty!(reach)
    end
    return G
end

#    _reml_value_grad!(G, theta, M::_REMLModel; dS = nothing) -> Float64
#
# `_reml_value` and its exact gradient in `G` (`NaN` when the value is `Inf`). If `dS` is a
# vector, it is filled with one symmetric m×m matrix per term, the derivative of the value
# with respect to `S_k`: a change ΔS_k changes the value by `Σ_k sum(dS[k] .* ΔS_k)`.
function _reml_value_grad!(G::AbstractVector, θ::AbstractVector, M::_REMLModel;
        dS::Union{Nothing, Vector{Matrix{Float64}}} = nothing)
    dS === nothing || empty!(dS)
    st = _reml_state(θ, M)
    if st === nothing
        fill!(G, NaN)
        return Inf
    end
    return _reml_grad!(G, st, M, dS)
end

# The gradient at an evaluated point.
function _reml_grad!(G::AbstractVector, st, M::_REMLModel, dS)
    N = length(M.y)
    d, α, c, Mm = st.d, st.α, st.c, st.Mm
    Xw = (st.E ./ sqrt.(d)) / st.R                          # P = V⁻¹ − Xw Xwᵀ
    # With a dense H and a dense C, D⁻¹ M H⁻¹ Mᵀ D⁻¹ as an N×N matrix costs less than one solve
    # for every column of Z.
    VM = c.perm === nothing && N <= 2 * size(Mm, 2) && any(t -> t.C !== nothing, M.terms) ?
        (Y = _reml_fsolve(c, Matrix((Mm ./ d)')); Y' * Y) : nothing
    lev = VM === nothing ? _reml_leverage(Mm, c) : diag(VM) .* d .^ 2

    # Residual groups: σ² Σ (P_ii − α_i²).
    o = _reml_npar(M) - M.nresid
    G[(o + 1):end] .= 0.0
    for i in 1:N
        M.resid[i] == 0 && continue
        pii = 1 / d[i] - lev[i] / d[i]^2 - sum(abs2, view(Xw, i, :))
        G[o + M.resid[i]] += st.σ²[M.resid[i]] * (pii - α[i]^2)
    end

    ranges = _reml_ranges(M.terms)
    for (k, t) in enumerate(M.terms)
        Zt = M.Zt[k]
        m = size(t.W, 1)
        r = size(Zt, 2) ÷ m
        # ½ Σ_{ij} C[g_i, g_j] (P − ααᵀ)_ij w_i w_jᵀ
        GS = (t.W .* (M.cdiag[k] ./ d)') * t.W'
        if VM !== nothing && t.C !== nothing
            GS .-= t.W * (VM .* view(t.C, t.level, t.level)) * t.W'
        else
            B = Mm' * (spdiagm(1 ./ d) * Zt)
            GS .-= _reml_block_gram(c, c.perm === nothing ? B : sparse(B), m)
        end
        U = reshape(Matrix(Zt' * Xw), m, r * size(Xw, 2))
        mul!(GS, U, U', -1.0, 1.0)
        A = reshape(Vector(Zt' * α), m, r)
        mul!(GS, A, A', -1.0, 1.0)
        GS = 0.25 .* (GS .+ GS')
        dS === nothing || push!(dS, GS)
        GL = 2 .* (GS * Matrix(st.Ls[k]))
        g = view(G, ranges[k])
        if t.shape === :lower
            g .= pack_lambda(GL)
        elseif t.shape === :diag
            g .= diag(GL)
        else
            g[1] = tr(GL)
        end
    end
    return st.f
end

# ---------------------------------------------------------------------------
# Coordinates free of the units of W and C
# ---------------------------------------------------------------------------
#
# w_new = B w and S = Bᵀ S_new B leave V unchanged. B gives weights of size 1 (after
# allowing for the size of C). A :lower term also gets orthogonal weights, since a rank-K S
# stays rank K; this removes near-collinearity such as an intercept and an uncentred year.

# Root mean square over the nonzero entries: 1 for a trait indicator.
function _reml_size(w)
    n = count(!iszero, w)
    return n == 0 ? 1.0 : sqrt(sum(abs2, w) / n)
end

# `noise[j]`: how much rounding error weight j carries, relative to its size.
function _reml_basis(t::_REMLTerm, cdiag::Vector{Float64},
        noise::Vector{Float64} = ones(size(t.W, 1)))
    m, N = size(t.W)
    c = sum(cdiag) / N
    root_c = c > 0 ? sqrt(c) : 1.0
    t.shape === :common && return Matrix(1.0I, m, m) ./ (_reml_size(t.W) * root_c)
    len = [(n = norm(view(t.W, j, :))) > 0 ? n : 1.0 for j in 1:m]
    B = Matrix(Diagonal(1 ./ len))
    if t.shape === :lower
        # A weight that depends on the earlier ones is left as it is. The test is the smallest
        # singular value; |R[j, j]| is not at rounding level for such a weight when the
        # earlier ones are nearly collinear. `R` has the singular values of any set of rows.
        R = Matrix(qr((t.W ./ len)').R)
        keep = Int[]
        for j in 1:m
            length(keep) < size(R, 1) || break
            with = [keep; j]
            tol = eps() * max(100 * sqrt(N), 10 * maximum(noise[with]))
            svdvals(R[:, with])[end] > tol && push!(keep, j)
        end
        isempty(keep) || (B[keep, :] = Matrix(qr(R[:, keep]).R)' \ B[keep, :])
    end
    W = B * t.W
    return Matrix(Diagonal([1 / (_reml_size(view(W, j, :)) * root_c) for j in 1:m]) * B)
end

# The same model with weights B_k w and response y / s.
function _reml_rebase(M::_REMLModel, Bs, s::Real)
    terms = _REMLTerm[]
    Zt = SparseMatrixCSC{Float64, Int}[]
    for (k, t) in enumerate(M.terms)
        push!(terms, _REMLTerm(t.name, t.level, Bs[k] * t.W, t.C, t.factor, t.K, t.shape))
        r = size(M.Zt[k], 2) ÷ size(t.W, 1)
        push!(Zt, M.Zt[k] * kron(sparse(1.0I, r, r), sparse(Bs[k]')))
    end
    return _REMLModel(M.y ./ s, M.X, terms, M.resid, M.known ./ s^2, M.fixed ./ s, M.nresid, Zt,
        M.cdiag, M.dense, M.denseH)
end

# θ with every term's L replaced by A_k L / s, and the residual SDs divided by s.
function _reml_change(θ::AbstractVector, M::_REMLModel, As, s::Real)
    out = Vector{Float64}(θ)
    ranges = _reml_ranges(M.terms)
    for (k, t) in enumerate(M.terms)
        L = As[k] * Matrix(_reml_sparse_L(t, out[ranges[k]])) ./ s
        if t.shape === :lower
            out[ranges[k]] .= pack_lambda(_lower_triangular_loadings(L))
        elseif t.shape === :diag
            out[ranges[k]] .= diag(L)
        else
            out[ranges[k]] .= L[1, 1]
        end
    end
    out[(length(out) - M.nresid + 1):end] .-= log(s)
    return out
end

# ---------------------------------------------------------------------------
# L-BFGS reference fit
# ---------------------------------------------------------------------------

#    _reml_lbfgs(M::_REMLModel, theta0; g_tol = 1e-5, iterations = 1000)
#        -> (; theta, value, converged, iterations)
#
# Minimise `_reml_value` by L-BFGS with a HagerZhang line search. The response is rescaled
# to unit residual size and each term to weights of size 1 (`_reml_basis`), so the result
# does not depend on the units of y, W or C, given `theta0` in the same units. Every
# zero or tiny loading or SD in `theta0` is moved away from zero, where the slope vanishes whether or
# not the point is a minimum. `converged` means the largest gradient entry on that scale is at
# most `g_tol * max(1, N / 100)`; a fit that ends with a variance at zero may not reach it.
function _reml_lbfgs(M::_REMLModel, θ0::AbstractVector; g_tol::Real = 1e-5,
        iterations::Integer = 1000)
    N, q = size(M.X)
    e = q > 0 ? M.y .- M.X * (M.X \ M.y) : M.y
    s = sqrt(sum(abs2, e) / N)
    (isfinite(s) && s > 0) || (s = 1.0)
    Bs = [_reml_basis(t, M.cdiag[k]) for (k, t) in enumerate(M.terms)]
    Ms = _reml_rebase(M, Bs, s)
    φ = _reml_change(θ0, M, [inv(B') for B in Bs], s)
    for r in _reml_ranges(Ms.terms)
        # Below 1e-3 the slope can already pass `g_tol`. Every entry is moved: where two
        # weights never meet, a zero loading has zero slope whatever the others are.
        for j in r
            abs(φ[j]) < 1e-3 && (φ[j] = 0.1)
        end
    end
    best = Ref((Inf, copy(φ)))
    function fg!(F, G, x)
        f = G === nothing ? _reml_value(x, Ms) : _reml_value_grad!(G, x, Ms)
        f < best[][1] && (best[] = (f, copy(x)))
        return F === nothing ? nothing : f
    end
    # A start too large to evaluate is shrunk towards zero variance.
    o = length(φ) - M.nresid
    for _ in 1:20
        isfinite(_reml_value(φ, Ms)) && break
        φ[1:o] ./= 10
    end
    best[] = (Inf, copy(φ))
    g = similar(φ)
    done = 0
    converged = false
    # A restart drops a stale L-BFGS memory after a failed line search.
    for _ in 1:3
        done < iterations || break
        before = best[][1]
        try
            res = Optim.optimize(Optim.only_fg!(fg!), φ,
                Optim.LBFGS(linesearch = Optim.LineSearches.HagerZhang()),
                Optim.Options(g_tol = g_tol, iterations = iterations - done))
            done += Optim.iterations(res)
        catch err
            # The line search asserts finite values; keep the best point seen.
            err isa InterruptException && rethrow()
        end
        φ = copy(best[][2])
        f = fg!(0.0, g, φ)
        # Rounding in the value limits the gradient that can be reached as N grows.
        converged = isfinite(f) && maximum(abs, g; init = 0.0) <= g_tol * max(1, N / 100)
        (converged || !(best[][1] < before)) && break
    end
    value = _reml_value(φ, Ms) + (N - q) * log(s)
    theta = _reml_change(φ, M, [Matrix(B') for B in Bs], 1 / s)
    return (; theta, value, converged, iterations = done)
end

# ---------------------------------------------------------------------------
# Can REML see it?
# ---------------------------------------------------------------------------
#
# The restricted information ½ tr(P dV_i P dV_j) has δ in its null space exactly when
# P dV(δ) P = 0, that is Q dV(δ) Q = 0 with Q the OLS projector off X. So V⁻¹ is not
# needed: apply Q dV_i Q to random probes z and take the null space of the columns. The
# ML information (P = V⁻¹) has δ in its null space exactly when dV(δ) = 0. Too few probes
# can only add a false loss, so probes are doubled until the null spaces stop shrinking.
#
# The maps are built from centred weights (`_reml_centred`) in the coordinates of
# `_reml_basis`, where they are well conditioned, and the results are carried back to the
# parameters in θ. It is a local test: it does not find two separate points with the same
# likelihood (factor analysis with (p − K)² = p + K can have them), so passing does not mean
# the estimate is unique. A parameter whose REML effect is below 1e-8 of its ML effect counts
# as absorbed (for example a :common term with weights 1 and a covariate near 1e-6).

# Orthonormal basis of X, by Gram–Schmidt done twice with the columns of fewest distinct values
# first and, among equals, the ones farthest from zero last. A large constant in a covariate is then subtracted as a constant and leaves no
# rounding noise; in a Householder QR that noise hides what X absorbs once the constant is
# about 1e8 times the spread.
function _reml_x_basis(X::Matrix{Float64})
    Q = zeros(size(X))
    offset(x) = ((low, high) = extrema(x); high > low ? max(abs(low), abs(high)) / (high - low) : 0.0)
    for (k, j) in enumerate(sortperm([(length(Set(x)), offset(x)) for x in eachcol(X)]))
        v = X[:, j]
        for _ in 1:2
            for i in 1:(k - 1)
                q = view(Q, :, i)
                v .-= dot(q, v) .* q
            end
            v ./= norm(v)
        end
        Q[:, k] = v
    end
    return Q
end

# Z and Z − X A give the same restricted likelihood for every S and C. So where a level's
# indicator lies in the span of X, a weight may be centred within that level. Otherwise the
# constant of an uncentred covariate sets the ML scale, and a coefficient that REML does see
# looks absorbed. A weight constant within every such level is left alone, so what X absorbs
# still shows as absorbed. Only the REML part may use them (ML does see the constant, see
# `_reml_ml_losses`). `Qx` is an orthonormal basis of X. Returns the term and the `noise` of
# `_reml_basis`.
function _reml_centred(t::_REMLTerm, Qx::Matrix{Float64})
    m, N = size(t.W)
    rows = [Int[] for _ in 1:maximum(t.level; init = 0)]
    for i in 1:N
        push!(rows[t.level[i]], i)
    end
    W = copy(t.W)
    spanned = Vector{Int}[]
    varies = falses(m)
    for idx in rows
        isempty(idx) && continue
        s = vec(sum(view(Qx, idx, :), dims = 1))
        sum(abs2, s) > (1 - 1e-6) * length(idx) || continue          # a cheap first look
        e = -(Qx * s)
        e[idx] .+= 1
        norm(e) <= 1e-10 * sqrt(length(idx)) || continue
        push!(spanned, idx)
        for j in 1:m
            low, high = extrema(view(W, j, idx))
            varies[j] |= high - low > 1e-10 * max(abs(low), abs(high))
        end
    end
    for idx in spanned, j in findall(varies)
        W[j, idx] .-= sum(view(W, j, idx)) / length(idx)
    end
    W == t.W && return t, ones(m)
    noise = [(n = norm(view(W, j, :))) > 0 ? norm(view(t.W, j, :)) / n : 1.0 for j in 1:m]
    return _REMLTerm(t.name, t.level, W, t.C, t.factor, t.K, t.shape), noise
end

# Maps the parameters in θ to those of the basis coordinates: B⁻ᵀ user[p] B⁻¹ = Σ_q T[q,p] dS[q].
function _reml_map(dS, user, B::Matrix{Float64})
    if isdiag(B)                                            # each parameter maps to itself
        b = diag(B) .* diag(B)'                             # B may have negative entries
        return Matrix(Diagonal([dot(x, y ./ b) / dot(x, x) for (x, y) in zip(dS, user)]))
    end
    Bi = inv(LowerTriangular(B))
    return reduce(hcat, vec.(dS)) \ reduce(hcat, [vec(Bi' * A * Bi) for A in user])
end

# A generic point of one term. `dS`: dS for each parameter in basis coordinates; `user`: the
# same for the parameters in θ, each per relative change of its coefficient's SD; `T`: from
# `_reml_map`; `sd`: the coefficient SDs behind `user`.
function _reml_generic(t::_REMLTerm, B::Matrix{Float64}, rng)
    m = size(t.W, 1)
    draw() = (0.5 + rand(rng)) * (rand(rng, Bool) ? 1 : -1)
    E(i, j) = (A = zeros(m, m); A[i, j] = 1.0; A)
    if t.shape !== :lower                                   # B is diagonal
        l = t.shape === :diag ? [draw() for _ in 1:m] : fill(draw(), m)
        sd = abs.(diag(B) .* l)
        dS = t.shape === :diag ? [2 * l[j] * E(j, j) for j in 1:m] :
             [2 * l[1] * Matrix(1.0I, m, m)]
        user = [B' * A * B .* (sd[j] / abs(B[j, j])) for (j, A) in enumerate(dS)]
        return (; dS, user, T = _reml_map(dS, user, B), sd)
    end
    # Small entries off the diagonal keep L well conditioned when m and K are large.
    Λ = zeros(m, t.K)
    for k in 1:t.K, i in k:m
        Λ[i, k] = i == k ? draw() : draw() / (2 * sqrt(t.K))
    end
    index = [(i == k ? k : _lower_index(m, t.K, i, k), i, k) for k in 1:t.K for i in k:m]
    function tangent(L)
        out = Vector{Matrix{Float64}}(undef, length(index))
        for (p, i, k) in index
            A = zeros(m, m)
            A[i, :] .+= L[:, k]
            A[:, i] .+= L[:, k]
            out[p] = A
        end
        return out
    end
    Lu = _lower_triangular_loadings(B' * Λ)                 # the same S, as θ stores it
    sd = [norm(view(Lu, i, :)) for i in 1:m]
    user = tangent(Lu)
    for (p, i, _) in index
        user[p] .*= sd[i]
    end
    dS = tangent(Λ)
    return (; dS, user, T = _reml_map(dS, user, B), sd)
end

# Columns of a null-space basis, row-reduced so that separate losses stay separate.
function _reml_reduce(V::AbstractMatrix)
    A = Matrix(V')
    nr, nc = size(A)
    r = 1
    for j in 1:nc
        r > nr && break
        v, i = findmax(abs, view(A, r:nr, j))
        v > 1e-6 || continue
        i += r - 1
        A[[r, i], :] = A[[i, r], :]
        A[r, :] ./= A[r, j]
        for k in 1:nr
            k == r || (A[k, :] .-= A[k, j] .* A[r, :])
        end
        r += 1
    end
    return [A[k, :] for k in 1:(r - 1)]
end

function _reml_nullspace(R::Matrix{Float64}, n::Int)
    size(R, 1) == 0 && return Matrix(1.0I, n, n)
    F = svd(R; full = true)
    s = vcat(F.S, zeros(n - length(F.S)))
    return Matrix(F.V[:, s .<= 1e-7 * max(maximum(s), 1.0)])
end

# Orthonormal basis of the columns (they are independent).
_reml_orth(V::AbstractMatrix) = size(V, 2) == 0 ? Matrix(V) : Matrix(svd(V).U)

# Column norms of the REML and ML maps: which parameters move nothing at all, which vanish
# only under REML, and the scale of every column.
function _reml_column_scales(Rr, Rm)
    nr = [norm(view(Rr, :, p)) for p in axes(Rr, 2)]
    nm = [norm(view(Rm, :, p)) for p in axes(Rm, 2)]
    zero_ml = nm .<= 1e-10 * maximum(nm; init = 0.0)
    absorbed = .!zero_ml .& (nr .<= 1e-8 .* nm)
    len = [zero_ml[p] ? 1.0 : absorbed[p] ? nm[p] : nr[p] for p in eachindex(nr)]
    return (; nm, zero_ml, absorbed, len)
end

# dV_p x for every parameter p; `tangents[k][j]` is dS_k for the j-th parameter of term k.
function _reml_images(M::_REMLModel, tangents, σ², x)
    npar = _reml_npar(M)
    J = zeros(length(x), npar)
    for (k, (t, r)) in enumerate(zip(M.terms, _reml_ranges(M.terms)))
        u = reshape(M.Zt[k]' * x, size(t.W, 1), :)
        for (p, A) in zip(r, tangents[k])
            J[:, p] .= M.Zt[k] * vec(A * u)
        end
    end
    for g in 1:M.nresid
        J[:, npar - M.nresid + g] .= 2 .* σ²[g] .* (M.resid .== g) .* x
    end
    return J
end

# For centred draws: the combinations of the REML losses `Vr` that leave V itself unchanged,
# with the weights as given. The losses are first written as changes of every S and row-reduced
# there, so that each touches few entries, and what is zero but for rounding is set to zero:
# times the constant of an uncentred covariate it would hide the rest. That constant also makes
# the images nearly parallel, hence the low cut.
function _reml_ml_losses(M::_REMLModel, a, σ², rng, probes::Int)
    N, npar = length(M.y), _reml_npar(M)
    o = npar - M.nresid
    ranges = _reml_ranges(M.terms)
    δ = a.Vr ./ a.len
    k = size(δ, 2)
    # One column per loss: every S, free of the units of W, then the residual log SDs.
    E = reduce(hcat, map(1:k) do d
        S = [sum(δ[p, d] .* a.at[i].user[j] for (j, p) in enumerate(r)) ./
             (a.at[i].sd .* a.at[i].sd') for (i, r) in enumerate(ranges)]
        vcat(vec.(S)..., δ[(o + 1):npar, d])
    end)
    R = reduce(hcat, _reml_reduce(svd(E).U); init = zeros(size(E, 1), 0))
    δ = δ * (E \ R)
    k = size(R, 2)
    changes = map(eachcol(R)) do x
        x = ifelse.(abs.(x) .<= 1e-8 * maximum(abs, x), 0.0, x)
        at = 0
        S = map(a.at) do u
            m = length(u.sd)
            at += m^2
            reshape(x[(at - m^2 + 1):at], m, m) .* (u.sd .* u.sd')
        end
        (S, 2 .* σ² .* x[(at + 1):end])
    end
    # The size of Z_k for each weight, to measure an image against its parts.
    size_Z = [[norm(M.Zt[i][:, j:size(t.W, 1):end]) for j in 1:size(t.W, 1)]
              for (i, t) in enumerate(M.terms)]
    R, len = zeros(0, k), ones(k)
    for probe in 1:probes
        z = randn(rng, N)
        u = [reshape(M.Zt[i]' * z, size(t.W, 1), :) for (i, t) in enumerate(M.terms)]
        J = zeros(N, k)
        for (d, (S, σ)) in enumerate(changes)
            for i in eachindex(S)
                J[:, d] .+= M.Zt[i] * vec(S[i] * u[i])
            end
            for g in 1:M.nresid
                J[:, d] .+= σ[g] .* (M.resid .== g) .* z
            end
            probe == 1 || continue
            parts = sum(abs, σ; init = 0.0) * norm(z)
            for i in eachindex(S)
                parts += dot(size_Z[i], abs.(S[i]) * norm.(eachrow(u[i])))
            end
            parts > 0 && (len[d] = parts)
        end
        R = Matrix(qr!(vcat(R, J ./ len')).R)
    end
    F = svd(R; full = true)
    null = F.V[:, vcat(F.S, zeros(k - length(F.S))) .<= 1e-10]
    return _reml_orth(a.len .* (δ * (null ./ len)))
end

# One generic point: null spaces of the REML and ML maps, for the parameters in θ. `given` is
# the model before centring, or `nothing` if no weight was centred.
function _reml_lost_draw(M::_REMLModel, Bs, Qx, rng, probes::Int, given = nothing)
    N = length(M.y)
    npar = _reml_npar(M)
    ranges = _reml_ranges(M.terms)
    at = [_reml_generic(t, Bs[k], rng) for (k, t) in enumerate(M.terms)]
    σ² = [exp(0.4 * rand(rng) - 0.2) for _ in 1:M.nresid]
    project(z) = size(Qx, 2) == 0 ? z : z .- Qx * (Qx' * z)
    Rr, Rm = zeros(0, npar), zeros(0, npar)
    done, target, before = 0, probes, (npar + 1, npar + 1)
    while true
        for _ in (done + 1):target
            z = randn(rng, N)
            dS = [x.dS for x in at]
            Jr = project(_reml_images(M, dS, σ², project(z)))
            Jm = _reml_images(M, dS, σ², z)
            Rr = Matrix(qr!(vcat(Rr, Jr)).R)
            Rm = Matrix(qr!(vcat(Rm, Jm)).R)
        end
        done = target
        a = _reml_column_scales(Rr, Rm)
        lenm = [a.zero_ml[p] ? 1.0 : a.nm[p] for p in 1:npar]
        R, S = copy(Rr), copy(Rm)
        R[:, a.absorbed .| a.zero_ml] .= 0
        S[:, a.zero_ml] .= 0
        Vr = _reml_nullspace(R ./ a.len', npar) ./ a.len
        Vm = _reml_nullspace(S ./ lenm', npar) ./ lenm
        found = (size(Vr, 2), size(Vm, 2))
        if found[1] == 0 || found == before || done >= npar
            # Carry the maps and null spaces to the parameters in θ.
            T = Matrix(1.0I, npar, npar)
            for k in eachindex(M.terms)
                T[ranges[k], ranges[k]] = at[k].T
            end
            b = _reml_column_scales(Rr * T, Rm * T)
            Vr = _reml_orth(b.len .* (T \ Vr))
            Vm = _reml_orth(b.len .* (T \ Vm))
            if given !== nothing && size(Vr, 2) > 0
                Vm = _reml_ml_losses(given, (; Vr, b.len, at), σ², rng,
                    max(done, min(npar, 32)))
            end
            return (; Vr, Vm, b.absorbed, b.len, at)
        end
        before, target = found, min(npar, 2done)
    end
end

#    _reml_lost(M::_REMLModel; draws = 3, probes, seed = 2172)
#
# The directions of θ that REML cannot estimate, at generic parameter values (nothing at
# zero; y and the known variances play no part). Empty when everything is identified. Each
# entry is `(; kind, names, params, coefficients)`: `kind` is `:absorbed` (the derivative
# vanishes under REML but not under ML), `:confounded` (a combination that vanishes once X
# is removed) or `:not_identified` (also under ML); `names` are the terms and residual
# groups involved; `params` the positions in θ; `coefficients` the affected entries of each
# term's S. A loss is reported only if it appears at every one of the `draws`; `params` and
# `coefficients` are pooled over the draws, as one point can leave an entry below the cut.
# `probes` is the starting number. With a covariate very far from zero and no centring
# possible, θ is badly scaled: `params` and `coefficients` can be short or too long, and a model
# with nearly collinear weights can be refused.
#
# Cost grows as `probes × N × npar²`, memory as `N × npar` (no N×N matrix). Measured on one
# core: 0.4 s for N = 10⁵ with 20 parameters, 3 s for N = 4000 with 298, 17 s for N = 4800
# with 821. A design with a loss costs a few times more (more probes, three draws). Larger
# in both N and npar has not been tried.
function _reml_lost(M::_REMLModel; draws::Integer = 3,
        probes::Integer = min(_reml_npar(M), 32, max(6, 200_000 ÷ length(M.y))),
        seed::Integer = 2172)
    Qx = _reml_x_basis(M.X)
    centred = [_reml_centred(t, Qx) for t in M.terms]
    Zt = SparseMatrixCSC{Float64, Int}[first(c) === t ? Z : _reml_design(first(c))[1]
                                       for (c, t, Z) in zip(centred, M.terms, M.Zt)]
    Mc = _REMLModel(M.y, M.X, _REMLTerm[first(c) for c in centred], M.resid, M.known,
        M.fixed, M.nresid, Zt, M.cdiag, M.dense, M.denseH)
    given = Zt == M.Zt ? nothing : M
    Bs = [_reml_basis(first(c), M.cdiag[k], last(c)) for (k, c) in enumerate(centred)]
    Mb = _reml_rebase(Mc, Bs, 1.0)
    rng = Random.Xoshiro(seed)
    best = []                                           # the draws with the fewest losses
    for _ in 1:draws
        a = _reml_lost_draw(Mb, Bs, Qx, rng, Int(probes), given)
        n = size(a.Vr, 2)
        (isempty(best) || n < size(best[1].Vr, 2)) && empty!(best)
        (isempty(best) || n == size(best[1].Vr, 2)) && push!(best, a)
        n == 0 && break
    end
    return _reml_describe(M, best)
end

# The independent lost directions of one draw, each with its kind.
function _reml_directions(a, npar::Int)
    found = Tuple{Symbol, Vector{Float64}}[(:not_identified, v) for v in _reml_reduce(a.Vm)]
    # Orthonormal basis of what has been explained so far.
    Qd = size(a.Vm, 2) == 0 ? zeros(npar, 0) : Matrix(qr(a.Vm).Q)
    # Every absorbed parameter is reported, even one that an ML combination already covers.
    for p in findall(a.absorbed)
        e = zeros(npar)
        e[p] = 1
        push!(found, (:absorbed, e))
        rest = e .- Qd * (Qd' * e)
        norm(rest) > 1e-6 && (Qd = hcat(Qd, rest ./ norm(rest)))
    end
    left = a.Vr .- Qd * (Qd' * a.Vr)
    if size(left, 2) > 0
        F = svd(left)
        append!(found, (:confounded, v) for v in _reml_reduce(F.U[:, F.S .> 1e-5]))
    end
    return found
end

function _reml_describe(M::_REMLModel, draws)
    npar = _reml_npar(M)
    ranges = _reml_ranges(M.terms)
    groups = Dict{Tuple{Symbol, Vector{String}}, Tuple{Set{Int}, Dict{String, Set{Tuple{Int, Int}}}}}()
    order = Tuple{Symbol, Vector{String}}[]
    for a in draws, (kind, v) in _reml_directions(a, npar)
        δ = v ./ a.len
        on = findall(abs.(v) .> 1e-6 * maximum(abs, v))
        names = String[]
        coefs = Dict{String, Set{Tuple{Int, Int}}}()
        for (k, t) in enumerate(M.terms)
            isempty(intersect(on, ranges[k])) && continue
            push!(names, t.name)
            m = size(t.W, 1)
            D = zeros(m, m)
            # All of the term's parameters: a small one can be needed to cancel an entry.
            for (j, p) in enumerate(ranges[k])
                D .+= δ[p] .* a.at[k].user[j]
            end
            D ./= a.at[k].sd .* a.at[k].sd'                  # free of the units of W
            top = maximum(abs, D)
            coefs[t.name] = Set((i, j) for j in 1:m for i in j:m if abs(D[i, j]) > 1e-6 * top)
        end
        for p in on
            g = p - (npar - M.nresid)
            g > 0 && push!(names, M.nresid == 1 ? "residual" : "residual group $g")
        end
        key = (kind, names)
        haskey(groups, key) || push!(order, key)
        params, all_coefs = get!(groups, key) do
            (Set{Int}(), Dict{String, Set{Tuple{Int, Int}}}())
        end
        union!(params, on)
        for (name, set) in coefs
            union!(get!(all_coefs, name, Set{Tuple{Int, Int}}()), set)
        end
    end
    return [(; kind, names, params = sort!(collect(groups[(kind, names)][1])),
             coefficients = Dict(n => sort!(collect(s)) for (n, s) in groups[(kind, names)][2]))
            for (kind, names) in order]
end

function _reml_lost_line(M::_REMLModel, x)
    what = map(x.names) do name
        k = findfirst(t -> t.name == name, M.terms)
        k === nothing && return name
        set = get(x.coefficients, name, Tuple{Int, Int}[])
        m = size(M.terms[k].W, 1)
        (m == 1 || isempty(set)) && return "term \"$name\""
        entry(i, j) = i == j ? "variance $i" : "covariance ($j,$i)"
        shown = join((entry(i, j) for (i, j) in first(set, 4)), ", ")
        more = length(set) > 4 ? ", … $(length(set)) entries" : ""
        return "term \"$name\" ($shown$more)"
    end
    why = x.kind === :absorbed ?
          "absorbed by the fixed effects, so the restricted likelihood does not measurably " *
          "change with it" :
          x.kind === :confounded ?
          "confounded once the fixed effects are removed, so only a combination can be estimated" :
          "not identified even by maximum likelihood"
    return "  - " * join(what, " with ") * ": " * why
end

#    _reml_check(M::_REMLModel)
#
# Throw an `ArgumentError` naming the terms REML cannot estimate (see `_reml_lost`);
# return `nothing` otherwise.
function _reml_check(M::_REMLModel)
    lost = _reml_lost(M)
    isempty(lost) && return nothing
    lines = [_reml_lost_line(M, x) for x in first(lost, 8)]
    length(lost) > 8 && push!(lines, "  - … and $(length(lost) - 8) more")
    throw(ArgumentError("REML cannot estimate every variance in this model:\n" *
                        join(lines, "\n") * "\nDrop or simplify the named term(s)."))
end
