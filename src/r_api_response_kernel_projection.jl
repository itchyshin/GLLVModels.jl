# For each response, write Z = Q*R and project its observations into Q.
# The orthogonal complement has independent residual variance. This reduces
# the dense covariance to at most p*q rows, even on an incomplete grid.
function _response_kernel_project(y, X, Z, ids, p)
    q, k = size(Z, 2), size(X, 2)
    groups = [findall(==(j), ids) for j in 1:p]
    widths = [min(length(rows), q) for rows in groups]
    offsets = cumsum([0; widths])
    ranges = [(offsets[j] + 1):offsets[j + 1] for j in 1:p]
    m = last(offsets)
    m < length(y) && rank(Z) == q ||
        throw(ArgumentError("the observed coefficient basis must have full rank and leave residual information"))
    rank(X) == k || throw(ArgumentError("the observed fixed effects are rank deficient"))

    Xr, yr = zeros(m, k), zeros(m)
    Xp, yp = copy(X), copy(y)
    factors = map(groups, ranges, widths) do rows, reduced, width
        if width == 0
            return zeros(0, q)
        end
        decomposition = qr(Z[rows, :])
        Q = Matrix(decomposition.Q)[:, 1:width]
        Xr[reduced, :] = Q' * X[rows, :]
        yr[reduced] = Q' * y[rows]
        Xp[rows, :] .-= Q * Xr[reduced, :]
        yp[rows] .-= Q * yr[reduced]
        return Matrix(decomposition.R)
    end

    for j in 1:q
        coefficient_design = zeros(length(y), p)
        for (level, rows) in enumerate(groups)
            coefficient_design[rows, level] .= view(Z, rows, j)
        end
        rank(hcat(X, coefficient_design); rtol = 1e-8) > k ||
            throw(ArgumentError("fixed effects already span a response coefficient basis"))
    end
    shared_basis = !isempty(first(ranges)) && all(==(first(factors)), factors)
    return (; factors, ranges, shared_basis, projected = hcat(Xr, yr), Xp, yp)
end

function _response_kernel_whiten(projection, L, source, s2; conditional = false)
    factors, ranges, projected = projection.factors, projection.ranges, projection.projected
    reduced = [R * L for R in factors]
    if source !== nothing && projection.shared_basis
        B = first(reduced)
        A = cholesky(Symmetric(kron(source, B * B') + s2 * I); check = false)
        issuccess(A) || return nothing
        return A.L \ projected, logdet(A), conditional ? r -> A.U \ r : nothing
    end
    if source === nothing
        # Reuse the factorization when the response blocks have the same design.
        if projection.shared_basis
            A = cholesky(Symmetric(first(reduced) * first(reduced)' + s2 * I); check = false)
            issuccess(A) || return nothing
            whitened = reshape(A.L \ reshape(projected, length(first(ranges)), :), size(projected))
            score = conditional ? r -> vec(A.U \ reshape(r, length(first(ranges)), :)) : nothing
            return whitened, length(ranges) * logdet(A), score
        end
        A = map(reduced, ranges) do B, rows
            isempty(rows) && return nothing
            return cholesky(Symmetric(B * B' + s2 * I); check = false)
        end
        all(F -> F === nothing || issuccess(F), A) || return nothing
        whitened = similar(projected, eltype(L))
        logdet_v = zero(s2)
        for (F, rows) in zip(A, ranges)
            F === nothing && continue
            whitened[rows, :] = F.L \ projected[rows, :]
            logdet_v += logdet(F)
        end
        score = conditional ? r -> vcat([F.U \ r[rows] for (F, rows) in zip(A, ranges) if F !== nothing]...) : nothing
        return whitened, logdet_v, score
    end

    m = size(projected, 1)
    covariance = zeros(eltype(L), m, m)
    for j in eachindex(ranges), i in j:length(ranges)
        rows, cols = ranges[i], ranges[j]
        (isempty(rows) || isempty(cols)) && continue
        covariance[rows, cols] = source[i, j] .* (reduced[i] * reduced[j]')
    end
    A = cholesky(Symmetric(covariance + s2 * I, :L); check = false)
    issuccess(A) || return nothing
    return A.L \ projected, logdet(A), conditional ? r -> A.U \ r : nothing
end
