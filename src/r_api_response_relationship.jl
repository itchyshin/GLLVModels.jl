function _resolve_response_source(key, reference, kernel_env)
    reference isa QuoteNode && (reference = reference.value)
    reference isa Symbol ||
        throw(ArgumentError("$key must name a source in kernel_env"))
    env = kernel_env isa NamedTuple ? kernel_env : NamedTuple(kernel_env)
    haskey(env, reference) ||
        throw(ArgumentError("$key=$reference was not found in kernel_env"))
    source = getproperty(env, reference)
    source === nothing && throw(ArgumentError("$key must supply a nonempty source"))
    return source
end

function _response_relationship_term(kind, formula, options, kernel_env, rho)
    source_names = if kind === :phylo_coef
        (:tree, :vcv)
    elseif kind === :phylo_slope
        (:tree, :vcv, :A, :Ainv)
    else
        (:pedigree, :A, :Ainv)
    end
    supplied = filter(key -> haskey(options, key), source_names)
    length(supplied) == 1 ||
        throw(ArgumentError("$kind requires exactly one of $(join(source_names, ", "))"))
    key = only(supplied)
    source = _resolve_response_source(key, options[key], kernel_env)
    if key in (:vcv, :A, :Ainv)
        source isa AbstractMatrix || throw(ArgumentError("$key must resolve to a matrix"))
        key === :A && issparse(source) &&
            throw(ArgumentError("supply a dense A covariance or use Ainv for a sparse precision"))
    end
    rho === nothing || rho isa Real || throw(ArgumentError("rho must be numeric or nothing"))
    args = NamedTuple{(key,)}((source,))
    kind === :phylo_coef && return phylo_coef(formula; args..., rho)
    kind === :phylo_slope && return phylo_slope(formula; args...)
    kind === :animal_slope && return animal_slope(formula; args...)
    return animal_coef(formula; args..., rho)
end

function _response_source_order(labels, supplied; allow_superset = false)
    allunique(supplied) && issubset(labels, supplied) &&
        (allow_superset || length(supplied) == length(labels)) ||
        throw(ArgumentError("source labels must cover every response exactly once"))
    positions = Dict(label => i for (i, label) in enumerate(supplied))
    return [positions[label] for label in labels]
end

function _response_symmetric_source(matrix)
    sparse_input = issparse(matrix)
    raw = sparse_input ? sparse(matrix) : matrix
    entries = sparse_input ? nonzeros(raw) : raw
    all(x -> x isa Real && isfinite(x), entries) ||
        throw(ArgumentError("the relationship source must contain finite real entries"))
    value = sparse_input ? Float64.(raw) : Matrix{Float64}(raw)
    values = sparse_input ? nonzeros(value) : value
    difference = value - value'
    deviations = sparse_input ? nonzeros(difference) : difference
    tolerance = sqrt(eps(Float64)) * max(1, maximum(abs, values; init = 0.0))
    maximum(abs, deviations; init = 0.0) <= tolerance ||
        throw(ArgumentError("the relationship source must be symmetric"))
    return (value + value') / 2
end

function _response_precision_covariance(Q, order)
    # Solve over all augmented nodes and extract the marginal covariance on
    # the fitted rows. Inverting Q[order, order] would condition on the others.
    Q = _response_symmetric_source(Q)
    factor = cholesky(Symmetric(Q); check = false)
    issuccess(factor) || throw(ArgumentError("the relationship precision must be positive definite"))
    p = length(order)
    covariance = Matrix{Float64}(undef, p, p)
    rhs = zeros(size(Q, 1))
    for (j, i) in enumerate(order)
        rhs[i] = 1
        covariance[:, j] = (factor \ rhs)[order]
        rhs[i] = 0
    end
    return (covariance + covariance') / 2
end

function _response_pedigree_precision(pedigree)
    ids, sires, dams, _ = _pedigree_column_vectors(pedigree)
    ids, sires, dams = _pedigree_standardize(ids, sires, dams)
    order = _pedigree_topological_order(ids, sires, dams)
    return _pedigree_ainv_sparse_ordered(ids[order], sires[order], dams[order]), ids[order]
end

function _response_relationship_matrix(term::ColumnCoefTerm, labels, kernel_labels)
    payload = term.payload
    tree = term.source === :phylo ? payload.tree : nothing
    pedigree = term.source === :animal ? payload.pedigree : nothing
    dense_endpoint = false
    if tree !== nothing || pedigree !== nothing
        kernel_labels === nothing ||
            throw(ArgumentError("tree tips and pedigree IDs supply their own labels"))
        if tree !== nothing
            phy, tips = _phylo_latent_tree_precision(tree)
            positions = _response_source_order(labels, tips; allow_superset = true)
            K = _response_precision_covariance(phy.Q, phy.species_aug_id[positions])
        else
            Q, ids = _response_pedigree_precision(pedigree)
            order = _response_source_order(labels, ids; allow_superset = true)
            K = _response_precision_covariance(Q, order)
        end
    else
        matrix = term.source === :phylo ? payload.vcv : something(payload.A, payload.Ainv)
        sparse_input = issparse(matrix)
        precision = sparse_input || (term.source === :animal && payload.Ainv !== nothing)
        supplied = kernel_labels === nothing ? labels : string.(collect(kernel_labels))
        order = _response_source_order(labels, supplied; allow_superset = sparse_input || term.source === :animal)
        size(matrix) == (length(supplied), length(supplied)) ||
            throw(DimensionMismatch("matrix size must match the number of kernel labels"))
        K = if precision
            _response_precision_covariance(matrix, order)
        else
            all(x -> x isa Real && isfinite(x), matrix) ||
                throw(ArgumentError("the relationship covariance must contain finite real entries"))
            _response_symmetric_source(matrix[order, order])
        end
        dense_endpoint = !sparse_input
    end
    all(isfinite, K) && isposdef(Symmetric(K)) ||
        throw(ArgumentError("the response covariance must be finite and positive definite"))
    if term.source === :phylo && term.rho_mode === :estimated
        values = eigvals(Symmetric(_cov2cor(K)))
        tolerance = sqrt(eps(Float64)) * max(1, maximum(abs, values))
        minimum(values) > tolerance ||
            throw(ArgumentError("the standardized phylogenetic covariance must be positive definite"))
        maximum(abs, values .- 1) > tolerance ||
            throw(ArgumentError("rho is not identifiable from this phylogenetic source; fix rho explicitly"))
    end
    # Only a dense relationship passed to the legacy slope-only endpoint
    # has the historical diagonal ridge.
    return dense_endpoint && !term.intercept && term.rho === 1.0 ? K + 1e-8I : K
end
