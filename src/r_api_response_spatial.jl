struct _ResponseSpatialSource
    projector::SparseMatrixCSC{Float64,Int}
    rhs::Matrix{Float64}
    mass::SparseMatrixCSC{Float64,Int}
    stiffness::SparseMatrixCSC{Float64,Int}
    stiffness_squared::SparseMatrixCSC{Float64,Int}
end

function _response_spatial_source(term::ColumnCoefTerm, labels)
    mesh = term.payload.mesh
    mesh.id_col == term.group && mesh.row_labels !== nothing ||
        throw(ArgumentError("build the spatial response mesh with id_col = \"$(term.group)\""))
    order = _response_source_order(labels, mesh.row_labels)
    length(order) >= 2 || throw(ArgumentError("spatial coefficients require at least two responses"))
    allunique(eachrow(mesh.loc_xy)) ||
        throw(ArgumentError("each response needs a unique coordinate pair"))
    projector = mesh.A_st[order, :]
    mass = spdiagm(0 => mesh.Cdiag)
    stiffness = mesh.G
    squared = stiffness * spdiagm(0 => inv.(mesh.Cdiag)) * stiffness
    return _ResponseSpatialSource(projector, Matrix(projector'), mass, stiffness, squared)
end

function _response_spatial_kernel(source::_ResponseSpatialSource, log_kappa)
    eta = ForwardDiff.value(log_kappa)
    kappa2 = exp(2eta)
    kappa4 = kappa2^2
    isfinite(kappa4) && kappa4 > 0 || return nothing
    precision = kappa4 * source.mass + 2kappa2 * source.stiffness + source.stiffness_squared
    factor = cholesky(Symmetric(precision); check = false)
    issuccess(factor) || return nothing

    solved = factor \ source.rhs
    covariance = source.projector * solved
    variances = diag(covariance)
    all(x -> isfinite(x) && x > 0, variances) || return nothing
    inverse_sd = inv.(sqrt.(variances))
    scale = inverse_sd * inverse_sd'
    correlation = ((covariance + covariance') / 2) .* scale
    correlation[diagind(correlation)] .= 1
    log_kappa isa ForwardDiff.Dual || return correlation

    # CHOLMOD operates on Float64. The derivative of A Q⁻¹ A' is
    # -U' (dQ/dη) U, with U = Q⁻¹ A' and η = log(κ).
    dprecision = 4kappa4 * source.mass + 4kappa2 * source.stiffness
    dcovariance = -(solved' * (dprecision * solved))
    dlog_variance = diag(dcovariance) ./ variances
    derivative = ((dcovariance + dcovariance') / 2) .* scale -
                 correlation .* ((dlog_variance .+ dlog_variance') / 2)
    derivative[diagind(derivative)] .= 0
    return correlation + (log_kappa - eta) * derivative
end
