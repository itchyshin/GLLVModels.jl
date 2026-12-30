# One-shot admission at precision-fitting boundaries.  `PrecisionPhy` remains
# a permissive diagnostic/raw container; this validator establishes the
# stronger invariant required before a public fitting route consumes it.

# Match the existing flat-payload checksum tolerance in `bridge.jl` without
# depending on that late-included bridge file.
const _PRECISION_FIT_LOGDET_TOL = 1e-8

# The limit is never raised above this, so `log_det` errs by at most 1e-4 log-likelihood
# units per latent axis in an admitted fit.
const _PRECISION_FIT_LOGDET_MAX_TOL = 1e-4

# Largest difference between the shipped and the recomputed log-determinant that rounding
# alone explains (#1218). Storing and factoring `Q` in Float64 changes each entry by about
# `eps * sqrt(Q_ii * Q_jj)`, and `d logdet(Q) = tr(inv(Q) * dQ)`, so the error is of order
# `eps * sum(Q_ii * inv(Q)_ii)`. For a tree that sum grows with tree height / shortest branch.
# On 270 random ultrametric trees (12, 60 and 300 tips, one pair of tips on branches of 1e-4 to 1e-13)
# the difference was at most 0.94 times this sum; the factor 2 leaves room for other platforms.
# The limit is not below `_PRECISION_FIT_LOGDET_TOL`, the fixed limit used before, so nothing
# admitted then is refused now. The sum is only computed when that fixed limit is exceeded.
function _precision_logdet_agrees(Q::SparseMatrixCSC, abs_diff::Real)
    abs_diff <= _PRECISION_FIT_LOGDET_TOL && return true
    abs_diff <= _PRECISION_FIT_LOGDET_MAX_TOL || return false      # also refuses NaN
    factor = cholesky(Symmetric(SparseMatrixCSC{Float64,Int}(Q)); check = false)
    issuccess(factor) || return false
    return abs_diff <= 2 * eps(Float64) * dot(diag(Q), takahashi_diag(factor))
end

@noinline function _precision_fit_input_gate(tag::AbstractString, msg::AbstractString)
    throw(ArgumentError("$(tag): $(msg)"))
end

# The raw bundle exposes mutable CSC buffers. Validate them before sparse
# indexing, symmetry checks or handing the arrays to a native factorizer.
function _precision_fit_validate_csc(Q::SparseMatrixCSC)
    pointers = Q.colptr
    rows = rowvals(Q)
    values = nonzeros(Q)
    length(pointers) == size(Q, 2) + 1 && first(pointers) == 1 &&
        length(rows) == length(values) && last(pointers) == length(values) + 1 &&
        issorted(pointers) || _precision_fit_input_gate("GJL-GATE-PRECISION-FIT-DIM",
            "Q has inconsistent sparse column pointers or storage lengths")
    for j in 1:size(Q, 2)
        previous = 0
        for k in pointers[j]:(pointers[j + 1] - 1)
            row = rows[k]
            previous < row <= size(Q, 1) || _precision_fit_input_gate(
                "GJL-GATE-PRECISION-FIT-DIM",
                "Q sparse row indices must be in bounds and strictly increasing within each column")
            previous = row
        end
    end
    return nothing
end

"""
    _validate_precision_fit_input(phy::PrecisionPhy) -> PrecisionPhy{Float64}

Validate one precision bundle at a fitting boundary and return an owned,
canonical snapshot. This is deliberately stricter than the raw
`PrecisionPhy` constructor: it verifies dimensions, maps, labels, finite
metadata, sparse symmetry, positive definiteness, and the shipped
`logdet(Q)` checksum. The checksum may differ from the recomputed value by `1e-8`,
or by what rounding explains for an ill-conditioned `Q`, up to `1e-4`. `scale` is
validated as positive metadata only; it is already reflected in `Q` and is never
reapplied. No covariance is inverted.
"""
function _validate_precision_fit_input(phy::PrecisionPhy)
    n_leaves = phy.n_leaves
    n_aug = phy.n_aug
    n_leaves > 0 || _precision_fit_input_gate("GJL-GATE-PRECISION-FIT-DIM",
        "n_leaves must be positive")
    n_aug >= n_leaves || _precision_fit_input_gate("GJL-GATE-PRECISION-FIT-DIM",
        "n_aug ($(n_aug)) must be >= n_leaves ($(n_leaves))")

    Q = phy.Q
    size(Q) == (n_aug, n_aug) ||
        _precision_fit_input_gate("GJL-GATE-PRECISION-FIT-DIM",
            "Q has size $(size(Q)); expected ($(n_aug), $(n_aug))")
    _precision_fit_validate_csc(Q)
    all(isfinite, nonzeros(Q)) ||
        _precision_fit_input_gate("GJL-GATE-PRECISION-FIT-NONFINITE",
            "Q entries must be finite")

    tip_map = phy.species_aug_id
    length(tip_map) == n_leaves ||
        _precision_fit_input_gate("GJL-GATE-PRECISION-FIT-TIPMAP",
            "species_aug_id length ($(length(tip_map))) must equal n_leaves ($(n_leaves))")
    (all(i -> 1 <= i <= n_aug, tip_map) && length(unique(tip_map)) == n_leaves) ||
        _precision_fit_input_gate("GJL-GATE-PRECISION-FIT-TIPMAP",
            "species_aug_id must be a unique 1-based map into 1:n_aug")

    labels = phy.node_labels
    length(labels) == n_aug ||
        _precision_fit_input_gate("GJL-GATE-PRECISION-FIT-LABEL",
            "node_labels length ($(length(labels))) must equal n_aug ($(n_aug))")
    all(label -> !isempty(strip(label)), labels) ||
        _precision_fit_input_gate("GJL-GATE-PRECISION-FIT-LABEL",
            "node_labels must be non-empty strings")

    isfinite(phy.log_det) ||
        _precision_fit_input_gate("GJL-GATE-PRECISION-FIT-NONFINITE",
            "log_det must be finite")
    isfinite(phy.scale) && phy.scale > 0 ||
        _precision_fit_input_gate("GJL-GATE-PRECISION-FIT-SCALE",
            "scale must be finite and positive metadata")

    # Check the stored sparse matrix itself before any `Symmetric` wrapper.
    # The latter would otherwise select one triangle and hide a malformed
    # payload that could still yield a positive-definite downstream system.
    try
        _symmetric_sparse_admit(Q, "precision Q")
    catch err
        err isa ArgumentError || rethrow()
        _precision_fit_input_gate("GJL-GATE-PRECISION-FIT-SYMMETRY", err.msg)
    end
    factor = try
        cholesky(Symmetric(Q); check = false)
    catch err
        err isa InterruptException && rethrow()
        _precision_fit_input_gate("GJL-GATE-PRECISION-FIT-PD",
            "Q could not be factored as a positive-definite sparse precision")
    end
    issuccess(factor) || _precision_fit_input_gate("GJL-GATE-PRECISION-FIT-PD",
        "Q must be positive definite before augmented likelihood construction")

    recomputed, shipped, abs_diff = try
        precision_logdet_check(phy)
    catch err
        err isa InterruptException && rethrow()
        _precision_fit_input_gate("GJL-GATE-PRECISION-FIT-LOGDET",
            "could not independently verify shipped log_det")
    end
    isfinite(recomputed) && isfinite(shipped) && isfinite(abs_diff) &&
        _precision_logdet_agrees(Q, abs_diff) ||
        _precision_fit_input_gate("GJL-GATE-PRECISION-FIT-LOGDET",
            "shipped log_det ($(shipped)) disagrees with recomputed ($(recomputed)) by $(abs_diff), " *
            "which is more than rounding explains or than the $(_PRECISION_FIT_LOGDET_MAX_TOL) allowed at most")

    # Copy every mutable field.  This preserves the canonical Q and its
    # recorded scale exactly; no second scale multiplication or covariance
    # inversion is permitted in this admission step.
    return PrecisionPhy{Float64}(n_leaves, n_aug,
        SparseMatrixCSC{Float64,Int}(Q), Float64(phy.log_det), Float64(phy.scale),
        copy(tip_map), copy(labels))
end
