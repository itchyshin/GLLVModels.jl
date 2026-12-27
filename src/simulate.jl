# For Q = (U P)' (U P), a solve against standard normals has covariance Q^-1
# in the original node order. CHOLMOD's UP factor carries the permutation.
_simulate_precision_fields(factor, rng::AbstractRNG, n_nodes::Integer, n_fields::Integer) =
    factor.UP \ randn(rng, n_nodes, n_fields)
