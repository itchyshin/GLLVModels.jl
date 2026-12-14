# Block-NA cross-lineage coevolution — the realistic data structure where host
# species measure only host traits and partner species only partner traits.
#
# This is the faithful block-NA companion to fit_coevolution_gaussian (the
# complete-data Kronecker fitter). The observed data is the two diagonal
# trait×species blocks:
#   Y_HH (T_H × n_H)  — host traits for host species,
#   Y_PP (T_P × n_P)  — partner traits for partner species,
# and d = [vec(Y_HH); vec(Y_PP)] is jointly Gaussian with the 2×2 block-of-
# Kroneckers covariance
#   M = [ A_H ⊗ Σ_HH     K_HP ⊗ Γ   ;
#         K_HPᵀ ⊗ Γᵀ   A_P ⊗ Σ_PP ]
# where Σ_T = Λ Λᵀ + σ² I (T×T trait covariance), Σ_HH/Σ_PP/Γ are its host/partner/
# cross blocks, A_H = K*[host,host], A_P = K*[partner,partner], K_HP = K*[host,
# partner]. The coevolution Γ = (Λ Λᵀ)[host_traits, partner_traits] is identified
# from the cross block K_HP ⊗ Γ — i.e. from how host-species host-traits covary
# with partner-species partner-traits across the phylogenetic bridge. (M verified
# to equal the selection of observed cells from the full K* ⊗ Σ_T to 0.)
#
# Smallest slice: a direct cholesky of M (O((T_H n_H + T_P n_P)³)) — exact, fine
# for moderate sizes; a Schur/Woodbury fast path is a perf follow-on. See
# docs/dev-log/2026-06-13-coevolution-kronecker-design.md.

using LinearAlgebra

# The 2×2 block-of-Kroneckers observed covariance.
function _blockna_cov(Σ_T::AbstractMatrix, A_H, A_P, K_HP, T_H::Int, T_P::Int)
    T = T_H + T_P
    Σ_HH = Σ_T[1:T_H, 1:T_H]
    Σ_PP = Σ_T[(T_H + 1):T, (T_H + 1):T]
    Γ = Σ_T[1:T_H, (T_H + 1):T]
    M12 = kron(K_HP, Γ)
    return [kron(A_H, Σ_HH) M12; M12' kron(A_P, Σ_PP)]
end

# params = [vec(Λ) (T*d), log σ]
function _coevolution_blockna_nll(params, d_obs, A_H, A_P, K_HP, T::Int, T_H::Int, T_P::Int, d::Int)
    Λ = reshape(@view(params[1:(T * d)]), T, d)
    σ2 = exp(2 * params[T * d + 1])
    Σ_T = Λ * Λ' + σ2 * I
    M = _blockna_cov(Σ_T, A_H, A_P, K_HP, T_H, T_P)
    chol = cholesky(Symmetric(M))
    dim = length(d_obs)
    return 0.5 * (dim * log(2π) + logdet(chol) + dot(d_obs, chol \ d_obs))
end

# A response block must be complete and finite: this fitter has no mask (the block-NA
# structure is the two blocks themselves). `missing` used to surface as a `MethodError` from
# `convert`, and NaN or Inf as LinearAlgebra's unnamed "matrix contains Infs or NaNs".
function _coevolution_blockna_response(Y::AbstractMatrix, name::AbstractString)
    if Missing <: eltype(Y)
        bad = findall(ismissing, Y)
        isempty(bad) || throw(ArgumentError(
            "fit_coevolution_blockna does not accept `missing` in `$name`: $(length(bad)) " *
            "missing cell(s), first at (row, column) = ($(bad[1][1]), $(bad[1][2])). " *
            "Each block must be complete; drop the species or trait with the missing cell."))
        Y = Matrix{nonmissingtype(eltype(Y))}(Y)
    end
    eltype(Y) <: Real || throw(ArgumentError(
        "fit_coevolution_blockna: `$name` must be a real matrix; got element type $(eltype(Y))."))
    bad = findall(!isfinite, Y)
    isempty(bad) || throw(ArgumentError(
        "fit_coevolution_blockna does not accept NaN or Inf in `$name`: $(length(bad)) " *
        "non-finite cell(s), first at (row, column) = ($(bad[1][1]), $(bad[1][2]))."))
    return Y
end

# The three kernel blocks must be the blocks of one valid species covariance
# K* = [A_H K_HP; K_HPᵀ A_P]. Each diagonal block has to be positive definite (it is solved
# against and Kronecker-multiplied into the observed covariance), and K* has to be positive
# semidefinite: with a cross block that is too large for the two diagonal blocks the model
# covariance is not a covariance, yet the optimiser used to return a `converged` fit by
# keeping the cross-trait block small enough for the Cholesky to go through.
function _coevolution_blockna_check_kernel(A_H::AbstractMatrix, A_P::AbstractMatrix,
                                           K_HP::AbstractMatrix)
    for (name, A) in (("A_H", A_H), ("A_P", A_P), ("K_HP", K_HP))
        (eltype(A) <: Real && all(isfinite, A)) || throw(ArgumentError(
            "fit_coevolution_blockna: `$name` must be a finite real matrix."))
    end
    for (name, A) in (("A_H", A_H), ("A_P", A_P))
        scale = max(maximum(abs, A), 1.0)
        maximum(abs, A .- transpose(A)) <= 1e-8 * scale || throw(ArgumentError(
            "fit_coevolution_blockna: `$name` must be symmetric."))
        emin = eigmin(Symmetric(Matrix{Float64}(A)))
        emin > 0 || throw(ArgumentError(
            "fit_coevolution_blockna: `$name` must be positive definite (min eigenvalue $emin)."))
    end
    Kjoint = Matrix{Float64}([A_H K_HP; transpose(K_HP) A_P])
    ev = eigvals(Symmetric(Kjoint))
    ev[1] >= -1e-8 * max(ev[end], 1.0) || throw(ArgumentError(
        "fit_coevolution_blockna: [A_H K_HP; K_HPᵀ A_P] must be positive semidefinite " *
        "(min eigenvalue $(ev[1])); K_HP is not a cross block of one species kernel with " *
        "A_H and A_P. Take all three blocks from one `make_cross_kernel` result."))
    return nothing
end

"""
    fit_coevolution_blockna(Y_HH, Y_PP, A_H, A_P, K_HP; d, ...) -> NamedTuple

Fit the block-NA cross-lineage coevolution model by maximum likelihood, where
`Y_HH` (`T_H × n_H`) are host traits for host species, `Y_PP` (`T_P × n_P`) are
partner traits for partner species, and `A_H`, `A_P`, `K_HP` are the host/partner/
cross blocks of the species kernel `K* = make_cross_kernel(...)`. Recovers the
coevolution `Γ = (Λ Λᵀ)[1:T_H, (T_H+1):T]` from the realistic data structure where
each lineage measures only its own traits.

Returns a NamedTuple with `Λ` (`T × d`, `T = T_H + T_P`, host block first), `σ`,
`logLik`, `converged`. Slice `Γ` from `Λ Λᵀ`.

`Y_HH` and `Y_PP` must be complete and finite, `1 ≤ d ≤ T`, `A_H` and `A_P` symmetric
positive definite, and `[A_H K_HP; K_HPᵀ A_P]` positive semidefinite; anything else is an
`ArgumentError`.
"""
function fit_coevolution_blockna(Y_HH::AbstractMatrix, Y_PP::AbstractMatrix,
                                 A_H::AbstractMatrix, A_P::AbstractMatrix,
                                 K_HP::AbstractMatrix; d::Integer,
                                 g_tol::Real = 1e-8, iterations::Integer = 1000)
    Y_HH = _coevolution_blockna_response(Y_HH, "Y_HH")
    Y_PP = _coevolution_blockna_response(Y_PP, "Y_PP")
    T_H, n_H = size(Y_HH)
    T_P, n_P = size(Y_PP)
    T = T_H + T_P
    (size(A_H) == (n_H, n_H) && size(A_P) == (n_P, n_P) && size(K_HP) == (n_H, n_P)) ||
        throw(ArgumentError("A_H/A_P/K_HP must be n_H×n_H / n_P×n_P / n_H×n_P."))
    d ≥ 1 || throw(ArgumentError("d must be ≥ 1."))
    d ≤ T || throw(ArgumentError("d must be ≤ T = T_H + T_P = $T."))
    _coevolution_blockna_check_kernel(A_H, A_P, K_HP)

    d_obs = vcat(vec(Y_HH), vec(Y_PP))

    # warm start: block-diagonal trait covariance (cross Γ starts ≈ 0, L-BFGS finds it).
    S_HH = Symmetric((Y_HH * (Symmetric(A_H) \ Y_HH')) ./ n_H)
    S_PP = Symmetric((Y_PP * (Symmetric(A_P) \ Y_PP')) ./ n_P)
    S = zeros(T, T)
    S[1:T_H, 1:T_H] = S_HH
    S[(T_H + 1):T, (T_H + 1):T] = S_PP
    E = eigen(Symmetric(S))
    idx = sortperm(E.values, rev = true)
    σ0 = sqrt(max(Statistics.mean(E.values[idx[min(d + 1, T):end]]), 1e-2))
    Λ0 = E.vectors[:, idx[1:d]] .* sqrt.(max.(E.values[idx[1:d]] .- σ0^2, 1e-2))'

    params0 = vcat(vec(Λ0), log(σ0))
    nll(θ) = _coevolution_blockna_nll(θ, d_obs, A_H, A_P, K_HP, T, T_H, T_P, d)
    res = Optim.optimize(nll, params0, Optim.LBFGS(),
                         Optim.Options(g_tol = g_tol, iterations = iterations);
                         autodiff = :forward)
    θ = Optim.minimizer(res)
    Λ = reshape(θ[1:(T * d)], T, d)
    σ = exp(θ[T * d + 1])
    _ll, _cv, _it = _fit_verdict(res)
    return (Λ = Λ, σ = σ, logLik = _ll, converged = _cv)
end
