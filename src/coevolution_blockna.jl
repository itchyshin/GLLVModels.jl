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
# Each trait has a free mean (μ_t, T of them; host traits are observed on host
# species, partner traits on partner species). They are estimated by GLS under M
# and profiled out of the likelihood: for given Σ_T, μ̂ = (Xᵀ M⁻¹ X)⁻¹ Xᵀ M⁻¹ d with
# X the 0/1 design that repeats μ_t over the species where trait t is observed,
# and the likelihood is evaluated at d − X μ̂ (maximum likelihood, not REML).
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

# 0/1 design mapping the T trait means onto d = [vec(Y_HH); vec(Y_PP)] (column-major,
# traits fastest within a species).
function _blockna_mean_design(T_H::Int, T_P::Int, n_H::Int, n_P::Int)
    X = zeros(T_H * n_H + T_P * n_P, T_H + T_P)
    X[1:(T_H * n_H), 1:T_H] = kron(ones(n_H), Matrix{Float64}(I, T_H, T_H))
    X[(T_H * n_H + 1):end, (T_H + 1):(T_H + T_P)] = kron(ones(n_P), Matrix{Float64}(I, T_P, T_P))
    return X
end

# Profile negative log-likelihood (GLS mean profiled out) and the GLS mean.
function _coevolution_blockna_profile(Λ, σ2, d_obs, A_H, A_P, K_HP, T_H::Int, T_P::Int)
    Σ_T = Λ * Λ' + σ2 * I
    M = _blockna_cov(Σ_T, A_H, A_P, K_HP, T_H, T_P)
    # Infeasible trial point (σ² underflowed to 0, or a line-search step sent Λ to
    # Inf): +Inf so the line search backs off, not a raw PosDefException.
    chol = cholesky(Symmetric(M); check = false)
    issuccess(chol) || return convert(eltype(Λ), Inf), fill(convert(eltype(Λ), NaN), T_H + T_P)
    dim = length(d_obs)
    X = _blockna_mean_design(T_H, T_P, size(A_H, 1), size(A_P, 1))
    μ = (X' * (chol \ X)) \ (X' * (chol \ d_obs))
    r = d_obs - X * μ
    return 0.5 * (dim * log(2π) + logdet(chol) + dot(r, chol \ r)), μ
end

# params = [vec(Λ) (T*d), log σ]
_coevolution_blockna_nll(params, d_obs, A_H, A_P, K_HP, T::Int, T_H::Int, T_P::Int, d::Int) =
    first(_coevolution_blockna_profile(reshape(@view(params[1:(T * d)]), T, d),
                                       exp(2 * params[T * d + 1]), d_obs, A_H, A_P, K_HP, T_H, T_P))

# A response block must be complete and finite: this fitter has no mask (the block-NA
# structure is the two blocks themselves). `missing` used to surface as a `MethodError` from
# `convert`, and NaN or Inf as LinearAlgebra's unnamed "matrix contains Infs or NaNs".
function _coevolution_blockna_response(Y::AbstractMatrix, name::AbstractString)
    bad = findall(ismissing, Y)
    isempty(bad) || throw(ArgumentError(
        "fit_coevolution_blockna does not accept `missing` in `$name`: $(length(bad)) " *
        "missing cell(s), first at (row, column) = ($(bad[1][1]), $(bad[1][2])). " *
        "Each block must be complete; drop the species or trait with the missing cell."))
    bad = findall(y -> !(y isa Real && isfinite(y)), Y)
    isempty(bad) || throw(ArgumentError(
        "fit_coevolution_blockna: every cell of `$name` must be a finite number; $(length(bad)) " *
        "cell(s) are not, first $(Y[bad[1]]) at (row, column) = ($(bad[1][1]), $(bad[1][2]))."))
    return Missing <: eltype(Y) ? Matrix{nonmissingtype(eltype(Y))}(Y) : Y
end

# Finite and, unless `symmetric = false`, symmetric. The fitters read the upper triangle only,
# so a matrix whose two triangles disagree would have half of it ignored. The tolerance (1e-3
# of the largest entry) is for rounding: the inverse of a precision matrix computed in Float32
# differs from its transpose by up to about 3e-5 and fits normally.
function _coevolution_check_kernel_entries(A::AbstractMatrix, name::AbstractString,
        caller::AbstractString; symmetric::Bool = true)
    all(a -> a isa Real && isfinite(a), A) || throw(ArgumentError(
        "$caller: every entry of `$name` must be a finite number."))
    symmetric || return nothing
    amax = maximum(abs, A; init = 0.0)
    maximum(abs, A .- transpose(A); init = 0.0) <= 1e-3 * amax || throw(ArgumentError(
        "$caller: `$name` must be symmetric."))
    return nothing
end

# The three kernel blocks must be the blocks of one species covariance
# K* = [A_H K_HP; K_HPᵀ A_P]. With a cross block that is too large for the two diagonal blocks
# (say, multiplied by 3) no such covariance exists, yet the fit could come back with
# `converged = true`. Only a clear violation is refused: a smallest eigenvalue below
# -5e-3 times the largest. A kernel built with |rho| = 1 is singular, so rounding it to 6, 4
# or 2 decimals makes that eigenvalue slightly negative (to about -3.5e-3 relative, 14
# species), and such kernels can fit normally.
function _coevolution_blockna_check_kernel(A_H::AbstractMatrix, A_P::AbstractMatrix,
                                           K_HP::AbstractMatrix)
    caller = "fit_coevolution_blockna"
    _coevolution_check_kernel_entries(A_H, "A_H", caller)
    _coevolution_check_kernel_entries(A_P, "A_P", caller)
    _coevolution_check_kernel_entries(K_HP, "K_HP", caller; symmetric = false)
    ev = eigvals(Symmetric(Matrix{Float64}([A_H K_HP; transpose(K_HP) A_P])))
    ev[1] >= -5e-3 * ev[end] || throw(ArgumentError(
        "$caller: `A_H`, `A_P` and `K_HP` are not blocks of one species covariance: " *
        "[A_H K_HP; K_HPᵀ A_P] has eigenvalues from $(ev[1]) to $(ev[end]), and none may be " *
        "negative. Take all three blocks from one `make_cross_kernel` result."))
    return nothing
end

"""
    fit_coevolution_blockna(Y_HH, Y_PP, A_H, A_P, K_HP; d, ...) -> NamedTuple

Fit the block-NA cross-lineage coevolution model by maximum likelihood, with one
free mean per trait (estimated by generalised least squares and profiled out of
the likelihood, so the data need not be centred), where
`Y_HH` (`T_H × n_H`) are host traits for host species, `Y_PP` (`T_P × n_P`) are
partner traits for partner species, and `A_H`, `A_P`, `K_HP` are the host/partner/
cross blocks of the species kernel `K* = make_cross_kernel(...)`. Recovers the
coevolution `Γ = (Λ Λᵀ)[1:T_H, (T_H+1):T]` from the realistic data structure where
each lineage measures only its own traits.

Returns a NamedTuple with `Λ` (`T × d`, `T = T_H + T_P`, host block first), `σ` (zero to
rounding when the likelihood is highest with no residual variance),
`logLik`, `converged`, and `mu` (the length-`T` GLS trait means, host block first).
`logLik` is the maximum-likelihood value with `μ` profiled out (not REML). The `T`
means are not counted by any parameter count here (this fit reports none). Slice
`Γ` from `Λ Λᵀ`.

`Y_HH` and `Y_PP` must be complete and finite, `1 ≤ d ≤ T`, and the kernel blocks finite,
with `A_H` and `A_P` symmetric and `[A_H K_HP; K_HPᵀ A_P]` a covariance matrix (no clearly
negative eigenvalue; rounding is allowed for). Anything else is an `ArgumentError`.
"""
function fit_coevolution_blockna(Y_HH::AbstractMatrix, Y_PP::AbstractMatrix,
                                 A_H::AbstractMatrix, A_P::AbstractMatrix,
                                 K_HP::AbstractMatrix; d::Integer,
                                 g_tol::Real = 1e-8, iterations::Integer = 1000)
    _refuse_na_response("fit_coevolution_blockna", Y_HH; nan = true)
    _refuse_na_response("fit_coevolution_blockna", Y_PP; nan = true)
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

    # warm start: block-diagonal trait covariance (cross Γ starts ≈ 0, L-BFGS finds it),
    # from the data centred at the within-block GLS means (the fit profiles the means).
    wH = Symmetric(A_H) \ ones(n_H); wP = Symmetric(A_P) \ ones(n_P)
    C_HH = Y_HH .- (Y_HH * wH) ./ sum(wH)
    C_PP = Y_PP .- (Y_PP * wP) ./ sum(wP)
    S_HH = Symmetric((C_HH * (Symmetric(A_H) \ C_HH')) ./ n_H)
    S_PP = Symmetric((C_PP * (Symmetric(A_P) \ C_PP')) ./ n_P)
    # Fit in units where the kernel-whitened trait variances average 1. The start
    # floors (1e-2) and `g_tol` are absolute, so on the raw scale the start and the
    # stopping rule depended on the units of the responses and on the scale of the
    # kernel blocks (1e-4 × Y, or 1e5 × Y, ended in a PosDefException from the line
    # search). The model is exactly equivariant (Y → cY gives μ → cμ, Λ → cΛ, σ → cσ,
    # logLik → logLik − N log c with N the number of observed cells), so the
    # estimates are mapped back below. The scale is that of the centred blocks. Blocks
    # that are constant within every trait leave only rounding error after centring,
    # hence the relative guard.
    s2_raw = (dot(Y_HH', Symmetric(A_H) \ Y_HH') / n_H + dot(Y_PP', Symmetric(A_P) \ Y_PP') / n_P) / T
    s2 = (tr(S_HH) + tr(S_PP)) / T
    (isfinite(s2) && s2 > (1e3 * eps())^2 * s2_raw) || throw(ArgumentError(
        "fit_coevolution_blockna: the responses have no variation around their trait means " *
        "to fit (kernel-whitened mean square $s2); such blocks have an unbounded likelihood."))
    s = sqrt(s2)
    d_std = d_obs ./ s
    S = zeros(T, T)
    S[1:T_H, 1:T_H] = S_HH ./ s2
    S[(T_H + 1):T, (T_H + 1):T] = S_PP ./ s2
    E = eigen(Symmetric(S))
    idx = sortperm(E.values, rev = true)
    σ0 = sqrt(max(Statistics.mean(E.values[idx[min(d + 1, T):end]]), 1e-2))
    Λ0 = E.vectors[:, idx[1:d]] .* sqrt.(max.(E.values[idx[1:d]] .- σ0^2, 1e-2))'

    # Optimise over σ itself (the likelihood depends on σ², so its sign is free), not
    # log σ. With d ≥ max(T_H, T_P) the maximum is often at σ = 0 (a Heywood case): in
    # log σ that is a flat ridge running to -Inf, where L-BFGS took hundreds of iterations
    # and `converged` was a matter of rounding; in σ it is an ordinary quadratic minimum.
    params0 = vcat(vec(Λ0), σ0)
    profile(θ, dv) = _coevolution_blockna_profile(reshape(@view(θ[1:(T * d)]), T, d),
                                                  θ[T * d + 1]^2, dv, A_H, A_P, K_HP, T_H, T_P)
    nll(θ) = first(profile(θ, d_std))
    res = Optim.optimize(nll, params0, Optim.LBFGS(),
                         Optim.Options(g_tol = g_tol, iterations = iterations);
                         autodiff = :forward)
    θ = Optim.minimizer(res)
    Λ = s .* reshape(θ[1:(T * d)], T, d)
    σ = s * abs(θ[T * d + 1])
    _ll, _cv, _it = _fit_verdict(res)
    # μ̂ depends on M only up to a constant factor, so `θ` (standardised units) with the
    # raw `d_obs` gives the means in the units of the responses as supplied.
    μ = last(profile(θ, d_obs))
    return (Λ = Λ, σ = σ, logLik = _ll - length(d_obs) * log(s), converged = _cv, mu = μ)
end
