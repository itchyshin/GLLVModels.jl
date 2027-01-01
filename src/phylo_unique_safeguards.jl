# Collapsed-at-origin guard for the phylo_unique block (per-trait σ_phy).

const _SIGMA_PHY_COLLAPSE_ABS = 1e-6
const _PHY_UNIQUE_NOPHYLO_LLTOL = 1e-6

# Σ_phy-scaled restart for the EM fitters after a σ_phy origin stall (#1179):
# 0.5 / sqrt(mean(diag(Σ_phy))), or 0.1 when the mean tip variance is not positive
# and finite. Default starts are unchanged. (Comments only: a docstring on these
# internal helpers would trip Documenter's missing_docs check.)
_scaled_sigma_phy_init(Σ_phy::AbstractMatrix) = _scaled_sigma_phy_init(diag(Σ_phy))

# Tip variances read from the tree by a selected inverse, without a dense Σ_phy.
function _scaled_sigma_phy_init(phy::AugmentedPhy{Float64})
    Q_cond, leaf_pos = _phylo_qcond(phy)
    return _scaled_sigma_phy_init(takahashi_diag(cholesky(Symmetric(Q_cond)))[leaf_pos])
end

function _scaled_sigma_phy_init(tip_var::AbstractVector)
    d = mean(tip_var)
    (isfinite(d) && d > 0) || return 0.1
    return 0.5 / sqrt(d)
end

_sigma_phy_collapsed(σ_phy::AbstractVector) =
    isempty(σ_phy) ? false : maximum(abs.(σ_phy)) < _SIGMA_PHY_COLLAPSE_ABS

function _phy_unique_loglik_without_block(y::AbstractMatrix, Λ::AbstractMatrix, σ_eps::Real)
    return gaussian_marginal_loglik(y, Λ, σ_eps)
end

# `true` when every |σ_phy[t]| is below `_SIGMA_PHY_COLLAPSE_ABS` and the marginal
# log-likelihood matches the model with no phylogenetic block (same Λ_B, σ_eps).
function _phy_unique_stalled_at_origin(σ_phy::AbstractVector, logLik::Real,
                                       y::AbstractMatrix, Λ_B::AbstractMatrix, σ_eps::Real)
    _sigma_phy_collapsed(σ_phy) || return false
    ll0 = _phy_unique_loglik_without_block(y, Λ_B, σ_eps)
    return abs(logLik - ll0) ≤ max(_PHY_UNIQUE_NOPHYLO_LLTOL, 1e-8 * max(1.0, abs(ll0)))
end
