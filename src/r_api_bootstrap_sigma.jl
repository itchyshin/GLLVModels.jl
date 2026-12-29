function _wide_rank_one_bootstrap_draws(fit::WideGaussianFit{GllvmFit}, rng, nsim, seed)
    response_count, unit_count = size(fit.responses)
    loading = fit.fit.pars.Λ
    sd = fit.fit.pars.σ_eps
    mean = _fitted_mean(fit.fit, fit.responses, fit.design)
    stream = seed === nothing ? nothing : _RUniformStream(seed)
    normal() = stream === nothing ? randn(rng) : _r_normal!(stream)
    unit_index = invperm(sortperm(fit.units))
    draws = Vector{Matrix{Float64}}(undef, nsim)
    for i in eachindex(draws)
        scores = [normal() for _ in 1:1, _ in 1:unit_count]
        errors = [normal() for _ in 1:response_count, _ in 1:unit_count]
        draws[i] = mean + loading * scores[:, unit_index] + sd .* errors
    end
    return draws
end

"""
    bootstrap_Sigma(fit::WideGaussianFit{GllvmFit}; rule = :native, kwargs...)

Bootstrap the covariance of a fitted wide Gaussian model. The default
uses the native covariance table and the training grid stored by
`gllvm`.

Set `rule = :gllvmtmb` on a complete rank-one Gaussian fit with
`unique = false` and numeric unit labels to request the paired R report.
On this route, use `level = :unit` and select `:Sigma`, `:R` or
`:communality` in `what`. Supply `keep_draws = true` to retain each
replicate's summaries. A supplied seed follows the R order of latent
and observation draws. The unit covariance excludes observation error.
"""
function bootstrap_Sigma(fit::WideGaussianFit{GllvmFit}; rule=:native, seed=nothing, kwargs...)
    if rule === :native
        return bootstrap_Sigma(fit.fit; y=fit.responses, X=fit.design, seed=something(seed, 0), kwargs...)
    end
    rule === :gllvmtmb || throw(ArgumentError("Use rule = :native or :gllvmtmb."))
    all(k -> k in (:n_boot, :level, :what, :conf, :n_cores, :progress, :keep_draws, :link_residual),
        keys(kwargs)) || throw(ArgumentError("Use ordinary covariance bootstrap keywords with the R rule."))
    model = fit.fit.model
    model.K == 1 && model.K_W == 0 && model.K_phy == 0 &&
        !model.has_diag && !model.has_phy_unique && !_has_lv_predictor(fit.fit) ||
        throw(ArgumentError("The R covariance bootstrap currently requires one independent latent axis with unique = false."))
    all(!ismissing, fit.responses) && all(u -> u isa Real && isfinite(u), fit.units) ||
        throw(ArgumentError("The R covariance bootstrap currently uses complete data and numeric unit labels."))
    rseed = _coefficient_seed(seed)
    draws = (rng, nsim) -> _wide_rank_one_bootstrap_draws(fit, rng, nsim, rseed)
    return bootstrap_Sigma_r(fit.fit; y=fit.responses, X=fit.design,
                             _simulate=draws, kwargs...)
end
