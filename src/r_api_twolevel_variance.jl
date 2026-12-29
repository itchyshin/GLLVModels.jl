function _replicated_variance_components(fit)
    core = fit.fit
    return (shared_unit=vec(sum(abs2,core.Λ_B;dims=2)),
            unique_unit=core.σ²_B,
            shared_unit_obs=vec(sum(abs2,core.Λ_W;dims=2)),
            unique_unit_obs=core.σ²_W .- fit.observation_variance,
            residual=fill(fit.observation_variance,length(fit.response_names)))
end

"""
    VP(fit::_FormulaTwoLevelFit)

Return the fitted variance shares by response. The two covariance tiers
each have a shared and a unique component. A supplied observation
variance appears separately in `residual`.
"""
function VP(fit::_FormulaTwoLevelFit)
    v = _replicated_variance_components(fit)
    columns = ["rr_B"=>v.shared_unit,"diag_B"=>v.unique_unit,
               "rr_W"=>v.shared_unit_obs,"diag_W"=>v.unique_unit_obs]
    fit.observation_variance > 0 && push!(columns,"residual"=>v.residual)
    labels = fit.response_names
    result = _variance_share_matrix(length(labels),columns)
    return _GaussianNamedMatrix(result,copy(labels),Tuple(first.(columns)))
end

"""
    extract_proportions(fit::_FormulaTwoLevelFit; link_residual=:auto, format=:long)

Report the fitted Gaussian variance shares as a long or wide table.
Both formats use the same total variance as `VP`, including any
supplied observation variance. Components with zero variance for
every response are omitted from the proportions table.
"""
function extract_proportions(fit::_FormulaTwoLevelFit;link_residual=:auto,format=:long)
    _sigma_choice(link_residual,"link_residual",("auto","none"))
    layout = _sigma_choice(format,"format",("long","wide"))
    v = _replicated_variance_components(fit)
    names = filter(k -> any(>(0),v[k]),keys(v))
    labels = fit.response_names
    total = sum(v)
    shares = map(k -> v[k] ./ total,names)
    if layout == "wide"
        return (;trait=copy(labels),NamedTuple{names}(shares)...,total_variance=total)
    end
    return (; trait=repeat(labels,length(names)),
            component=repeat(collect(string.(names));inner=length(labels)),
            variance=vcat(map(k -> v[k],names)...),
            proportion=vcat(shares...))
end

"""
    extract_residual_split(fit::_FormulaTwoLevelFit)

Report the link-implied and cell-level diagonal variances. The Gaussian
link contributes zero and the fitted within-record unique diagonal is
the cell-level component.
"""
function extract_residual_split(fit::_FormulaTwoLevelFit)
    labels = fit.response_names
    unique = fit.fit.σ²_W .- fit.observation_variance
    return _residual_split_table(labels,zeros(length(labels)),unique)
end

"""
    extract_Omega(fit::_FormulaTwoLevelFit; tiers=nothing, link_residual=:auto)

Sum the selected fitted latent covariance tiers. With the automatic
link rule, attach the observation-level diagonal report separately.
A supplied Gaussian observation variance is available through `VP`.
"""
function extract_Omega(fit::_FormulaTwoLevelFit;tiers=nothing,link_residual=:auto)
    labels = fit.response_names
    within = fit.fit.Σ_W - fit.observation_variance*I
    unique = fit.fit.σ²_W .- fit.observation_variance
    return _omega_report(fit.fit.Σ_B,labels,false,()->zeros(length(labels));tiers,link_residual,
                         within_covariance=within,observation_variance=unique)
end

function _replicated_variance_wald(fit, log_odds; level, unavailable_is_error)
    isfinite(level) && 0 < level < 1 || throw(ArgumentError("The confidence level must be between zero and one."))
    Y, _, groups, _ = _twolevel_formula_cells(fit.frame,fit.measured_key,fit.unit_key,
                                              fit.record_key,fit.response_key,fit.response_names)
    info = _replicated_information(fit,Y,groups,_replicated_score_coordinates(fit,:unit,nothing))
    n = length(fit.response_names)
    if info.status !== :available
        unavailable_is_error && throw(ArgumentError("Wald repeatability is unavailable at the fitted variance or curvature boundary."))
        return fill(NaN,n),fill(NaN,n)
    end
    function target(theta)
        _, B, W, vb, vw = info.unpack(theta)
        return log_odds(vec(sum(abs2,B;dims=2)),vec(sum(abs2,W;dims=2)),vb,vw)
    end
    η = target(info.theta)
    J = ForwardDiff.jacobian(target,info.theta)
    z = quantile(Normal(),0.5+level/2)
    se_factor = info.factor.L \ transpose(J)
    spread = z .* vec(sqrt.(sum(abs2,se_factor;dims=1)))
    inverse(x) = inv(1+exp(-x))
    return [isfinite(e) && isfinite(s) ? inverse(e-s) : NaN for (e,s) in zip(η,spread)],
           [isfinite(e) && isfinite(s) ? inverse(e+s) : NaN for (e,s) in zip(η,spread)]
end

"""
    extract_communality(fit::_FormulaTwoLevelFit; level=:unit, link_residual=:auto,
                        ci=false, conf_level=0.95, method=:wald)

Report the share of the selected latent tier variance explained by
shared loadings. Request `ci=true` for log-odds Wald intervals.
"""
function extract_communality(fit::_FormulaTwoLevelFit;level=:unit,link_residual=:auto,
                             ci::Bool=false,conf_level::Real=0.95,method=:wald)
    _sigma_choice(link_residual,"link_residual",("auto","none"))
    kind = _sigma_choice(method,"method",("wald","profile","bootstrap"))
    tier = _sigma_tier(level)
    tier == "phy" && return nothing
    tier in ("unit","unit_obs") || throw(ArgumentError("Use level = :unit or :unit_obs."))
    v = _replicated_variance_components(fit)
    shared = tier == "unit" ? v.shared_unit : v.shared_unit_obs
    unique = tier == "unit" ? v.unique_unit : v.unique_unit_obs
    est = _safe_ratio.(shared,shared .+ unique)
    labels = fit.response_names
    ci || return _GaussianNamedVector(est,copy(labels))
    kind == "wald" || throw(ArgumentError("This replicated communality report supports method = :wald."))
    log_odds(b,w,vb,vw) = tier == "unit" ? log.(b) .- log.(vb) : log.(w) .- log.(vw)
    lo, hi = _replicated_variance_wald(fit,log_odds;level=conf_level,unavailable_is_error=false)
    return [(trait=labels[i],tier,c2=est[i],lower=lo[i],upper=hi[i],method="wald") for i in eachindex(est)]
end

"""
    extract_ICC_site(fit::_FormulaTwoLevelFit; link_residual=:auto)

Return the share of latent variance belonging to the between-unit tier.
A supplied observation-error variance enters `VP` separately and does
not enter this latent repeatability ratio.
"""
function extract_ICC_site(fit::_FormulaTwoLevelFit;link_residual=:auto)
    _sigma_choice(link_residual,"link_residual",("auto","none"))
    b = diag(fit.fit.Σ_B)
    w = diag(fit.fit.Σ_W) .- fit.observation_variance
    return _GaussianNamedVector(_safe_ratio.(b,b .+ w),copy(fit.response_names))
end

"""
    extract_repeatability(fit::_FormulaTwoLevelFit; level=0.95, method=:wald)

Return the latent repeatability share and log-odds Wald intervals using
the fitted marginal parameter covariance. This route supports Wald
intervals on interior fits with positive-definite curvature.
"""
function extract_repeatability(fit::_FormulaTwoLevelFit;level::Real=0.95,method=:wald)
    kind = _sigma_choice(method,"method",("wald","profile","bootstrap"))
    kind == "wald" || throw(ArgumentError("This replicated Gaussian report supports method = :wald."))
    est = extract_ICC_site(fit)
    all(x -> 0 < x < 1,est) || throw(ArgumentError("Wald repeatability requires positive variance at both latent tiers."))
    log_odds(b,w,vb,vw) = log.(b .+ vb) .- log.(w .+ vw)
    lo, hi = _replicated_variance_wald(fit,log_odds;level,unavailable_is_error=true)
    return [(trait=fit.response_names[i],R=est[i],lower=lo[i],upper=hi[i],method="wald") for i in eachindex(est)]
end
