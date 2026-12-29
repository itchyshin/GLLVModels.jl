function _replicated_score_coordinates(fit, tier, loading_signs)
    core = fit.fit
    B = _twolevel_sim_factor(core.Λ_B,tier === :unit ? loading_signs : nothing)
    W = _twolevel_sim_factor(core.Λ_W,tier === :unit_obs ? loading_signs : nothing)
    return B, W, core.σ²_B, core.σ²_W
end

function _replicated_scores(Y, groups, means, B, W, vb, vw, tier)
    ΣB = Symmetric(_dense_sigma(B,vb))
    ΣV = Symmetric(_dense_sigma(W,vw))
    FV = cholesky(ΣV)
    factors = Dict(n => cholesky(Symmetric(ΣB+ΣV/n)) for n in unique(length.(groups)))
    between = tier === :unit
    loading = between ? B : W
    result = Matrix{eltype(ΣB)}(undef,between ? length(groups) : size(Y,2),size(loading,2))
    for (g,ids) in pairs(groups)
        factor = factors[length(ids)]
        centered = view(Y,:,ids) .- means
        parent = factor \ vec(mean(centered;dims=2))
        if between
            result[g,:] .= B' * parent
        else
            adjusted = centered .- ΣB*parent
            result[ids,:] .= transpose(W' * (FV \ adjusted))
        end
    end
    return result
end

function _replicated_information(fit, Y, groups, coordinates)
    B, W, vb, vw = coordinates
    latent_vw = vw .- fit.observation_variance
    if any(<=(0),vb) || any(<=(0),latent_vw)
        return (; status=:boundary, factor=nothing)
    end
    p = size(Y,1)
    kb, kw = size(B,2), size(W,2)
    function unpack(theta)
        β = view(theta,1:p)
        lb, var_b, lw, var_w = _twolevel_unpack(view(theta,p+1:length(theta)),p,kb,kw)
        return β, lb, lw, var_b, var_w
    end
    function objective(theta)
        β, lb, lw, var_b, var_w = unpack(theta)
        return -_twolevel_loglik(Y .- β,groups,lb,var_b,lw,var_w .+ fit.observation_variance;
                                profile_mean=false)
    end
    theta = vcat(fit.means,pack_lambda(B),log.(vb),pack_lambda(W),log.(latent_vw))
    H = ForwardDiff.hessian(objective,theta)
    factor = all(isfinite,H) ? cholesky(Symmetric(H);check=false) : nothing
    if factor === nothing || !issuccess(factor)
        return (; status=:curvature, factor=nothing)
    end
    return (; status=:available, factor, theta, unpack)
end

function _replicated_conditional_covariance(Y, groups, tier, coordinates)
    B, W, vb, vw = coordinates
    ΣB = Symmetric(_dense_sigma(B,vb))
    ΣV = Symmetric(_dense_sigma(W,vw))
    between = tier === :unit
    loading = between ? B : W
    k = size(loading,2)
    nlevels = between ? length(groups) : size(Y,2)
    cov = Array{Float64}(undef,k,k,nlevels)
    identity = Matrix{Float64}(I,k,k)
    within_precision = between ? nothing : cholesky(ΣV) \ W
    blocks = Dict{Int,Matrix{Float64}}()
    for (g,ids) in pairs(groups)
        n = length(ids)
        block = get!(blocks,n) do
            F = cholesky(Symmetric(ΣB+ΣV/n))
            precision = F \ loading
            if !between
                # The diagonal of the marginal precision blends group
                # contrasts with the precision of the group average.
                precision = (1-1/n).*within_precision .+ precision./n^2
            end
            Matrix(Symmetric(identity - loading' * precision))
        end
        for i in (between ? (g,) : ids)
            cov[:,:,i] = block
        end
    end
    return cov
end

function _replicated_score_covariance(fit, ord; parm_uncertainty=true)
    cov = _replicated_conditional_covariance(ord.Y,ord.groups,ord.tier,ord.coordinates)
    parm_uncertainty || return cov
    info = _replicated_information(fit,ord.Y,ord.groups,ord.coordinates)
    if info.status !== :available
        if info.status === :boundary
            @warn "The fitted unique-variance boundary prevents a latent-score Wald report."
        else
            @warn "Positive-definite marginal information is unavailable for latent-score standard errors."
        end
        return fill!(cov,NaN)
    end
    function modes(theta)
        β, B, W, vb, vw = info.unpack(theta)
        return vec(_replicated_scores(ord.Y,ord.groups,β,B,W,vb,vw .+ fit.observation_variance,ord.tier))
    end
    J = ForwardDiff.jacobian(modes,info.theta)
    # Whiten once on the full parameter dimension, then retain only
    # covariance blocks for individual fitted units or records.
    whitened = info.factor.L \ transpose(J)
    n = size(cov,3)
    for i in axes(cov,3)
        block = view(whitened,:,i:n:size(J,1))
        cov[:,:,i] .+= Symmetric(block' * block)
    end
    if any(v -> !isfinite(v),cov) ||
       any(i -> any(<(-sqrt(eps(Float64))),diag(view(cov,:,:,i))),axes(cov,3))
        @warn "Latent-score marginal variance is unavailable at the fitted parameters."
        return fill!(cov,NaN)
    end
    for i in axes(cov,3), j in axes(cov,1)
        cov[j,j,i] = max(cov[j,j,i],0.0)
    end
    return cov
end

function _replicated_score_tier(level)
    tier = _sigma_tier(level)
    tier in ("unit","unit_obs") || throw(ArgumentError("Use level = :unit or :unit_obs."))
    return Symbol(tier)
end

function _replicated_ordination(fit, level, format, component, level_order, loading_signs)
    p = _replicated_score_tier(level)
    component = _sigma_choice(component,"component",("total","innovation","mean"))
    format in (:matrix,:native) || throw(ArgumentError("Use format = :native or :matrix."))
    Y, units, groups, _ = _twolevel_formula_cells(
        fit.frame,fit.measured_key,fit.unit_key,fit.record_key,fit.response_key,fit.response_names)
    fitted_labels = p === :unit ? [units[first(idx)] for idx in groups] : sort(unique(fit.frame[fit.record_key]))
    positions, _ = _twolevel_sim_order(fitted_labels,level_order,:level_order)
    order = invperm(positions)
    coordinates = _replicated_score_coordinates(fit,p,loading_signs)
    B, W, vb, vw = coordinates
    Λ = p === :unit ? B : W
    score = component == "mean" ? zeros(length(order),size(Λ,2)) :
        _replicated_scores(Y,groups,fit.means,B,W,vb,vw,p)[order,:]
    axes_names = Tuple("LV$j" for j in axes(Λ,2))
    row_id = _known_scale_dep_unit_key.(fitted_labels[order])
    return (; score, Λ, row_id, axes_names, Y, groups, order, tier=p, coordinates)
end

function _replicated_score_matrix(values, labels, axes_names, format)
    format === :native && return values
    allunique(labels) || throw(ArgumentError("Fitted labels must be distinct as strings."))
    return _GaussianNamedMatrix(values,labels,axes_names)
end

"""
    extract_ordination(fit::_FormulaTwoLevelFit; level=:unit, component=:total,
                       format=:matrix, level_order=nothing, loading_signs=nothing)

Return standardized latent scores and fitted loadings at the selected
unit or observation-record tier. Use `level_order` to supply the reference
factor levels and `loading_signs` to align its signed axes. Each tier has
zero predictor-informed mean scores in the replicated intercept model.
"""
function extract_ordination(fit::_FormulaTwoLevelFit; level=:unit,component=:total,
                            format=:matrix,level_order=nothing,loading_signs=nothing)
    ord = _replicated_ordination(fit,level,format,component,level_order,loading_signs)
    scores = _replicated_score_matrix(ord.score,ord.row_id,ord.axes_names,format)
    loadings = _replicated_score_matrix(ord.Λ,fit.response_names,ord.axes_names,format)
    return (; scores, loadings, ord.row_id)
end

"""
    extract_latent_scores(fit::_FormulaTwoLevelFit; level=:unit, format=:native, kwargs...)

Return the latent innovation scores at the selected tier. Use
`format = :matrix` for row and axis labels.
"""
extract_latent_scores(fit::_FormulaTwoLevelFit;format=:native,kwargs...) =
    extract_ordination(fit;format,component=:innovation,kwargs...).scores

function _replicated_rotation(ord, method)
    return _rotate_loading_axes(ord.Λ,ord.score;method=Symbol(method),
                                order_axes=method != "none",
                                sign_anchor=method == "none" ? :none : :auto,
                                anchor_traits=nothing)
end

"""
    getLV(fit::_FormulaTwoLevelFit; level=:unit, rotate=:none, se=false,
          format=:matrix, level_order=nothing, loading_signs=nothing)

Return fitted latent scores, optionally rotated by varimax or promax.
Use `se = true` with unrotated scores to include marginal Wald standard
errors. These include parameter uncertainty from the fitted likelihood
as well as conditional score variance. At a binding unique variance
or unavailable curvature, the standard errors are reported as `NaN`.
"""
function getLV(fit::_FormulaTwoLevelFit;level=:unit,rotate=:none,se::Bool=false,
               format=:matrix,level_order=nothing,loading_signs=nothing)
    method = _sigma_choice(rotate,"rotate",("none","varimax","promax"))
    se && method != "none" && throw(ArgumentError("Use rotate = :none for score standard errors."))
    ord = _replicated_ordination(fit,level,format,:total,level_order,loading_signs)
    score = method == "none" ? ord.score : _replicated_rotation(ord,method).scores
    scores = _replicated_score_matrix(score,ord.row_id,ord.axes_names,format)
    se || return scores
    sd = _gaussian_ou_se(_replicated_score_covariance(fit,ord))[ord.order,:]
    return (; scores, se=_replicated_score_matrix(sd,ord.row_id,ord.axes_names,format))
end

"""
    getLoadings(fit::_FormulaTwoLevelFit; level=:unit, rotate=:none,
                format=:matrix, loading_signs=nothing)

Return response-by-axis loadings at the selected tier. Varimax and
promax use the same axis order and orientation as `getLV`.
"""
function getLoadings(fit::_FormulaTwoLevelFit;level=:unit,rotate=:none,
                     format=:matrix,loading_signs=nothing)
    method = _sigma_choice(rotate,"rotate",("none","varimax","promax"))
    format in (:matrix,:native) || throw(ArgumentError("Use format = :native or :matrix."))
    tier = _replicated_score_tier(level)
    raw = tier === :unit ? fit.fit.Λ_B : fit.fit.Λ_W
    Λ = _twolevel_sim_factor(raw,loading_signs)
    axes_names = Tuple("LV$j" for j in axes(Λ,2))
    ord = (; Λ, score=zeros(0,size(Λ,2)))
    loadings = method == "none" ? Λ : _replicated_rotation(ord,method).Lambda
    return _replicated_score_matrix(loadings,fit.response_names,axes_names,format)
end

"""
    extract_loadings(fit::_FormulaTwoLevelFit; kwargs...)

Return the same labeled loadings as `getLoadings`.
"""
extract_loadings(fit::_FormulaTwoLevelFit;kwargs...) = getLoadings(fit;kwargs...)


"""
    ordination_uncertainty(fit::_FormulaTwoLevelFit; level=:unit,
                          parm_uncertainty=true, level_order=nothing,
                          loading_signs=nothing, format=:native)

Return labeled latent scores, Wald standard errors, and one full
axis-by-axis covariance block per fitted unit or observation record.
Set `parm_uncertainty = false` for conditional covariance at the fitted
parameters. Marginal covariance requires usable fitted curvature.
Set `format = :text` to display the selected tier, covariance mode,
array dimensions and any unavailable covariance entries.
"""
function ordination_uncertainty(fit::_FormulaTwoLevelFit; level=:unit,
                                parm_uncertainty::Bool=true,level_order=nothing,
                                loading_signs=nothing,format=:native)
    layout = _sigma_choice(format,"format",("native","text"))
    ord = _replicated_ordination(fit,level,:matrix,:total,level_order,loading_signs)
    cov = _replicated_score_covariance(fit,ord;parm_uncertainty)[:,:,ord.order]
    labels = ord.row_id
    scores = _replicated_score_matrix(ord.score,labels,ord.axes_names,:matrix)
    se = _replicated_score_matrix(_gaussian_ou_se(cov),labels,ord.axes_names,:matrix)
    result = (; scores,se,cov,level=String(ord.tier))
    return layout == "text" ? sprint(_show_ordination_uncertainty, result, parm_uncertainty) : result
end

function _show_ordination_uncertainty(io::IO, result, parm_uncertainty)
    n, k = size(result.scores)
    count_label = result.level == "unit" ? (n == 1 ? "unit" : "units") :
                                          (n == 1 ? "observation record" : "observation records")
    axes_label = k == 1 ? "axis" : "axes"
    println(io, "GLLVModels ordination score uncertainty")
    println(io, "  Level ", result.level, ", ", n, " ", count_label, ", ", k, " latent ", axes_label)
    if parm_uncertainty
        println(io, "  Score covariance includes fitted-parameter uncertainty.")
    else
        println(io, "  Score covariance holds the fitted parameters fixed.")
    end
    println(io, "  Unrotated latent axes in the selected sign orientation.")
    if !all(isfinite, result.cov)
        println(io, "  Nonfinite covariance entries are unavailable.")
    end
    println(io, "  scores and se are ", n, " × ", k, " matrices.")
    print(io, "  cov is a ", k, " × ", k, " × ", n, " array.")
end
