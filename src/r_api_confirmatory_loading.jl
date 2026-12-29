function _zero_mean_loading_term(formula)
    Meta.isexpr(formula, :call, 3) && first(formula.args) === :~ || return nothing
    terms = _flatten_plus(formula.args[3])
    length(terms) == 2 || return nothing
    term = terms[1] === 0 ? terms[2] : terms[2] === 0 ? terms[1] : nothing
    return _is_gaussian_unit_covariance_term(term, :latent) ? term : nothing
end

function _fit_zero_mean_loading_formula(formula, data; unit, response, trait=nothing,
                                        lambda_constraint=nothing, se::Bool=true, kwargs...)
    term = _zero_mean_loading_term(formula)
    term === nothing &&
        throw(ArgumentError("Use zero fixed means and one latent(...) term for this Gaussian formula."))
    all(key -> key in (:iterations, :x_tol, :f_tol, :g_tol), keys(kwargs)) ||
        throw(ArgumentError("Use fitting controls iterations, x_tol, f_tol, or g_tol."))
    lhs = formula.args[2]
    wide = Meta.isexpr(lhs, :call) && first(lhs.args) in (:responses, :traits)
    if wide
        response === nothing && trait === nothing ||
            throw(ArgumentError("Select wide responses in responses(...)."))
        specs, group, rank, unique = _wide_latent_terms(Expr(:call, :~, lhs, Expr(:call, :+, 1, term)), Normal())
        response_columns = [spec.label for spec in specs]
        columns, units = _wide_response_columns(data, response_columns, group, something(unit, group))
        Y = _wide_gaussian_responses(columns)
        labels = string.(response_columns)
    else
        lhs isa Symbol || throw(ArgumentError("Use the measured column on the left of the formula."))
        columns = Tables.columntable(data)
        label = _long_column_selector(response, trait === nothing ? nothing : Symbol(trait),
                                      haskey(columns, :response) ? :response : :trait,
                                      :response, :trait)
        args = copy(term.args)
        bars = findall(arg -> Meta.isexpr(arg, :call, 3) && first(arg.args) === :|, args)
        length(bars) == 1 || throw(ArgumentError("Supply one latent grouping formula."))
        position = only(bars)
        bar = args[position]
        bar.args[2] == Expr(:call, :+, 0, label) && bar.args[3] isa Symbol ||
            throw(ArgumentError("Use latent(0 + response | unit, unique = false) for long data."))
        group = bar.args[3]
        allunique((lhs,label,group)) ||
            throw(ArgumentError("Use distinct value, response, and unit columns."))
        unit === nothing || Symbol(unit) === group ||
            throw(ArgumentError("unit must name the grouping column in latent(...)."))
        Y, labels, units, _ = _gaussian_unit_covariance_long(columns, lhs, label, group, "zero-mean")
        # Validate the same rank and latent options as the wide route.
        args[position] = Expr(:call, :|, 1, group)
        names = [gensym(:response) for _ in labels]
        normalized = Expr(:call, :~, Expr(:call, :responses, names...),
                          Expr(:call, :+, 1, Expr(:call, args...)))
        _, _, rank, unique = _wide_latent_terms(normalized, Normal())
    end
    unique && throw(ArgumentError("Set unique = false for the zero-mean Gaussian loading fit."))
    length(units) >= 2 || throw(ArgumentError("The zero-mean Gaussian loading fit requires at least two units."))
    if lambda_constraint === nothing
        se || throw(ArgumentError("The se option here requires explicit loading constraints."))
        fit = fit_gaussian_gllvm(Y; K=rank, kwargs...)
        return WideGaussianFit(fit, Y, nothing, labels, collect(units), group, false)
    end
    matrix = if lambda_constraint isa NamedTuple && keys(lambda_constraint) == (:unit,)
        lambda_constraint.unit
    else
        lambda_constraint
    end
    matrix isa AbstractMatrix && size(matrix) == (length(labels), rank) ||
        throw(ArgumentError("lambda_constraint must provide a response-by-axis matrix for the unit block."))
    all(x -> ismissing(x) || (x isa Real && !(x isa Bool) && !isinf(Float64(x))), matrix) ||
        throw(ArgumentError("Use finite loading pins and missing or NaN for free entries."))
    pins = map(value -> ismissing(value) ? NaN : Float64(value), matrix)
    for axis in 2:rank, i in 1:(axis-1)
        value = pins[i, axis]
        isnan(value) || iszero(value) ||
            throw(ArgumentError("Nonzero loading pin ($i, $axis) lies above the structural diagonal."))
    end
    fit = fit_gaussian_gllvm(Y; K=rank, lambda_constraint=pins, kwargs...)
    if !se
        pars = merge(fit.pars, (; loading_ci_se=false))
        fit = GllvmFit(fit.model, pars, fit.logLik, fit.n_iter, fit.converged,
                       fit.optim_result, fit.cputime, fit.integration,
                       fit.optimizer_info, fit.convergence)
    end
    return WideGaussianFit(fit, Y, nothing, labels, collect(units), group, false)
end

_is_confirmatory_loading_formula(object::WideGaussianFit{GllvmFit}) =
    object.design === nothing && haskey(object.fit.pars, :lambda_constraint)

function modelmatrix(object::WideGaussianFit{GllvmFit}; rule=:native)
    if object.design === nothing
        _check_training_design_rule(rule)
        return zeros(length(object.responses), 0)
    end
    return invoke(modelmatrix, Tuple{WideGaussianFit}, object; rule)
end

function terms(object::WideGaussianFit{GllvmFit}; rule=:native)
    if object.design === nothing
        _check_training_design_rule(rule)
        return @formula(value ~ 0)
    end
    return invoke(terms, Tuple{WideGaussianFit}, object; rule)
end

"""
    loading_profile(fit::WideGaussianFit{GllvmFit}; level=:unit, entries=nothing,
                    n_grid=11, grid_extent=6, conf_level=0.95, interval=true)

Profile free unit loadings from a complete zero-mean Gaussian formula fit
with explicit `lambda_constraint`. Use a two-column integer matrix of
response and axis positions to select entries. The result includes named
profile rows and `plot`, an SVG view of the likelihood-ratio curves.
"""
function loading_profile(object::WideGaussianFit{GllvmFit}; level=:unit, entries=nothing,
                         n_grid::Integer=11, grid_extent::Real=6,
                         conf_level::Real=0.95, interval::Bool=true)
    return _confirmatory_loading_profile(object; level, entries, n_grid, grid_extent,
                                         conf_level, interval)
end

_confirmatory_loading_covariance(fit, y) = get(fit.pars, :loading_ci_se, true) ?
    _tw_sigma_from_hessian(fit, y, nothing, nothing) : (nothing, false)

function _confirmatory_loading_profile(object; level=:unit, entries=nothing,
                                       n_grid::Integer=11, grid_extent::Real=6,
                                       conf_level::Real=0.95, interval::Bool=true,
                                       information=nothing)
    _is_confirmatory_loading_formula(object) ||
        throw(ArgumentError("Fit a zero-mean Gaussian formula with lambda_constraint before profiling."))
    level in (:unit, "unit", :B, "B") ||
        throw(ArgumentError("Only the unit loading tier is available on this fit."))
    !(n_grid isa Bool) && n_grid >= 1 || throw(ArgumentError("n_grid must be a positive integer."))
    isfinite(grid_extent) && !(grid_extent isa Bool) && grid_extent > 0 ||
        throw(ArgumentError("grid_extent must be finite and positive."))
    !(conf_level isa Bool) && 0 < conf_level < 1 ||
        throw(ArgumentError("conf_level must be strictly between zero and one."))
    fit, responses = object.fit, object.responses
    pins = fit.pars.lambda_constraint
    free = _enumerate_free_lambda_entries(pins, fit.model.p, fit.model.K; entries)
    isempty(free) && throw(ArgumentError("No free loading entries to profile."))
    entries === nothing && sort!(free; by=reverse)

    covariance, positive = information === nothing ?
        _confirmatory_loading_covariance(fit, responses) : information
    rows = NamedTuple[]
    for (i,k) in free
        estimate = fit.pars.Λ[i,k]
        parameter = _lambda_b_theta_index(fit,i,k)
        variance = positive ? covariance[parameter,parameter] : NaN
        scale = isfinite(variance) && variance > 0 ? sqrt(variance) : abs(estimate)/2 + 0.5
        radius = grid_extent * scale / 2
        grid = n_grid == 1 ? [estimate - radius] : range(estimate - radius, estimate + radius; length=n_grid)
        refits = [_confirmatory_profile_refit_lambda_pin(fit,responses,pins,i,k,value; require_paste=false)
                  for value in grid]
        objective = [ok ? -ll : NaN for (ll,ok) in refits]
        reference = _loading_profile_reference(-fit.logLik, objective)
        failures = count(!isfinite, objective)
        failures > 0 && @warn "Some confirmatory profile refits failed." response=object.traits[i] axis=k failures
        for (j,value) in enumerate(grid)
            push!(rows,(; trait=object.traits[i], axis="LV$k", i, k, profile_value=value,
                         objective=objective[j], delta_deviance=2 * (objective[j] - reference),
                         estimate, conf_level, converged=refits[j][2]))
        end
    end
    return (; table=rows, level=:unit, n_grid, grid_extent, conf_level, entries=free,
            plot=_ConfirmatoryLoadingPlot(rows, conf_level, interval))
end

_loading_profile_reference(fitted, objective) =
    minimum(filter(isfinite, objective); init=isfinite(fitted) ? fitted : Inf)

struct _ConfirmatoryLoadingPlot{T,L}
    rows::T
    level::L
    interval::Bool
end

function _loading_bound(rows, direction, cutoff)
    any(row -> isfinite(row.objective), rows) || return missing
    center = argmin([isfinite(row.objective) ? row.objective : Inf for row in rows])
    for out in (center + direction):direction:(direction < 0 ? 1 : length(rows))
        a, b = rows[out - direction], rows[out]
        b.delta_deviance > cutoff || continue
        isfinite(a.delta_deviance) && a.delta_deviance <= cutoff &&
            isfinite(b.delta_deviance) || return missing
        return a.profile_value + (b.profile_value - a.profile_value) *
               (cutoff - a.delta_deviance) / (b.delta_deviance - a.delta_deviance)
    end
    return missing
end

"""
    loading_ci(fit::WideGaussianFit{GllvmFit}; level=:unit, method=:wald,
               loading_scale=nothing, conf_level=0.95)

Report intervals from a zero-mean Gaussian formula fit with unit loading
constraints. Wald methods use the fitted geometry. Raw profile intervals use
an 11-point grid for each free loading and report availability per entry.
Fit with `se=false` to omit Wald uncertainty and use the fallback profile
grid. An explicitly pinned loading has point bounds in the profile table.
"""
function loading_ci(object::WideGaussianFit{GllvmFit}; level=:unit, method=:wald,
                    loading_scale=nothing, conf_level::Real=0.95, sigma_d2=nothing)
    _is_confirmatory_loading_formula(object) ||
        throw(ArgumentError("Fit a zero-mean Gaussian formula with lambda_constraint before requesting loading intervals."))
    fit, responses = object.fit, object.responses
    if !(isequal(method, :profile) || isequal(method, "profile"))
        return loading_ci(fit; y=responses, response_names=object.traits,
                          level, method, loading_scale, conf_level, sigma_d2)
    end
    any(scale -> isequal(loading_scale, scale), (nothing, :raw, "raw")) ||
        throw(ArgumentError("Profile loading intervals are available only on the raw scale."))
    sigma_d2 === nothing || @warn "sigma_d2 is deprecated and ignored."
    information = _confirmatory_loading_covariance(fit, responses)
    profile = _confirmatory_loading_profile(object; level, conf_level, information)
    cutoff = quantile(Chisq(1), conf_level)

    p, d = size(fit.pars.Λ)
    n = p * d
    estimate = vec(copy(fit.pars.Λ))
    pinned = vec(.!isnan.(fit.pars.lambda_constraint))
    lower, upper = Vector{Union{Missing,Float64}}(estimate), Vector{Union{Missing,Float64}}(estimate)
    status = ifelse.(pinned, "pinned", "interval_unavailable")
    for (entry, (i, k)) in enumerate(profile.entries)
        idx = i + (k - 1) * p
        first_row = (entry - 1) * profile.n_grid + 1
        rows = view(profile.table, first_row:(first_row + profile.n_grid - 1))
        lower[idx] = _loading_bound(rows, -1, cutoff)
        upper[idx] = _loading_bound(rows, 1, cutoff)
        if !any(row -> isfinite(row.objective), rows)
            status[idx] = "interval_unavailable_no_minimum"
        elseif !ismissing(lower[idx]) && !ismissing(upper[idx])
            status[idx] = "profile"
        end
    end
    return (; trait=repeat(object.traits, d), axis=repeat(["LV$k" for k in 1:d]; inner=p),
            estimate, se=fill(missing, n), lower, upper, method=fill("profile", n),
            loading_scale=fill("raw", n), pinned, pd_hessian=fill(last(information), n),
            ci_status=status)
end

"""
    flag_unreliable_loadings(fit::WideGaussianFit{GllvmFit}; null_region=(-0.1, 0.1), kwargs...)

Flag confirmatory loading intervals that overlap the closed null region.
Arguments such as `method` and `conf_level` pass to `loading_ci`.
Explicitly pinned loadings have a missing flag.
"""
function flag_unreliable_loadings(object::WideGaussianFit{GllvmFit};
                                  null_region=(-0.1, 0.1), kwargs...)
    return flag_unreliable_loadings(loading_ci(object; kwargs...); null_region)
end

Base.show(io::IO, plot::_ConfirmatoryLoadingPlot) =
    print(io, "Confirmatory loading profiles (SVG)")

function Base.show(io::IO, ::MIME"image/svg+xml", plot::_ConfirmatoryLoadingPlot)
    groups = unique([(row.i,row.k) for row in plot.rows])
    columns = min(2,length(groups))
    height = 360 * cld(length(groups),columns)
    width = 600 * columns
    cutoff = quantile(Chisq(1),plot.level)
    finite = [row.delta_deviance for row in plot.rows if isfinite(row.delta_deviance)]
    ylimits = (minimum(finite; init=0.), 1.08 * maximum(finite; init=cutoff))
    println(io, """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 $width $height" role="img" aria-label="Confirmatory loading profiles">""")
    for (j,(i,k)) in enumerate(groups)
        rows = sort!([row for row in plot.rows if row.i==i && row.k==k];by=row->row.profile_value)
        first_row = first(rows)
        panel_x = 600 * mod(j-1,columns)
        panel_y = 360 * div(j-1,columns)
        label = "$(first_row.trait) | $(first_row.axis)"
        lower = plot.interval ? _loading_bound(rows,-1,cutoff) : missing
        upper = plot.interval ? _loading_bound(rows,1,cutoff) : missing
        curve = (; parm=fill(label,length(rows)),
                 parm_value_natural=[row.profile_value for row in rows],
                 deviance_drop=[row.delta_deviance for row in rows])
        bounds = (; estimate_natural=[first_row.estimate],lower_natural=[lower],
                  upper_natural=[upper], wald_lower_natural=[missing], wald_upper_natural=[missing])
        panel = _KnownScaleProfileFigure(curve,bounds,cutoff,Float64(plot.level))
        _show_likelihood_profile(io, panel; position=(panel_x,panel_y), ylimits)
    end
    println(io,"</svg>")
end
