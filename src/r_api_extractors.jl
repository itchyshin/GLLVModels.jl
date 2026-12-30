struct _GaussianNamedVector <: AbstractVector{Float64}
    values::Vector{Float64}
    names::Vector{String}
end

Base.size(result::_GaussianNamedVector) = size(result.values)
Base.IndexStyle(::Type{_GaussianNamedVector}) = IndexLinear()
Base.getindex(result::_GaussianNamedVector, i::Int) = result.values[i]
Base.getindex(result::_GaussianNamedVector, i::AbstractString) = result.values[_gaussian_name_index(result.names, i)]

"""
    extract_Sigma(fit::WideGaussianFit; level = :unit, part = :total,
                  link_residual = :auto, rule = :native)

Extract the unit-level covariance or one of its components from a
one-row-per-unit Gaussian fit. `part = "shared"` gives the loading
covariance. `part = "unique"` (or `"psi"`) gives the trait-specific
diagonal variances. `"total"` returns both the unit covariance and its
correlation matrix. The unit covariance excludes the observation
residual, which is reported separately by `VP`. Set `rule = :gllvmtmb`
to return `nothing` for the unit tier of a fixed-effects-only fit.
"""
extract_Sigma(object::WideGaussianFit; kwargs...) =
    _gaussian_unit_sigma(object.fit, object.traits; kwargs...)

function _gaussian_unit_sigma(fit, traits; level = :unit, part = :total,
                              link_residual = :auto, rule = :native, _skip_info::Bool = false)
    reporting_rule = _sigma_legacy_rule(rule)
    level isa Symbol && (level = String(level))
    part isa Symbol && (part = String(part))
    link_residual isa Symbol && (link_residual = String(link_residual))
    level isa AbstractString || throw(ArgumentError("level must be the name of a covariance tier."))
    part isa AbstractString && part in ("total", "shared", "unique", "psi") ||
        throw(ArgumentError("part must be total, shared, unique or psi."))
    link_residual isa AbstractString && link_residual in ("auto", "none") ||
        throw(ArgumentError("link_residual must be auto or none."))
    if level == "B"
        @warn "The covariance level B is deprecated. Use unit." maxlog = 1
        level = "unit"
    elseif level == "W"
        @warn "The covariance level W is deprecated. Use unit_obs." maxlog = 1
        level = "unit_obs"
    end
    level == "unit_obs" && return nothing
    level == "unit" || throw(ArgumentError("This fit has no covariance tier at level $(repr(level))."))

    columns = Tuple(traits)
    has_unique = fit isa GaussianPerVarFit
    loadings = _loadings(fit)
    if reporting_rule === :gllvmtmb && !has_unique && size(loadings, 2) == 0
        return nothing
    end
    diagonal = has_unique ? fit.ψ² : zeros(length(traits))
    note = String[]
    if part == "unique" || part == "psi"
        return (; s = _GaussianNamedVector(copy(diagonal), copy(traits)), level, part = "unique", note)
    end

    covariance = loadings * loadings'
    if part == "shared"
        return (; Sigma = _GaussianNamedMatrix(covariance, copy(traits), columns), level, part, note)
    end
    if has_unique
        for i in eachindex(diagonal)
            covariance[i, i] += diagonal[i]
        end
    elseif !(fit isa _KnownScaleGaussianDepFit)
        push!(note, "Unit covariance contains only the shared loading covariance. Use unique = true to estimate per-trait diagonal variances.")
        _skip_info || @info only(note)
    end
    sigma = _GaussianNamedMatrix(covariance, copy(traits), columns)
    correlations = if has_unique && size(loadings, 2) == 0
        [diagonal[i] > 0 && diagonal[j] > 0 ? Float64(i == j) : NaN
         for i in eachindex(diagonal), j in eachindex(diagonal)]
    elseif fit isa _KnownScaleGaussianDepFit
        sd = sqrt.(diag(covariance))
        [sd[i] > 0 && sd[j] > 0 ? covariance[i, j] / (sd[i] * sd[j]) : NaN
         for i in eachindex(sd), j in eachindex(sd)]
    else
        _cov2cor(covariance)
    end
    correlation = _GaussianNamedMatrix(correlations, copy(traits), columns)
    return (; Sigma = sigma, R = correlation, level, part, note)
end

"""
    extract_latent_scores(fit::WideGaussianFit; level = :unit, format = :native)

Return the fitted Gaussian latent scores in the original unit order.
`format = :matrix` adds stringified unit row names and axis names
`LV1`, `LV2`, and so on. The default is the native unnamed matrix.
This model fits one between-unit tier. An explicit `level = :unit_obs`
returns `nothing`. The R-compatible strings `"unit"` and `"unit_obs"`
are also accepted.
"""
function extract_latent_scores(object::WideGaussianFit; level = :unit, format::Symbol = :native)
    format in (:native, :matrix) || throw(ArgumentError("format must be :native or :matrix."))
    level isa AbstractString && (level = Symbol(level))
    if level === :B
        @warn "The latent score level B is deprecated. Use unit." maxlog = 1
        level = :unit
    elseif level === :W
        @warn "The latent score level W is deprecated. Use unit_obs." maxlog = 1
        level = :unit_obs
    end
    level === :unit_obs && return nothing
    level === :unit || throw(ArgumentError("level must be :unit or :unit_obs."))
    object.fit isa _KnownScaleGaussianDepFit &&
        throw(ArgumentError("Latent-axis scores for a known-SD Gaussian dep fit are unavailable."))
    scores = extract_latent_scores(object.fit, object.responses; level, X = object.design)
    format === :native && return scores
    units = string.(object.units)
    allunique(units) || throw(ArgumentError("The unit labels must be distinct as strings for format = :matrix."))
    return _GaussianNamedMatrix(scores, units, Tuple("LV$j" for j in axes(scores, 2)))
end

"""
    getLV(fit::PoissonFit; level=:unit, rotate=:none, se=false,
          format=:native, unit_names=nothing)

Return saved conditional unit modes from an ordinary Poisson quadrature fit.
Use `format = :matrix` to add axis names and optional `unit_names` in fitted
order. The observation tier is absent. Score standard errors and rotated
reports are unavailable on this route.
"""
function getLV(fit::PoissonFit; level=:unit, rotate=:none, se::Bool=false,
               format::Symbol=:native, unit_names=nothing)
    _is_poisson_aghq(fit) || throw(ArgumentError(
        "Supply the original response matrix as the second argument for a Laplace Poisson fit."))
    format in (:native, :matrix) || throw(ArgumentError("Use format = :native or :matrix."))
    unit_names === nothing || format === :matrix ||
        throw(ArgumentError("unit_names requires format = :matrix."))
    level in (:unit, "unit", :unit_obs, "unit_obs") ||
        throw(ArgumentError("Use level = :unit or :unit_obs."))
    rotate in (:none, "none") || throw(ArgumentError("Use rotate = :none on Poisson quadrature fits."))
    level in (:unit_obs, "unit_obs") && return nothing
    se && throw(ArgumentError("Poisson quadrature does not report latent-score standard errors."))
    data = fit.integration.data
    scores = getLV(fit, data.responses; rotate=false, mask=data.mask)
    format === :native && return scores
    labels = _bridge_prediction_names(unit_names, size(scores, 1), "unit")
    return _GaussianNamedMatrix(scores, labels, Tuple("LV$j" for j in axes(scores, 2)))
end

"""
    extract_latent_scores(fit::PoissonFit; level=:unit, format=:native, unit_names=nothing)

Extract the saved, unrotated unit modes from a Poisson quadrature fit.
"""
function extract_latent_scores(fit::PoissonFit; level=:unit, format::Symbol=:native, unit_names=nothing)
    return getLV(fit; level, format, unit_names)
end

"""
    extract_ordination(fit::PoissonFit; level = :unit, component = :total,
                       format = :matrix, response_names = nothing, unit_names = nothing)

Read the saved conditional unit modes and fitted response loadings from a
Poisson quadrature fit. The loadings-only model has zero mean scores, so
`:total` and `:innovation` return the same modes. Pass the response and unit
labels in fitted order, or use `format = :native` for plain matrices.
"""
function extract_ordination(fit::PoissonFit; level=:unit, component=:total,
                            format::Symbol=:matrix, response_names=nothing, unit_names=nothing)
    part = _sigma_choice(component, "component", ("total", "innovation", "mean"))
    format in (:native, :matrix) || throw(ArgumentError("Use format = :native or :matrix."))
    fitted_scores = getLV(fit; level, format=:matrix, unit_names)
    fitted_scores === nothing && return nothing
    row_id = copy(fitted_scores.rownames)
    labels = _bridge_prediction_names(response_names, size(fit.Λ, 1), "trait")
    values = part == "mean" ? zeros(size(fitted_scores)) : Matrix(fitted_scores)
    axes_names = fitted_scores.colnames
    scores = _replicated_score_matrix(values, copy(row_id), axes_names, format)
    loadings = _replicated_score_matrix(copy(fit.Λ), labels, axes_names, format)
    return (; scores, loadings, row_id)
end

"""
    extract_latent_scores(simulation; level = :unit, format = :native)

Return the generating scores from `simulate_site_trait`. Use `:unit` for
site-level scores and `:unit_obs` for site-by-species scores. A simulation
without loadings at the selected level returns `nothing`.

By default, rows follow the stored simulation order. Use `format = :matrix`
for labels and the site-by-species key order used in the paired R example. The strings
`"unit"` and `"unit_obs"` are accepted for `level`.
"""
function extract_latent_scores(simulation::NamedTuple{(:data, :truth, :Cphy, :coords)};
                               level = :unit, format::Symbol = :native)
    data, truth = simulation.data, simulation.truth
    if !(data isa NamedTuple && truth isa NamedTuple &&
         hasproperty(data, :site) && hasproperty(data, :site_species) &&
         hasproperty(truth, :z_B) && hasproperty(truth, :z_W))
        throw(ArgumentError("extract_latent_scores requires a result from simulate_site_trait"))
    end
    format in (:native, :matrix) || throw(ArgumentError("format must be :native or :matrix."))
    level isa AbstractString && (level = Symbol(level))
    if level === :B
        @warn "The latent score level B is deprecated. Use unit." maxlog = 1
        level = :unit
    elseif level === :W
        @warn "The latent score level W is deprecated. Use unit_obs." maxlog = 1
        level = :unit_obs
    end
    (level === :unit || level === :unit_obs) || throw(ArgumentError("level must be :unit or :unit_obs."))
    scores = level === :unit ? truth.z_B : truth.z_W
    scores === nothing && return nothing
    format === :native && return copy(scores)
    labels = string.(level === :unit ? unique(data.site) : unique(data.site_species))
    # Factor collation in the paired R locale sorts the two decimal key components.
    order = level === :unit ? eachindex(labels) :
        sortperm(labels; by = label -> Tuple(split(label, '_'; limit = 2)))
    axes_names = Tuple("LV$j" for j in axes(scores, 2))
    return _GaussianNamedMatrix(scores[order, :], labels[order], axes_names)
end

"""
    predict(fit::GroupedGaussianFit; type = :response, re_form = :zero)

Predict the training means of a grouped Gaussian model. The default uses
fixed effects, as in R's `re_form = ~0`. Use `re_form = :all` to include
the conditional modes of all fitted grouping terms, as in R's default
training prediction. The identity link gives the same mean for `:link`,
`:response` and `:mean`.
"""
function predict(fit::GroupedGaussianFit; type::Symbol = :response, re_form::Symbol = :zero)
    re_form in (:zero, :all) || throw(ArgumentError("re_form must be :zero or :all."))
    population = destination_b_population_predict(fit; type)
    re_form === :zero && return population
    isempty(fit.terms) && return population
    p, n = fit.response_shape
    q = length(fit.beta)
    covariance_parameters = view(fit.parameters, (q + 1):(length(fit.parameters) - 1))
    loads, uniques, _, used = _grouped_term_unpack(covariance_parameters, p, fit.terms)
    used == length(covariance_parameters) || throw(ArgumentError("grouped covariance packing is inconsistent"))
    result = _grouped_gaussian_factor_result(
        fit.response - population, zeros(p), fit.incidences, loads, fit.sigma_eps; uniques,
    )
    return population + reshape(result.random_effect, p, n)
end

"""
    fitted(fit::GroupedGaussianFit; re_form = :zero)

Return fixed-effect training means by default. Use `re_form = :all`
to include the fitted group effects.
"""
fitted(fit::GroupedGaussianFit; re_form::Symbol = :zero) = predict(fit; re_form)

function _cross_table_names(names, count, argument)
    names === nothing && return string.(1:count)
    (names isa AbstractVector || names isa Tuple) && length(names) == count ||
        throw(ArgumentError("`$argument` must contain $count labels in fitted order."))
    all(x -> x isa Union{AbstractString,Symbol,Integer} && !isempty(string(x)), names) ||
        throw(ArgumentError("`$argument` must contain nonempty labels."))
    labels = [string(label) for label in names]
    allunique(labels) || throw(ArgumentError("`$argument` must contain distinct labels."))
    return labels
end

function _cross_table_indices(selection, labels, argument)
    selection isa Union{AbstractString,Symbol,Integer} && (selection = (selection,))
    (selection isa AbstractVector || selection isa Tuple) && !isempty(selection) ||
        throw(ArgumentError("`$argument` must select at least one label or position."))
    if all(x -> x isa Integer && !(x isa Bool), selection)
        all(i -> 1 <= i <= length(labels), selection) ||
            throw(ArgumentError("`$argument` positions must lie in 1:$(length(labels))."))
        indices = collect(Int, selection)
    elseif all(x -> x isa Union{AbstractString,Symbol}, selection)
        lookup = Dict(label => i for (i, label) in pairs(labels))
        indices = [get(lookup, string(x), 0) for x in selection]
        all(!iszero, indices) || throw(ArgumentError(
            "`$argument` contains unknown labels: $(join((x for (x, i) in zip(selection, indices) if i == 0), ", "))."))
    else
        throw(ArgumentError("`$argument` must use either labels or integer positions."))
    end
    allunique(indices) || throw(ArgumentError("`$argument` must not contain duplicate selections."))
    return indices
end

"""
    predict_cross_covariance(fit::GaussianSourcesFit; level,
        row_levels=nothing, col_levels=nothing, row_traits, col_traits,
        level_names=nothing, trait_names=nothing, host_levels=nothing,
        partner_levels=nothing, rho=nothing)

Return a labeled cross-covariance table from the kernel retained at the
named fitted source. Supply `level_names` in fitted kernel order and
`trait_names` in response order to use named selectors. Integer selectors
index into these same orders. With no names supplied, the table labels
are the string forms of the fitted positions.

If `row_levels` or `col_levels` is omitted, pass its host or partner set
as `host_levels` or `partner_levels`. Pass `rho` when the retained kernel
was built with that fixed bridge strength. It fills the `rho` and
`kernel_includes_rho` columns without rescaling the covariance. With
`rho` omitted, the columns report `missing` and `false`. For a single
source, `level = :phy` can refer to its fitted name.

The first selector varies fastest, as in the R table. The positional
`predict_cross_covariance(fit, K; ...)` call retains its native ordering
and columns.
"""
function predict_cross_covariance(fit::GaussianSourcesFit; level,
                                  row_levels = nothing, col_levels = nothing,
                                  row_traits, col_traits,
                                  level_names = nothing, trait_names = nothing,
                                  host_levels = nothing, partner_levels = nothing, rho = nothing)
    (level isa Symbol || level isa AbstractString) && !isempty(string(level)) ||
        throw(ArgumentError("`level` must name a fitted kernel source."))
    name = Symbol(level)
    index = findfirst(source -> source.name === name, fit.sources)
    if index === nothing && name === :phy && length(fit.sources) == 1
        index = 1
    end
    index === nothing && throw(ArgumentError(
        "`level` must name a fitted kernel source; available: $(join(getfield.(fit.sources, :name), ", "))."))
    source = fit.sources[index]
    kernel = source.covariance
    level_labels = _cross_table_names(level_names, size(kernel, 1), "level_names")
    trait_labels = _cross_table_names(trait_names, size(fit.trait_covariances[index], 1), "trait_names")
    row_selector = row_levels === nothing ? host_levels : row_levels
    col_selector = col_levels === nothing ? partner_levels : col_levels
    row_selector === nothing &&
        throw(ArgumentError("supply `row_levels` or the cross-kernel `host_levels`."))
    col_selector === nothing &&
        throw(ArgumentError("supply `col_levels` or the cross-kernel `partner_levels`."))
    rl = _cross_table_indices(row_selector, level_labels, "row_levels")
    cl = _cross_table_indices(col_selector, level_labels, "col_levels")
    rt = _cross_table_indices(row_traits, trait_labels, "row_traits")
    ct = _cross_table_indices(col_traits, trait_labels, "col_traits")
    if rho !== nothing && !(rho isa Real && !(rho isa Bool) && isfinite(rho) && abs(rho) <= 1)
        throw(ArgumentError("`rho` must be a finite bridge strength in [-1, 1]."))
    end

    rows = predict_cross_covariance(fit, kernel; level = source.name,
                                    row_levels = rl, col_levels = cl,
                                    row_traits = rt, col_traits = ct)
    n = length(rows.covariance)
    # The existing Julia method varies col_traits fastest. R varies row_levels fastest.
    order = vec(permutedims(reshape(1:n, length(ct), length(rt), length(cl), length(rl)), (4, 3, 2, 1)))
    return (; component = fill(string(source.name), n),
            row_level = level_labels[rows.row_level[order]],
            col_level = level_labels[rows.col_level[order]],
            row_trait = trait_labels[rows.row_trait[order]],
            col_trait = trait_labels[rows.col_trait[order]],
            kernel_value = rows.kernel_value[order], gamma_shape = rows.gamma_shape[order],
            covariance = rows.covariance[order],
            rho = fill(rho === nothing ? missing : Float64(rho), n),
            kernel_includes_rho = fill(rho !== nothing, n))
end

include("r_api_sigma_table.jl")
include("r_api_correlations.jl")

include("r_api_derived_reports.jl")

const _omega_shared_unit_note =
    "Sigma_unit is latent-only (Lambda Lambda^T): this fit used `latent(..., unique = FALSE)`, " *
    "so trait-specific residual variance Psi is not modelled and correlations from " *
    "this matrix overstate cross-trait coupling. For the full decomposition " *
    "Sigma = Lambda Lambda^T + Psi, refit with `unique = TRUE`, the default for `latent()`."

function _covariance_response_names(fit::GllvmFit, response_names)
    if response_names === nothing
        saved = get(fit.pars, :training_frame, nothing)
        info = saved === nothing ? nothing : get(saved, :comparison, nothing)
        response_names = info === nothing ? nothing : info.responses
    end
    return _bridge_prediction_names(response_names, fit.model.p, "trait")
end

function _r_omega(fit::GllvmFit; tiers, link_residual, response_names)
    if _r_tier_present(fit, :unit_obs) || fit.model.K_phy > 0 || fit.model.has_phy_unique
        throw(ArgumentError("This R report supports a Gaussian unit covariance without within-unit or phylogenetic tiers."))
    end
    labels = _covariance_response_names(fit, response_names)
    unit_covariance = _r_tier_present(fit, :unit) ? _r_tier_total(fit, :unit) : nothing
    advisory = !fit.model.has_diag && 0 < fit.model.K < length(labels)
    return _omega_report(unit_covariance, labels, advisory, () -> zeros(length(labels));
                         tiers, link_residual)
end

"""
    extract_Omega(object::WideGaussianFit; rule = :native, tiers = nothing,
                  link_residual = :auto)
    extract_Omega(fit::Union{BinomialFit,PoissonFit}; rule = :gllvmtmb,
                  tiers = nothing, link_residual = :auto, response_names = nothing)

Return the combined response covariance. A quoted wide Gaussian fit
uses the native Julia matrix by default. With `rule = :gllvmtmb`, return
a named report matching pinned R for the supported ordinary unit-tier
fits. The report includes `Omega`, `R_Omega`, `tiers_used` and `note`.
The report accepts R spellings `"B"`, `"W"` and their aliases `"unit"`
and `"unit_obs"`. An absent within-unit tier is skipped. Repeated
(requested) tiers are added in order. Automatic selection refuses a fit
with no covariance tiers.

Use `link_residual = "none"` to return fitted covariance alone.
The R default `"auto"` adds the link residual once to the summed
diagonal and returns `residual_split`. For a Poisson fit supply the
original response matrix as `y` to compute the conditional mean used
by the log-link approximation.
"""
function extract_Omega(object::WideGaussianFit; rule=:native, tiers=nothing, link_residual=:auto)
    if rule === :native
        tiers === nothing && link_residual === :auto ||
            throw(ArgumentError("tiers and link_residual require rule = :gllvmtmb."))
        if object.fit isa GllvmFit
            return extract_Omega(object.fit)
        end
        loadings = _loadings(object.fit)
        return loadings * loadings' + Diagonal(object.fit.ψ²)
    end
    rule === :gllvmtmb || throw(ArgumentError("Use rule = :native or :gllvmtmb."))
    core = object.fit
    if core isa GllvmFit
        return _r_omega(core; tiers, link_residual, response_names=object.traits)
    end
    loadings = _loadings(core)
    covariance = Matrix(loadings * loadings' + Diagonal(core.ψ²))
    return _omega_report(covariance, object.traits, false, () -> zeros(length(object.traits));
                         tiers, link_residual)
end

function _binomial_link_variance(fit::BinomialFit)
    if fit.link isa LogitLink
        return π^2 / 3
    elseif fit.link isa ProbitLink
        return 1.0
    elseif fit.link isa CLogLogLink
        return π^2 / 6
    end
    throw(ArgumentError("The binomial report supports logit, probit and complementary log-log links."))
end

function _poisson_link_variances(fit::PoissonFit, y)
    fit.link isa LogLink || throw(ArgumentError("The Poisson report requires a log link."))
    y isa AbstractMatrix{<:Real} && size(y, 1) == size(fit.Λ, 1) && size(y, 2) > 0 ||
        throw(ArgumentError("Supply the complete Poisson training response matrix as y."))
    means = vec(mean(predict(fit, y; type=:response); dims=2))
    return [isfinite(mu) && mu > 0 ? log1p(inv(mu)) : missing for mu in means]
end

function extract_Omega(fit::BinomialFit; rule=:gllvmtmb, tiers=nothing,
                       link_residual=:auto, response_names=nothing)
    rule === :gllvmtmb || throw(ArgumentError("Use rule = :gllvmtmb for the binomial covariance report."))
    labels = _bridge_prediction_names(response_names, size(fit.Λ, 1), "trait")
    variance = _binomial_link_variance(fit)
    covariance = size(fit.Λ, 2) == 0 ? nothing : fit.Λ * fit.Λ'
    return _omega_report(covariance, labels, false, () -> fill(variance, length(labels));
                         tiers, link_residual)
end

function extract_Omega(fit::PoissonFit; rule=:gllvmtmb, tiers=nothing, link_residual=:auto,
                       response_names=nothing, y=nothing)
    rule === :gllvmtmb || throw(ArgumentError("Use rule = :gllvmtmb for the Poisson covariance report."))
    fit.link isa LogLink || throw(ArgumentError("The Poisson report requires a log link."))
    labels = _bridge_prediction_names(response_names, size(fit.Λ, 1), "trait")
    covariance = size(fit.Λ, 2) == 0 ? nothing : fit.Λ * fit.Λ'
    return _omega_report(covariance, labels, false, () -> _poisson_link_variances(fit, y);
                         tiers, link_residual)
end

"""
    extract_Omega(fit::TwoLevelFit; rule = :gllvmtmb, tiers = nothing,
                  link_residual = :auto, response_names = nothing)

Return the named R report for a repeated-occasion Gaussian model. Automatic
selection adds the between-unit and within-unit covariances. Use `tiers` to
select `"B"` or `"W"` (also `"unit"` or `"unit_obs"`). With the automatic
link-residual option, report the within-unit observation diagonal separately.
That diagonal is already included in the fitted within-unit covariance.
"""
function extract_Omega(fit::TwoLevelFit; rule=:gllvmtmb, tiers=nothing,
                       link_residual=:auto, response_names=nothing)
    rule === :gllvmtmb || throw(ArgumentError("Use rule = :gllvmtmb for the two-level covariance report."))
    labels = _bridge_prediction_names(response_names, length(fit.σ²_W), "trait")
    return _omega_report(fit.Σ_B, labels, false, () -> zeros(length(labels));
                         tiers, link_residual, within_covariance=fit.Σ_W,
                         observation_variance=fit.σ²_W)
end

"""
    extract_residual_split(fit; rule = :gllvmtmb, response_names = nothing, y = nothing)

Report the distribution or link residual `sigma2_d`, the observation-level
diagonal `sigma2_e`, and their sum. This report supports the ordinary Gaussian,
binomial and log-link Poisson fits and the repeated-occasion Gaussian
`TwoLevelFit`. The binomial component depends on the fitted link. For Poisson,
pass the original response matrix as `y` so the report can use the conditional
fitted mean for each response.

A wide Gaussian fit uses its retained names and its observation component is
zero, even if the unit covariance includes a fitted diagonal. Only a genuine
within-unit observation diagonal enters `sigma2_e`. On a `TwoLevelFit`, the
native call without keywords retains its integer response indices.
"""
function extract_residual_split(fit::Union{WideGaussianFit,GllvmFit}; rule=:gllvmtmb,
                                response_names=nothing)
    rule === :gllvmtmb || throw(ArgumentError("Use rule = :gllvmtmb for the Gaussian residual report."))
    core = fit isa WideGaussianFit ? fit.fit : fit
    if core isa GllvmFit && _r_tier_present(core, :unit_obs)
        throw(ArgumentError("The within-unit diagonal requires a fitted observation-level design."))
    end
    labels = if fit isa WideGaussianFit
        supplied = response_names === nothing ? fit.traits : response_names
        _bridge_prediction_names(supplied, length(fit.traits), "trait")
    else
        _covariance_response_names(fit, response_names)
    end
    return _residual_split_table(labels, zeros(length(labels)), zeros(length(labels)))
end

function extract_residual_split(fit::BinomialFit; rule=:gllvmtmb, response_names=nothing)
    rule === :gllvmtmb || throw(ArgumentError("Use rule = :gllvmtmb for the binomial residual report."))
    labels = _bridge_prediction_names(response_names, size(fit.Λ, 1), "trait")
    return _residual_split_table(labels, fill(_binomial_link_variance(fit), length(labels)),
                                 zeros(length(labels)))
end

function extract_residual_split(fit::PoissonFit; rule=:gllvmtmb, response_names=nothing, y=nothing)
    rule === :gllvmtmb || throw(ArgumentError("Use rule = :gllvmtmb for the Poisson residual report."))
    labels = _bridge_prediction_names(response_names, size(fit.Λ, 1), "trait")
    return _residual_split_table(labels, _poisson_link_variances(fit, y), zeros(length(labels)))
end

function _residual_split_table(labels, implicit, observation)
    return (; trait=copy(labels), sigma2_d=copy(implicit), sigma2_e=copy(observation),
            sigma2_total=implicit .+ observation)
end

const _omega_phy_latent_note =
    "Phylogenetic tier is currently latent-only (Lambda_phy Lambda_phy^T). " *
    "To add a diagonal Psi component, refit with `phylo_latent(species, d = K, unique = TRUE)`."

"""
    extract_Omega(fit::GaussianSourcesFit; rule = :gllvmtmb, tiers = nothing,
                  link_residual = :auto, response_names = nothing)

Report the fitted response covariance on a complete Gaussian fit with one
dense kernel. Automatic selection uses `"phy"`. Pass the fitted kernel's
name to select the same response covariance with its source note.
Use `response_names` in the fitted response order for named axes.
"""
function extract_Omega(fit::GaussianSourcesFit; rule=:gllvmtmb, tiers=nothing,
                       link_residual=:auto, response_names=nothing)
    rule === :gllvmtmb || throw(ArgumentError("Use rule = :gllvmtmb for the named kernel report."))
    length(fit.sources) == 1 || throw(ArgumentError("The named kernel report requires a single fitted source."))
    source = only(fit.sources)
    covariance = only(fit.trait_covariances)
    name = string(source.name)
    labels = _bridge_prediction_names(response_names, size(covariance, 1), "trait")
    notes = ["Kernel tier '$name' is fitted with its dense kernel matrix."]
    latent_only = source.mode === :latent && !source.unique
    if latent_only
        push!(notes, "Kernel tier '$name' is currently latent-only (Lambda Lambda^T). " *
                     "To add a diagonal Psi component, refit with `kernel_latent(..., unique = TRUE)`.")
    end
    structured = Dict("phy" => (covariance, latent_only ? [_omega_phy_latent_note] : String[]))
    structured[name] = (covariance, notes)
    return _omega_report(nothing, labels, false, () -> zeros(length(labels));
                         tiers, link_residual, structured)
end

"""
    extract_Omega(fit::PrecisionMultivariateFit; rule = :gllvmtmb, tiers = nothing,
                  link_residual = :auto, response_names = nothing)

Report the response covariance of an intercept-only phylogenetic tier on
the fitted loading scale, including a fitted unique diagonal where present.
Supply response labels in fitted order with `response_names`.
"""
function extract_Omega(fit::PrecisionMultivariateFit; rule=:gllvmtmb, tiers=nothing,
                       link_residual=:auto, response_names=nothing)
    rule === :gllvmtmb || throw(ArgumentError("Use rule = :gllvmtmb for the named phylogenetic report."))
    covariance = extract_Sigma(fit; level=:phy, part=:total).Sigma
    labels = _bridge_prediction_names(response_names, size(covariance, 1), "trait")
    notes = fit.mode === :barelowrank ? [_omega_phy_latent_note] : String[]
    return _omega_report(nothing, labels, false, () -> zeros(length(labels));
                         tiers, link_residual, structured=Dict("phy" => (covariance, notes)))
end

function _omega_report(unit_covariance, labels, advisory, link_variance; tiers, link_residual,
                       within_covariance=nothing, observation_variance=zeros(length(labels)),
                       structured=nothing)
    link_residual isa Union{Symbol,AbstractString} &&
        Symbol(link_residual) in (:auto, :none) ||
        throw(ArgumentError("link_residual must be auto or none."))
    names = if tiers === nothing
        present = String[]
        structured === nothing || push!(present, "phy")
        unit_covariance === nothing || push!(present, "B")
        within_covariance === nothing || push!(present, "W")
        present
    elseif tiers isa Union{Symbol,AbstractString}
        [string(tiers)]
    elseif tiers isa Union{Tuple,AbstractVector} &&
           all(t -> t isa Union{Symbol,AbstractString}, tiers)
        string.(collect(tiers))
    else
        throw(ArgumentError("tiers must contain covariance tier names."))
    end
    isempty(names) && throw(ArgumentError("No covariance tiers available in this fit."))

    p = length(labels)
    total = zeros(p, p)
    used = String[]
    notes = String[]
    for name in names
        if structured !== nothing && haskey(structured, name)
            covariance, tier_notes = structured[name]
            total .+= covariance
            push!(used, name)
            append!(notes, tier_notes)
        elseif name in ("B", "unit")
            unit_covariance === nothing && continue
            total .+= unit_covariance
            push!(used, name)
            advisory && push!(notes, _omega_shared_unit_note)
        elseif name in ("W", "unit_obs")
            within_covariance === nothing && continue
            total .+= within_covariance
            push!(used, name)
        else
            throw(ArgumentError("No supported covariance tier at level $(repr(name))."))
        end
    end

    auto = Symbol(link_residual) === :auto
    variance = auto ? link_variance() : zeros(p)
    if any(v -> !ismissing(v) && isfinite(v) && v != 0, variance)
        display_variance(v) = ismissing(v) ? "   NA" : Printf.@sprintf("%.3f", v)
        formatted = display_variance.(variance)
        widths = maximum(length, formatted)
        lines = ["  - $(label): $(lpad(v, widths))" for (label, v) in zip(labels, formatted)]
        push!(notes, "Added per-trait link-implicit residual variance to diag(Omega):\n" *
                     join(lines, "\n"))
        total = total + Diagonal(variance)
    end
    scales = [!ismissing(v) && isfinite(v) && v > 0 ? sqrt(v) : missing for v in diag(total)]
    correlation = [total[i, j] / (scales[i] * scales[j]) for i in 1:p, j in 1:p]
    result = (; Omega = _GaussianNamedMatrix(total, copy(labels), Tuple(labels)),
              R_Omega = _GaussianNamedMatrix(correlation, copy(labels), Tuple(labels)),
              tiers_used = used, note = notes)
    return auto ? (; result..., residual_split = _residual_split_table(labels, variance,
                                                                       observation_variance)) : result
end

"""
    rotate_loadings(fit::WideGaussianFit; level = :unit, method = :varimax,
                    order_axes = true, sign_anchor = :auto, anchor_traits = nothing)

Rotate fitted unit loadings and scores from an ordinary wide Gaussian fit.
The score calculation uses the fitted responses and design. Name the sign
anchors in returned axis order. Short vectors and `missing` entries let the
largest absolute loading choose the anchor on the remaining axes.
With `method = "none"`, the fitted axes keep their order and signs.
"""
function rotate_loadings(object::WideGaussianFit; level=:unit, method=:varimax,
                         order_axes::Bool=true, sign_anchor=:auto, anchor_traits=nothing)
    level in (:unit, "unit", :B, "B", :unit_obs, "unit_obs", :W, "W") ||
        throw(ArgumentError("level must be unit, unit_obs, B, or W."))
    if level in (:B, "B", :W, "W")
        canonical = level in (:B, "B") ? "unit" : "unit_obs"
        @warn "The rotation level $level is deprecated. Use $canonical." maxlog=1
        level = canonical
    end
    level in (:unit, "unit") ||
        throw(ArgumentError("This wide Gaussian fit has no unit_obs latent tier."))
    method in (:none, :varimax, :promax, "none", "varimax", "promax") ||
        throw(ArgumentError("method must be varimax, promax, or none."))
    sign_anchor in (:auto, :none, "auto", "none") ||
        throw(ArgumentError("sign_anchor must be auto or none."))
    method = Symbol(method)
    sign_anchor = Symbol(sign_anchor)
    Λ = Matrix{Float64}(_loadings(object.fit))
    d = size(Λ, 2)
    d > 0 || throw(ArgumentError("The fit has no active unit latent axes."))
    indices = if anchor_traits === nothing
        nothing
    else
        anchor_traits isa AbstractVector && length(anchor_traits) <= d ||
            throw(ArgumentError("anchor_traits must be a vector with at most one response name per axis."))
        values = Vector{Union{Missing,Int}}(missing, d)
        for (i, anchor) in enumerate(anchor_traits)
            ismissing(anchor) && continue
            anchor isa AbstractString ||
                throw(ArgumentError("anchor_traits must contain response names or missing."))
            index = findfirst(==(anchor), object.traits)
            index === nothing && throw(ArgumentError("Unknown response name in anchor_traits: $(repr(anchor))."))
            values[i] = index
        end
        values
    end
    scores = extract_latent_scores(object; format=:matrix)
    ordering = method !== :none && order_axes
    sign_rule = method === :none ? :none : sign_anchor
    rot = _rotate_loading_axes(Λ, Matrix(scores); method, order_axes=ordering,
                               sign_anchor=sign_rule, anchor_traits=indices)
    axis = Tuple("LV$j" for j in 1:d)
    named_loadings = _GaussianNamedMatrix(rot.Lambda, copy(object.traits), axis)
    named_scores = _GaussianNamedMatrix(rot.scores, copy(scores.rownames), axis)
    anchors = rot.anchor_traits === nothing ? fill(missing, d) : object.traits[rot.anchor_traits]
    return (; rot..., Lambda=named_loadings, scores=named_scores, method=String(method),
            anchor_traits=anchors)
end

"""
    extract_rotated_loadings_table(fit::WideGaussianFit; loading_scale = :raw, kwargs...)

Return one row per response and rotated axis, using the same arguments as
[`rotate_loadings`](@ref). Set `loading_scale = "standardized"` to divide
by the fitted unit covariance's response standard deviations. Axis variance
and variance shares still use the raw rotated loadings.
"""
function extract_rotated_loadings_table(object::WideGaussianFit; loading_scale=:raw,
        level=:unit, method=:varimax, order_axes::Bool=true, sign_anchor=:auto, anchor_traits=nothing)
    loading_scale in (:raw, :standardized, "raw", "standardized") ||
        throw(ArgumentError("loading_scale must be raw or standardized."))
    rot = rotate_loadings(object; level, method, order_axes, sign_anchor, anchor_traits)
    p, d = size(rot.Lambda)
    Λ = Matrix(rot.Lambda)
    if Symbol(loading_scale) === :standardized
        covariance = extract_Sigma(object; level=:unit, _skip_info=true).Sigma
        scales = sqrt.(diag(covariance))
        all(x -> isfinite(x) && x > 0, scales) ||
            throw(ArgumentError("Standardization requires positive finite unit variance for every response."))
        Λ ./= scales
    end
    total = sum(rot.axis_variance)
    share = isfinite(total) && total > 0 ? rot.axis_variance ./ total : fill(missing, d)
    n = p * d
    return (level=fill("unit", n), trait=repeat(rot.Lambda.rownames, d),
            axis=repeat(collect(rot.Lambda.colnames); inner=p), loading=vec(Λ),
            abs_loading=abs.(vec(Λ)), axis_variance=repeat(rot.axis_variance; inner=p),
            axis_share=repeat(share; inner=p), rotation=fill(rot.method, n),
            order_axes=fill(rot.method != "none" && order_axes, n),
            sign_anchor=fill(rot.method == "none" ? "none" : string(sign_anchor), n),
            anchor_trait=repeat(rot.anchor_traits; inner=p), loading_scale=fill(string(loading_scale), n))
end

"""
    suggest_lambda_constraint(fit::WideGaussianFit; convention = :lower_triangular,
                              level = :unit, threshold = 0.30, retention_prob = 0.90)

Suggest a loading-constraint matrix for an ordinary wide Gaussian fit with
a shared latent tier. Row names follow the fitted responses and column
names identify factors as `f1`, `f2`, and so on. A `NaN` leaves an entry free
when the matrix is supplied to a Julia fitter.

`convention = "wald_retention"` evaluates the information at the fitted
parameters with the retained response matrix and fixed-effect design.
The varimax threshold rule uses point estimates. Profile-retention
refits for a wide model with its fixed design are a separate route.
"""
function suggest_lambda_constraint(object::WideGaussianFit; convention=:lower_triangular,
        level=:unit, threshold::Real=0.30, retention_prob::Real=0.90,
        sigma_d2=nothing, unit=nothing, site=nothing)
    level = _slc_level(level)
    level === :unit || throw(ArgumentError("This wide Gaussian fit has no unit_obs latent tier."))
    core = object.fit
    core isa GllvmFit || throw(ArgumentError(
        "The wide suggestion currently requires a Gaussian fit with a shared latent tier and unique = false."))
    core.model.K > 0 || throw(ArgumentError("This fit has no active unit latent axes."))
    convention = _slc_convention_name(convention)
    convention === :profile_retention && throw(ArgumentError(
        "Profile retention requires refits with the wide fixed-effect design and is not available on this route."))
    suggestion = if convention === :wald_retention
        _slc_sigma_site!(sigma_d2, site)
        _slc_check_retention_args(convention, threshold, retention_prob)
        any(ismissing, object.responses) && throw(ArgumentError(
            "The wide Wald suggestion requires complete fitted responses."))
        _suggest_lambda_retention(core, object.traits, core.model.K;
            y=Matrix{Float64}(object.responses), X=object.design,
            convention, level, threshold, retention_prob)
    else
        suggest_lambda_constraint(core; trait_names=object.traits, convention,
                                  level, threshold, retention_prob, sigma_d2, site, unit)
    end
    rows = copy(object.traits)
    columns = Tuple("f$j" for j in axes(suggestion.constraint, 2))
    hint = "gllvm(@formula(value ~ 0), Y_centered, (;); K = $(suggestion.d), lambda_constraint = result.constraint)"
    return (; suggestion..., constraint=_GaussianNamedMatrix(suggestion.constraint, rows, columns),
            usage_hint=hint)
end

"""
    suggest_lambda_constraints(fit::WideGaussianFit;
        methods = ("varimax_threshold", "wald_retention"), kwargs...)

Compare named loading-constraint suggestions for the ordinary wide Gaussian
fit. The summary follows the supplied method order and includes the number
of pinned and free loadings. The recommendation uses the same evidence
ranking as the native Julia fit methods.
"""
function suggest_lambda_constraints(fit::WideGaussianFit;
        methods=("varimax_threshold", "wald_retention"), kwargs...)
    return _suggest_lambda_constraints(methods) do method
        suggest_lambda_constraint(fit; convention=method, kwargs...)
    end
end

"""
    loading_ci(fit::GllvmFit; y, response_names = nothing, method = :wald,
               loading_scale = nothing, conf_level = 0.95, level = :unit)

Return the named R-compatible Wald table for an ordinary confirmatory Gaussian
unit fit. Supply the response matrix used to fit the model and its response
labels in fitted order. Standardized loadings use the fitted unit covariance
and exclude Gaussian observation variance. The method `"wald"` gives symmetric
intervals and `"wald_asym"` gives Fisher-z intervals on the standardized scale.
The native positional `loading_ci(fit, y)` keeps its existing conventions.
"""
function loading_ci(fit::GllvmFit; y::AbstractMatrix, response_names=nothing,
        method=:wald, loading_scale=nothing, conf_level::Real=0.95,
        level=:unit, sigma_d2=nothing)
    level = _slc_level(level)
    level === :unit || throw(ArgumentError("The named confirmatory loading table supports level = unit."))
    method isa Union{Symbol,AbstractString} ||
        throw(ArgumentError("method must be wald or wald_asym."))
    method = Symbol(method)
    method in (:wald, :wald_asym) ||
        throw(ArgumentError("The named loading table supports wald and wald_asym intervals."))
    scale = loading_scale === nothing ? (method === :wald_asym ? :standardized : :raw) :
            loading_scale
    scale isa Union{Symbol,AbstractString} && Symbol(scale) in (:raw, :standardized) ||
        throw(ArgumentError("loading_scale must be raw or standardized."))
    scale = Symbol(scale)
    method === :wald_asym && scale === :raw &&
        throw(ArgumentError("wald_asym requires loading_scale = standardized."))
    0 < conf_level < 1 || throw(ArgumentError("conf_level must be in (0, 1)."))
    sigma_d2 === nothing || @warn "sigma_d2 is deprecated and ignored. The standardized scale uses fitted unit covariance."

    _slc_is_ordinary_unit(fit, :unit) ||
        throw(ArgumentError("The named loading report requires an ordinary Gaussian unit tier."))
    pins = get(fit.pars, :lambda_constraint, nothing)
    (pins === nothing || all(isnan, pins)) &&
        throw(ArgumentError("The named loading table requires at least one confirmatory pin."))
    Λ = fit.pars.Λ
    p, d = size(Λ)
    size(y, 1) == p || throw(DimensionMismatch("y must have $p fitted response rows."))
    if scale === :standardized
        all(v -> isfinite(v) && v > 0, sum(abs2, Λ; dims=2)) ||
            throw(ArgumentError("Standardization requires positive finite fitted unit variance for every response."))
    end
    labels = _covariance_response_names(fit, response_names)
    pinned = vec(.!isnan.(pins))
    θ = fit.pars.θ_packed
    spec = _derived_spec(fit)
    rotation = Matrix{Float64}(I, d, d)
    transform = scale === :raw ?
        (t -> vec(_derived_unpack(t, spec).Λ_B)) :
        (t -> vec(_slc_rho_rotated(t, spec, rotation, :unit)))
    estimate = transform(θ)
    covariance, pd = _confirmatory_loading_covariance(fit, y)
    n = p * d
    if pd
        J = ForwardDiff.jacobian(transform, θ)
        se = sqrt.(max.(diag(J * covariance * J'), 0.0))
        if scale === :raw
            se[pinned] .= 0.0
        else
            # A response with a single nonzero loading and all other loadings
            # fixed at zero has a constant standardized loading of ±1.
            for k in 1:d, i in 1:p
                if !iszero(Λ[i, k]) && all(j -> j == k ||
                        (iszero(Λ[i, j]) && _raw_loading_fixed(fit, i, j, :B)), 1:d)
                    idx = i + (k - 1) * p
                    estimate[idx] = sign(Λ[i, k])
                    se[idx] = 0.0
                end
            end
        end
        crit = quantile(Normal(), 0.5 + conf_level / 2)
        lower, upper = _r_named_loading_bounds(estimate, se, method, crit)
    else
        @warn "The fitted Hessian is not positive definite. Wald loading intervals are unavailable."
        se, lower, upper = fill(missing, n), fill(missing, n), fill(missing, n)
    end
    status = pd ? "ok" : "not_available_non_positive_definite_hessian"
    return (; trait=repeat(labels, d), axis=repeat(["LV$k" for k in 1:d]; inner=p),
            estimate, se, lower, upper, method=fill(String(method), n),
            loading_scale=fill(String(scale), n), pinned, pd_hessian=fill(pd, n),
            ci_status=fill(status, n))
end

function _r_named_loading_bounds(estimate, se, method, crit)
    method === :wald && return (estimate .- crit .* se, estimate .+ crit .* se)
    all(isfinite, estimate) && all(isfinite, se) ||
        throw(ArgumentError("Standardized estimates and standard errors must be finite."))
    any((se .> 0) .& (abs.(estimate) .>= 1 - sqrt(eps()))) &&
        throw(ArgumentError("Fisher-z intervals are unavailable at |rho| = 1 with a positive standard error."))
    clipped = clamp.(estimate, -1 + eps(), 1 - eps())
    z = atanh.(clipped)
    step = crit .* se ./ max.(1 .- clipped .^ 2, eps())
    fixed = iszero.(se)
    return (ifelse.(fixed, estimate, tanh.(z .- step)),
            ifelse.(fixed, estimate, tanh.(z .+ step)))
end

"""
    flag_unreliable_loadings(fit::GllvmFit; y, null_region = (-0.1, 0.1), kwargs...)
    flag_unreliable_loadings(table::NamedTuple; null_region = (-0.1, 0.1),
                             loading_scale = nothing)

Use the named loading table and flag intervals that overlap the closed null
region. Pinned loadings have a missing flag. A table supplied directly must
have one unambiguous loading scale, matching any explicitly requested scale.
"""
function flag_unreliable_loadings(fit::GllvmFit; y::AbstractMatrix,
                                  null_region=(-0.1, 0.1), kwargs...)
    return flag_unreliable_loadings(loading_ci(fit; y, kwargs...); null_region)
end

function flag_unreliable_loadings(table::NamedTuple; null_region=(-0.1, 0.1), loading_scale=nothing)
    fields = (:estimate, :lower, :upper, :pinned, :loading_scale)
    all(name -> hasproperty(table, name) && getproperty(table, name) isa AbstractVector, fields) ||
        throw(ArgumentError("Pass a named loading table with estimate, lower, upper, pinned and loading_scale columns."))
    n = length(table.estimate)
    all(name -> length(getproperty(table, name)) == n, fields) ||
        throw(DimensionMismatch("The loading table columns must have matching lengths."))
    scales = unique(string.(skipmissing(table.loading_scale)))
    length(scales) == 1 && only(scales) in ("raw", "standardized") ||
        throw(ArgumentError("The table must have one unambiguous loading scale."))
    loading_scale === nothing || string(loading_scale) == only(scales) ||
        throw(ArgumentError("loading_scale does not match the interval table."))
    null_region isa Union{Tuple,AbstractVector} && length(null_region) == 2 &&
        all(x -> x isa Real && !(x isa Bool), null_region) && null_region[1] < null_region[2] ||
        throw(ArgumentError("null_region must contain two ordered numbers."))
    a, b = Float64.(null_region)
    flag = map(table.lower, table.upper, table.pinned) do lo, hi, pin
        ismissing(pin) && return missing
        pin && return missing
        above = _flag_bound_unknown(hi) ? missing : hi >= a
        below = _flag_bound_unknown(lo) ? missing : lo <= b
        return above & below
    end
    return (; table..., unreliable=flag, null_region_lo=fill(a, n), null_region_hi=fill(b, n))
end
