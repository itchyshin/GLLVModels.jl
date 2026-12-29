function _phylo_diagonal_profile_sources(fit, phylo_level, cluster_level)
    phylo = _signal_source_index(fit.sources, phylo_level, :phylo_level)
    ordinary = _signal_source_index(fit.sources, cluster_level, :cluster_level)
    phy, iid = fit.sources[phylo], fit.sources[ordinary]
    length(fit.sources) == 2 && phylo != ordinary && phy.mode === :latent &&
        phy.unique && !phy.common && iid.mode === :indep && !iid.common &&
        iid.covariance == I ||
        throw(ArgumentError("The diagonal signal profile requires phylo_latent(..., unique = true) and an independent per-response diagonal."))
    _signal_source_partition(phy) == _signal_source_partition(iid) ||
        throw(ArgumentError("The two profile sources must use the same grouping."))
    all(x -> isapprox(x, 1; atol=2e-8, rtol=0), diag(phy.covariance)) ||
        throw(ArgumentError("The phylogenetic profile requires a unit-diagonal kernel."))
    return phylo, ordinary
end

# With equal replication, orthonormal group means and within-group
# contrasts split the same dense marginal covariance. Diagonalizing
# the grouping kernel then leaves one p-by-p block per observed group.
function _phylo_diagonal_profile_likelihood(fit, phylo, ordinary)
    dense = _phylo_signal_likelihood(fit)
    p, n = fit.response_shape
    source = fit.sources[phylo]
    counts = vec(sum(source.projection; dims=1))
    observed = findall(>(0), counts)
    isempty(observed) && return dense
    repetitions = counts[first(observed)]
    all(==(repetitions), counts[observed]) || return dense
    eig = eigen(Symmetric(source.covariance[observed, observed]))
    basis = source.projection[:, observed] * eig.vectors / sqrt(repetitions)
    Y = reshape(fit.observed_response, p, n)
    Z = Y * basis
    within = vec(Y - Z * basis')
    q = length(fit.beta)
    design = Matrix{Float64}(undef, length(Z), q)
    within_design = similar(fit.mean_design)
    for j in 1:q
        X = reshape(view(fit.mean_design, :, j), p, n)
        projected = X * basis
        design[:, j] = vec(projected)
        within_design[:, j] = vec(X - projected * basis')
    end
    contrast_count = p * (n - length(observed))
    last_source = q + sum(s -> _source_nparams(s, p), fit.sources)
    function likelihood(theta)
        invalid = oftype(first(theta), Inf)
        all(isfinite, theta) || return invalid
        beta = view(theta, 1:q)
        B = _source_trait_covariances(fit.sources, p, view(theta, q+1:last_source))
        variance = fit.residual_fixed ? fit.sigma_eps^2 : exp(2theta[end])
        isfinite(variance) && variance > 0 || return invalid
        residual = reshape(vec(Z) - design * beta, size(Z))
        value = length(Y) * log(2pi) + contrast_count * log(variance) +
                sum(abs2, within - within_design * beta) / variance
        for k in eachindex(observed)
            V = repetitions * (eig.values[k] * B[phylo] + B[ordinary]) + variance * I
            all(isfinite, V) || return invalid
            factor = cholesky(Symmetric(V); check=false)
            issuccess(factor) || return invalid
            r = view(residual, :, k)
            value += logdet(factor) + dot(r, factor \ r)
        end
        return value / 2
    end
    isapprox(likelihood(fit.parameters), -fit.loglik; atol=1e-8, rtol=1e-8) ||
        throw(ArgumentError("Unable to replay the balanced phylogenetic likelihood."))
    return likelihood
end

function _phylo_diagonal_profile_deviance(nll, mle, phylo_coord, ordinary_coord)
    center = 2 * (mle[phylo_coord] - mle[ordinary_coord])
    baseline = nll(mle)
    free = filter(!=(phylo_coord), eachindex(mle))
    ordinary_idx = findfirst(==(ordinary_coord), free)
    ordinates = [center]
    starts = [mle[free]]
    losses = [0.0]
    options = Optim.Options(g_tol=1e-6, iterations=250)

    function deviance(logratio)
        found = findfirst(==(logratio), ordinates)
        found === nothing || return losses[found]
        nearest = argmin(abs.(ordinates .- logratio))
        function conditional(par)
            log_sd_phylo = par[ordinary_idx] + logratio / 2
            full = [i == phylo_coord ? log_sd_phylo : par[i > phylo_coord ? i-1 : i]
                    for i in eachindex(mle)]
            return nll(full)
        end
        result = Optim.optimize(conditional, copy(starts[nearest]), Optim.LBFGS(),
                                options; autodiff=:forward)
        value = Optim.minimum(result)
        (Optim.converged(result) || Optim.g_residual(result) <= 1e-4) &&
            isfinite(value) && value >= baseline - 1e-5 || return NaN
        loss = max(0.0, 2 * (value - baseline))
        push!(ordinates, logratio)
        push!(starts, Optim.minimizer(result))
        push!(losses, loss)
        return loss
    end
    return center, deviance
end

function _phylo_diagonal_profile_bound(deviance, center, cutoff, side)
    inner, inner_loss = center, 0.0
    for distance in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
        outer = center + side * distance
        outer_loss = deviance(outer)
        isfinite(outer_loss) || return missing
        if outer_loss >= cutoff
            bound = _profile_root_falsepos(deviance, inner, outer, inner_loss, outer_loss, cutoff)
            return isfinite(bound) ? _tw_logistic(bound) : missing
        end
        # A stable limiting loss below the cutoff leaves the natural endpoint in the interval.
        if distance == 32.0 && isapprox(outer_loss, inner_loss; rtol=0, atol=1e-4)
            return side < 0 ? 0.0 : 1.0
        end
        inner, inner_loss = outer, outer_loss
    end
    return missing
end

"""
    profile_phylo_signal(fit::GaussianSourcesFit; trait_idx=nothing, n_grid=21,
                         grid_extent=4, conf_level=0.95, phylo_level=:phy,
                         cluster_level=:cluster, response_names=nothing)

Profile the diagonal phylogenetic variance divided by the sum of the
phylogenetic and ordinary diagonals. Use a complete Gaussian fit with a
unit-diagonal phylogenetic kernel, `phylo_latent(..., unique = true)` and
`indep(...)` at the same grouping level. The loading covariance contributes
to the fitted likelihood. The ratio excludes the loading covariance and
observation variance.

Select one-based indices in fitted response order with `trait_idx`. The
returned columns give the exact constrained objective evaluated at the
R-style grid, likelihood-ratio deviance and fitted diagonal share.
`refit_bounds` holds the interval results from the same constrained
likelihood. Unresolved bounds are `missing`. The point extractor
[`extract_phylo_signal`](@ref) reports the total phylogenetic share.
"""
function profile_phylo_signal(fit::GaussianSourcesFit;
        trait_idx=nothing, n_grid=21, grid_extent=4, conf_level=0.95,
        phylo_level=:phy, cluster_level=:cluster, response_names=nothing)
    conf_level isa Real && !(conf_level isa Bool) && 0 < conf_level < 1 ||
        throw(ArgumentError("conf_level must be a single number in (0, 1)."))
    n_grid isa Integer && !(n_grid isa Bool) && n_grid > 0 ||
        throw(ArgumentError("n_grid must be a positive integer."))
    grid_extent isa Real && !(grid_extent isa Bool) && isfinite(grid_extent) && grid_extent > 0 ||
        throw(ArgumentError("grid_extent must be finite and positive."))
    phylo, ordinary = _phylo_diagonal_profile_sources(fit, phylo_level, cluster_level)
    p = first(fit.response_shape)
    requested = trait_idx === nothing ? (1:p) :
                trait_idx isa Union{AbstractVector,Tuple} ? trait_idx : (trait_idx,)
    all(i -> i isa Integer && !(i isa Bool) && 1 <= i <= p, requested) ||
        throw(ArgumentError("trait_idx must contain one-based response indices."))
    fit.converged || throw(ArgumentError("The phylogenetic profile requires a converged fit."))
    nll = _phylo_diagonal_profile_likelihood(fit, phylo, ordinary)
    labels = _bridge_prediction_names(response_names === nothing && fit.prediction_frame !== nothing ?
                                       fit.prediction_frame.responses : response_names, p, "trait")
    cutoff = quantile(Chisq(1), conf_level)
    rank_coordinates = rr_theta_len(p, fit.sources[phylo].rank)
    target = String[]
    profile_value = Float64[]
    objective = Union{Missing,Float64}[]
    delta_deviance = Union{Missing,Float64}[]
    estimate = Float64[]
    bounds = NamedTuple[]
    for i in requested
        label = "phylo_signal:$(labels[i])"
        ph = _phylo_signal_diag_coordinate(fit, phylo, i) + rank_coordinates
        non = _phylo_signal_diag_coordinate(fit, ordinary, i)
        center, deviance = _phylo_diagonal_profile_deviance(nll, fit.parameters, ph, non)
        h2 = _tw_logistic(center)
        scale = max(min(h2 - 0.001, 0.999 - h2) / 2 + 0.05, 0.15)
        half_width = grid_extent * scale / 2
        lo, hi = clamp.((h2 - half_width, h2 + half_width), 0.001, 0.999)
        grid = n_grid == 1 ? (lo,) : range(lo, hi; length=n_grid)
        for value in grid
            loss = deviance(log(value) - log1p(-value))
            push!(target, label)
            push!(profile_value, value)
            push!(objective, isfinite(loss) ? -fit.loglik + loss / 2 : missing)
            push!(delta_deviance, isfinite(loss) ? loss : missing)
            push!(estimate, h2)
        end
        lower, upper = (_phylo_diagonal_profile_bound(deviance, center, cutoff, side)
                        for side in (-1, 1))
        push!(bounds, (; target=label, lower, upper))
    end
    return (; target, profile_value, objective, delta_deviance, estimate,
              conf_level=fill(Float64(conf_level), length(target)),
              quantity=:phylogenetic_diagonal_share, refit_bounds=bounds)
end

struct _PhyloSignalProfileFigure{P}
    panels::P
end

"""
    plot(curve; interval=true)

Draw the result of [`profile_phylo_signal`](@ref) as an SVG figure. Each
target gets its own horizontal scale and the panels share a
likelihood-ratio scale. The blue mark is the fitted diagonal share and
the dotted red line is the likelihood-ratio cutoff.

The green markers use the stored refitted interval endpoints, including
those outside the sampled curve. An unavailable endpoint is omitted.
Use `interval=false` to omit both endpoints.
"""
function plot(curve::NamedTuple{(:target, :profile_value, :objective, :delta_deviance,
                                 :estimate, :conf_level, :quantity, :refit_bounds)};
              interval=true)
    curve.quantity === :phylogenetic_diagonal_share ||
        throw(ArgumentError("Use a phylogenetic diagonal share curve from profile_phylo_signal."))
    isempty(curve.target) && throw(ArgumentError("The phylogenetic profile has no targets to plot."))
    panels = map(sort!(unique(curve.target))) do target
        rows = findall(==(target), curve.target)
        sort!(rows; by=i -> curve.profile_value[i])
        fitted = first(rows)
        level = curve.conf_level[fitted]
        points = (; parm=curve.target[rows], parm_value_natural=curve.profile_value[rows],
                   deviance_drop=_plot_num.(curve.delta_deviance[rows]))
        endpoint = interval === true ? findfirst(row -> row.target == target, curve.refit_bounds) : nothing
        lower, upper = if endpoint === nothing
            (missing, missing)
        else
            bounds = curve.refit_bounds[endpoint]
            (bounds.lower, bounds.upper)
        end
        bounds = (; estimate_natural=[curve.estimate[fitted]], lower_natural=[lower],
                   upper_natural=[upper], wald_lower_natural=[missing], wald_upper_natural=[missing])
        _KnownScaleProfileFigure(points, bounds, quantile(Chisq(1), level), level)
    end
    return _PhyloSignalProfileFigure(panels)
end

Base.show(io::IO, ::_PhyloSignalProfileFigure) = print(io, "Phylogenetic diagonal share profiles (SVG)")

function Base.show(io::IO, ::MIME"image/svg+xml", figure::_PhyloSignalProfileFigure)
    panels = figure.panels
    columns = min(2, length(panels))
    width, height = 600 * columns, 360 * cld(length(panels), columns)
    cutoff = maximum(panel.cutoff for panel in panels)
    finite = (d for panel in panels for d in panel.curve.deviance_drop if isfinite(d))
    low, high = extrema(finite; init=(0.0, cutoff))
    println(io, """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 $width $height" role="img" aria-label="Profiles of the phylogenetic diagonal share">""")
    for (i, panel) in pairs(panels)
        position = (600 * mod(i - 1, columns), 360 * div(i - 1, columns))
        _show_likelihood_profile(io, panel; position, ylimits=(low, 1.08 * high),
                                 coordinate_label="Phylogenetic diagonal share",
                                 xpadding=0.04, profile_dash="7 4")
    end
    println(io, "</svg>")
end
