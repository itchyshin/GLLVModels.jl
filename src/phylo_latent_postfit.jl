# Post-fit twin of gllvmTMB's `extract_phylo_signal()` for the phylo_latent
# twin (`fit_phylo_latent_gllvm`), at gllvmTMB P1 (R/extract-omega.R:468-640).
# `extract_Sigma(fit; level = :phy)` is served by the existing
# PrecisionMultivariateFit method in `destination_b_postfit.jl`, where `:phy`
# is R's level name and `:phylo` the earlier Julia spelling.

"""
    extract_phylo_signal(fit::PrecisionMultivariateFit; ci = false, rule = :native,
                         response_names = nothing, link_residual = :none, method = :profile)
    extract_phylo_signal(fit::GaussianSourcesFit; ci = false, rule = :gllvmtmb,
                         method = :profile, conf_level = 0.95,
                         response_names = nothing, link_residual = :none,
                         phylo_level = nothing, cluster_level = nothing)

Per-trait phylogenetic signal of a [`fit_phylo_latent_gllvm`](@ref) (or any
[`PrecisionMultivariateFit`](@ref)) fit, R's `extract_phylo_signal()` point
estimate: `H2[t] = Sigma_phy[t,t] / V_eta[t]` with
`V_eta[t] = Sigma_phy[t,t] + Sigma_non[t,t] + Psi_non[t,t]`, the
species-level latent variance. The observation residual is not part of this
estimand. This fit has no species-level non-phylogenetic component, so
`Sigma_non = Psi_non = 0`, `H2 = 1` for every trait, `C2_non = Psi = 0`, and
`V_eta = diag(Sigma_phy)` (including the phylogenetic unique variance when
`unique = true`), exactly as R reports for a bare `phylo_latent()` fit.

Returns a column table `(trait, H2, C2_non, Psi, V_eta)`. A
`PrecisionMultivariateFit` supports the point report.

Use `rule = :gllvmtmb` for the pinned R point report on the checked
bare Gaussian phylogenetic fit or an ordinary Gaussian fit with one
dense kernel. Supply `response_names` in fitted order. The denominator
is the diagonal of the fitted response covariance. It excludes
observation residual variance. `link_residual = "auto"` adds the link
variance share column, zero for a positive Gaussian denominator.

For a crossed Gaussian fit made with explicit sources, use `phylo_level`
and `cluster_level` to select the response covariance and the
independent diagonal on the same cluster grouping. A unit-level source
on a different grouping is excluded. The denominator contains the
phylogenetic response variance and the selected non-phylogenetic
cluster variance. The latter contributes to `Psi`.
For a complete Gaussian fit with exactly these two diagonal sources and a
unit-diagonal phylogenetic kernel, `ci = true` adds `H2_lower`, `H2_upper`
and `H2_method` to the report. Both `method = :profile` and `:wald` return
the pinned numeric Wald interval. Set `conf_level` for its confidence level.
See [`profile_ci_phylo_signal`](@ref).
"""
function extract_phylo_signal(fit::PrecisionMultivariateFit; ci::Bool=false, rule=:native,
        response_names=nothing, link_residual=:none, method=:profile)
    if rule === :gllvmtmb
        covariance = extract_Sigma(fit; level=:phy, part=:total).Sigma
        return _r_gaussian_phylo_signal(covariance; ci, response_names, link_residual, method)
    end
    rule === :native || throw(ArgumentError("Use rule = :native or :gllvmtmb."))
    response_names === nothing && link_residual === :none && method === :profile ||
        throw(ArgumentError("response_names, link_residual and method require rule = :gllvmtmb."))
    ci && throw(ArgumentError("phylogenetic signal intervals are outside the " *
        "A14/A15 first-order scope (GJL-GATE-PHYLO-LATENT-SIGNAL-CI)"))
    total = extract_Sigma(fit; level = :phy, part = :total).Sigma
    v_eta = collect(Float64, diag(total))
    n = length(v_eta)
    h2 = [v > 0 ? v / v : NaN for v in v_eta]
    return (trait = ["trait$(t)" for t in 1:n], H2 = h2, C2_non = zeros(n),
            Psi = zeros(n), V_eta = v_eta)
end

function extract_phylo_signal(fit::GaussianSourcesFit; ci::Bool=false, rule=:gllvmtmb,
        response_names=nothing, link_residual=:none, method=:profile, conf_level=0.95,
        phylo_level=nothing, cluster_level=nothing)
    rule === :gllvmtmb || throw(ArgumentError("Use rule = :gllvmtmb for the kernel signal report."))
    if length(fit.sources) == 1 && phylo_level === nothing && cluster_level === nothing
        return _r_gaussian_phylo_signal(only(fit.trait_covariances);
                                      ci, response_names, link_residual, method)
    end
    phylo = _signal_source_index(fit.sources, phylo_level, :phylo_level)
    cluster = _signal_source_index(fit.sources, cluster_level, :cluster_level)
    phylo != cluster || throw(ArgumentError("phylo_level and cluster_level must name separate sources."))
    phylo_source = fit.sources[phylo]
    cluster_source = fit.sources[cluster]
    partition = _signal_source_partition(phylo_source)
    _signal_source_partition(cluster_source) == partition || throw(ArgumentError(
        "cluster_level must have the same fitted grouping as phylo_level."))
    cluster_source.mode === :indep && cluster_source.covariance == I ||
        throw(ArgumentError("cluster_level must name an independent cluster diagonal with an identity grouping covariance."))
    provider = phylo_source.covariance
    observed_nodes = findall(!iszero, vec(sum(phylo_source.projection; dims=1)))
    observed_provider = view(provider, observed_nodes, observed_nodes)
    if isdiag(observed_provider) && allequal(diag(observed_provider))
        throw(ArgumentError("The selected phylogenetic and cluster grouping covariances are proportional."))
    end
    for (index, source) in pairs(fit.sources)
        index in (phylo, cluster) && continue
        _signal_source_partition(source) == partition && throw(ArgumentError(
            "The fitted source $(source.name) also uses the phylogenetic grouping. The crossed signal report supports one ordinary cluster source."))
    end
    if ci && link_residual isa Union{Symbol,AbstractString} && Symbol(link_residual) === :none &&
             method isa Union{Symbol,AbstractString} && Symbol(method) in (:profile, :wald)
        labels = response_names === nothing && fit.prediction_frame !== nothing ?
                 fit.prediction_frame.responses : response_names
        point = _r_gaussian_phylo_signal(fit.trait_covariances[phylo];
            ci=false, response_names=labels, link_residual, method,
            cluster_variance=diag(fit.trait_covariances[cluster]))
        intervals = profile_ci_phylo_signal(fit; level=conf_level, phylo_level,
                                             cluster_level, response_names=labels)
        return (; point..., H2_lower=getproperty.(intervals, :lower),
                  H2_upper=getproperty.(intervals, :upper),
                  H2_method=getproperty.(intervals, :method))
    end
    return _r_gaussian_phylo_signal(fit.trait_covariances[phylo];
        ci, response_names, link_residual, method,
        cluster_variance=diag(fit.trait_covariances[cluster]))
end

function _signal_source_index(sources, level, keyword)
    level isa Union{Symbol,AbstractString} ||
        throw(ArgumentError("$keyword must name a fitted source explicitly."))
    index = findfirst(source -> source.name === Symbol(level), sources)
    index === nothing && throw(ArgumentError("$keyword does not name a fitted source: $(repr(level))."))
    return index
end

function _signal_source_partition(source)
    # Number groups by first appearance so equivalent projections can use different node labels.
    groups = Dict{Int,Int}()
    return map(eachrow(source.projection)) do row
        node = findfirst(isone, row)
        node !== nothing && count(!iszero, row) == 1 ||
            throw(ArgumentError("The fitted source $(source.name) must use a single grouping level per unit."))
        return get!(() -> length(groups) + 1, groups, node)
    end
end

function _r_gaussian_phylo_signal(covariance; ci, response_names, link_residual, method,
                                 cluster_variance=zeros(size(covariance, 1)))
    link_residual isa Union{Symbol,AbstractString} && Symbol(link_residual) in (:none, :auto) ||
        throw(ArgumentError("link_residual must be none or auto."))
    method isa Union{Symbol,AbstractString} && Symbol(method) in (:profile, :wald, :bootstrap) ||
        throw(ArgumentError("method must be profile, wald, or bootstrap."))
    auto = Symbol(link_residual) === :auto
    ci && auto && throw(ArgumentError("ci = true is not implemented with link_residual = auto."))
    ci && throw(ArgumentError("Intervals are outside this Gaussian phylogenetic point report."))
    phylo_variance = diag(covariance)
    v_eta = phylo_variance .+ cluster_variance
    labels = _bridge_prediction_names(response_names, length(v_eta), "trait")
    available = isfinite.(v_eta) .& (v_eta .> 0)
    h2 = ifelse.(available, phylo_variance ./ v_eta, missing)
    other = ifelse.(available, 0.0, missing)
    psi = ifelse.(available, cluster_variance ./ v_eta, missing)
    point = (trait=labels, H2=h2, C2_non=other, Psi=psi)
    return auto ? (; point..., link_residual=copy(other), V_eta=v_eta) :
                  (; point..., V_eta=v_eta)
end
