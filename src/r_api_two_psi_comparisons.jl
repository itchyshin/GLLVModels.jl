function _two_psi_refit_sources(fit, frame, mode, phylo_vcv, phylo_tree)
    phy = first(fit.sources)
    if phylo_tree !== nothing
        tree, labels = _phylo_latent_tree_precision(phylo_tree)
        covariance = _response_precision_covariance(tree.Q, tree.species_aug_id)
        lookup = Dict(string(label) => i for (i, label) in enumerate(labels))
        ids = [get(lookup, string(group), 0) for group in frame.groups]
        all(!iszero, ids) || throw(ArgumentError("phylo_tree must contain every fitted group"))
        alt_phy = SourceCovariance(covariance; groups=ids, name=:phy, mode)
    elseif phylo_vcv !== nothing
        labels = sort!(unique(frame.groups))
        size(phylo_vcv) == (length(labels), length(labels)) ||
            throw(DimensionMismatch("phylo_vcv must match the sorted fitted groups"))
        covariance = _quoted_relationship_covariance(phylo_vcv, (; key=:vcv, animal=false))
        lookup = Dict(label => i for (i, label) in enumerate(labels))
        ids = [lookup[group] for group in frame.groups]
        alt_phy = SourceCovariance(covariance; groups=ids, name=:phy, mode)
    else
        alt_phy = SourceCovariance(phy.covariance, phy.projection; name=:phy, mode)
    end
    levels = unique(frame.groups)
    lookup = Dict(label => i for (i, label) in enumerate(levels))
    ids = [lookup[group] for group in frame.groups]
    independent = SourceCovariance(Matrix{Float64}(I, length(levels), length(levels));
                                   groups=ids, name=:cluster, mode)
    return [alt_phy, independent]
end

function _two_psi_covariances(fit, labels, diagonal)
    phy = first(fit.trait_covariances)
    other = length(fit.sources) == 2 ? last(fit.trait_covariances) : nothing
    if diagonal
        return (; Sigma_phy_diag=_GaussianNamedVector(diag(phy), copy(labels)),
                Sigma_non_diag=other === nothing ? nothing : _GaussianNamedVector(diag(other), copy(labels)))
    end
    return (; Sigma_phy=_GaussianNamedMatrix(copy(phy), copy(labels), Tuple(labels)),
            Sigma_non=other === nothing ? nothing : _GaussianNamedMatrix(copy(other), copy(labels), Tuple(labels)))
end

function _two_psi_lr(fit, alt, diagonal)
    if alt === nothing || length(fit.sources) == 1
        return (; loglik_joint=[missing], loglik_alt=[missing],
                chi2=[missing], df=[missing], p_value=[missing])
    end
    full, reduced = diagonal ? (fit, alt) : (alt, fit)
    chi2 = 2 * (loglikelihood(full) - loglikelihood(reduced))
    df = dof(full) - dof(reduced)
    return (; loglik_joint=[loglikelihood(fit)], loglik_alt=[loglikelihood(alt)],
            chi2=[chi2], df=[df],
            p_value=[isfinite(chi2) && df > 0 ? ccdf(Chisq(df), max(chi2, 0)) : missing])
end

function _two_psi_boundary_flags(fit)
    fit === nothing && return String[]
    phy = first(fit.sources)
    p = first(fit.response_shape)
    flags = String[]
    if length(fit.sources) == 2 && last(fit.sources).mode === :dep
        offset = length(fit.beta) + _source_nparams(phy, p)
        L = unpack_lambda(view(fit.parameters, offset + 1:offset + rr_theta_len(p, p)), p, p)
        any(x -> abs(x) < 1e-3, diag(L)) && push!(flags, "near_zero_B_loading")
    end
    if phy.unique || phy.mode === :indep
        stop = length(fit.beta) + _source_nparams(phy, p)
        count = phy.common ? 1 : p
        sds = exp.(view(fit.parameters, stop - count + 1:stop))
        if any(<(1e-4), sds) || (length(sds) > 1 && minimum(sds) < 1e-3 * maximum(sds))
            push!(flags, "near_zero_sd_phy_diag")
        end
    end
    return flags
end

function _compare_two_psi(fit::GaussianSourcesFit, mode; threshold, phylo_vcv, phylo_tree)
    frame = fit.prediction_frame
    if frame === nothing || fit.observed_response === nothing || isempty(fit.sources) ||
       first(fit.sources).name !== :phy || first(fit.sources).mode !== :latent ||
       !first(fit.sources).unique || length(fit.sources) > 2 ||
       (length(fit.sources) == 2 && (last(fit.sources).name !== :cluster ||
                                    last(fit.sources).mode !== :indep))
        throw(ArgumentError("Fit the complete Gaussian formula with phylo_latent(..., unique = true) and optional cluster indep(...)."))
    end
    source = get(frame, :source_metadata, nothing)
    if source !== nothing
        source.kind === :phylo || throw(ArgumentError("The retained source must be phylogenetic."))
        isone(source.rho) || throw(ArgumentError("The covariance refit requires the unattenuated phylogenetic source."))
    elseif length(fit.sources) == 1
        throw(ArgumentError("Refit the phylogenetic formula to retain its source metadata."))
    end
    diagonal = mode === :indep
    diagonal || frame.unit === frame.group ||
        throw(ArgumentError("compare_dep_vs_two_psi requires unit and cluster to name the same column."))
    threshold isa Real && !(threshold isa Bool) && isfinite(threshold) && threshold >= 0 ||
        throw(ArgumentError("threshold must be finite and nonnegative"))

    sources = _two_psi_refit_sources(fit, frame, mode, phylo_vcv, phylo_tree)
    Y = reshape(fit.observed_response, fit.response_shape)
    fixed_sigma = fit.residual_fixed ? fit.sigma_eps : nothing
    alt = try
        fit_gaussian_sources(Y; sources, X=fit.mean_design,
                             coefficient_names=fit.coefficient_names, sigma_eps_fixed=fixed_sigma)
    catch error
        error isa Union{ArgumentError,PosDefException,SingularException} || rethrow()
        @warn "The $mode covariance refit failed." exception=error
        nothing
    end
    if alt !== nothing
        alt = _with_source_prediction_frame(alt, deepcopy(frame))
    end
    joint = _two_psi_covariances(fit, frame.responses, diagonal)
    alternative = alt === nothing ? map(_ -> nothing, joint) : _two_psi_covariances(alt, frame.responses, diagonal)
    rmse = map(values(joint), values(alternative)) do A, B
        A === nothing || B === nothing ? missing : sqrt(mean(abs2, A - B))
    end
    mag = map(values(joint), values(alternative)) do A, B
        A === nothing || B === nothing ? missing : sqrt(mean(abs2, B))
    end
    relative = map(rmse, mag) do r, m
        !ismissing(m) && isfinite(m) && m > 0 ? r / m : missing
    end
    flags = collect(relative .> threshold)
    magnitude = NamedTuple{(diagonal ? :indep_mag : :dep_mag,)}((collect(mag),))
    agreement = (; component=string.(collect(keys(joint))), rmse=collect(rmse),
                  magnitude..., rel_disagreement=collect(relative), flag=flags)
    flag = all(ismissing, flags) ? missing : any(skipmissing(flags))
    lrt = _two_psi_lr(fit, alt, diagonal)
    boundary = (; joint=_two_psi_boundary_flags(fit), alt=_two_psi_boundary_flags(alt))
    if !isempty(boundary.joint) || !isempty(boundary.alt)
        @info "A fit sits on a boundary. The likelihood-ratio p_value is unreliable." boundary
    end
    shared = (; agreement, flag, threshold, lrt, boundary, alt_fit=alt)
    return diagonal ? (; joint, indep=alternative, shared...) : (; joint=(; joint..., trait_names=copy(frame.responses)), dep=alternative, shared...)
end

"""
    compare_dep_vs_two_psi(fit; threshold=0.1, phylo_vcv=nothing, phylo_tree=nothing)

Refit a complete Gaussian `phylo_latent(..., unique = true)` formula with
unstructured phylogenetic and ordinary response covariances. The fit
requires an unattenuated phylogenetic source. The unit and
cluster selectors must identify the same column. The report contains both
covariance components, the fitted alternative, per-component disagreement,
likelihood-ratio results and boundary flags. It retains the fitted mean
design and any fixed observation SD. A phylogenetic override takes the tree
or a covariance in sorted group order. A disagreement flag indicates that
the relative RMSE exceeds `threshold`.

See [`compare_indep_vs_two_psi`](@ref) for a diagonal alternative. For two
already fitted models use [`compare_fits_dep_vs_two_psi`](@ref).
"""
function compare_dep_vs_two_psi(fit::GaussianSourcesFit;
                               threshold=0.1, phylo_vcv=nothing, phylo_tree=nothing)
    return _compare_two_psi(fit, :dep; threshold, phylo_vcv, phylo_tree)
end

"""
    compare_indep_vs_two_psi(fit; threshold=0.1, phylo_vcv=nothing, phylo_tree=nothing)

Refit a complete Gaussian `phylo_latent(..., unique = true)` formula with
diagonal phylogenetic and ordinary response covariances. This comparison
supports units nested within clusters. It reports the response variances
and compares the paired fit against the diagonal fit. The chi-square
reference is approximate because the loadings are unidentified in the
diagonal model.

See [`compare_dep_vs_two_psi`](@ref) for the full-covariance comparison.
For two already fitted models use [`compare_fits_indep_vs_two_psi`](@ref).
"""
function compare_indep_vs_two_psi(fit::GaussianSourcesFit;
                                 threshold=0.1, phylo_vcv=nothing, phylo_tree=nothing)
    return _compare_two_psi(fit, :indep; threshold, phylo_vcv, phylo_tree)
end
