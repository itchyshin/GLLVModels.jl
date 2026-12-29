# The two projected fields share a tip kernel but estimate independent
# response-loading blocks. The core fit's synthetic units stay internal.
struct _PhyloSlopeFormulaFit{T} <: StatsAPI.StatisticalModel
    fit::GaussianSourcesFit
    frame::T
    response_labels::Vector{String}
    response::Symbol
    unit::Symbol
    group::Symbol
    predictor::Symbol
end

StatsAPI.coef(f::_PhyloSlopeFormulaFit) = copy(f.fit.beta)
StatsAPI.coefnames(f::_PhyloSlopeFormulaFit) = copy(f.fit.coefficient_names)
StatsAPI.loglikelihood(f::_PhyloSlopeFormulaFit) = f.fit.loglik
StatsAPI.nobs(f::_PhyloSlopeFormulaFit) = f.fit.observations
StatsAPI.dof(f::_PhyloSlopeFormulaFit) = length(f.fit.parameters)
modelframe(f::_PhyloSlopeFormulaFit) = map(copy, f.frame)

function _quoted_phylo_slope_bar(term)
    Meta.isexpr(term, :call) && first(term.args) === :phylo_latent || return nothing
    for argument in term.args[2:end]
        Meta.isexpr(argument, :call, 3) && first(argument.args) === :| || continue
        lhs = argument.args[2]
        lhs isa Expr && lhs.head === :call && first(lhs.args) === :+ &&
            1 in lhs.args[2:end] && return argument
    end
    return nothing
end

function _fit_quoted_phylo_slope(lhs, term, fixed, bar, data; unit, response,
        kernel_env, kernel_labels, trait=nothing, cluster=nothing, phylo_tree=nothing,
        integration=:laplace, estimator=:ML, REML=false, se=nothing, iterations=500, g_tol=1e-6)
    lhs isa Symbol || throw(ArgumentError("phylo_latent random slopes require a measured long-format response column"))
    basis, group = bar.args[2:3]
    group isa Symbol && Meta.isexpr(basis, :call, 3) && basis.args[2] === 1 &&
        basis.args[3] isa Symbol ||
        throw(ArgumentError("use phylo_latent(1 + predictor | group, d = 1)"))
    predictor = basis.args[3]
    options = _quoted_kernel_options(term, (:species, :d, :tree, :unique, :rho))
    d = get(options, :d, 1)
    isequal(d, 1) && !(d isa Bool) && get(options, :unique, false) === false &&
        isequal(get(options, :rho, 1), 1) ||
        throw(ArgumentError("phylo_latent random slopes require rank one, unique=false and rho=1"))
    se === false && REML === false && estimator in (:ML, "ML") &&
        integration in (:laplace, "laplace") ||
        throw(ArgumentError("use Gaussian ML and specify se=false for phylo_latent random slopes"))
    kernel_labels === nothing || throw(ArgumentError("phylo_latent random slope labels come from the tree tips"))
    if haskey(options, :tree)
        phylo_tree === nothing || throw(ArgumentError("supply one phylogenetic tree"))
        phylo_tree = _resolve_response_source(:tree, options[:tree], kernel_env)
    end
    phylo_tree === nothing && throw(ArgumentError("supply phylo_tree or a tree reference in phylo_latent"))
    for (name, selector) in ((:unit, unit), (:cluster, cluster), (:response, response), (:trait, trait))
        selector isa Union{Nothing,Symbol,AbstractString} ||
            throw(ArgumentError("`$name` must name one column"))
    end
    cluster === nothing || Symbol(cluster) === group ||
        throw(ArgumentError("cluster must name the grouping column in phylo_latent"))
    cols = Tables.columntable(data)
    unit_key = _long_column_selector(unit, nothing,
        haskey(cols, :unit) ? :unit : :site, :unit, :site)
    fallback = haskey(cols, :response) ? :response : :trait
    trait_key = _long_column_selector(response, trait === nothing ? nothing : Symbol(trait),
        fallback, :response, :trait)
    length(fixed) == 2 && count(==(0), fixed) == 1 && count(==(trait_key), fixed) == 1 ||
        throw(ArgumentError("use 0 + $trait_key for separate response means"))
    fields = unique([lhs, trait_key, unit_key, group, predictor])
    all(key -> haskey(cols, key), fields) ||
        throw(ArgumentError("long data must contain the measured response, response ID, unit, group and slope predictor"))
    y, x = cols[lhs], cols[predictor]
    all(v -> v isa Real && !(v isa Bool) && isfinite(Float64(v)), y) &&
        all(v -> v isa Real && !(v isa Bool) && isfinite(Float64(v)), x) ||
        throw(ArgumentError("phylo_latent random slopes require complete finite measurements and predictors"))
    for key in unique([trait_key, unit_key, group])
        all(v -> !ismissing(v) && v !== nothing && !(v isa AbstractFloat && !isfinite(v)), cols[key]) ||
            throw(ArgumentError("`$key` must contain complete labels"))
    end
    _quoted_kernel_groups(cols, unit_key, group)
    phy, tip_labels = _phylo_latent_tree_precision(phylo_tree)
    tip_lookup = Dict(label => i for (i, label) in enumerate(tip_labels))
    tip = [get(tip_lookup, string(label), 0) for label in cols[group]]
    all(!iszero, tip) && length(unique(tip)) >= 2 ||
        throw(ArgumentError("the tree must contain every observed group and at least two must be measured"))
    K = _response_precision_covariance(phy.Q, phy.species_aug_id)

    observed = Set(cols[trait_key])
    allunique(string.(collect(observed))) ||
        throw(ArgumentError("response labels must have distinct displayed names"))
    response_values = string.(filter(in(observed), StatsModels.levels(cols[trait_key])))
    p, n = length(response_values), length(y)
    p >= 2 || throw(ArgumentError("phylo_latent random slopes require multiple responses"))
    response_lookup = Dict(label => i for (i, label) in enumerate(response_values))
    row_cells = [CartesianIndex(response_lookup[string(label)], i)
                 for (i, label) in enumerate(cols[trait_key])]
    P = zeros(n, length(tip_labels))
    P[CartesianIndex.(eachindex(tip), tip)] .= 1
    sources = [
        SourceCovariance(K, P; name=:intercept, mode=:latent, rank=1),
        SourceCovariance(K, Diagonal(Float64.(x)) * P; name=:slope, mode=:latent, rank=1),
    ]
    Y = fill(NaN, p, n)
    Y[row_cells] = y
    mask = falses(p, n)
    mask[row_cells] .= true
    coefficient_names = string.(trait_key, response_values)
    fit = _fit_masked_gaussian_rank(Y, mask, sources; X=nothing, coefficient_names,
        sigma_eps_fixed=nothing, g_tol, iterations, optimizer=nothing, analytic_gradient=true)
    frame = (; (key => copy(cols[key]) for key in fields)...)
    return _PhyloSlopeFormulaFit(fit, frame, response_values, trait_key, unit_key, group, predictor)
end

struct _PhyloSlopeSigma{M}
    intercept::M
    slope::M
    Lambda_intercept::Vector{Float64}
    Lambda_slope::Vector{Float64}
    level::Symbol
    part::Symbol
    header::String
    notes::NTuple{2,String}
end

function extract_Sigma(f::_PhyloSlopeFormulaFit; level=:unit, part=:total, link_residual=:auto)
    level in (:phy_slope, "phy_slope") || throw(ArgumentError("use level = :phy_slope for this fitted phylogenetic slope"))
    part in (:total, "total", :shared, "shared", :unique, "unique", :psi, "psi") ||
        throw(ArgumentError("part must be total, shared, unique or psi"))
    link_residual in (:auto, "auto", :none, "none") ||
        throw(ArgumentError("link_residual must be auto or none"))
    labels = f.response_labels
    first_block, second_block = f.fit.trait_covariances
    beta_count = length(f.fit.beta)
    p = length(labels)
    intercept = _GaussianNamedMatrix(copy(first_block), copy(labels), Tuple(labels))
    slope = _GaussianNamedMatrix(copy(second_block), copy(labels), Tuple(labels))
    intercept_loadings = f.fit.parameters[beta_count .+ (1:p)]
    slope_loadings = f.fit.parameters[(beta_count + p) .+ (1:p)]
    return _PhyloSlopeSigma(intercept, slope, intercept_loadings, slope_loadings,
        :phy_slope, Symbol(part), "phylo_latent",
        ("phylo_latent random slope: block-diagonal across LHS columns.",
         "The per-column cross-trait covariances are Lambda_k Lambda_k^T."))
end

function _show_phylo_slope_matrix(io, matrix)
    rows = [@sprintf("%.3f", value) for value in matrix.values]
    row_width = maximum(length, matrix.rownames) + 2
    widths = [max(length(matrix.colnames[j]), maximum(length, rows[:, j])) + 1
              for j in axes(rows, 2)]
    print(io, " "^row_width)
    println(io, join(lpad(matrix.colnames[j], widths[j]) for j in axes(rows, 2)))
    for i in axes(rows, 1)
        print(io, rpad(matrix.rownames[i], row_width))
        println(io, join(lpad(rows[i, j], widths[j]) for j in axes(rows, 2)))
    end
end

function Base.show(io::IO, ::MIME"text/plain", result::_PhyloSlopeSigma)
    println(io, result.header, " random slope -- per-LHS-column cross-trait Sigma")
    println(io, "(block-diagonal across LHS columns; no intercept-slope correlation)\n")
    println(io, "Sigma (intercept column):")
    _show_phylo_slope_matrix(io, result.intercept)
    println(io, "\nSigma (slope column):")
    _show_phylo_slope_matrix(io, result.slope)
    println(io)
    for note in result.notes
        println(io, "  ", note)
    end
end

Base.show(io::IO, result::_PhyloSlopeSigma) = show(io, MIME"text/plain"(), result)
