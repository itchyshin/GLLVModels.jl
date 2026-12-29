# A phylogenetic missing predictor is indexed by the response tips. It is
# detected before the ordinary unit-level imputation parser sees the call.
function _quoted_phylo_impute(impute)
    formula = impute isa NamedTuple && length(impute) == 1 ? only(values(impute)) : impute
    Meta.isexpr(formula, :call, 3) && first(formula.args) === :~ || return nothing
    rhs = last(formula.args)
    Meta.isexpr(rhs, :call) && first(rhs.args) === :phylo || return nothing
    return formula
end

function _phylo_impute_frame(cols, value, response, unit, predictor, tip_order)
    keys = (value, response, unit, predictor)
    allunique(keys) && all(key -> hasproperty(cols, key), keys) ||
        throw(ArgumentError("Measured value, response, unit and predictor must name distinct columns."))
    y, responses, units, x = getproperty.(Ref(cols), keys)
    !any(ismissing, responses) && !any(ismissing, units) ||
        throw(ArgumentError("Response and unit labels must be present on every row."))
    all(v -> v isa Real && isfinite(v), y) ||
        throw(ArgumentError("Phylogenetic mi() requires a complete, finite Gaussian response grid."))
    all(v -> ismissing(v) || (v isa Real && !isinf(v)), x) ||
        throw(ArgumentError("The modelled predictor must contain numeric values or missing values."))
    unique_responses = unique(responses)
    labels = string.(unique_responses)
    tip_rows = _response_source_order(labels, tip_order; allow_superset=true)
    order = sortperm(tip_rows)
    ordered_responses, labels, tip_rows = unique_responses[order], labels[order], tip_rows[order]
    unit_labels = unique(units)
    response_index = Dict(label => i for (i, label) in enumerate(ordered_responses))
    unit_index = Dict(label => i for (i, label) in enumerate(unit_labels))
    Y = Matrix{Float64}(undef, length(labels), length(unit_labels))
    X = Vector{Union{Missing,Float64}}(missing, length(labels))
    seen, seen_response = falses(size(Y)), falses(length(labels))
    for row in eachindex(y)
        i, j = response_index[responses[row]], unit_index[units[row]]
        seen[i,j] && throw(ArgumentError("Each response and unit pair must occur exactly once."))
        v = ismissing(x[row]) || isnan(x[row]) ? missing : Float64(x[row])
        seen_response[i] && !isequal(X[i],v) &&
            throw(ArgumentError("The modelled predictor must have a single value per response tip."))
        Y[i,j], X[i] = y[row], v
        seen[i,j] = seen_response[i] = true
    end
    all(seen) || throw(ArgumentError("Phylogenetic mi() requires one measurement per response and unit."))
    return (; Y, X, labels, tip_rows)
end

function _fit_quoted_phylo_impute(formula, data, covariate; unit, response, kernel_env,
                                   impute, missing=nothing, trait=nothing, cluster=nothing,
                                   se::Bool=true, g_tol::Real=1e-8, iterations::Integer=1000,
                                   kwargs...)
    isempty(kwargs) || throw(ArgumentError("Unsupported phylogenetic mi() options: $(join(keys(kwargs), ", "))."))
    Meta.isexpr(formula,:call,3) && first(formula.args) === :~ ||
        throw(ArgumentError("Use a quoted Gaussian formula with mi(predictor)."))
    missing isa MissControl && missing.predictor == "model" && missing.engine == "laplace" ||
        throw(ArgumentError("Use miss_control(predictor = \"model\", engine = \"laplace\") for phylogenetic mi()."))
    value = formula.args[2]
    value isa Symbol || throw(ArgumentError("Phylogenetic mi() expects a long response table."))
    for selector in (response, trait, unit, cluster)
        selector isa Union{Nothing,Symbol,AbstractString} ||
            throw(ArgumentError("The response, unit and cluster selectors must name columns."))
    end
    response_key = _long_column_selector(response, trait === nothing ? nothing : Symbol(trait),
                                         :response, :response, :trait)
    unit_key = unit === nothing ? :unit : Symbol(unit)
    cluster_key = cluster === nothing ? response_key : Symbol(cluster)
    cluster_key === response_key ||
        throw(ArgumentError("The covariate tree must be grouped by the selected response tip column."))
    predictor = covariate.args[2]
    predictor isa Symbol && (!(impute isa NamedTuple) || only(keys(impute)) === predictor) ||
        throw(ArgumentError("Name the impute entry for the column on the left of its formula."))
    tree_options = _quoted_kernel_options(last(covariate.args), (:formula,:tree); required_keyword=:tree)
    get(tree_options,:formula,nothing) == Expr(:call,:|,1,response_key) ||
        throw(ArgumentError("Use phylo(1 | $response_key, tree = tree) in the predictor formula."))
    tree = _resolve_response_source(:tree,tree_options[:tree],kernel_env)

    terms = _compoisson_formula_terms(last(formula.args))
    mi_call = Expr(:call,:mi,predictor)
    count(==(mi_call),terms) == 1 ||
        throw(ArgumentError("Supply one mi($predictor) term in the measurement formula."))
    other = filter(term -> term != mi_call && term !== 1, terms)
    length(other) == 1 && Meta.isexpr(only(other),:call) && first(only(other).args) === :latent ||
        throw(ArgumentError("Use a shared intercept, mi($predictor), and a single latent term."))
    latent = _quoted_kernel_options(only(other),(:formula,:d,:unique))
    loading = Expr(:call,:|,Expr(:call,:+,0,response_key),unit_key)
    get(latent,:formula,nothing) == loading && !_read_optional_flag(latent,:unique,true) ||
        throw(ArgumentError("Use latent(0 + $response_key | $unit_key, d = rank, unique = false)."))
    rank = _literal_positive_int(get(latent,:d,1),:d)

    phylo, tips = _phylo_latent_tree_precision(tree)
    frame = _phylo_impute_frame(Tables.columntable(data),value,response_key,unit_key,predictor,tips)
    indices = phylo.species_aug_id[frame.tip_rows]
    basis = zeros(phylo.n_aug,length(indices))
    for (column,index) in enumerate(indices)
        basis[index,column] = 1.0
    end
    tree_factor = cholesky(Symmetric(phylo.Q))
    A = (tree_factor \ basis)[indices,:]
    A = Matrix(Symmetric((A + A')/2))
    fit = fit_gaussian_mi_phylo(frame.Y,frame.X,A; K=rank,nugget=true,
                                variable=String(predictor),g_tol,iterations)
    observed = .!ismissing.(frame.X)
    errors, status = _phylo_imputed_se(fit,frame.Y,frame.X,A,observed,se)
    return _GaussianImputedFit(fit,String(predictor),String(response_key),frame.labels,
                               observed,errors,status)
end

function _phylo_imputed_se(fit, y, x, A, observed, se)
    errors = fill(NaN,length(x))
    se || return errors, "sdreport_skipped"
    fit.converged || return errors, "sdreport_nonfinite"
    obs, mis = findall(observed), findall(!,observed)
    isempty(mis) && return errors, "ok"
    p, n = size(y)
    K = size(fit.Λ,2)
    xo = Float64.(x[obs])

    # Remove rotations from the information calculation. This is the same
    # covariance in coordinates with a lower-triangular leading block.
    Q = Matrix(lq(fit.Λ[1:K,:]).Q)
    loadings = tril(fit.Λ * Q')
    θ = [fit.a; fit.b_x; fit.α; log(fit.sd_x); log(fit.σ_eps); vec(loadings); log(fit.sigma_mi)]
    free = [1:5; [5+i+(j-1)*p for j in 1:K for i in j:p]; length(θ)]
    function unpack(par)
        full = θ .+ zero(first(par))
        full[free] .= par
        return full
    end
    objective(par) = _mi_phylo_nugget_nll(unpack(par),y,xo,obs,mis,A,p,n,K)
    information = ForwardDiff.hessian(objective,θ[free])
    all(isfinite,information) || return errors, "sdreport_nonfinite"
    factor = cholesky(Symmetric(information);check=false)
    issuccess(factor) || return errors, "sdreport_nonfinite"

    function posterior(par)
        a, b, μ, lx, ly = par[1:5]
        L = reshape(view(par,6:5+p*K),p,K)
        V = exp(2 * lx) .* A + exp(2 * last(par)) * I
        _, regression, conditional = _mi_phylo_cond(V,obs,mis)
        # The same ridge as in the marginal likelihood.
        R = Symmetric(L * L' + (exp(2 * ly) + 1e-8)*I)
        Rinv = inv(cholesky(R))
        location = μ .+ regression * (xo .- μ)
        residual_sum = vec(sum(y;dims=2)) .- n*a
        residual_sum[obs] .-= (n*b) .* xo
        covariance = inv(Symmetric(inv(Symmetric(conditional)) + (n*b^2) .* Rinv[mis,mis]))
        mode = covariance * (conditional \ location + b .* (Rinv * residual_sum)[mis])
        return mode, covariance
    end
    J = ForwardDiff.jacobian(par -> first(posterior(unpack(par))),θ[free])
    _, conditional = posterior(θ)
    variance = diag(conditional) .+ vec(sum(J .* transpose(factor \ J');dims=2))
    all(v -> isfinite(v) && v >= 0,variance) || return errors, "sdreport_nonfinite"
    errors[mis] .= sqrt.(variance)
    return errors, "ok"
end

phylo_signal_mi(fit::_GaussianImputedFit;kwargs...) = phylo_signal_mi(fit.fit;kwargs...)
