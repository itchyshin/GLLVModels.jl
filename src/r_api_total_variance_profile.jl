# A public unit-tier profile for the retained Gaussian unique-diagonal model.
# The log-variance penalty and bracketing conventions follow pinned R. Optim
# solves in scaled coordinates, so a given refit need not have R's optimizer
# trace. Nothing on this route certifies interval coverage.

function _total_profile_covariance(theta, p, rank, common, target, row_entries, log_target)
    rr = rr_theta_len(p, rank)
    selected = rr + (common ? 1 : target)
    row = view(theta, row_entries)
    # The selected loading row and its diagonal share partition a positive
    # variance. Use log total variance as a coordinate and scale its step
    # by sqrt(1e6), the square root of R's penalty weight.
    shift = theta[selected] / 1000
    unique_variance = exp(log_target + shift) / (1 + sum(abs2, row; init=zero(shift)))
    loadings = copy(view(theta, 1:rr))
    loadings[row_entries] .= sqrt(unique_variance) .* row
    diagonal = if common
        fill(unique_variance, p)
    else
        variances = exp.(2 .* view(theta, rr+1:rr+p))
        variances[target] = unique_variance
        variances
    end
    return unpack_lambda(loadings, p, rank), diagonal, shift
end

# Group the observed subsets once. A marginal Gaussian likelihood
# for each subset needs only its count, mean and centered scatter.
function _total_profile_groups(y, mask)
    sites = Dict{Tuple{Vararg{Int}},Vector{Int}}()
    for j in axes(y, 2)
        key = Tuple(findall(view(mask, :, j)))
        isempty(key) || push!(get!(() -> Int[], sites, key), j)
    end
    return map(collect(sites)) do (pattern, columns)
        rows = collect(pattern)
        values = y[rows, columns]
        center = vec(mean(values; dims=2))
        centered = values .- center
        (; rows, n=length(columns), center, scatter=centered * centered')
    end
end

function _total_profile_group_nll(groups, loading, variances, beta)
    value = zero(eltype(variances))
    for group in groups
        rows = group.rows
        factor = _pervar_obs_cholesky(loading, variances, rows)
        delta = group.center .- beta[rows]
        value += group.n * (length(rows) * log(2π) + logdet(factor) + dot(delta, factor \ delta))
        value += tr(factor \ group.scatter)
    end
    return value / 2
end

function _total_profile_probe(object, target)
    fit, y, X = object.fit, object.responses, object.design
    p, rank = size(fit.Λ)
    rr = rr_theta_len(p, rank)
    common = object isa WideGaussianFit && object.common_unique
    diagonal_count = common ? 1 : p
    unique_position = rr + (common ? 1 : target)
    row_entries = [target == k ? k : _lower_index(p, rank, target, k) for k in 1:min(rank, target)]
    yfit = Float64.(coalesce.(y, 0))
    mask = any(ismissing, y) ? .!ismissing.(y) : nothing
    groups = X === nothing && mask !== nothing ? _total_profile_groups(yfit, mask) : nothing
    residual_variance = abs2(fit.fixed_residual_sd)
    starting_diagonal = common ? fit.ψ²[1:1] : fit.ψ²
    positive_diagonal = max.(starting_diagonal, eps(Float64) * maximum(fit.φ²))
    start = [pack_lambda(fit.Λ); log.(positive_diagonal) ./ 2; fit.β]
    start[row_entries] ./= sqrt(positive_diagonal[common ? 1 : target])
    start[unique_position] = 0.0
    beta_start = rr + diagonal_count + 1

    function components(theta, log_target)
        L, diagonal, shift = _total_profile_covariance(theta, p, rank, common,
                                                         target, row_entries, log_target)
        variances = diagonal .+ residual_variance
        all(v -> isfinite(v) && v > 0, variances) || return oftype(shift, Inf), shift
        b = view(theta, beta_start:length(theta))
        nll = try
            if groups !== nothing
                _total_profile_group_nll(groups, L, variances, b)
            elseif X === nothing
                -gaussian_pervar_marginal_loglik(yfit .- b, L, variances)
            else
                -gaussian_pervar_marginal_loglik(yfit, L, variances; X, β=b, mask)
            end
        catch err
            err isa PosDefException || rethrow()
            oftype(shift, Inf)
        end
        return nll, shift
    end
    function probe(log_target)
        function penalized(theta)
            nll, shift = components(theta, log_target)
            return nll + abs2(1000 * shift)
        end
        result = Optim.optimize(penalized, copy(start), Optim.BFGS(),
            Optim.Options(iterations=160, f_calls_limit=250, g_tol=1e-7, f_reltol=1e-12);
            autodiff=:forward)
        nll, shift = components(Optim.minimizer(result), log_target)
        return isfinite(nll) && abs(shift) <= 0.05 ? nll + fit.loglik : NaN
    end
    return probe
end

# Safeguarded inverse interpolation on the log-variance scale. Returning
# the best bracket endpoint at the abscissa tolerance implements the
# pinned report's stopping convention, rather than rounding exact limits.
function _total_profile_root(excess, lo, hi; tolerance=0.005)
    a, b = minmax(lo, hi)
    fa, fb = excess(a), excess(b)
    isfinite(fa) && isfinite(fb) || return NaN
    iszero(fa) && return a
    iszero(fb) && return b
    signbit(fa) != signbit(fb) || return NaN
    c, fc = a, fa
    previous = b - a
    for _ in 1:25
        if signbit(fb) == signbit(fc)
            c, fc = a, fa
            previous = b - a
        end
        if abs(fc) < abs(fb)
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        end
        halfway = (c - b) / 2
        tol = tolerance / 2 + 2eps(Float64) * abs(b)
        (abs(halfway) <= tol || iszero(fb)) && return b
        step = halfway
        if abs(previous) >= tol && abs(fa) > abs(fb)
            ratio = fb / fa
            num, den = if a == c
                (2 * halfway * ratio, 1 - ratio)
            else
                q, r = fa / fc, fb / fc
                (ratio * (2 * halfway * q * (q - r) - (b - a) * (r - 1)),
                 (q - 1) * (r - 1) * (ratio - 1))
            end
            candidate = -num / den
            if isfinite(candidate) && signbit(candidate) == signbit(halfway) &&
               abs(candidate) < min(1.5 * abs(halfway) - tol / 2, abs(previous) / 2)
                step = candidate
            end
        end
        a, fa = b, fb
        b += abs(step) >= tol ? step : copysign(tol, halfway)
        fb = excess(b)
        isfinite(fb) || return NaN
        previous = step
    end
    return b
end

function _total_profile_bound(excess, point, target_cutoff, direction)
    boundary = point + 15 * direction
    inside, f_inside = point, -target_cutoff
    for distance in (0.35 .* 1.6 .^ (0:7)..., 15.0)
        trial = point + direction * distance
        f_trial = excess(trial)
        isfinite(f_trial) || continue
        if f_trial >= 0
            endpoint = _total_profile_root(excess, inside, trial)
            isfinite(endpoint) && return exp(endpoint)
            return exp(inside - f_inside * (trial - inside) / (f_trial - f_inside))
        end
        inside, f_inside = trial, f_trial
    end
    return inside == point ? missing : exp(boundary)
end

"""
    profile_ci_total_variance(fit; tier=:unit, trait_idx=nothing, level=0.95)

Profile the fitted unit covariance diagonal, the loading variance plus
the unique variance. The fixed observation variance is outside this
quantity. This method accepts ordinary Gaussian fits with a fitted
unit diagonal, including a retained long per-response Gaussian fit.

Use a one-based index or a vector of indices for `trait_idx`. The
default reports every response in fitted order. Repeated indices
produce repeated rows. Each row reports the estimate, endpoints and
the `"route-only"` marker for an available penalty-profile interval.
`"none"` means no endpoints are available.
"""
function profile_ci_total_variance(object::Union{WideGaussianFit,_RetainedGaussianPerVarFit};
                                   tier=:unit, trait_idx=nothing, level=0.95)
    level isa Real && !(level isa Bool) && 0 < level < 1 ||
        throw(ArgumentError("level must be a single number in (0, 1)."))
    level_name = _sigma_tier(_sigma_choice(tier, "tier", ("unit","unit_obs","phy","B","W")))
    level_name == "unit" ||
        throw(ArgumentError("This fit has no latent or diagonal component at tier $level_name."))
    fit = object.fit
    fit isa GaussianPerVarFit && fit.fixed_residual_sd > 0 ||
        throw(ArgumentError("Total variance at the unit tier requires a fitted unit diagonal. Use unique = true."))
    labels = object isa WideGaussianFit ? object.traits : string.(object.response_levels)
    requested = trait_idx === nothing ? eachindex(labels) :
                trait_idx isa Union{AbstractVector,Tuple} ? trait_idx : (trait_idx,)
    all(i -> i isa Integer && !(i isa Bool) && 1 <= i <= length(labels), requested) ||
        throw(ArgumentError("trait_idx must contain one-based response indices."))
    isempty(requested) && return nothing

    covariance = extract_Sigma(object; level=:unit).Sigma
    cutoff = quantile(Chisq(1), level) / 2
    reports = Dict{Int,NamedTuple}()
    return map(collect(requested)) do id
        get!(reports, id) do
            value = covariance[id,id]
            estimate = value > 0 && isfinite(value) ? value : missing
            lower, upper = if ismissing(estimate)
                (missing, missing)
            else
                point = log(value)
                probe = _total_profile_probe(object, id)
                excess(q) = probe(q) - cutoff
                (_total_profile_bound(excess, point, cutoff, -1),
                 _total_profile_bound(excess, point, cutoff, 1))
            end
            status = ismissing(lower) && ismissing(upper) ? "none" : "route-only"
            (; trait=labels[id], tier=level_name, estimate, lower, upper,
               method="profile", interval_status=status)
        end
    end
end
