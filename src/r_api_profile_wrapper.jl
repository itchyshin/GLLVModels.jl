function _r_gaussian_profile_target(fit, name, which, lincomb)
    params = fit.pars.θ_packed
    if lincomb !== nothing
        lincomb isa AbstractVector && length(lincomb) == length(params) &&
            all(x -> x isa Real && !(x isa Bool) && isfinite(x), lincomb) ||
            throw(ArgumentError("lincomb must be a finite numeric vector of length $(length(params))."))
        return Float64.(lincomb)
    end
    model_p = fit.model.p
    names = [fill("b_fix", length(fit.pars.β)); "log_sigma_eps";
             fill("theta_rr_B", rr_theta_len(model_p, fit.model.K))]
    i = if name isa Integer && !(name isa Bool)
        1 <= name <= length(params) ||
            throw(ArgumentError("Parameter index is outside the fitted coordinates."))
        Int(name)
    else
        name isa Union{AbstractString,Symbol} ||
            throw(ArgumentError("name must be a single character or integer."))
        positions = findall(==(String(name)), names)
        isempty(positions) && throw(ArgumentError("Parameter $(repr(name)) is absent from the fitted coordinates."))
        which isa Integer && !(which isa Bool) && 1 <= which <= length(positions) ||
            throw(ArgumentError("which is outside the fitted block $(repr(name))."))
        positions[which]
    end
    target = zeros(length(params))
    target[i] = 1
    return target
end

function _r_gaussian_profile_bound(nll, mle, target, pivot, cutoff, step, budget, limits, side)
    free = filter(!=(pivot), eachindex(mle))
    remaining = target[free]
    center = dot(target, mle)
    baseline = nll(mle)
    prior = nothing
    prior_loss = 0.0
    x = center
    jump = side * 1e-4
    current = mle[free]
    options = Optim.Options(g_tol=1e-7, f_reltol=1e-13, iterations=250)
    function objective(beta, fixed)
        selected = (fixed - dot(remaining,beta)) / target[pivot]
        full = [i == pivot ? selected : beta[i > pivot ? i-1 : i] for i in eachindex(mle)]
        return nll(full)
    end
    max_points = ceil(Int, 5 * budget / step)
    for _ in 1:max_points
        scan = x + jump
        limits[1] <= scan <= limits[2] || break
        result = Optim.optimize(beta -> objective(beta,scan),current,Optim.LBFGS(),options;autodiff=:forward)
        (Optim.converged(result) || Optim.g_residual(result) <= 1e-4) || break
        loss = Optim.minimum(result) - baseline
        isfinite(loss) || break
        if loss > cutoff && prior !== nothing
            inside, inside_loss = prior
            inside_z = sqrt(2 * max(0, inside_loss))
            outside_z = sqrt(2 * loss)
            return inside + (sqrt(2 * cutoff) - inside_z) / (outside_z - inside_z) * (scan - inside)
        end
        abs(loss) > budget && break
        if loss <= cutoff
            prior = (scan, loss)
        end
        increment = abs(loss-prior_loss)
        if increment > step
            jump /= 2
        elseif increment < step/(loss >= 0 ? 4 : 8)
            jump *= 2
        end
        prior_loss = loss
        x = scan
        current = Optim.minimizer(result)
    end
    return missing
end

"""
    tmbprofile_wrapper(fit; name=nothing, which=1, lincomb=nothing, level=0.95,
                       transform=identity, ystep=0.5, ytol=nothing, parm_range=nothing)

Profile a fixed coefficient, residual log-SD, or linear contrast of those
coordinates on a complete single-tier Gaussian fit. The fit retains its data
through the wide formula interface or long `keep_data = true` option.

Select a packed coordinate by index, or select a fitted block such as
`"b_fix"` or `"log_sigma_eps"` and an occurrence. `lincomb` overrides
`name` and `which`. The three fields are `estimate`, `lower`, and `upper`.
The transformation acts on the estimate and available endpoints.
Use `parm_range` for search bounds on the working scale or use the R
spelling `var"parm.range"`. The likelihood scan uses `ystep` to adjust step
size and `ytol` as its likelihood budget. Unbracketed endpoints are missing.
"""
function tmbprofile_wrapper(object::WideGaussianFit{GllvmFit}; kwargs...)
    return _r_gaussian_keyword_profile(object.fit, object.responses, object.design; kwargs...)
end

function tmbprofile_wrapper(fit::GllvmFit; kwargs...)
    training = get(fit.pars, :training_frame, nothing)
    training === nothing &&
        throw(ArgumentError("The keyword profile requires a retained Gaussian fit. Use keep_data=true when fitting long data."))
    values = getproperty(training.frame, training.formula.lhs.sym)
    Y = reshape(values, fit.model.p, :)
    _require_complete_y("tmbprofile_wrapper", Y)
    X = reshape(training.design, size(Y)..., size(training.design, 2))
    return _r_gaussian_keyword_profile(fit, Y, X; kwargs...)
end

function _r_gaussian_keyword_profile(fit, Y, X;
        name=nothing, which=1, lincomb=nothing, level=0.95, transform=identity,
        ystep=0.5, ytol=nothing, parm_range=nothing, var"parm.range"=nothing)
    _check_unpinned_refit(fit, "tmbprofile_wrapper")
    haskey(fit.pars, :prior_resolution) &&
        throw(ArgumentError("The keyword likelihood profile requires an unpenalized fit."))
    model = fit.model
    model.K_W == 0 && !model.has_diag && model.K_phy == 0 && !model.has_phy_unique &&
        !_has_lv_predictor(fit) ||
        throw(ArgumentError("The keyword profile uses a single-tier Gaussian model."))
    _require_complete_y("tmbprofile_wrapper", Y)
    level isa Real && !(level isa Bool) && 0 < level < 1 ||
        throw(ArgumentError("level must be in (0, 1)."))
    ystep isa Real && !(ystep isa Bool) && isfinite(ystep) && ystep > 0 ||
        throw(ArgumentError("ystep must be finite and positive."))
    cutoff = quantile(Chisq(1),level)/2
    budget = ytol === nothing ? cutoff + 1 : ytol
    budget isa Real && !(budget isa Bool) && isfinite(budget) && budget > 0 ||
        throw(ArgumentError("ytol must be finite and positive."))
    parm_range !== nothing && var"parm.range" !== nothing &&
        throw(ArgumentError("Supply one of parm_range and parm.range."))
    parm_range = something(parm_range, var"parm.range", (-Inf, Inf))
    parm_range isa Union{Tuple,AbstractVector} && length(parm_range)==2 &&
        all(v -> v isa Real && !(v isa Bool) && !isnan(v), parm_range) &&
        parm_range[1] <= parm_range[2] ||
        throw(ArgumentError("parm_range must be an increasing pair of working-scale bounds."))
    target = _r_gaussian_profile_target(fit,name,which,lincomb)
    mle = fit.pars.θ_packed
    if any(!iszero, view(target, length(fit.pars.β)+2:length(target)))
        throw(ArgumentError("Keyword profiles currently cover fixed effects and residual scale; a signed loading needs an explicit orientation."))
    end
    estimate = transform(dot(target, mle))
    if all(iszero,target)
        @warn "Cannot profile a zero linear contrast."
        return (; estimate, lower=missing, upper=missing)
    end
    nll = _confint_reconstruct_nll(fit, Y, X, nothing)
    pivot = argmax(abs.(target))
    lower, upper = (_r_gaussian_profile_bound(nll,mle,target,pivot,cutoff,
                     ystep,budget,parm_range,side) for side in (-1,1))
    return (; estimate, lower=ismissing(lower) ? missing : transform(lower),
                      upper=ismissing(upper) ? missing : transform(upper))
end
