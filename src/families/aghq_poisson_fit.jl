"""
    fit_poisson_gllvm(Y; K, n_init=1, aghq=false, aghq_control=(;), kwargs...) -> PoissonFit

Fit Poisson counts (responses × sites) with an ordinary loadings-only latent
block. Default `aghq=false` preserves the existing Laplace fit and its controls
(`link`, `mask`, `offset`, `X_lv`, starts, tolerances and iteration limits).

Set `aghq=5` for five nodes per latent axis or `aghq=true`/`:auto` for automatic
selection. `aghq=1` uses the Laplace optimizer. Auto declines at 20 traits;
quadrature requires log link, positive latent dimension ≤5 and no `X_lv`.
Ineligible requests retain Laplace with a warning and recorded reason.

`n_init` (default `1`, a single start) fits from `n_init` starts and returns the one with the
highest log-likelihood, preferring converged fits. Start 1 is the usual warm start (or your
`Λ_init`); starts `2:n_init` use lower-triangular `0.3 * randn` loadings from fixed seeds, so the
result is reproducible and the global random stream is untouched. The Laplace likelihood can have
several local optima, and a fit that reports `converged = true` is a local optimum only
(#915: on `ade4::mafragh flo table`, `K = 2`, the default start stops 8.4 log-likelihood units below
another converged start). Compare `loglik` across `n_init` values to check. Fit time is roughly
`n_init` times the single-start time. A start that throws is skipped; if all of starts `2:n_init`
fail, the first fit is returned. `n_init > 1` is not available with `aghq`
(`aghq_control.multistart` is its own multistart).

Laplace retention (all AGHQ fitters share this rule). If the selected AGHQ run never left its start
(`parameter_shift == 0`) and did not converge, no AGHQ estimate exists: the Laplace fit is returned
with `integration.actual == :laplace`, `integration.reason` set to the run's own stop reason, and one
warning. `fit.converged` is the Laplace fit's flag, not the quadrature run's. A run that moved is kept
as an AGHQ fit even if it did not converge (inspect `fit.converged`). The rule is exact, not
thresholded, and it also applies to `aghq_control=(n_adapt=1,)`.

`aghq_control` is a named tuple of `n_adapt`, `iter_cap`, `continuation`,
`escalate_patience`, `shift_tol`, `grad_tol`, `grad_tol_rel`, `f_tol`, `rho_min`,
`optimizer_iterations`, `multistart`, `mode_gradient_tol`, `mode_maxiter`, and `mode_tol`. Defaults match the
unpenalized frozen-reference outer loop; no loading ridge is used. All supplied
starts are retained and converged usable results rank before raw objective.

AGHQ always uses observed adaptation curvature; an explicit `hessian` must be
`:observed`. Warm-start controls are copied and replayed by bootstrap.
`fit.integration` records actual integration, controls, final observed caches,
input identity and diagnostics. AGHQ convergence refers to the **frozen-node
surrogate gradient**, not the total derivative through changing adaptation.
`confint(fit,Y)` uses that fitted objective; prediction retains masks/offsets.
This function covers Poisson; the separate binomial candidate does not establish
the full family or structured-model Stage1a contract.
"""
function fit_poisson_gllvm(Y::AbstractMatrix;K::Integer,n_init::Integer=1,aghq=false,aghq_control=(;),kwargs...)
    n_init>=1 || throw(ArgumentError("fit_poisson_gllvm: n_init must be at least 1; got $n_init"))
    if haskey(kwargs, :optimizer) && kwargs[:optimizer] !== nothing &&
       _aghq_request(aghq) !== :off
        _refuse_optimizer(kwargs[:optimizer], "fit_poisson_gllvm", "an AGHQ request")
    end
    kwargs=_entry_offset_kwargs(kwargs,Y,"fit_poisson_gllvm")
    request=_aghq_request(aghq);c=_aghq_controls(aghq_control)
    n_init>1 && request!==:off && throw(ArgumentError(
        "fit_poisson_gllvm: n_init > 1 is not available with aghq; use aghq_control=(multistart=true,)"))
    request===:off && return _poisson_best_of_starts(Y,K,n_init,kwargs)
    get(kwargs,:weights,nothing)===nothing || _refuse_weights("fit_poisson_gllvm","AGHQ integration (aghq)")
    c=_aghq_controls(merge(c,(mode_maxiter=get(kwargs,:newton_maxiter,c.mode_maxiter),mode_tol=get(kwargs,:newton_tol,c.mode_tol))))
    base_controls=deepcopy((;kwargs...))
    p,n=size(Y);k=request===:auto ? 5 : request
    link=get(kwargs,:link,LogLink())
    reason=k==1 ? :laplace_rule : K==0 ? :no_latent_block :
        get(kwargs,:X_lv,nothing)!==nothing ? :predictor_latents :
        !(link isa LogLink) ? :unsupported_link : K>5 ? :unaffordable_dimension :
        request===:auto && p>=20 ? :auto_trait_cutoff : :eligible
    if reason!==:eligible
        base=_fit_poisson_gllvm_laplace(Y;K=K,kwargs...)
        reason===:laplace_rule || @warn "AGHQ request retained Laplace" reason=reason requested=request
        info=AGHQFitInfo(request,:laplace,1,k,1,reason,false,Inf,c,base_controls,nothing,
            AGHQAdaptation[],nothing,"",NaN)
        return _poisson_with_integration(base,info)
    end
    get(kwargs,:hessian,:observed)===:observed || throw(ArgumentError("AGHQ uses observed curvature; omit hessian or set hessian=:observed"))
    problem=aghq_poisson_problem(Y,K;k=k,mask=get(kwargs,:mask,nothing),offset=get(kwargs,:offset,nothing),
        mode_maxiter=c.mode_maxiter,mode_tol=c.mode_tol,
        mode_gradient_tol=c.mode_gradient_tol)
    base_kwargs=merge((;kwargs...),(mask=problem.data.mask,
        offset=get(kwargs,:offset,nothing)===nothing ? nothing : problem.data.offset,
        newton_maxiter=c.mode_maxiter,newton_tol=c.mode_tol))
    base=_fit_poisson_gllvm_laplace(Int.(problem.data.responses);K=K,base_kwargs...)
    theta=vcat(base.β,pack_lambda(base.Λ));starts=[theta]
    if c.multistart
        alt=copy(theta);alt[p+1:end].=.3;push!(starts,alt)
    end
    result=aghq_multistart_optimize(starts,problem.adapt,problem.objective;_aghq_outer_controls(c)...)
    if !result.usable
        @warn "AGHQ failed; retained Laplace" requested=request
        info=AGHQFitInfo(request,:laplace,1,k,1,:adaptation_failed,false,Inf,c,base_controls,result,
            AGHQAdaptation[],nothing,"",NaN)
        return _poisson_with_integration(base,info)
    end
    selected=result.selected;t=selected.parameters
    # Unmoved and unconverged: no AGHQ estimate exists; retain Laplace and record the
    # run's own stop reason (policy and the exact stop reasons: _aghq_unmoved_unconverged).
    if _aghq_unmoved_unconverged(selected)
        @warn "AGHQ did not move from its start and did not converge; retained Laplace" requested=request reason=selected.stop_reason
        info=AGHQFitInfo(request,:laplace,1,k,1,selected.stop_reason,false,Inf,c,base_controls,result,
            AGHQAdaptation[],nothing,"",NaN)
        return _poisson_with_integration(base,info)
    end
    prediction_offset=copy(problem.data.offset)
    raw_offset=get(kwargs,:offset,nothing)
    if raw_offset!==nothing
        for j in eachindex(prediction_offset)
            v=raw_offset[j]
            if v isa Real && isfinite(v);prediction_offset[j]=v;end
        end
    end
    data=AGHQPoissonData(problem.data.responses,problem.data.mask,prediction_offset)
    mode_gradient=maximum(d.gradient_max for d in problem.mode_diagnostics(t))
    info=AGHQFitInfo(request,:aghq,k,k,length(problem.grid.logw),selected.stop_reason,false,Inf,c,base_controls,
        result,deepcopy(selected.adaptation),data,_aghq_data_digest(data),mode_gradient)
    selected.parameter_shift==0 && @warn "AGHQ returned its warm start without parameter movement" reason=selected.stop_reason
    # Keep the training offset on the fit, as the Laplace fit does: post-fit code with no AGHQ
    # branch (link_residual) reads `fit.offset`, and `nothing` there means "fitted without an offset".
    return PoissonFit(copy(t[1:p]),unpack_lambda(t[p+1:end],p,K),link,-selected.objective,
        selected.converged,selected.passes,nothing,copy(t),:observed,info,
        raw_offset===nothing ? nothing : copy(prediction_offset),nothing)
end
# Best of `n_init` Laplace fits (#915). Start 1 is the unchanged default call; the extra
# starts replace `Λ_init` with a seeded lower-triangular draw. Converged fits rank before
# unconverged ones, then higher `loglik`; ties keep the earlier start, so `n_init = 1` and any
# case where start 1 wins are exactly the single-start fit. Only start 1 runs the all-zero
# column check, so one public call gives one warning however large `n_init` is.
function _poisson_best_of_starts(Y,K,n_init,kwargs)
    best=_fit_poisson_gllvm_laplace(Y;K=K,kwargs...)
    n_init==1 && return best
    p=size(Y,1)
    better(a,b)=a.converged!=b.converged ? a.converged : a.loglik>b.loglik
    for s in 2:n_init
        L=0.3 .* randn(Random.Xoshiro(915+s),p,K)
        for k in 1:K,i in 1:min(k-1,p);L[i,k]=0.0;end
        cand=try
            _fit_poisson_gllvm_laplace(Y;K=K,merge((;kwargs...),(Λ_init=L,_warn_zero_columns=false))...)
        catch e
            e isa InterruptException && rethrow()
            nothing
        end
        cand!==nothing && isfinite(cand.loglik) && better(cand,best) && (best=cand)
    end
    return best
end
_poisson_with_integration(f::PoissonFit,i)=PoissonFit(f.β,f.Λ,f.link,f.loglik,f.converged,
    f.iterations,f.alpha_lv,f.theta_packed,f.hessian,i,f.offset,f.weights)
_is_poisson_aghq(f)=f isa PoissonFit && f.integration!==nothing && f.integration.actual===:aghq

function _poisson_aghq_problem(fit::PoissonFit,Y;mask=nothing,offset=nothing,require_identity=false)
    size(Y,1)==size(fit.Λ,1) || throw(DimensionMismatch("AGHQ responses must match fitted trait count"))
    i=fit.integration;d=i.data
    # Compare only observed inputs; masked placeholders cannot alter the model.
    m=mask===nothing && size(Y)==size(d.responses) ? d.mask : mask
    o=offset===nothing && size(Y)==size(d.responses) ? d.offset : offset
    q=aghq_poisson_problem(Y,size(fit.Λ,2);k=i.k,mask=m,offset=o,
        mode_gradient_tol=i.controls.mode_gradient_tol,mode_maxiter=i.controls.mode_maxiter,mode_tol=i.controls.mode_tol)
    data=AGHQPoissonData(q.data.responses,q.data.mask,q.data.offset)
    same=_aghq_data_digest(data)==i.input_digest
    require_identity && !same && throw(ArgumentError("AGHQ inference requires the original observed responses, mask and offset"))
    !same && offset===nothing && any(!iszero,d.offset) &&
        throw(ArgumentError("new-data AGHQ prediction requires an explicit offset"))
    return q,same
end
function _poisson_aghq_scores(fit,Y;rotate=true,mask=nothing,offset=nothing)
    q,same=_poisson_aghq_problem(fit,Y;mask=mask,offset=offset)
    a=same ? fit.integration.caches : q.adapt(vcat(fit.β,pack_lambda(fit.Λ)))
    z=permutedims(reduce(hcat,(cache.mode for cache in a)))
    return rotate ? z*_svd_rotation(fit.Λ) : z
end
function _poisson_aghq_simulate(fit,n;rng=Random.default_rng(),offset=nothing)
    p,K=size(fit.Λ);stored=fit.integration.data.offset
    off=offset===nothing ? (size(stored,2)==n ? stored : any(!iszero,stored) ?
        throw(ArgumentError("AGHQ simulation at a new site count requires offset")) : zeros(p,n)) : offset
    size(off)==(p,n) && all(isfinite,off) || throw(ArgumentError("simulation offset must be finite p by n"))
    Y=Matrix{Int}(undef,p,n)
    for s in 1:n
        eta=fit.β+fit.Λ*randn(rng,K)+off[:,s]
        for t in 1:p;Y[t,s]=rand(rng,Poisson(exp(eta[t])));end
    end
    return Y
end

# Finite supplied offsets still define predictions for cells omitted from fitting.
function _aghq_prediction_offset(fit,Y,offset)
    d=fit.integration.data
    off=offset===nothing ? (size(Y)==size(d.offset) ? d.offset : zeros(size(Y))) : offset
    size(off)==size(Y) || throw(DimensionMismatch("prediction offset must match Y"))
    return map(v->v isa Real && isfinite(v) ? Float64(v) : NaN,off)
end

function _poisson_aghq_refit_kwargs(fit)
    i=fit.integration
    return merge(deepcopy(i.base_controls),(K=size(fit.Λ,2),aghq=i.k,
        aghq_control=i.controls,mask=copy(i.data.mask),offset=copy(i.data.offset)))
end

export aghq_psi_profile

# ---------------------------------------------------------------------------
# Nested rank-1 Poisson AGHQ engine and unique-variance profiling
# ---------------------------------------------------------------------------
# Model (complete data, log link, rank-1 shared factor + per-trait unique RE):
#   eta_{t,s} = beta_t + offset_{t,s} + lambda_t * z_s + u_{t,s},
#   z_s ~ N(0, 1),  u_{t,s} ~ N(0, psi_t) independent across (t, s) and z_s.
# Given z_s, traits factor: log L_s = log int phi(z_s) prod_t I_{t,s}(z_s) dz_s,
# where I_{t,s}(z_s) is closed-form when psi_t == 0 and a 1D AGHQ integral over
# u_{t,s} = sqrt(psi_t) * eps when psi_t > 0.

const _AGHQ_PSI_PROFILE_BETTER_TOL = 1e-6

# Scalar primal value extraction that handles nested ForwardDiff.Dual types.
@inline _aghq_primal(x::Real) = Float64(x)
@inline _aghq_primal(x::ForwardDiff.Dual) = _aghq_primal(ForwardDiff.value(x))

function _poisson_nested_inner_mode_primal(y::Float64, mu::Float64, sigma::Float64)
    # Maximize g(e) = y * (mu + sigma * e) - exp(mu + sigma * e) - 0.5 * e^2.
    # Strictly concave: g'(e) = sigma * (y - exp(eta)) - e,
    #                  -g''(e) = sigma^2 * exp(eta) + 1 >= 1.
    e = mu > 30.0 ? (log(y + 1.0) - mu) / sigma : 0.0
    @inline obj(v) = begin
        eta = mu + sigma * v
        eta > 700.0 ? -Inf : y * eta - exp(eta) - 0.5 * v * v
    end
    gcur = obj(e)
    for _ in 1:60
        eta = mu + sigma * e
        if eta > 500.0
            e = (log(y + 1.0) - mu) / sigma
            gcur = obj(e)
            continue
        end
        ex = exp(eta)
        grad = sigma * (y - ex) - e
        hess = sigma * sigma * ex + 1.0
        step = grad / hess
        tol = 1e-12 * max(1.0, abs(e), abs(y * sigma))
        if abs(grad) <= tol && abs(step) <= 1e-12 * max(1.0, abs(e))
            break
        end
        max_step = 10.0 / max(sigma, 1e-12)
        if abs(step) > max_step
            step = copysign(max_step, step)
        end
        alpha = 1.0
        enew = e + step
        gnew = obj(enew)
        for _ in 1:25
            isfinite(gnew) && gnew >= gcur - 1e-14 * max(1.0, abs(gcur)) && break
            alpha *= 0.5
            enew = e + alpha * step
            gnew = obj(enew)
        end
        e = enew
        gcur = gnew
    end
    return e
end

function _poisson_nested_inner_logI(y::Float64, mu::T, sigma::T, c::Float64,
        grid1::AGHQGrid) where {T<:Real}
    if _aghq_primal(sigma) == 0.0 && sigma == zero(T)
        # Exact zero unique variance: no inner random effect.
        eta = mu
        _aghq_primal(eta) > 700.0 && return convert(T, -Inf)
        return y * eta - exp(eta) - c
    end
    mu_p = _aghq_primal(mu)
    sig_p = _aghq_primal(sigma)
    (isfinite(mu_p) && isfinite(sig_p) && sig_p > 0.0) || return convert(T, -Inf)
    e0 = _poisson_nested_inner_mode_primal(y, mu_p, sig_p)
    # Two implicit-function Newton polish steps in T propagate exact 1st and 2nd
    # derivatives through the inner conditional mode without AD-tracing the loop.
    e = convert(T, e0)
    @inbounds for _ in 1:2
        eta = mu + sigma * e
        _aghq_primal(eta) > 700.0 && return convert(T, -Inf)
        ex = exp(eta)
        e = e + (sigma * (y - ex) - e) / (sigma * sigma * ex + one(T))
    end
    eta_m = mu + sigma * e
    _aghq_primal(eta_m) > 700.0 && return convert(T, -Inf)
    h = sigma * sigma * exp(eta_m) + one(T)
    inv_root = inv(sqrt(h))
    logjac = -0.5 * log(h)
    half_log2pi = 0.5 * log(2pi)
    k = length(grid1.logw)
    terms = Vector{T}(undef, k)
    @inbounds for j in 1:k
        ej = e + inv_root * grid1.nodes[j, 1]
        etaj = mu + sigma * ej
        if _aghq_primal(etaj) > 700.0
            terms[j] = convert(T, -Inf)
        else
            terms[j] = grid1.logw[j] + y * etaj - exp(etaj) - c - 0.5 * ej * ej - half_log2pi
        end
    end
    return logjac + _aghq_logsumexp(terms)
end

function _poisson_nested_site_logjoint(z::T, y_s::AbstractVector{Float64},
        off_s::AbstractVector{Float64}, c_s::AbstractVector{Float64},
        beta::AbstractVector, lambda::AbstractVector, sigma::AbstractVector,
        grid1::AGHQGrid) where {T<:Real}
    val = -0.5 * z * z - 0.5 * log(2pi)
    p = length(y_s)
    @inbounds for t in 1:p
        mu = beta[t] + off_s[t] + lambda[t] * z
        sig = sigma[t]
        S = promote_type(typeof(mu), typeof(sig))
        val += _poisson_nested_inner_logI(y_s[t], convert(S, mu), convert(S, sig), c_s[t], grid1)
    end
    return val
end

function _poisson_nested_outer_mode(y_s::AbstractVector{Float64}, off_s::AbstractVector{Float64},
        c_s::AbstractVector{Float64}, beta::AbstractVector{Float64},
        lambda::AbstractVector{Float64}, sigma::AbstractVector{Float64},
        grid1::AGHQGrid, site::Int;
        mode_maxiter::Int=100, mode_tol::Float64=1e-9, mode_gradient_tol::Float64=1e-7)
    f = z -> _poisson_nested_site_logjoint(z, y_s, off_s, c_s, beta, lambda, sigma, grid1)
    df = z -> ForwardDiff.derivative(f, z)
    d2f = z -> ForwardDiff.derivative(df, z)
    z = 0.0
    fcur = f(z)
    isfinite(fcur) || error("AGHQ nested Poisson log-joint is not finite at site $site")
    for _ in 1:mode_maxiter
        g = df(z)
        h = -d2f(z)
        isfinite(g) && isfinite(h) ||
            error("AGHQ nested Poisson derivatives are not finite at site $site")
        if abs(g) <= mode_tol
            break
        end
        denom = h > 1e-8 ? h : 1e-8
        step = g / denom
        if abs(step) > 5.0
            step = copysign(5.0, step)
        end
        alpha = 1.0
        znew = z + step
        fnew = f(znew)
        for _ in 1:25
            isfinite(fnew) && fnew >= fcur - 1e-13 * max(1.0, abs(fcur)) && break
            alpha *= 0.5
            znew = z + alpha * step
            fnew = f(znew)
        end
        z = znew
        fcur = fnew
        abs(alpha * step) <= mode_tol * max(1.0, abs(z)) && break
    end
    g = df(z)
    h = -d2f(z)
    step_negligible = isfinite(g) && isfinite(h) && h > 0.0 &&
        abs(g / h) <= 1e-12 * max(1.0, abs(z))
    isfinite(z) && isfinite(fcur) && isfinite(g) && (abs(g) <= mode_gradient_tol || step_negligible) ||
        error("AGHQ nested Poisson conditional mode failed at site $site (gradient_max=$(abs(g)), tolerance=$mode_gradient_tol)")
    isfinite(h) && h > 0.0 ||
        error("AGHQ nested Poisson observed curvature is invalid at site $site (H=$h)")
    cache = aghq_adaptation([z], reshape([h], 1, 1))
    diag = (site=site, gradient_max=abs(g), minimum_eigenvalue=cache.minimum_eigenvalue,
        curvature_repaired=cache.curvature_repaired)
    return cache, diag
end

function _aghq_poisson_nested_problem(Y::AbstractMatrix; k::Integer,
        offset=nothing, fixed_psi::Union{Nothing,AbstractVector{<:Real}}=nothing,
        free_psi_indices::AbstractVector{<:Integer}=Int[],
        mode_maxiter::Integer=100, mode_tol::Real=1e-9, mode_gradient_tol::Real=1e-7)
    p, n = size(Y)
    p > 0 && n > 0 || throw(ArgumentError("AGHQ nested Poisson needs nonempty responses"))
    k isa Integer && !(k isa Bool) && k > 0 ||
        throw(ArgumentError("AGHQ nested Poisson k must be a positive integer"))
    counts = Matrix{Float64}(undef, p, n)
    off = zeros(Float64, p, n)
    constants = Matrix{Float64}(undef, p, n)
    offset === nothing || size(offset) == (p, n) ||
        throw(DimensionMismatch("AGHQ nested Poisson offset must match Y"))
    for s in 1:n, t in 1:p
        y = Y[t, s]
        !ismissing(y) || throw(ArgumentError("AGHQ nested Poisson requires complete data without missing values"))
        y isa Real && !(y isa Bool) && isfinite(y) && y >= 0 && isinteger(y) && y <= 2.0^53 ||
            throw(ArgumentError("AGHQ nested Poisson response ($t,$s) must be a finite nonnegative count"))
        o = offset === nothing ? 0.0 : offset[t, s]
        o isa Real && !(o isa Bool) && isfinite(o) && isfinite(Float64(o)) ||
            throw(ArgumentError("AGHQ nested Poisson offset ($t,$s) must be finite"))
        counts[t, s] = Float64(y)
        off[t, s] = Float64(o)
        constants[t, s] = loggamma(counts[t, s] + 1.0)
    end
    base_sigma = zeros(Float64, p)
    if fixed_psi !== nothing
        length(fixed_psi) == p || throw(DimensionMismatch("fixed_psi length must equal trait count $p"))
        for t in 1:p
            v = Float64(fixed_psi[t])
            isfinite(v) && v >= 0.0 || throw(ArgumentError("fixed_psi[$t] must be finite and nonnegative"))
            base_sigma[t] = sqrt(v)
        end
    end
    free_idx = collect(Int, free_psi_indices)
    nfree = length(free_idx)
    nparams = 2 * p + nfree
    grid1 = aghq_grid(1, k)

    function unpack(theta)
        length(theta) == nparams ||
            throw(DimensionMismatch("AGHQ nested Poisson parameter length must be $nparams"))
        all(x -> isfinite(_aghq_primal(x)), theta) ||
            throw(ArgumentError("AGHQ nested Poisson parameters must be finite"))
        T = eltype(theta)
        beta = view(theta, 1:p)
        lambda = view(theta, (p + 1):(2 * p))
        sigma = Vector{T}(undef, p)
        @inbounds for t in 1:p
            sigma[t] = convert(T, base_sigma[t])
        end
        @inbounds for (j, t) in enumerate(free_idx)
            lg = theta[2 * p + j]
            if _aghq_primal(lg) > 30.0
                sigma[t] = convert(T, Inf)
            else
                sigma[t] = exp(lg)
            end
        end
        return beta, lambda, sigma
    end

    function checked_modes(theta)
        beta, lambda, sigma = unpack(Float64.(theta))
        all(isfinite, sigma) || error("AGHQ nested Poisson sigma overflowed")
        caches = AGHQAdaptation[]
        diagnostics = NamedTuple[]
        for s in 1:n
            cache, diag = _poisson_nested_outer_mode(
                view(counts, :, s), view(off, :, s), view(constants, :, s),
                beta, lambda, sigma, grid1, s;
                mode_maxiter=Int(mode_maxiter), mode_tol=Float64(mode_tol),
                mode_gradient_tol=Float64(mode_gradient_tol))
            push!(caches, cache)
            push!(diagnostics, diag)
        end
        return caches, diagnostics
    end

    function objective(theta, caches)
        beta, lambda, sigma = unpack(theta)
        length(caches) == n ||
            throw(DimensionMismatch("AGHQ nested Poisson needs one cache per site"))
        any(s -> !isfinite(_aghq_primal(s)), sigma) && return convert(eltype(theta), Inf)
        total = zero(eltype(theta))
        for s in 1:n
            y_s = view(counts, :, s)
            o_s = view(off, :, s)
            c_s = view(constants, :, s)
            total -= aghq_frozen_logintegral(
                z -> _poisson_nested_site_logjoint(z[1], y_s, o_s, c_s, beta, lambda, sigma, grid1),
                caches[s], grid1)
        end
        return total
    end

    return (adapt=theta -> first(checked_modes(theta)), objective=objective,
        mode_diagnostics=theta -> last(checked_modes(theta)), grid=grid1,
        nparams=nparams, free_psi_indices=free_idx,
        data=(responses=copy(counts), mask=trues(p, n), offset=copy(off)))
end

"""
    PoissonNestedAGHQFit

Internal fit object for a complete unpenalised rank-1 log-link Poisson GLLVM
with per-trait unique variances `ψ` (variance scale) fitted by nested adaptive
Gauss–Hermite quadrature (AGHQ). Supported directly by [`aghq_psi_profile`](@ref).
"""
struct PoissonNestedAGHQFit
    β::Vector{Float64}
    Λ::Matrix{Float64}
    ψ::Vector{Float64}
    link::Link
    loglik::Float64
    converged::Bool
    iterations::Int
    theta_packed::Vector{Float64}
    trait_names::Union{Nothing,Vector{String}}
    integration::AGHQFitInfo
    offset::Union{Nothing,Matrix{Float64}}
end

loglikelihood(fit::PoissonNestedAGHQFit) = fit.loglik
StatsAPI.nobs(fit::PoissonNestedAGHQFit) = length(fit.integration.data.responses)

function Base.show(io::IO, f::PoissonNestedAGHQFit)
    p, K = size(f.Λ)
    print(io, "PoissonNestedAGHQFit(p=", p, ", K=", K, ", link=", nameof(typeof(f.link)),
        ", loglik=", round(f.loglik; sigdigits=7),
        ", aghq(k=", f.integration.k, ")",
        f.converged ? "" : ", NOT CONVERGED", ")")
end

const _POISSON_NESTED_MIN_SD = 1e-6

# The log-SD gradient tends to zero even when there is a clear outward
# likelihood slope on the variance scale. Test a candidate at the numerical
# floor, refit the remaining parameters, and retain the candidate only if it
# improves the likelihood and does not have a downward one-sided derivative.
function _poisson_nested_boundary_refit(result, problem, Y, offset, k, c)
    sel = result.selected
    sel.converged || return result
    p = size(Y, 1)
    floor = _POISSON_NESTED_MIN_SD
    logfloor = log(floor)
    δ = 1e-7 # one-sided derivative probe on the variance scale
    fixed = Int[]
    for _ in 1:p
        θ = sel.parameters
        candidate = nothing
        best = sel.objective
        for j in setdiff(1:p, fixed)
            point = copy(θ)
            point[2p + j] = logfloor
            # Other coordinates are held fixed while screening candidates.
            value = problem.objective(point, problem.adapt(point))
            if value < best - 1e-10
                candidate, best = j, value
            end
        end
        candidate === nothing && break
        active = [fixed; candidate]
        free = setdiff(1:p, active)
        fixed_psi = zeros(p)
        fixed_psi[active] .= floor^2
        reduced = _aghq_poisson_nested_problem(Y; k, offset, fixed_psi,
            free_psi_indices=free, mode_maxiter=c.mode_maxiter,
            mode_tol=c.mode_tol, mode_gradient_tol=c.mode_gradient_tol)
        start = [θ[1:2p]; θ[2p .+ free]]
        refit = aghq_outer_optimize(start, reduced.adapt, reduced.objective;
                                    _aghq_outer_controls(c)...)
        refit.converged && refit.objective < sel.objective - 1e-10 || break
        point = [refit.parameters[1:2p]; fill(logfloor, p)]
        point[2p .+ free] = refit.parameters[2p+1:end]
        outward = all(active) do j
            probe = copy(point)
            probe[2p + j] = log(floor^2 + δ) / 2
            value = problem.objective(probe, problem.adapt(probe))
            return value >= refit.objective - 1e-10
        end
        outward || break
        fixed = active
        sel = merge(refit, (; parameters=point, active_variance_floor=copy(fixed)))
    end
    isempty(fixed) && return result
    runs = [result.runs; [sel]]
    return merge(result, (; runs, winner=length(runs), selected=sel))
end

function _normalize_trait_names(trait_names, p::Int)
    trait_names === nothing && return nothing
    length(trait_names) == p ||
        throw(ArgumentError("trait_names length ($(length(trait_names))) must equal trait count $p"))
    out = Vector{String}(undef, p)
    for i in 1:p
        nm = trait_names[i]
        (nm isa AbstractString || nm isa Symbol) && !isempty(String(nm)) ||
            throw(ArgumentError("trait_names must contain nonempty strings or symbols"))
        out[i] = String(nm)
    end
    length(unique(out)) == p || throw(ArgumentError("trait_names must be unique"))
    return out
end

"""
    fit_poisson_nested_aghq(Y; aghq=15, offset=nothing, trait_names=nothing,
        aghq_control=(;), ψ_init=nothing) -> PoissonNestedAGHQFit

Fit a complete unpenalised rank-1 log-link Poisson GLLVM with per-trait unique
variances `ψ` via nested adaptive Gauss–Hermite quadrature (AGHQ).
"""
function fit_poisson_nested_aghq(Y::AbstractMatrix; aghq::Integer=15,
        offset=nothing, trait_names=nothing, aghq_control=(;), ψ_init=nothing)
    p, n = size(Y)
    p > 0 && n > 0 || throw(ArgumentError("fit_poisson_nested_aghq requires nonempty Y"))
    aghq isa Integer && !(aghq isa Bool) && aghq >= 1 ||
        throw(ArgumentError("aghq must be a positive integer node count"))
    k = Int(aghq)
    c = _aghq_controls(aghq_control)
    tnames = _normalize_trait_names(trait_names, p)
    prob = _aghq_poisson_nested_problem(Y; k=k, offset=offset, free_psi_indices=1:p,
        mode_maxiter=c.mode_maxiter, mode_tol=c.mode_tol,
        mode_gradient_tol=c.mode_gradient_tol)

    # Warm start from loadings-only Laplace fit + method-of-moments unique variance.
    base = _fit_poisson_gllvm_laplace(Int.(prob.data.responses); K=1,
        offset=offset === nothing ? nothing : prob.data.offset,
        newton_maxiter=c.mode_maxiter, newton_tol=c.mode_tol)
    log_sig_start = if ψ_init !== nothing
        length(ψ_init) == p || throw(DimensionMismatch("ψ_init length must equal $p"))
        [begin
            v = Float64(ψ_init[t])
            isfinite(v) && v > 0 || throw(ArgumentError("ψ_init entries must be finite and positive"))
            0.5 * log(v)
        end for t in 1:p]
    else
        fill(log(0.4), p)
    end
    start1 = vcat(base.β, vec(base.Λ), log_sig_start)
    starts = [start1]
    if c.multistart
        alt = copy(start1)
        alt[(p + 1):(2 * p)] .= 0.3
        alt[(2 * p + 1):(3 * p)] .= log(0.25)
        push!(starts, alt)
    end
    result = aghq_multistart_optimize(starts, prob.adapt, prob.objective; _aghq_outer_controls(c)...)
    result.usable || error("fit_poisson_nested_aghq: nested AGHQ optimization failed to produce a usable fit")
    result = _poisson_nested_boundary_refit(result, prob, Y, offset, k, c)
    sel = result.selected
    t = sel.parameters
    β = copy(t[1:p])
    Λ = reshape(copy(t[(p + 1):(2 * p)]), p, 1)
    ψ = exp.(2.0 .* t[(2 * p + 1):(3 * p)])
    data = AGHQPoissonData(prob.data.responses, prob.data.mask, prob.data.offset)
    mode_gradient = maximum(d.gradient_max for d in prob.mode_diagnostics(t))
    info = AGHQFitInfo(k, :aghq, k, k, length(prob.grid.logw), sel.stop_reason,
        false, Inf, c, (;), result, deepcopy(sel.adaptation), data,
        _aghq_data_digest(data), mode_gradient)
    return PoissonNestedAGHQFit(β, Λ, ψ, LogLink(), -sel.objective, sel.converged,
        sel.passes, copy(t), tnames, info,
        offset === nothing ? nothing : copy(prob.data.offset))
end

function _aghq_psi_resolve_trait(trait, p::Int, tnames::Union{Nothing,Vector{String}})
    if trait isa Integer && !(trait isa Bool)
        idx = Int(trait)
        1 <= idx <= p ||
            throw(ArgumentError("aghq_psi_profile: trait index $idx out of range 1:$p"))
        label = tnames === nothing ? "trait$idx" : tnames[idx]
        return idx, label
    elseif trait isa AbstractString || trait isa Symbol
        key = String(trait)
        !isempty(key) || throw(ArgumentError("aghq_psi_profile: trait name must be nonempty"))
        labels = tnames === nothing ? ["trait$i" for i in 1:p] : tnames
        idx = findfirst(==(key), labels)
        idx === nothing && throw(ArgumentError(
            "aghq_psi_profile: unknown trait \"$key\"; available traits: $(join(labels, ", "))"))
        return idx, labels[idx]
    else
        throw(ArgumentError("aghq_psi_profile: trait must be an integer index, String, or Symbol; got $(typeof(trait))"))
    end
end

function _aghq_psi_validate_grid(variance, fitted_var::Float64)
    variance isa AbstractVector ||
        throw(ArgumentError("aghq_psi_profile: variance must be a vector of finite nonnegative real values"))
    !isempty(variance) ||
        throw(ArgumentError("aghq_psi_profile: variance must be nonempty"))
    vals = Float64[]
    sizehint!(vals, length(variance) + 2)
    for v in variance
        v isa Real && !(v isa Bool) && isfinite(v) && v >= 0 ||
            throw(ArgumentError("aghq_psi_profile: variance must contain finite nonnegative real values; got $v"))
        fv = Float64(v)
        isfinite(fv) || throw(ArgumentError("aghq_psi_profile: variance value $v is not finite in Float64"))
        push!(vals, fv)
    end
    push!(vals, 0.0)
    sqrt(fitted_var) > _POISSON_NESTED_MIN_SD * (1 + 1e-8) && push!(vals, fitted_var)
    sort!(vals)
    unique!(vals)
    return vals
end

function _aghq_psi_validate_fit(fit, Y_arg, trait_names, rule)
    rule in (:gllvmtmb, :native) || throw(ArgumentError("aghq_psi_profile: use rule=:gllvmtmb or :native"))
    (fit isa PoissonNestedAGHQFit || (rule === :native && fit isa PoissonFit)) ||
        throw(ArgumentError("aghq_psi_profile requires a nested rank-1 Poisson AGHQ fit. Use unique=true and an explicit AGHQ node count."))
    info = fit.integration
    info !== nothing && info.actual === :aghq ||
        throw(ArgumentError("aghq_psi_profile requires an AGHQ fit (integration.actual === :aghq)"))
    fit.converged ||
        throw(ArgumentError("aghq_psi_profile requires a converged unrestricted fit"))
    isfinite(fit.loglik) ||
        throw(ArgumentError("aghq_psi_profile requires a finite unrestricted log-likelihood"))
    fit.link isa LogLink ||
        throw(ArgumentError("aghq_psi_profile requires a log-link Poisson model"))
    p, K = size(fit.Λ)
    K == 1 ||
        throw(ArgumentError("aghq_psi_profile requires a rank-1 (K = 1) fit; got K = $K"))
    !info.penalised && isinf(info.ridge) ||
        throw(ArgumentError("aghq_psi_profile requires an unpenalised fit (ridge = Inf)"))
    if fit isa PoissonFit
        fit.alpha_lv === nothing ||
            throw(ArgumentError("aghq_psi_profile does not support predictor-informed latent fits (X_lv)"))
        fit.weights === nothing ||
            throw(ArgumentError("aghq_psi_profile does not support weighted fits"))
    end
    stored = info.data
    if stored === nothing && Y_arg === nothing
        throw(ArgumentError("aghq_psi_profile: fit does not store training responses; pass Y explicitly"))
    end
    if stored !== nothing
        stored isa AGHQPoissonData ||
            throw(ArgumentError("aghq_psi_profile requires Poisson AGHQ training data"))
        all(stored.mask) ||
            throw(ArgumentError("aghq_psi_profile requires complete data without missing or masked cells"))
    end
    Y = if Y_arg === nothing
        stored.responses
    else
        size(Y_arg, 1) == p ||
            throw(DimensionMismatch("aghq_psi_profile: Y has $(size(Y_arg, 1)) rows, expected $p"))
        any(ismissing, Y_arg) &&
            throw(ArgumentError("aghq_psi_profile requires complete data without missing values"))
        if stored !== nothing
            size(Y_arg) == size(stored.responses) ||
                throw(DimensionMismatch("aghq_psi_profile: Y size $(size(Y_arg)) does not match fitted data size $(size(stored.responses))"))
            all(Float64(Y_arg[i]) == stored.responses[i] for i in eachindex(Y_arg)) ||
                throw(ArgumentError("aghq_psi_profile: supplied Y does not match the fitted responses"))
        end
        Y_arg
    end
    off = stored !== nothing ? stored.offset : (fit.offset === nothing ? nothing : fit.offset)
    tnames = if trait_names !== nothing
        _normalize_trait_names(trait_names, p)
    elseif fit isa PoissonNestedAGHQFit
        fit.trait_names
    else
        nothing
    end
    has_free_other_psi = fit isa PoissonNestedAGHQFit
    psi_hat = fit isa PoissonNestedAGHQFit ? copy(fit.ψ) : zeros(Float64, p)
    return (p=p, k=info.k, Y=Y, offset=off, tnames=tnames,
        controls=info.controls, has_free_other_psi=has_free_other_psi,
        psi_hat=psi_hat, nll_unrestricted=-Float64(fit.loglik))
end

"""
    aghq_psi_profile(fit, trait, variance; trait_names=nothing, aghq_control=nothing, rule=:gllvmtmb)
    aghq_psi_profile(fit, Y, trait, variance; trait_names=nothing, aghq_control=nothing, rule=:gllvmtmb)

Profile one trait's unique variance (`psi`) in a converged, unpenalised nested
rank-one Poisson AGHQ fit. The default follows gllvmTMB's admission rule.
Use `rule=:native` to explore a unique variance starting from a loadings-only
Julia fit, with other unique variances fixed at zero.

At each grid point in `variance` (which must contain finite, nonnegative values
on the variance scale; `0.0` and the fitted variance `psi_hat` are added
automatically and the grid is sorted and deduplicated; a fitted SD at the
numerical floor contributes zero rather than an extra grid point), that trait's unique
variance is held fixed (exact zero removes that trait's unique random effect)
and all remaining parameters (`β`, `Λ`, and any other free unique variances
`ψ_{-t}`) are re-estimated using nested AGHQ with the same node count `k` as the
original fit.

Returns a `Tables.jl`-compatible `Vector{NamedTuple}` ordered by `variance` with
columns:
- `trait::String`: trait label (from `trait_names`, `fit.trait_names`, or `"trait\$idx"`).
- `variance::Float64`: fixed unique variance on the variance scale.
- `nll::Union{Float64,Missing}`: profile negative log-likelihood (`missing` if failed).
- `delta_nll::Union{Float64,Missing}`: `nll - nll_unrestricted` (`missing` if failed).
- `status::String`: `"ok"`, `"failed"`, or `"better_than_fit"` (when `nll` is
  more than `1e-6` below the unrestricted negative log-likelihood).
"""
function aghq_psi_profile(fit, trait, variance; trait_names=nothing, aghq_control=nothing, rule=:gllvmtmb)
    return _aghq_psi_profile_impl(fit, nothing, trait, variance;
        trait_names, aghq_control, rule)
end

function aghq_psi_profile(fit, Y::AbstractMatrix, trait, variance;
        trait_names=nothing, aghq_control=nothing, rule=:gllvmtmb)
    return _aghq_psi_profile_impl(fit, Y, trait, variance;
        trait_names, aghq_control, rule)
end

function _aghq_psi_profile_impl(fit, Y_arg, trait, variance;
        trait_names=nothing, aghq_control=nothing, rule=:gllvmtmb)
    meta = _aghq_psi_validate_fit(fit, Y_arg, trait_names, rule)
    p = meta.p
    t_idx, t_label = _aghq_psi_resolve_trait(trait, p, meta.tnames)
    fitted_var = meta.psi_hat[t_idx]
    grid = _aghq_psi_validate_grid(variance, fitted_var)
    c = aghq_control === nothing ? meta.controls : _aghq_controls(merge(meta.controls, aghq_control))
    outer_kw = _aghq_outer_controls(c)

    free_other = meta.has_free_other_psi ? [j for j in 1:p if j != t_idx] : Int[]
    base_theta = if meta.has_free_other_psi
        log_sig_other = [0.5 * log(max(meta.psi_hat[j], 1e-10)) for j in free_other]
        vcat(fit.β, vec(fit.Λ), log_sig_other)
    else
        vcat(fit.β, vec(fit.Λ))
    end

    # Evaluate outward from the grid point closest to fitted_var for smooth warm starts.
    m = length(grid)
    anchor = argmin(abs.(grid .- fitted_var))
    order = vcat(collect(anchor:m), collect((anchor - 1):-1:1))

    RowT = NamedTuple{(:trait, :variance, :nll, :delta_nll, :status),
        Tuple{String, Float64, Union{Float64, Missing}, Union{Float64, Missing}, String}}
    rows = Vector{RowT}(undef, m)
    warm_right = copy(base_theta)
    warm_left = copy(base_theta)

    for idx in order
        v = grid[idx]
        fixed_psi = zeros(Float64, p)
        fixed_psi[t_idx] = v
        prob = _aghq_poisson_nested_problem(meta.Y; k=meta.k, offset=meta.offset,
            fixed_psi=fixed_psi, free_psi_indices=free_other,
            mode_maxiter=c.mode_maxiter, mode_tol=c.mode_tol,
            mode_gradient_tol=c.mode_gradient_tol)

        warm = idx >= anchor ? warm_right : warm_left
        starts = [copy(warm)]
        if warm != base_theta
            push!(starts, copy(base_theta))
        end
        if c.multistart && length(starts) == 1 && v != fitted_var
            alt = copy(base_theta)
            alt[(p + 1):(2 * p)] .= 0.3
            if !isempty(free_other)
                alt[(2 * p + 1):end] .= log(0.3)
            end
            push!(starts, alt)
        end

        res = try
            aghq_multistart_optimize(starts, prob.adapt, prob.objective; outer_kw...)
        catch e
            e isa InterruptException && rethrow()
            (usable=false, selected=nothing)
        end

        if res.usable && res.selected !== nothing && res.selected.converged &&
                isfinite(res.selected.objective)
            nll = Float64(res.selected.objective)
            delta = nll - meta.nll_unrestricted
            status = delta < -_AGHQ_PSI_PROFILE_BETTER_TOL ? "better_than_fit" : "ok"
            rows[idx] = (trait=t_label, variance=v, nll=nll, delta_nll=delta, status=status)
            if idx >= anchor
                warm_right = copy(res.selected.parameters)
                idx == anchor && (warm_left = copy(res.selected.parameters))
            else
                warm_left = copy(res.selected.parameters)
            end
        else
            rows[idx] = (trait=t_label, variance=v, nll=missing, delta_nll=missing, status="failed")
        end
    end
    return rows
end
