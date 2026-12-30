"""
    fit_binomial_gllvm(Y; K, N=nothing, aghq=false, aghq_control=(;), kwargs...)

Fit successes in a responses × sites matrix, with matching trials `N` (default
one). `N` may be a matrix of integers or of whole-valued reals: an observed cell must hold a
finite whole number >= 0 (`ArgumentError` naming the first bad cell otherwise); an unobserved
cell (`mask` false or `missing` in `Y`) may hold anything, `missing` and `NaN` included.
Default off and `aghq=1` preserve the Laplace optimizer. Positive node
counts or `true`/`:auto` request ordinary loadings-only AGHQ with logit, probit
or cloglog link. Automatic selection declines at 20 traits; dimensions above
five or predictor-informed scores retain Laplace with warning and provenance.

`aghq_control` uses the controls documented by [`fit_poisson_gllvm`](@ref).
Adaptation uses observed curvature without a ridge. Complete rank-two
Bernoulli-logit fits with at least four nodes and the default outer controls
can use the total gradient of the re-adapted likelihood. When a candidate
cannot be certified with that gradient, the fit uses the frozen-node outer
loop. Fit metadata records which gradient certified convergence.
`confint(fit,Y)` uses the fitted frozen objective; `predict` returns success
probabilities and `simulate` returns counts using retained trials. At new sites,
provide trials and offsets explicitly when training used nonunit/nonzero values.
EXPERIMENTAL: `prior_penalty`, when set, is added outside the quadrature: the latent integral
does not depend on fixed-effect priors, so the outer objective is the AGHQ
negative log marginal plus that penalty (normalising constant included).
`loglik` stays the unpenalised marginal at the penalised point. `theta_init`
is the packed start; `fit_gllvm` passes the penalised Laplace estimate.
`confint` refuses a fit that carried `prior_penalty`.
The original seed43 five-node R/Julia comparison remains a known failed gate;
this API is not a full parity or calibrated-inference claim.

`n_init` (default `1`, a single start; the call is then exactly the fit without the keyword)
fits from `n_init` starts and returns the one with the highest log-likelihood, preferring
converged fits, with the same seeding and selection as `n_init` in [`fit_nb_gllvm`](@ref)
(start 1 is the usual warm start or your `Λ_init`; starts `2:n_init` use seeded
lower-triangular `0.3 * randn` loadings). Fit time is roughly `n_init` times the
single-start time. A start that throws is skipped; if all of starts `2:n_init` fail, the first
fit is returned. `n_init > 1` is not available with `aghq`
(`aghq_control.multistart` is its own multistart).

**Laplace audit (warning only).** With the default `aghq=false`, a fit with `1 <= K <= 3`, a supported link (logit, probit or cloglog) and no `X_lv` is
checked after fitting: the 9-node adaptive Gauss-Hermite marginal likelihood is evaluated at the fitted parameters
(no refit), and one warning is issued if the Laplace `loglik` is more than 2 units above it, the threshold of
gllvmTMB's Laplace audit. gllvmTMB then refits by default (`laplace_auto_refit = TRUE`); this package does not: the
returned fit, `loglik` and `converged` are unchanged. Refit with `aghq = 9` to compare. A failed or non-finite
quadrature gives no warning. Families without an existing quadrature marginal evaluated at given parameters
(NB2, Tweedie, ordinal, delta-Gamma, Gaussian, and every other Laplace fitter) are not audited.
"""
function fit_binomial_gllvm(Y::AbstractMatrix;K::Integer,n_init::Integer=1,aghq=false,aghq_control=(;),
        prior_penalty=nothing,theta_init=nothing,_laplace_audit::Bool=true,kwargs...)
    Y = _ordinary_response(Y; caller = "fit_binomial_gllvm")
    n_init>=1 || throw(ArgumentError("fit_binomial_gllvm: n_init must be at least 1; got $n_init"))
    kwargs=_entry_offset_kwargs(kwargs,Y,"fit_binomial_gllvm")
    request=_aghq_request(aghq);c=_aghq_controls(aghq_control)
    n_init>1 && request!==:off && throw(ArgumentError(
        "fit_binomial_gllvm: n_init > 1 is not available with aghq; use aghq_control=(multistart=true,)"))
    if request!==:off && isfinite(get(kwargs,:loading_ridge,Inf))
        throw(ArgumentError("fit_binomial_gllvm: loading_ridge is not supported together with aghq (aghq != false)"))
    end
    if prior_penalty!==nothing
        prior_penalty isa Function || throw(ArgumentError(
            "fit_binomial_gllvm: prior_penalty must be a function of the packed parameter vector"))
        request===:off && throw(ArgumentError(
            "fit_binomial_gllvm: prior_penalty belongs on an AGHQ fit; Laplace prior fits use fit_gllvm"))
    end
    if request===:off
        fit=_best_of_starts(_fit_binomial_gllvm_laplace, Y, K, n_init, kwargs)
        _laplace_audit && _laplace_audit_warn(fit,"fit_binomial_gllvm") do
            get(kwargs,:X_lv,nothing)===nothing && 1<=K<=3 && fit.link isa Union{LogitLink,ProbitLink,CLogLogLink} ?
                aghq_binomial_problem(Y,K;k=9,N=get(kwargs,:N,nothing),link=fit.link,mask=get(kwargs,:mask,nothing),offset=fit.offset) : nothing
        end
        return fit
    end
    c=_aghq_controls(merge(c,(mode_maxiter=get(kwargs,:newton_maxiter,c.mode_maxiter),mode_tol=get(kwargs,:newton_tol,c.mode_tol))))
    base_controls=deepcopy((;kwargs...))
    p,n=size(Y)
    link=get(kwargs,:link,LogitLink())
    k,reason=_binomial_aghq_reason(Y,K,request,link,kwargs)
    if prior_penalty!==nothing && reason!==:eligible
        throw(ArgumentError("fit_gllvm prior tables are not supported with this AGHQ request ($reason); omit aghq for the Laplace prior route"))
    end
    if reason!==:eligible
        base=_fit_binomial_gllvm_laplace(Y;K=K,kwargs...)
        reason===:laplace_rule || @warn "AGHQ request retained Laplace" reason=reason requested=request
        info=AGHQFitInfo(request,:laplace,1,k,1,reason,false,Inf,c,base_controls,nothing,
            AGHQAdaptation[],nothing,"",NaN)
        return _binomial_with_integration(base,info)
    end
    get(kwargs,:hessian,:observed)===:observed || throw(ArgumentError("AGHQ uses observed curvature; omit hessian or set hessian=:observed"))
    problem=aghq_binomial_problem(Y,K;k=k,N=get(kwargs,:N,nothing),link=link,mask=get(kwargs,:mask,nothing),offset=get(kwargs,:offset,nothing),
        mode_maxiter=c.mode_maxiter,mode_tol=c.mode_tol,
        mode_gradient_tol=c.mode_gradient_tol)
    base_kwargs=merge((;kwargs...),(N=Int.(problem.data.trials),mask=problem.data.mask,
        offset=get(kwargs,:offset,nothing)===nothing ? nothing : problem.data.offset,
        newton_maxiter=c.mode_maxiter,newton_tol=c.mode_tol))
    theta = if theta_init===nothing
        base=_fit_binomial_gllvm_laplace(Int.(problem.data.responses);K=K,base_kwargs...)
        vcat(base.β,pack_lambda(base.Λ))
    else
        init=Vector{Float64}(theta_init)
        length(init)==problem.nparams || throw(DimensionMismatch(
            "AGHQ theta_init length must be $(problem.nparams)"))
        all(isfinite,init) || throw(ArgumentError("AGHQ theta_init must be finite"))
        init
    end
    # The penalty is a function of the fixed parameters only, so it is added
    # after the site integrals. An absent penalty keeps the original objective.
    objective = prior_penalty===nothing ? problem.objective :
        (theta,caches)->problem.objective(theta,caches)+prior_penalty(theta)
    starts=[theta]
    if c.multistart
        alt=copy(theta);alt[p+1:end].=.3
        for t in 1:p
            # Frozen R fit-multi.R:6461–6469 uses raw mean successes,
            # intentionally not success/trial proportion, for the alternate start.
            obs=view(problem.data.mask,t,:);total=count(obs)
            mu=total>0 ? sum(problem.data.responses[t,obs])/total : .5
            eps=1/(4n);mu=clamp(mu,eps,1-eps)
            alt[t]=log(mu/(1-mu))
        end
        push!(starts,alt)
    end
    outer_controls = _aghq_outer_controls(c)
    # The compiled two-axis logit route has its own objective, without a penalty.
    direct = prior_penalty === nothing && K == 2 && k >= 4 && link isa LogitLink &&
        all(problem.data.mask) && all(isone, problem.data.trials) &&
        outer_controls == _aghq_outer_controls(_aghq_controls((;)))
    run = direct ? _aghq_logit2_multistart(starts, problem, c) :
        aghq_multistart_optimize(starts, problem.adapt, objective; outer_controls...)
    result = merge(run, (starts=deepcopy(starts),))
    if !result.usable
        prior_penalty!==nothing && throw(ArgumentError(
            "fit_binomial_gllvm: AGHQ with fixed-effect priors failed and was not replaced by an unpenalised Laplace fit"))
        @isdefined(base) || (base=_fit_binomial_gllvm_laplace(Int.(problem.data.responses);K=K,base_kwargs...))
        @warn "AGHQ failed; retained Laplace" requested=request
        info=AGHQFitInfo(request,:laplace,1,k,1,:adaptation_failed,false,Inf,c,base_controls,result,
            AGHQAdaptation[],nothing,"",NaN)
        return _binomial_with_integration(base,info)
    end
    selected=result.selected;t=selected.parameters
    # Unmoved and unconverged: no AGHQ estimate exists; retain Laplace and record the
    # run's own stop reason (policy and the exact stop reasons: _aghq_unmoved_unconverged).
    if _aghq_unmoved_unconverged(selected)
        prior_penalty!==nothing && throw(ArgumentError(
            "fit_binomial_gllvm: AGHQ with fixed-effect priors did not move from its start; omit aghq for the Laplace prior route"))
        @isdefined(base) || (base=_fit_binomial_gllvm_laplace(Int.(problem.data.responses);K=K,base_kwargs...))
        @warn "AGHQ did not move from its start and did not converge; retained Laplace" requested=request reason=selected.stop_reason
        info=AGHQFitInfo(request,:laplace,1,k,1,selected.stop_reason,false,Inf,c,base_controls,result,
            AGHQAdaptation[],nothing,"",NaN)
        return _binomial_with_integration(base,info)
    end
    prediction_offset=copy(problem.data.offset)
    raw_offset=get(kwargs,:offset,nothing)
    if raw_offset!==nothing
        for j in eachindex(prediction_offset)
            v=raw_offset[j]
            if v isa Real && isfinite(v);prediction_offset[j]=v;end
        end
    end
    prediction_trials=copy(problem.data.trials)
    raw_trials=get(kwargs,:N,nothing)
    for j in eachindex(prediction_trials)
        v=raw_trials===nothing ? 1 : raw_trials[j]
        prediction_trials[j]=v isa Real && isfinite(v) && isinteger(v) && 0<=v<=2.0^53 ? Float64(v) : NaN
    end
    data=AGHQBinomialData(problem.data.responses,prediction_trials,problem.data.mask,prediction_offset)
    mode_gradient=maximum(d.gradient_max for d in problem.mode_diagnostics(t))
    info=AGHQFitInfo(request,:aghq,k,k,length(problem.grid.logw),selected.stop_reason,
        prior_penalty!==nothing,Inf,c,base_controls,
        result,deepcopy(selected.adaptation),data,_aghq_data_digest(data),mode_gradient)
    selected.parameter_shift==0 && @warn "AGHQ returned its warm start without parameter movement" reason=selected.stop_reason
    # selected.objective includes the fixed-effect penalty. loglik is the
    # unpenalised AGHQ marginal at that point, matching logLik() on a penalised fit.
    penalty_at_map = prior_penalty===nothing ? 0.0 : Float64(prior_penalty(t))
    # Keep the training offset on the fit, as the Laplace fit does (see fit_poisson_gllvm).
    return BinomialFit(copy(t[1:p]),unpack_lambda(t[p+1:end],p,K),link,
        -selected.objective+penalty_at_map,
        selected.converged,selected.passes,nothing,copy(t),:observed,nothing,info,Inf,
        raw_offset===nothing ? nothing : copy(prediction_offset),NaN)
end
_binomial_with_integration(f::BinomialFit,i)=BinomialFit(f.β,f.Λ,f.link,f.loglik,f.converged,
    f.iterations,f.alpha_lv,f.theta_packed,f.hessian,f.saturation,i,f.loading_ridge,f.offset,f.trials,f.gradient_norm,f.variational)
_is_binomial_aghq(f)=f isa BinomialFit && f.integration!==nothing && f.integration.actual===:aghq


_is_aghq_fit(f)=_is_poisson_aghq(f) || _is_binomial_aghq(f)
_binomial_aghq_probability(eta,link)=link isa CLogLogLink ? -expm1(-exp(min(eta,700))) : clamp(linkinv(link,eta),1e-12,1-1e-12)

function _binomial_aghq_problem(fit::BinomialFit,Y;N=nothing,mask=nothing,offset=nothing,require_identity=false)
    size(Y,1)==size(fit.Λ,1) || throw(DimensionMismatch("AGHQ responses must match fitted trait count"))
    i=fit.integration;d=i.data;same_shape=size(Y)==size(d.responses)
    if !same_shape
        N===nothing && any(x->x!=1,d.trials) && throw(ArgumentError("new-data AGHQ prediction requires explicit trials N"))
        offset===nothing && any(!iszero,d.offset) && throw(ArgumentError("new-data AGHQ prediction requires an explicit offset"))
    end
    m=mask===nothing && same_shape ? d.mask : mask
    nt=N===nothing && same_shape ? d.trials : N
    o=offset===nothing && same_shape ? d.offset : offset
    q=aghq_binomial_problem(Y,size(fit.Λ,2);k=i.k,N=nt,link=fit.link,mask=m,offset=o,
        mode_gradient_tol=i.controls.mode_gradient_tol,mode_maxiter=i.controls.mode_maxiter,mode_tol=i.controls.mode_tol)
    data=AGHQBinomialData(q.data.responses,q.data.trials,q.data.mask,q.data.offset)
    same=_aghq_data_digest(data)==i.input_digest
    require_identity && !same && throw(ArgumentError("AGHQ inference requires original observed responses, trials, mask and offset"))
    !same && N===nothing && any(x->x!=1,d.trials) && throw(ArgumentError("new-data AGHQ prediction requires explicit trials N"))
    !same && offset===nothing && any(!iszero,d.offset) && throw(ArgumentError("new-data AGHQ prediction requires an explicit offset"))
    return q,same
end
function _binomial_aghq_scores(fit,Y;N=nothing,rotate=true,mask=nothing,offset=nothing)
    q,same=_binomial_aghq_problem(fit,Y;N=N,mask=mask,offset=offset)
    a=same ? fit.integration.caches : q.adapt(fit.theta_packed)
    z=permutedims(reduce(hcat,(cache.mode for cache in a)))
    return rotate ? z*_svd_rotation(fit.Λ) : z
end
function _binomial_aghq_simulate(fit,n;N=nothing,rng=Random.default_rng(),offset=nothing)
    d=fit.integration.data;p,K=size(fit.Λ)
    n>0 || throw(ArgumentError("simulation site count must be positive"))
    # Stored trials are NaN where the fit's `N` held no usable count; that happens only at
    # unobserved cells (observed trials are validated at fit time). Draw from zero trials there:
    # the cell is masked in every refit, as `_binomial_aghq_refit_kwargs` already assumes.
    nt=N===nothing ? (size(d.trials,2)==n ? map(v->isfinite(v) ? v : 0.0,d.trials) : all(==(1),d.trials) ? ones(p,n) :
        throw(ArgumentError("new-site AGHQ simulation requires trials N"))) : N
    off=offset===nothing ? (size(d.offset,2)==n ? d.offset : all(iszero,d.offset) ? zeros(p,n) :
        throw(ArgumentError("new-site AGHQ simulation requires offset"))) : offset
    size(nt) == (p, n) || throw(DimensionMismatch("N must be $(p)×$(n)"))
    all(v -> v isa Real && isfinite(v) && isinteger(v) && 0 <= v <= 2.0^53, nt) ||
        throw(ArgumentError("simulation trials must be finite nonnegative integers"))
    size(off)==(p,n) && all(v->v isa Real && isfinite(v),off) || throw(ArgumentError("simulation offset must be finite p by n"))
    Y=Matrix{Int}(undef,p,n)
    for s in 1:n
        eta=fit.β+fit.Λ*randn(rng,K)+off[:,s]
        for t in 1:p;Y[t,s]=rand(rng,Binomial(Int(nt[t,s]),_binomial_aghq_probability(eta[t],fit.link)));end
    end
    return Y
end
function _binomial_aghq_refit_kwargs(fit)
    i=fit.integration
    return merge(deepcopy(i.base_controls),(K=size(fit.Λ,2),N=map(x->isfinite(x) ? Int(x) : 0,i.data.trials),
        aghq=i.k,aghq_control=i.controls,mask=copy(i.data.mask),offset=copy(i.data.offset)))
end

# Negative log density of the fixed-effect rows, including the normalising
# constant, on the intercept block of an AGHQ parameter vector. Loading-ridge
# rows stay refused: that penalty is a different outer term.
function _binomial_aghq_reason(Y, K, request, link, kwargs)
    p = size(Y, 1)
    k = request === :auto ? 5 : request
    reason = k == 1 ? :laplace_rule : K == 0 ? :no_latent_block :
        get(kwargs, :X_lv, nothing) !== nothing ? :predictor_latents :
        !(link isa Union{LogitLink,ProbitLink,CLogLogLink}) ? :unsupported_link :
        K > 5 ? :unaffordable_dimension :
        request === :auto && p >= 20 ? :auto_trait_cutoff : :eligible
    return k, reason
end

function _binomial_aghq_fixed_prior_penalty(priors, response_names, p::Integer)
    controls = _gllv_prior_table_controls(priors)
    isfinite(controls.loading_ridge) && throw(ArgumentError(
        "fit_gllvm: a loading-ridge prior in the prior table is not supported together with AGHQ"))
    isempty(controls.coefficient_priors) && throw(ArgumentError(
        "fit_gllvm: AGHQ fixed-effect priors need at least one finite Normal or Student-t row"))
    names = response_names === nothing ? ["trait_$i" for i in 1:p] : String.(response_names)
    length(names) == p || throw(ArgumentError(
        "response_names must contain one name for each response row"))
    specs = NamedTuple[]
    seen = Set{Int}()
    for spec in controls.coefficient_priors
        targets = if spec.coef == "all"
            collect(eachindex(names))
        else
            matches = findall(i -> spec.coef == names[i] ||
                spec.coef == string(names[i], "::(Intercept)"), eachindex(names))
            length(matches) <= 1 || throw(ArgumentError(
                "fixed-effect prior target `$(spec.coef)` is ambiguous between response intercepts"))
            isempty(matches) && throw(ArgumentError(
                "fixed-effect prior target `$(spec.coef)` is absent from response_names; AGHQ fixed-effect priors on this route are intercept-only"))
            matches
        end
        for idx in targets
            idx in seen && throw(ArgumentError(
                "prior_table contains duplicate or overlapping fixed-effect target `$(names[idx])`"))
            push!(seen, idx)
            push!(specs, merge(spec, (parameter_index=idx, parameter_role=:response_intercept)))
        end
    end
    return function (theta)
        fixed, loading = _gllv_cov_prior_penalties(theta, p, 0, 1, 0, specs, Inf)
        return fixed + loading
    end
end

function _fit_binomial_gllvm_aghq_priors(Y::AbstractMatrix, priors, response_names, K::Integer, kwargs)
    p, n = size(Y)
    request = _aghq_request(kwargs[:aghq])
    passed_link = get(kwargs, :link, nothing)
    check_link = passed_link === nothing ? LogitLink() : passed_link
    _, reason = _binomial_aghq_reason(Y, K, request, check_link, kwargs)
    reason === :eligible || throw(ArgumentError(
        "fit_gllvm prior tables are not supported with this AGHQ request ($reason); omit aghq for the Laplace prior route"))
    penalty = _binomial_aghq_fixed_prior_penalty(priors, response_names, p)
    X0 = zeros(Float64, p, n, 0)
    lap = fit_gllvm_cov(Y; family=Binomial(), X=X0, K=K, priors=priors,
        response_names=response_names, link=passed_link,
        g_tol=get(kwargs, :g_tol, 1e-5),
        iterations=get(kwargs, :iterations, 500),
        newton_maxiter=get(kwargs, :newton_maxiter, 100),
        newton_tol=get(kwargs, :newton_tol, 1e-9))
    return fit_binomial_gllvm(Y; K=K, aghq=kwargs[:aghq],
        aghq_control=get(kwargs, :aghq_control, (;)),
        link=lap.link,
        newton_maxiter=get(kwargs, :newton_maxiter, 100),
        newton_tol=get(kwargs, :newton_tol, 1e-9),
        prior_penalty=penalty,
        theta_init=vcat(lap.β, pack_lambda(lap.Λ)))
end
