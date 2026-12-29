# Masked/offset Gaussian refit: `converged` needs the (exact, ForwardDiff) gradient at the stop
# to meet `g_tol` outright; an x/f-only stop does not count (#735).
const _MASKED_GAUSSIAN_POLISH_RESTARTS=5
_masked_gaussian_g_met(res,g_tol)=(g=Optim.g_residual(res);isfinite(g)&&g<=g_tol)

# `fit_gllvm(Y; family = Normal(), link = …)` and direct `fit_gaussian_gllvm(...; link = …)`
# used to forward `link` into `_fit_gaussian_gllvm_exact`, which does not admit it (#1631).
function _peel_gaussian_link(kwargs; route = "fit_gaussian_gllvm")
    haskey(kwargs, :link) || return kwargs
    link = kwargs[:link]
    link === nothing || link isa IdentityLink || throw(ArgumentError(
        "$route: Gaussian responses use the identity link (IdentityLink()); " *
        "got $(nameof(typeof(link))). Pass link = IdentityLink() or omit link."))
    # an explicit `link = nothing` is also dropped: the exact fitter has no `link` keyword
    return Base.structdiff((; kwargs...), NamedTuple{(:link,)})
end

"""
    fit_gaussian_gllvm(Y; K, aghq=false, aghq_control=(;), mask=nothing,
                       offset=nothing, hessian=:observed,
                       lambda_constraint=nothing, kwargs...) -> GllvmFit

Fit a Gaussian GLLVM with shared residual SD. Default `aghq=false` retains the
closed-form Gaussian fitter and its existing keywords. In particular `X=nothing`
means **zero mean**; a complete `X[p,n,q]` defines all fixed effects. `β_fixed`
retains the existing fixed-zero coefficient convention. The public route
`fit_gllvm(Y; family = Normal(), K)` without `X` instead estimates one intercept
per trait (stored in `pars.β`, and applied by post-fit helpers without `X`).

**W tier (`K_W`, `has_diag`; #135):** `K_W > 0` adds a second loading block
`Λ_W` whose scores are shared by all traits of a unit, so it contributes the
full `Λ_W Λ_Wᵀ` to the per-unit covariance, as in gllvmTMB. Each column of `Y`
is one unit observed once, so only `Λ Λᵀ + Λ_W Λ_Wᵀ` (and only
`σ²_B + σ²_W + σ²_eps`) is identified: the fit matches a single-tier fit with
`K + K_W` axes, and the split between the tiers depends on the starting
values. Do not interpret tier-scoped summaries (`communality`, `proportions`,
`extract_Sigma` at `level = :unit` / `:unit_obs`, `getLV`) or Wald SEs of
single `Λ` / `Λ_W` entries from such a fit. For a between-unit /
within-unit decomposition, use [`fit_twolevel_gaussian`](@ref) on repeated
observations per unit.

`aghq=3` requests three nodes per latent axis; `true`/`:auto` selects five nodes
below 20 traits. The ordinary loadings-only block with K≤5 is eligible; additional
random blocks or predictor-informed latent scores retain exact Gaussian/Laplace
with a warning and recorded reason. `aghq=1` follows exact Gaussian/Laplace.
No loading ridge is added. Controls follow the unpenalized frozen-surrogate
outer optimizer used by the Poisson and binomial candidates.
A finite `loading_ridge` is applied only by the closed-form complete-data fit:
together with an eligible `aghq` request, a mask (or `missing` responses) with at
least one unobserved cell, or an `offset`, it raises an `ArgumentError`, because
those routes maximise an unpenalised objective.

Masks/missing responses and offsets are admitted for the ordinary Gaussian block.
Omitting `mask` when `Y` contains `missing` derives that mask (`false` where `Y`
is `missing`; the same rule as the Poisson fitter) and emits one `@info`
(`maxlog=1`) that the mask was derived. An explicit `mask` does not emit it.
A `missing` cell marked observed is an `ArgumentError`. The masked exact marginal
is used for baseline fitting; omitted entries are never included in the target
likelihood. Structured masked/offset routes remain separate.
On a masked or offset fit, `converged` is `true` only if the final gradient meets `g_tol`
(`Optim.g_residual(fit.optim_result) <= g_tol`); an `x_tol` or `f_tol` stop alone does not
count. The optimiser continues on the gradient test for up to five restarts.
With the default optimiser, one final BFGS pass can resolve a stalled gradient.
A masked fit with `X = nothing` is still a zero-mean model; pass a one-hot trait design
(`X[t, :, t] .= 1`) for per-trait intercepts. [`predict_missing`](@ref) needs the same
`mask` passed again (`predict_missing(fit, Y; mask = mask)`).
The fit's `integration` records requested/actual method, node count, starting
vectors, controls, convergence, observed caches and input identity. AGHQ convergence
and inference refer to the **frozen-node surrogate**, not its moving-node derivative.
This route does not establish full R↔Julia parity.

**Number of sites.** The Gaussian fitter requires `n_sites ≥ p` and throws an
`ArgumentError` otherwise; the masked / offset / `aghq` route above inherits this
because its warm start is the closed-form fit. So do `fit_gllvm` with `Normal()`
or `Lognormal()` (a Gaussian fit to `log(Y)`, see [`fit_lognormal_gllvm`](@ref)) and
the R bridge's `"gaussian"` and `"lognormal"` families. The Laplace fitters
(`fit_gllvm` with `Poisson()`, `Binomial()`, `NegativeBinomial()` and the rest) have
no such condition and accept `n_sites < p`; with few sites, check the `converged`
flag and the saturation warnings. The Gaussian likelihood itself is valid for
`n_sites < p`; only this fitter refuses (#149).

**`lambda_constraint`:** fits a confirmatory model in which specific loadings
are held fixed at given values instead of estimated, mirroring R gllvmTMB's
`lambda_constraint = list(unit = M)`. Pass a `p × K` matrix of raw `Λ` values
(`NaN` = free, a number = pinned at that value); this first fits the ordinary
model with nothing pinned, then re-optimises with the requested entries held
fixed. Available for the ordinary Gaussian latent-variable model only: no
phylogenetic or diagonal random-effect terms, and no fixed-effect covariates
(`X`) or predictor-informed latent scores (`X_lv`). Combining
`lambda_constraint` with `aghq`, `mask`, or `offset` is not yet supported;
each of these combinations raises a clear `ArgumentError` rather than
silently fitting the wrong model. The re-optimisation uses the same optimiser
controls as the base fit (`g_tol`, `x_tol`, `f_tol` and `iterations`, with the
same defaults), and `converged` reports whether it met them. As in R, entries
above the diagonal of the first `K` rows are not estimated and stay at zero; a
number given there is ignored for fitting but recorded as a pin at zero, so a
constraint whose only pin is such a structural zero fits the ordinary model
and is still treated as confirmatory. The returned fit's `pars.lambda_constraint`
records the normalised pin matrix, which [`loading_profile`](@ref) and the Wald
routes read to determine which entries are free: on this fit `confint`, `vcov`
and [`loading_ci`](@ref) use the covariance of the free parameters, as R's
`sd_report\$cov.fixed`. The fitted model and the loading Wald intervals are
compared numerically with gllvmTMB's in `test/test_namespace_gaussian_w1_p1.jl`.

**Note on `σ_phy` (#136; see the gllvmTMB parity page):** `σ_phy` is a signed
parameter of the row model. It enters the likelihood only as the last column
of the augmented phylogenetic loading `Λ_phy_aug = hcat(Λ_phy, σ_phy)`,
through `B = (Λ_phy_aug * Λ_phy_aug') .* Σ_phy`. When `K_phy = 0`, signs are
identified only within each group of rows that `Σ_phy` links by nonzero
entries: inside a group the relative signs set the sign of each cross-trait
entry `B[t, t′]`, but each group's sign can flip on its own without changing
the likelihood. For a tree-derived `Σ_phy` the root's daughter clades are
always separate groups, because `sigma_phy_dense` drops the root edge, so the
global sign anchor pins only the clade that holds the largest `abs(σ_phy)`;
the global flip `σ_phy → -σ_phy` is the sole symmetry only for a supplied
`Σ_phy` that links all rows. The magnitudes `abs.(σ_phy)`
are the per-row scales. When `K_phy ≥ 1`, `σ_phy` is not identified
separately from `Λ_phy`, because rotating it together with a column of
`Λ_phy` leaves the likelihood unchanged; read the implied `B`, and do not
interpret per-entry intervals for `sigma_phy[t]`. With `X_lv`, the fitter
skips both its sign-pattern search and its sign anchor, so it can stop at a
sign pattern that is not the best one. gllvmTMB's `phylo_unique` term (now
spelled `phylo_indep()` on its own, or `phylo_latent(..., unique = TRUE)`
when paired with a latent term) is a different model term: an independent
phylogenetic field for each trait with its own scale
(`exp(log_sd_phy_diag[t])` in the phylo_diag block of gllvmTMB's
`src/gllvmTMB.cpp`, for the paired form). Compare the fitted models
(log-likelihood, implied covariance), not these parameters, and do not expect
them to agree, even in absolute value. The Julia counterparts of those
gllvmTMB terms are `fit_kernel_indep_gllvm` for a standalone `phylo_indep()`
and `fit_phylo_latent_gllvm(...; unique = true)` for the paired form (the
latter a documented extra, not yet a verified twin).

For an ordinary Gaussian model, `K = 0` fits the mean defined by `X` with
a single shared residual standard deviation and no latent term. Omit
`X` for a zero-mean matrix fit. The fit uses a closed-form Gaussian
regression on the measured cells, with the ML variance divisor. It
retains the design, observation mask and offset for post-fit calls.
"""
function fit_gaussian_gllvm(Y::AbstractMatrix;K::Integer,aghq=false,aghq_control=(;),
        mask=nothing,offset=nothing,hessian=:observed,lambda_constraint=nothing,kwargs...)
    kwargs = _peel_gaussian_link(kwargs)
    requested_optimizer = get(kwargs, :optimizer, nothing)
    _optimizer_method(requested_optimizer, Optim.LBFGS(); route = "fit_gaussian_gllvm")
    lambda_constraint === nothing || _refuse_optimizer(requested_optimizer,
        "fit_gaussian_gllvm", "the lambda_constraint confirmatory refit")
    request=_aghq_request(aghq)
    request === :off || _refuse_optimizer(requested_optimizer, "fit_gaussian_gllvm",
        "AGHQ/adaptive integration (fixed internal outer solver)")
    hessian===:observed || throw(ArgumentError("Gaussian integration uses observed curvature"))
    # #1107: derive the mask before the exact-path gate (`mask === nothing` would
    # otherwise copy `missing` into the closed-form fitter).
    mask = _derive_obs_mask(mask, Y; caller = "fit_gaussian_gllvm")
    # A NaN or Inf at an observed cell is not a missing value: at `K == p` it gave `loglik = NaN`
    # with no error, and at `K < p` an unnamed LinearAlgebra error. Cells hidden by `mask` or
    # `missing` are not checked.
    _check_response_support(:finite, Y, mask; caller = "fit_gaussian_gllvm")
    offset=_normalize_offset(offset,size(Y,1),size(Y,2);Y=Y,mask=mask,caller="fit_gaussian_gllvm")
    if lambda_constraint!==nothing
        aghq===false || throw(ArgumentError(
            "lambda_constraint does not yet support aghq in Stage 1; use the default aghq=false"))
        (mask===nothing && offset===nothing) || throw(ArgumentError(
            "lambda_constraint does not yet support mask/offset in Stage 1"))
        get(kwargs,:X,nothing)===nothing || throw(ArgumentError(
            "lambda_constraint currently supports X = nothing (zero-mean) fits only"))
        get(kwargs,:X_lv,nothing)===nothing || throw(ArgumentError(
            "lambda_constraint does not yet support X_lv (predictor-informed latent " *
            "scores) in Stage 1"))
        base=fit_gaussian_gllvm(Y;K=K,hessian=hessian,kwargs...)
        # The refit takes the same optimiser controls as the base fit (#794).
        controls=(;(k=>v for (k,v) in pairs(kwargs) if k in (:x_tol,:f_tol,:g_tol,:iterations))...)
        return _fit_confirmatory_lambda_constraint(base,Y,lambda_constraint;controls...)
    end
    c=_aghq_controls(aghq_control)
    if K == 0 && !(K isa Bool)
        return _fit_gaussian_zero_rank(Y, mask, offset, request, c; kwargs...)
    end
    if request===:off && mask===nothing && offset===nothing
        return _fit_gaussian_gllvm_exact(Y;K=K,kwargs...)
    end
    p,n=size(Y);1<=K<=p || throw(ArgumentError("K must lie in 1:p"))
    structured=get(kwargs,:K_W,0)>0 || get(kwargs,:has_diag,false) ||
        get(kwargs,:K_phy,0)>0 || get(kwargs,:has_phy_unique,false) || get(kwargs,:Σ_phy,nothing)!==nothing
    predictor=get(kwargs,:X_lv,nothing)!==nothing
    k=request in (:off,:auto) ? 5 : request
    reason=request===:off ? :exact_gaussian : k==1 ? :laplace_rule : structured ? :other_random_blocks :
        predictor ? :predictor_latents : K>5 ? :unaffordable_dimension :
        request===:auto && p>=20 ? :auto_trait_cutoff : :eligible
    base_controls=deepcopy((;kwargs...));t0=time()
    if structured || predictor
        (mask===nothing && offset===nothing) || throw(ArgumentError("structured Gaussian masks/offsets require a separate model route"))
        base=_fit_gaussian_gllvm_exact(Y;K=K,kwargs...)
        reason===:laplace_rule || request===:off || @warn "AGHQ request retained exact Gaussian/Laplace" reason=reason requested=request
        info=AGHQFitInfo(request,:laplace,1,k,1,reason,false,Inf,c,base_controls,nothing,AGHQAdaptation[],nothing,"",NaN)
        return _gaussian_with_integration(base,info)
    end
    # A finite loading_ridge reaches only the closed-form warm start below: neither the masked/offset
    # refit nor the AGHQ objective carries the penalty, so the request was dropped without a word.
    if isfinite(get(kwargs,:loading_ridge,Inf)) &&
            (reason===:eligible || offset!==nothing || (mask!==nothing && any(v->v===false,mask)))
        throw(ArgumentError("fit_gaussian_gllvm: a finite loading_ridge is applied only by the closed-form " *
            "complete-data fit; it is not supported together with " *
            (reason===:eligible ? "aghq" : "a mask, missing responses or an offset") *
            ". Omit loading_ridge, or fit complete data with no offset and aghq=false."))
    end
    X=get(kwargs,:X,nothing);fullX=X===nothing ? zeros(p,n,0) : X
    # Validation uses k=1 so ineligible node requests can retain Laplace.
    checked=aghq_gaussian_problem(Y,K;k=1,X=fullX,mask=mask,offset=offset,
        mode_maxiter=c.mode_maxiter,mode_tol=c.mode_tol,mode_gradient_tol=c.mode_gradient_tol)
    qfull=size(checked.data.design,3)
    fixed=_fixed_zero_mask(get(kwargs,:β_fixed,nothing),qfull,"β_fixed")
    X===nothing && get(kwargs,:β_fixed,nothing)!==nothing && !isempty(get(kwargs,:β_fixed,[])) &&
        throw(ArgumentError("β_fixed requires X"))
    data=AGHQGaussianData(checked.data.responses,checked.data.mask,checked.data.offset,checked.data.design)
    # Keep finite supplied offsets for predictions at omitted cells as well.
    if offset!==nothing
        for j in eachindex(data.offset)
            v=offset[j]
            v isa Real && isfinite(v) && (data.offset[j]=v)
        end
    end
    all(t->any(data.mask[t,:]),1:p) || throw(ArgumentError("every trait requires observed Gaussian responses"))
    free=findall(!,fixed);Xfree=data.design[:,:,free]
    # A complete-data fit supplies starts only for the masked/offset baseline.
    warm=copy(data.responses)-data.offset
    for t in 1:p
        obs=findall(data.mask[t,:]);mu=mean(warm[t,obs])
        warm[t,.!data.mask[t,:]].=mu
    end
    _fixed_init_free(get(kwargs,:β_init,nothing),fixed,"β_init")
    warm_kwargs=isempty(free) ? merge((;kwargs...),(X=nothing,β_fixed=nothing,β_init=nothing)) : (;kwargs...)
    base=_fit_gaussian_gllvm_exact(warm;K=K,warm_kwargs...)
    base=_gaussian_update(base,base.pars.θ_packed,base.logLik,base.n_iter,base.converged,base.optim_result,base.cputime,fixed)
    if any(!,data.mask) || offset!==nothing
        nll=_gaussian_data_nll(data,K,fixed)
        start=base.pars.θ_packed
        default_outer=Optim.LBFGS(linesearch=Optim.LineSearches.BackTracking(order=3))
        outer=_optimizer_method(requested_optimizer,default_outer;route="fit_gaussian_gllvm mask/offset refit")
        g_tol=get(kwargs,:g_tol,1e-6);iters=get(kwargs,:iterations,500)
        opts=Optim.Options(iterations=iters,g_tol=g_tol,
            x_abstol=get(kwargs,:x_tol,1e-8),f_reltol=get(kwargs,:f_tol,0.0))
        stages=base.optimizer_info===nothing ? OptimizerStage[] : OptimizerStage[base.optimizer_info.stages...]
        refit_controls=(iterations=iters,g_tol=g_tol,
            x_abstol=get(kwargs,:x_tol,1e-8),f_reltol=get(kwargs,:f_tol,0.0),optim_options=opts)
        res=Optim.optimize(nll,start,outer,opts;autodiff=:forward)
        _optimizer_stage!(stages,:mask_offset_refit,outer,:forwarddiff,refit_controls,res)
        # An x or f stop is not a stationary point (#735): continue on the gradient test alone,
        # restarting the selected outer optimizer from the stop with a fresh iteration budget
        # each time. Sharing the leftover count skipped the polish whenever the first run used
        # the full `iterations` cap, which is how existing masked tests reported converged = false.
        # Every solve is recorded as its own optimizer stage; a polish that does not lower the
        # objective is recorded with accepted = false and discarded.
        total_iters=Optim.iterations(res)
        polish_opts=Optim.Options(iterations=iters,g_tol=g_tol,x_abstol=0.0,f_reltol=0.0)
        polish_controls=merge(refit_controls,(x_abstol=0.0,f_reltol=0.0,optim_options=polish_opts))
        for _ in 1:_MASKED_GAUSSIAN_POLISH_RESTARTS
            _masked_gaussian_g_met(res,g_tol) && break
            nxt=Optim.optimize(nll,Optim.minimizer(res),outer,polish_opts;autodiff=:forward)
            total_iters+=Optim.iterations(nxt)
            better=Optim.minimum(nxt)<=Optim.minimum(res)
            _optimizer_stage!(stages,:mask_offset_polish,outer,:forwarddiff,polish_controls,nxt;accepted=better)
            better || break
            res=nxt
        end
        # L-BFGS can stall when improvement is below the NLL's precision (#1051).
        # Credit the BFGS polish proposed in PR #1382. Keep an explicitly
        # selected optimiser and require the original gradient test.
        if requested_optimizer === nothing && !_masked_gaussian_g_met(res, g_tol)
            bfgs = Optim.BFGS()
            nxt = try
                Optim.optimize(nll, Optim.minimizer(res), bfgs, polish_opts; autodiff = :forward)
            catch err
                # The objective is +Inf at a non-positive-definite trial point (#716). The
                # default HagerZhang search asserts a finite value there and aborts the fit.
                # Repeat the polish with BackTracking, which backs off, as the other stages do.
                err isa AssertionError || rethrow()
                bfgs = Optim.BFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
                Optim.optimize(nll, Optim.minimizer(res), bfgs, polish_opts; autodiff = :forward)
            end
            total_iters += Optim.iterations(nxt)
            current_nll = Optim.minimum(res)
            accepted = _masked_gaussian_g_met(nxt, g_tol) &&
                Optim.minimum(nxt) <= current_nll + 8eps(current_nll)
            _optimizer_stage!(stages, :mask_offset_bfgs_polish, bfgs, :forwarddiff,
                polish_controls, nxt; accepted)
            accepted && (res = nxt)
        end
        t=Optim.minimizer(res)
        info=_optimizer_record(requested_optimizer,stages;
            controls=(warmstart=base.optimizer_info===nothing ? (;) : base.optimizer_info.controls,
                      mask_offset_refit=refit_controls),derivative=:forwarddiff)
        base=_gaussian_update(base,t,-nll(t),total_iters,
            _fit_verdict(res)[2] && _masked_gaussian_g_met(res,g_tol),res,time()-t0,fixed;
            optimizer_info=info)
    end
    problem=aghq_gaussian_problem(Y,K;k=reason===:eligible ? k : 1,X=Xfree,
        mask=data.mask,offset=data.offset,mode_maxiter=c.mode_maxiter,mode_tol=c.mode_tol,
        mode_gradient_tol=c.mode_gradient_tol)
    if reason!==:eligible
        reason in (:laplace_rule,:exact_gaussian) || @warn "AGHQ request retained exact Gaussian/Laplace" reason=reason requested=request
        cache=problem.adapt(base.pars.θ_packed)
        info=AGHQFitInfo(request,:laplace,1,k,1,reason,false,Inf,c,base_controls,nothing,cache,data,_aghq_data_digest(data),
            maximum(d.gradient_max for d in problem.mode_diagnostics(base.pars.θ_packed)))
        return _gaussian_with_integration(base,info)
    end
    start=copy(base.pars.θ_packed);starts=[start]
    if c.multistart
        alt=copy(start);alt[length(free)+2:end].=.3;push!(starts,alt)
    end
    raw=aghq_multistart_optimize(starts,problem.adapt,problem.objective;_aghq_outer_controls(c)...)
    result=merge(raw,(starts=deepcopy(starts),))
    if !result.usable
        @warn "AGHQ failed; retained exact Gaussian/Laplace" requested=request
        lap=aghq_gaussian_problem(Y,K;k=1,X=Xfree,mask=data.mask,offset=data.offset)
        info=AGHQFitInfo(request,:laplace,1,k,1,:adaptation_failed,false,Inf,c,base_controls,result,
            lap.adapt(base.pars.θ_packed),data,_aghq_data_digest(data),NaN)
        return _gaussian_with_integration(base,info)
    end
    sel=result.selected;t=sel.parameters
    # Unmoved and unconverged: no AGHQ estimate exists; retain Laplace and record the
    # run's own stop reason (policy and the exact stop reasons: _aghq_unmoved_unconverged).
    if _aghq_unmoved_unconverged(sel)
        @warn "AGHQ did not move from its start and did not converge; retained exact Gaussian/Laplace" requested=request reason=sel.stop_reason
        lap=aghq_gaussian_problem(Y,K;k=1,X=Xfree,mask=data.mask,offset=data.offset)
        info=AGHQFitInfo(request,:laplace,1,k,1,sel.stop_reason,false,Inf,c,base_controls,result,
            lap.adapt(base.pars.θ_packed),data,_aghq_data_digest(data),NaN)
        return _gaussian_with_integration(base,info)
    end
    info=AGHQFitInfo(request,:aghq,k,k,length(problem.grid.logw),sel.stop_reason,false,Inf,c,base_controls,result,
        deepcopy(sel.adaptation),data,_aghq_data_digest(data),maximum(d.gradient_max for d in problem.mode_diagnostics(t)))
    return _gaussian_with_integration(_gaussian_update(base,t,-sel.objective,sel.passes,sel.converged,result,time()-t0,fixed),info)
end
_gaussian_with_integration(f,i)=GllvmFit(f.model,f.pars,f.logLik,f.n_iter,f.converged,
    f.optim_result,f.cputime,i,f.optimizer_info)
function _gaussian_update(base,t,ll,it,conv,res,elapsed,fixed;optimizer_info=base.optimizer_info)
    q=count(!,fixed);p,K=base.model.p,base.model.K
    pars=merge(base.pars,(β=_expand_fixed_zero(t[1:q],fixed),β_fixed=copy(fixed),σ_eps=exp(t[q+1]),
        Λ=unpack_lambda(t[q+2:end],p,K),θ_packed=copy(t)))
    return GllvmFit(base.model,pars,ll,it,conv,res,elapsed,base.integration,optimizer_info)
end
_has_gaussian_record(f)=f isa GllvmFit && f.integration!==nothing && f.integration.data isa AGHQGaussianData
_is_gaussian_aghq(f)=_has_gaussian_record(f) && f.integration.actual===:aghq
# Unlike the positive-rank routes this needs no modes, quadrature, or
# latent warm start. The masked design is an ordinary linear regression
# with one shared observation variance and the ML divisor nobs.
function _zero_rank_gaussian_data(Y, X, mask, offset)
    p, n = size(Y)
    p > 0 && n > 0 || throw(ArgumentError("rank-zero Gaussian fitting requires nonempty responses."))
    X isa AbstractArray && ndims(X) == 3 && size(X, 1) == p && size(X, 2) == n ||
        throw(DimensionMismatch("Gaussian X must have shape p by n by q."))
    design = Float64.(X)
    all(isfinite, design) || throw(ArgumentError("Gaussian X must be finite."))
    mask === nothing || eltype(mask) <: Bool ||
        throw(ArgumentError("Gaussian mask must contain Bool values."))
    resolved = _resolve_obs_mask_cells(mask, Y)
    observed = resolved === nothing ? trues(p, n) : BitMatrix(resolved)
    _check_response_support(:finite, Y, observed; caller = "rank-zero Gaussian fit")
    responses = zeros(p, n)
    responses[observed] .= Float64.(Y[observed])
    all(isfinite, responses) || throw(ArgumentError("Observed Gaussian responses must be finite as Float64."))
    if offset !== nothing
        size(offset) == size(Y) || throw(DimensionMismatch("Gaussian offset must match Y."))
        all(v -> v isa Real && isfinite(Float64(v)), offset[observed]) ||
            throw(ArgumentError("Observed Gaussian offsets must be finite."))
    end
    off = offset === nothing ? zeros(p, n) :
        map(v -> v isa Real && isfinite(Float64(v)) ? Float64(v) : 0.0, offset)
    return AGHQGaussianData(responses, observed, off, design)
end

function _fit_gaussian_zero_rank(Y, mask, offset, request, controls;
                                X = nothing, β_fixed = nothing, g_tol = 1e-6, kwargs...)
    isempty(kwargs) || throw(ArgumentError(
        "The closed-form rank-zero Gaussian route does not use these options: $(join(keys(kwargs), ", "))."))
    request === :off || throw(ArgumentError("Rank-zero Gaussian fits have no latent variables to integrate. Omit aghq."))
    p, n = size(Y)
    design = X === nothing ? zeros(p, n, 0) : X
    data = _zero_rank_gaussian_data(Y, design, mask, offset)
    fixed = _fixed_zero_mask(β_fixed, size(data.design, 3), "β_fixed")
    observed = data.mask
    _check_every_trait_observed(observed, Y)
    N = count(observed)
    q = count(!, fixed)
    N > q || throw(ArgumentError("The rank-zero Gaussian fit requires more observations than free coefficients."))
    design_obs = reshape(data.design, p * n, :)[vec(observed), .!fixed]
    response = data.responses[observed] - data.offset[observed]
    β = if q == 0
        Float64[]
    else
        factor = qr(design_obs, ColumnNorm())
        rank(factor.R) == q || throw(ArgumentError(
            "The observed fixed-effect design is rank deficient. Remove aliased columns or fix the corresponding coefficients."))
        factor \ response
    end
    residual = response - design_obs * β
    σ = norm(residual) / sqrt(N)
    floor = eps(Float64) * norm(response) / sqrt(N)
    isfinite(σ) && σ > floor || throw(ArgumentError(
        "The rank-zero Gaussian fit has no positive residual variance at the fitted mean."))

    θ = vcat(β, log(σ))
    nll = _gaussian_data_nll(data, 0, fixed)
    loglik = -nll(θ)
    diagnostics = _fit_convergence(optimizer_finished = true, objective = loglik, logLik = loglik,
        gradient = _fit_objective_gradient(nll, θ), hessian = _fit_objective_hessian(nll, θ),
        boundary_check_available = true, relative_gradient_tol = g_tol)
    pars = (σ_eps = σ, Λ = zeros(p, 0), β = _expand_fixed_zero(β, fixed), β_fixed = fixed,
        alpha_lv = nothing, Λ_W = nothing, σ²_B = nothing, σ²_W = nothing,
        Λ_phy = nothing, σ_phy = nothing, Σ_phy = nothing, θ_packed = θ, n_sites = n)
    info = AGHQFitInfo(:off, :laplace, 1, 1, 1, :no_latent_axis, false, Inf, controls,
        (; g_tol), nothing, AGHQAdaptation[], data, _aghq_data_digest(data), NaN)
    return GllvmFit(GllvmModel(p, 0), pars, loglik, 0, diagnostics.status === :converged,
        nothing, 0.0, info, nothing, diagnostics)
end

function _gaussian_data_nll(data,K,fixed)
    p,n=size(data.responses);X=data.design[:,:,findall(!,fixed)];q=size(X,3)
    if K == 0
        measured_X = reshape(X, p * n, q)[vec(data.mask), :]
        measured_Y = data.responses[data.mask] - data.offset[data.mask]
        return function (t)
            logσ = t[q + 1]
            residual = (measured_Y - measured_X * t[1:q]) ./ exp(logσ)
            return length(measured_Y) * (log(2π) / 2 + logσ) + sum(abs2, residual) / 2
        end
    end
    rows=[findall(data.mask[:,s]) for s in 1:n]
    return function(t)
        L=unpack_lambda(t[q+2:end],p,K);variance=exp(2t[q+1]);value=zero(eltype(t))
        for s in 1:n
            obs=rows[s];isempty(obs) && continue
            # A line-search trial point can drive log σ so low that Λ_oΛ_oᵀ + σ²I is not
            # numerically positive definite; return +Inf so the line search backs off (#716).
            F=cholesky(Symmetric(L[obs,:]*L[obs,:]'+variance*I);check=false)
            issuccess(F) || return oftype(value,Inf)
            e=data.responses[obs,s]-X[obs,s,:]*t[1:q]-data.offset[obs,s]
            value+=(length(obs)*log(2pi)+logdet(F)+dot(e,F\e))/2
        end
        return value
    end
end
function _gaussian_record_problem(f,Y;X=nothing,mask=nothing,offset=nothing,require_identity=false)
    size(Y,1)==f.model.p || throw(DimensionMismatch("responses must match fitted trait count"))
    i=f.integration;d=i.data;same_shape=size(Y)==size(d.responses)
    xx=X===nothing ? (same_shape ? d.design : size(d.design,3)==0 ? zeros(size(Y)...,0) :
        throw(ArgumentError("new-data Gaussian prediction requires X"))) : X
    size(xx,3)==size(d.design,3) || throw(DimensionMismatch("X coefficient count must match fit"))
    m=mask===nothing && same_shape ? d.mask : mask
    o=offset===nothing && same_shape ? d.offset : offset
    if f.model.K == 0
        data = _zero_rank_gaussian_data(Y, xx, m, o)
        same = _aghq_data_digest(data) == i.input_digest
        require_identity && !same && throw(ArgumentError("Gaussian inference requires original observed Y, X, mask and offset"))
        !same && X === nothing && size(d.design, 3) > 0 &&
            throw(ArgumentError("new-data Gaussian prediction requires explicit X"))
        !same && offset === nothing && any(!iszero, d.offset) &&
            throw(ArgumentError("new-data Gaussian prediction requires explicit offset"))
        return (; data), same
    end
    full=aghq_gaussian_problem(Y,f.model.K;k=1,X=xx,mask=m,offset=o)
    dd=AGHQGaussianData(full.data.responses,full.data.mask,full.data.offset,full.data.design)
    same=_aghq_data_digest(dd)==i.input_digest
    require_identity && !same && throw(ArgumentError("Gaussian inference requires original observed Y, X, mask and offset"))
    !same && X===nothing && size(d.design,3)>0 && throw(ArgumentError("new-data Gaussian prediction requires explicit X"))
    !same && offset===nothing && any(!iszero,d.offset) && throw(ArgumentError("new-data Gaussian prediction requires explicit offset"))
    free=findall(!,f.pars.β_fixed)
    q=aghq_gaussian_problem(Y,f.model.K;k=i.k,X=full.data.design[:,:,free],mask=full.data.mask,offset=full.data.offset,
        mode_maxiter=i.controls.mode_maxiter,mode_tol=i.controls.mode_tol,
        mode_gradient_tol=i.controls.mode_gradient_tol)
    return q,same
end
function _gaussian_record_predict(f,Y;X=nothing,mask=nothing,offset=nothing,component=:total,rotate=false,scores=false)
    q,same=_gaussian_record_problem(f,Y;X=X,mask=mask,offset=offset)
    if f.model.K == 0
        p, n = size(Y)
        scores && return zeros(n, 0)
        μ = reshape(reshape(q.data.design, p * n, :) * f.pars.β, p, n)
        return μ + _aghq_prediction_offset(f, Y, offset)
    end
    cache=same ? f.integration.caches : q.adapt(f.pars.θ_packed)
    z=permutedims(reduce(hcat,(c.mode for c in cache)))
    component===:mean && (z.=0)
    scores && return rotate ? z*_svd_rotation(f.pars.Λ) : z
    qfree=size(q.data.design,3);beta=f.pars.θ_packed[1:qfree];p,n=size(Y)
    mean=[dot(q.data.design[t,s,:],beta) for t in 1:p,s in 1:n]
    return mean+f.pars.Λ*z'+_aghq_prediction_offset(f,Y,offset)
end
"""
    simulate(fit::GllvmFit, n; rng=Random.default_rng(), X=nothing, offset=nothing)

Draw ordinary Gaussian observations with the fitted covariance. For fits retaining
integration data, use the original design and offsets at the original site count;
otherwise supply those inputs explicitly. Structured Gaussian simulation uses the
separate model-specific simulation interfaces.
"""
function simulate(f::GllvmFit,n::Integer;rng=Random.default_rng(),X=nothing,offset=nothing)
    n>0 || throw(ArgumentError("n must be positive"))
    (f.model.K_W==0 && !f.model.has_diag && f.model.K_phy==0 && !f.model.has_phy_unique && !_has_lv_predictor(f)) ||
        throw(ArgumentError("this Gaussian simulator requires an ordinary loadings-only block"))
    p,K=f.model.p,f.model.K;q=length(f.pars.β)
    d=_has_gaussian_record(f) ? f.integration.data : nothing
    xx=X===nothing ? (d!==nothing && size(d.responses,2)==n ? d.design : q==0 ? zeros(p,n,0) :
        _has_intercept_design(f) ? _intercept_design(f,n) :
        throw(ArgumentError("Gaussian simulation requires X at the requested site count"))) : X
    off=offset===nothing ? (d!==nothing && size(d.responses,2)==n ? d.offset :
        d!==nothing && any(!iszero,d.offset) ? throw(ArgumentError("simulation at new site count requires offset")) : zeros(p,n)) : offset
    size(xx)==(p,n,q) && all(isfinite,xx) || throw(ArgumentError("simulation X must be finite p by n by q"))
    size(off)==(p,n) && all(isfinite,off) || throw(ArgumentError("simulation offset must be finite p by n"))
    mu=[dot(xx[t,s,:],f.pars.β) for t in 1:p,s in 1:n]
    return mu+off+f.pars.Λ*randn(rng,K,n)+f.pars.σ_eps*randn(rng,p,n)
end

function _gaussian_record_ci(f,Y;X=nothing,mask=nothing,offset=nothing,Σ_phy=nothing,objective=:fit)
    Σ_phy===nothing || throw(ArgumentError("ordinary Gaussian integration has no phylogenetic covariance"))
    expected=_is_gaussian_aghq(f) ? :aghq : :laplace
    objective in (:fit,expected) || throw(ArgumentError("Gaussian inference must use the fitted integration objective"))
    q,_=_gaussian_record_problem(f,Y;X=X,mask=mask,offset=offset,require_identity=true)
    i=f.integration;t=copy(f.pars.θ_packed)
    nll=expected===:aghq ? (v->q.objective(v,i.caches)) : _gaussian_data_nll(i.data,f.model.K,f.pars.β_fixed)
    names,kinds=_confint_all_term_names(f)
    refit=function(Yb)
        fb=_gaussian_record_refit(f,Yb)
        return fb===nothing ? nothing : copy(fb.pars.θ_packed)
    end
    return _FamilyCI(t,nll,names,[k===:log_sd ? :log : :linear for k in kinds],
        rng->simulate(f,size(Y,2);rng=rng),refit)
end
function _gaussian_record_confint(f,Y;method=:wald,level=.95,parm=nothing,X=nothing,mask=nothing,offset=nothing,
        Σ_phy=nothing,objective=:fit,n_boot::Integer=200,seed::Integer=0,parallel::Bool=false,
        profile_iterations::Integer=200,profile_g_tol::Real=1e-4,profile_max_expand::Integer=20,profile_max_bisect::Integer=30)
    0<level<1 || throw(ArgumentError("level must be between zero and one"))
    n_boot>0 || throw(ArgumentError("n_boot must be positive"))
    ad=_gaussian_record_ci(f,Y;X=X,mask=mask,offset=offset,Σ_phy=Σ_phy,objective=objective)
    sel=_confint_select_indices(parm,ad.names)
    isempty(sel) && throw(ArgumentError("parm selector matched no parameters"))
    result=if method===:wald
        _family_wald(ad,sel,level;hessian=ForwardDiff.hessian(ad.nll,ad.θ))
    elseif method===:profile
        _family_profile(ad,sel,level;profile_iterations=profile_iterations,profile_g_tol=profile_g_tol,
            profile_max_expand=profile_max_expand,profile_max_bisect=profile_max_bisect)
    elseif method===:bootstrap
        _family_bootstrap(ad,sel,level,n_boot,seed,parallel;retain_replicates=true)
    else
        throw(ArgumentError("method must be :wald, :profile or :bootstrap"))
    end
    return merge(result,(objective=f.integration.actual,gradient_kind=_is_gaussian_aghq(f) ? :frozen_surrogate : :exact_marginal,))
end
function _gaussian_record_vcov(f,Y;kwargs...)
    ad=_gaussian_record_ci(f,Y;kwargs...)
    H=ForwardDiff.hessian(ad.nll,ad.θ);m=length(ad.θ)
    F=try
        cholesky(Symmetric((H+H')/2))
    catch e
        e isa InterruptException && rethrow()
        nothing
    end
    return F===nothing ? fill(NaN,m,m) : F\Matrix{Float64}(I,m,m)
end

function _gaussian_record_refit(f, Yb; initial = NamedTuple())
    i=f.integration
    controls=merge(deepcopy(i.base_controls),initial,(K=f.model.K,aghq=i.requested===:off ? false : i.requested,aghq_control=i.controls,
        X=copy(i.data.design),β_fixed=copy(f.pars.β_fixed),mask=copy(i.data.mask),offset=copy(i.data.offset)))
    fb=try
        fit_gaussian_gllvm(Yb;controls...)
    catch e
        e isa InterruptException && rethrow()
        return nothing
    end
    return fb.converged && fb.integration!==nothing && fb.integration.actual===i.actual ? fb : nothing
end
function _gaussian_record_bootstrap_derived(f,fn;Y,X,Σ_phy,n_sites,n_boot,level,seed)
    n_sites===nothing || n_sites==size(Y,2) || throw(ArgumentError("derived bootstrap preserves the fitted site count"))
    _gaussian_record_ci(f,Y;X=X,Σ_phy=Σ_phy) # bind observed inputs before any draw
    call=function(fb)
        try
            return Float64(fn(fb))
        catch e
            e isa MethodError || rethrow()
            return Float64(fn(fb.pars.θ_packed))
        end
    end
    est=call(f);isfinite(est) || throw(ArgumentError("derived estimate must be finite"))
    reps=fill(NaN,n_boot);ok=falses(n_boot)
    for b in 1:n_boot
        fb=_gaussian_record_refit(f,simulate(f,size(Y,2);rng=MersenneTwister(seed+b)))
        fb===nothing && continue
        ok[b]=true
        try
            value=call(fb);isfinite(value) && (reps[b]=value)
        catch e
            e isa InterruptException && rethrow()
        end
    end
    valid=filter(isfinite,reps);a=(1-level)/2
    lo,hi=length(valid)>=10 ? (quantile(valid,a),quantile(valid,1-a)) : (NaN,NaN)
    return (estimate=est,lower=lo,upper=hi,n_converged=sum(ok),n_valid=length(valid),replicates=reps,
        converged=ok,objective=f.integration.actual)
end
