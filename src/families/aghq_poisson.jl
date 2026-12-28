# Internal real-family adapter; see docs/dev-log/core070/aghq-poisson-contract.md.
# This adapter constructs no fit object; public wiring is in aghq_poisson_fit.jl.

# Both this adapter and the long-row iSDM kernel have eta available.
# Never recover it via log(exp(eta)). Near a large count use the same
# centred Poisson deviance as the ZIP rank likelihood to avoid subtracting
# the log factorial from another number of order y*log(y).
@inline function _poisson_logmass_eta(y, eta, logfactorial = loggamma(y + 1.0))
    μ = exp(eta)
    isinf(μ) && return oftype(μ, -Inf)
    iszero(y) && return -μ
    y >= 1_000_000 && return _zip_rank_poisson_logmass(y, eta, μ, logfactorial)
    return y * eta - μ - logfactorial
end

# Backup Newton step for a weighted Gram matrix that lost the identity
# prior to rounding. Solve the augmented least-squares system directly.
# Carry scores with tiny (possibly zero) weights in the prior rows to
# avoid dividing by a vanishing square root.
function _weighted_mode_qr_step(L, score, W, z)
    root = sqrt.(W)
    T = promote_type(eltype(L), eltype(score), eltype(root), eltype(z))
    rhs = similar(score, T)
    prior = -collect(T, z)
    for i in eachindex(W)
        if W[i] >= 1
            rhs[i] = score[i] / root[i]
        else
            rhs[i] = zero(T)
            prior .+= score[i] .* view(L, i, :)
        end
    end
    return qr(vcat(root .* L, Matrix{T}(I, length(z), length(z)))) \ vcat(rhs, prior)
end

# The general Laplace proposal clamps eta. Here the checked target has
# no clamp, so use its own score, precision and log joint throughout.
function _aghq_poisson_mode(y, η0, L, logjoint, maxiter, tol)
    z = zeros(size(L, 2))
    # A large positive offset can cost one iteration per unit of eta
    # (or overflow at the origin). Try a projection onto the log-count
    # scale, keeping it only if the actual log posterior improves.
    if any(>(30), η0)
        trial = copy(z)
        for i in eachindex(y)
            row = view(L, i, :)
            η = η0[i] + dot(row, trial)
            n2 = sum(abs2, row)
            if η > 30 && n2 > 0
                trial .+= ((log1p(y[i]) - η) / n2) .* row
            end
        end
        all(isfinite, trial) && logjoint(trial) > logjoint(z) && (z = trial)
    end
    for _ in 1:maxiter
        μ = exp.(η0 + L*z)
        g = L' * (y - μ) - z
        H = Symmetric(I + L' * (μ .* L))
        all(isfinite, g) && all(isfinite, H) || break
        C = cholesky(H; check = false)
        Δ = issuccess(C) ? C \ g : _weighted_mode_qr_step(L, y - μ, μ, z)
        all(isfinite, Δ) || break
        # For |LΔ| <= 1/2, the exponential curvature can grow by at
        # most exp(1/2) < 2 along the step. Take the Newton correction
        # even when the improvement is below log-likelihood resolution.
        shift = norm(L * Δ, Inf)
        if shift <= 0.5
            z .+= Δ
            max(norm(Δ, Inf), shift) < tol && break
            continue
        end
        q0 = logjoint(z)
        step = 1.0
        accepted = false
        for _ in 1:64
            trial = z .+ step .* Δ
            q1 = logjoint(trial)
            if isfinite(q1) && q1 >= q0
                z = trial
                accepted = true
                break
            end
            step *= 0.5
        end
        accepted || break
    end
    return z
end

"""
    aghq_poisson_problem(Y, K; k, mask=nothing, offset=nothing,
        mode_maxiter=100, mode_tol=1e-9, mode_gradient_tol=1e-7)

Internal loadings-only, log-link Poisson AGHQ problem. Parameters are intercepts
followed by `pack_lambda` loadings. Returns `adapt(theta)`,
`objective(theta, caches)`, `mode_diagnostics(theta)`, `grid`, and `nparams`.
Inputs are copied; missing or explicitly masked cells contribute no likelihood.

The normalized joint uses `y*eta - exp(eta) - log(y!)` and a standard-normal
latent prior, with no predictor clipping or loading penalty. Damped Newton
steps provide proposals. The joint gradients and observed Hessians are
checked independently before constructing caches. Nonstationary/nonfinite modes or
nonpositive curvature fail with site information, never a convergence claim.
`objective` differentiates only the frozen-cache surrogate. This adapter does
not provide public controls, multistart selection, inference or parity evidence.
"""
function aghq_poisson_problem(Y::AbstractMatrix, K; k, mask=nothing, offset=nothing,
        mode_maxiter=100, mode_tol=1e-9, mode_gradient_tol=1e-7)
    p,n=size(Y)
    p>0 && n>0 || throw(ArgumentError("AGHQ Poisson needs nonempty responses"))
    K isa Integer && !(K isa Bool) && 1<=K<=p ||
        throw(ArgumentError("AGHQ Poisson K must be an integer in 1:p"))
    k isa Integer && !(k isa Bool) && k>0 ||
        throw(ArgumentError("AGHQ Poisson k must be a positive integer"))
    _aghq_kd_bound(K,k)
    mode_maxiter isa Integer && !(mode_maxiter isa Bool) && mode_maxiter>0 ||
        throw(ArgumentError("AGHQ mode_maxiter must be a positive integer"))
    for (name,value) in ((:mode_tol,mode_tol),(:mode_gradient_tol,mode_gradient_tol))
        value isa Real && !(value isa Bool) && isfinite(value) && value>0 ||
            throw(ArgumentError("$name must be finite and positive"))
    end
    if mask !== nothing
        size(mask)==size(Y) || throw(DimensionMismatch("AGHQ mask must match Y"))
        eltype(mask)<:Bool || throw(ArgumentError("AGHQ mask must contain Bool values"))
    end
    offset===nothing || size(offset)==size(Y) ||
        throw(DimensionMismatch("AGHQ offset must match Y"))
    observed=falses(p,n);counts=zeros(p,n);off=zeros(p,n);constants=zeros(p,n)
    for s in 1:n,t in 1:p
        (mask===nothing || mask[t,s]) && !ismissing(Y[t,s]) || continue
        y=Y[t,s]
        y isa Real && isfinite(y) && y>=0 && isinteger(y) && y<=2.0^53 ||
            throw(ArgumentError("AGHQ Poisson observed response ($t,$s) must be a finite nonnegative count"))
        o=offset===nothing ? 0.0 : offset[t,s]
        o isa Real && isfinite(o) && isfinite(Float64(o)) ||
            throw(ArgumentError("AGHQ Poisson observed offset ($t,$s) must be finite"))
        observed[t,s]=true;counts[t,s]=Float64(y);off[t,s]=Float64(o)
        constants[t,s]=loggamma(counts[t,s]+1)
    end
    rows=[findall(view(observed,:,s)) for s in 1:n]
    grid=aghq_grid(K,k);nparams=p+rr_theta_len(p,K)
    function unpack(theta)
        length(theta)==nparams || throw(DimensionMismatch("AGHQ Poisson parameter length must be $nparams"))
        all(isfinite,theta) || throw(ArgumentError("AGHQ Poisson parameters must be finite"))
        return view(theta,1:p),unpack_lambda(view(theta,p+1:nparams),p,K)
    end
    function joint(z,beta,loading,s)
        value=-sum(abs2,z)/2-K*log(2pi)/2
        for t in rows[s]
            eta=beta[t]+off[t,s]+dot(view(loading,t,:),z)
            value+=_poisson_logmass_eta(counts[t,s],eta,constants[t,s])
        end
        return value
    end
    function checked_modes(theta)
        beta,loading=unpack(theta)
        caches=AGHQAdaptation[];diagnostics=NamedTuple[]
        for s in 1:n
            obs=rows[s]
            logjoint=v->joint(v,beta,loading,s)
            L=loading[obs,:]
            η0=beta[obs]+off[obs,s]
            z=_aghq_poisson_mode(counts[obs,s],η0,L,logjoint,mode_maxiter,mode_tol)
            gradient=ForwardDiff.gradient(logjoint,z)
            g=maximum(abs,gradient)
            all(isfinite,z) && isfinite(logjoint(z)) && isfinite(g) ||
                error("AGHQ Poisson conditional mode failed at site $s (gradient_max=$g)")
            H=-ForwardDiff.hessian(logjoint,z)
            all(isfinite,H) || error("AGHQ Poisson observed curvature is invalid at site $s")
            C=cholesky(Symmetric(H); check=false)
            if !issuccess(C) || (K > 1 && maximum(abs,H) > inv(sqrt(eps(Float64))))
                B=exp.((η0 + L*z)/2) .* L
                factor=qr(vcat(B, Matrix{Float64}(I,K,K)))
                cache=_aghq_qr_adaptation(z,factor)
            else
                cache=aghq_adaptation(z,H)
            end
            if g > mode_gradient_tol
                # The usual negligible-step certificate, also checking
                # predictor movement when a loading is extremely large.
                Δ=cache.inverse_root * (cache.inverse_root' * gradient)
                norm(Δ,Inf) <= 1e-12 * max(1.0,norm(z,Inf)) && norm(L*Δ,Inf) <= 1e-12 ||
                    error("AGHQ Poisson conditional mode failed at site $s (gradient_max=$g, tolerance=$mode_gradient_tol)")
            end
            push!(caches,cache)
            push!(diagnostics,(site=s,gradient_max=g,minimum_eigenvalue=cache.minimum_eigenvalue,
                curvature_repaired=cache.curvature_repaired))
        end
        return caches,diagnostics
    end
    function objective(theta,caches)
        beta,loading=unpack(theta)
        length(caches)==n || throw(DimensionMismatch("AGHQ Poisson needs one cache per site"))
        return -sum(aghq_frozen_logintegral(z->joint(z,beta,loading,s),caches[s],grid) for s in 1:n)
    end
    return (adapt=theta->first(checked_modes(theta)),objective=objective,
        mode_diagnostics=theta->last(checked_modes(theta)),grid=grid,nparams=nparams,
        data=(responses=copy(counts),mask=copy(observed),offset=copy(off)))
end
