# Exact constraints on natural covariance coordinates. The GaussianQuartet
# likelihood and unrestricted fits remain unchanged.
function _target_orient!(L,j; first=1)
    v = copy(view(L, first:size(L,1), j))
    r = norm(v)
    r == 0 && return L
    v[1] += copysign(r,v[1])
    normalize!(v)
    part = view(L, first:size(L,1), :)
    part .-= 2v*(v'part)
    part[1,j] < 0 && (part[1,:] .*= -1)
    L
end

function _target_value(d,W,target,j,other=j)
    P,Q = GaussianQuartet._cc_blocks(d,W)
    target == :variance && return P[j,j]
    if target == :repeatability
        total = P[j,j]+Q[j,j]
        return total>0 ? P[j,j]/total : NaN
    end
    if target == :correlation
        scale = sqrt(P[j,j])*sqrt(P[other,other])
        return scale>0 ? clamp(P[j,other]/scale,-1.,1.) : NaN
    end
    throw(ArgumentError("Unsupported target"))
end

function _target_check_candidate(target,x,noise)
    x isa Real && isfinite(x) || throw(ArgumentError("Expected a finite candidate"))
    if target==:variance
        x>=0 || throw(ArgumentError("Variance must be nonnegative"))
    elseif target==:repeatability
        0<=x<=1 || throw(ArgumentError("Repeatability must be in [0,1]"))
        return x!=1 || noise==0
    elseif target==:correlation
        -1<=x<=1 || throw(ArgumentError("Correlation must be in [-1,1]"))
    else
        throw(ArgumentError("Unsupported target"))
    end
    true
end

function _target_pack(d,W,target,x,j,other=j)
    w=copy(W)
    P,Q=GaussianQuartet._cc_blocks(d,W)
    A=view(w,d.q+1:d.m-1,:)
    B=view(w,d.m+1:size(w,1)-1,:)
    _target_orient!(A,j)
    if target == :correlation
        return _correlation_pack!(d,w,P,A,j,other,x)
    end
    angle=atan(norm(view(A,:,j)),sqrt(w[d.m,j]))
    A[:,j].=0
    A[1,j]=angle
    w[d.m,j]=0
    if target==:repeatability
        _target_orient!(B,j)
        independent_angle=atan(norm(view(B,:,j)),sqrt(w[end,j]))
        B[:,j].=0
        B[1,j]=independent_angle
        w[end,j]=0
        floor=x==1 ? 0. : d.noise[j]/(1-x)
        w[d.m,j]=sqrt(max(P[j,j]+Q[j,j]-floor,.01))
    end
    w
end

# The returned pullback applies the exact chain rule to the likelihood
# gradient on the physical parameter matrix, including at zero scales.
function _target_map(d,w,target,x,j,other=j)
    W=copy(w)
    p=d.q+1; m=d.m; q=m+1; n=size(w,1)
    A=p:m-1
    B=q:n-1
    if target == :correlation
        return _correlation_map(d,w,j,other,x)
    end
    st,ct=sincos(w[p,j])
    W[A,j].=0
    if target==:variance
        r=sqrt(x)
        W[p,j]=r*st
        W[m,j]=x*ct^2
        return W, G -> begin
            H=copy(G)
            H[A,j].=0
            H[p,j]=r*ct*G[p,j]-2x*st*ct*G[m,j]
            H[m,j]=0
            H
        end
    end
    @assert target==:repeatability
    sq,cq=sincos(w[q,j])
    v=w[m,j]
    floor=x==1 ? 0. : d.noise[j]/(1-x)
    r=sqrt(x*(floor+v^2))
    z=sqrt(1-x)
    W[p,j]=r*st
    W[m,j]=r^2*ct^2
    W[B,j].=0
    W[q,j]=z*v*sq
    W[n,j]=(z*v*cq)^2
    W,G -> begin
        H=copy(G)
        H[A,j].=0; H[B,j].=0
        H[p,j]=r*ct*G[p,j]-2r^2*st*ct*G[m,j]
        H[q,j]=z*v*cq*G[q,j]-2(z*v)^2*sq*cq*G[n,j]
        dr=r==0 ? sqrt(x) : x*v/r
        H[m,j]=dr*st*G[p,j]+2x*v*ct^2*G[m,j]+z*sq*G[q,j]+2z^2*v*cq^2*G[n,j]
        H[n,j]=0
        H
    end
end

# The first trait uses a single loading axis. The other trait uses that
# axis for covariance and splits its remaining variance across a second
# axis and its diagonal component. At rank one only the diagonal split
# remains. This leaves all other traits unconstrained.
function _correlation_split(x,theta)
    s,c = sincos(theta)
    x == 0 && return (s,c,0.,0.,1.,0.)
    z = sqrt((1-x)*(1+x))
    l = hypot(x,z*s)
    dl = (z*s/l)*z*c
    u = x/l
    v = z*s/l
    (l,dl,u,-u*dl/l,v,z*c/l-v*dl/l)
end

function _correlation_pack!(d,w,P,A,j,k,x)
    size(A,1)>1 && _target_orient!(A,k;first=2)
    z2 = (1-x)*(1+x)
    share = P[j,j]>0 ? A[1,j]^2/P[j,j] : .5
    theta = z2>0 ? asin(sqrt(clamp((share-x^2)/z2,0.01,0.99))) : 0.
    _,_,_,_,v,_ = _correlation_split(x,theta)
    sj,sk = sqrt(P[j,j]),sqrt(P[k,k])
    omega = size(A,1)>1 && sk*abs(v)>0 ? asin(clamp(A[2,k]/(sk*v),-.95,.95)) : 0.
    A[:,j] .= 0
    A[:,k] .= 0
    A[1,j] = theta
    if size(A,1)>1
        A[2,k] = omega
    end
    w[d.m,j] = max(sj,.01)
    w[d.m,k] = max(sk,.01)
    w
end

function _correlation_map(d,w,j,k,x)
    W = copy(w)
    p,m = d.q+1,d.m
    rank_two = m-p>1
    s,c = sincos(w[p,j])
    a,b = rank_two ? sincos(w[p+1,k]) : (0.,1.)
    sj,sk = w[m,j],w[m,k]
    z2 = (1-x)*(1+x)
    l,dl,u,du,v,dv = _correlation_split(x,w[p,j])
    W[p:m-1,j] .= 0
    W[p:m-1,k] .= 0
    W[p,j] = sj*l
    W[m,j] = sj^2*z2*c^2
    W[p,k] = sk*u
    if rank_two
        W[p+1,k] = sk*v*a
    end
    W[m,k] = (sk*v*b)^2
    return W,G -> begin
        H = copy(G)
        H[p:m-1,j] .= 0
        H[p:m-1,k] .= 0
        g2 = rank_two ? G[p+1,k] : 0.
        H[p,j] = sj*dl*G[p,j] - 2sj^2*z2*s*c*G[m,j] +
                 sk*du*G[p,k] + sk*dv*a*g2 + 2sk^2*v*dv*b^2*G[m,k]
        H[m,j] = l*G[p,j] + 2sj*z2*c^2*G[m,j]
        H[m,k] = u*G[p,k] + v*a*g2 + 2sk*v^2*b^2*G[m,k]
        if rank_two
            H[p+1,k] = sk*v*b*g2 - 2(sk*v)^2*a*b*G[m,k]
        end
        H
    end
end

# Same projected-BFGS qualification and tolerance as the existing engine.
function _target_fit(d,Y,init,target,x,j,other)
    w = _target_pack(d,init,target,x,j,other)
    expand(w)=_target_map(d,w,target,x,j,other)
    function evaluate(w)
        W,pullback=expand(w)
        value,gradient=GaussianQuartet._cc_fg(d,Y,W,nothing)
        value,pullback(gradient)
    end
    f,G=evaluate(w)
    J = Matrix{Float64}(I,length(w),length(w))/size(Y,1)
    H = copy(J)
    qualified = nothing
    polish_until = 500
    for iter in 1:500
        isfinite(f) && all(isfinite,G) || break
        g = vec(copy(G))
        active = vec((w .== 0) .& (G .> 0) .& d.bound)
        g[active] .= 0
        score = norm(g,Inf)
        if score <= 1e-7
            W = first(expand(w))
            # A zero total may be optimal. Keep its likelihood, then flag
            # the undefined fraction when assessing the selected solution.
            if isnothing(qualified)
                polish_until = min(iter + 6,500)
            end
            if isnothing(qualified) || score < qualified.score
                qualified = (nll=f,W=W,score=score)
            end
            score <= 1e-10 && return qualified
        end
        iter >= polish_until && break
        step = -H*g
        step[active] .= 0
        moved = false
        for trial in 0:49
            trial == 25 && (step = -J*g; H .= J)
            b = w + (0.5^(trial%25))*reshape(step,size(w))
            b[d.bound] .= max.(0,b[d.bound])
            s = vec(b-w)
            slope = dot(G,s)
            slope < 0 || continue
            value,D = evaluate(b)
            # When the decrease is beneath objective precision, require
            # a strictly smaller projected score to accept a roundoff tie.
            tied = isfinite(value) && abs(value-f) <= 8eps(f)
            if tied
                trial_score = copy(D)
                trial_score[(b .== 0) .& d.bound .& (D .> 0)] .= 0
                tied = norm(trial_score,Inf) < norm(g,Inf)
            end
            if isfinite(value) && (value <= f + 1e-4*slope || tied)
                # Keep changes in multipliers for fixed coordinates out of
                # the secant equation on the current free subspace.
                y = vec(D-G)
                y[active] .= 0
                if any(active)
                    H[:,active] .= J[:,active]
                    H[active,:] .= J[active,:]
                end
                sy = dot(s,y)
                if sy > 1e-10*norm(s)*norm(y)
                    u = H*y
                    H .+= ((1+dot(y,u)/sy)*(s*s') - u*s' - s*u')/sy
                end
                f,G,w = value,D,b
                moved = true
                break
            end
        end
        moved || break
    end
    return qualified
end


function _target_best(data,starts,target,x,j,other=j)
    best=nothing
    # Rank-one zero correlation is the union of two loading-zero nulls.
    orientations = target == :correlation && x == 0 && data.d.m-data.d.q == 2 ?
                   ((j,other),(other,j)) : ((j,other),)
    for (i,k) in orientations, w in starts
        f=_target_fit(data.d,data.y,w,target,x,i,k)
        isnothing(f) && continue
        if isnothing(best) || f.nll<best.nll-1e-11 ||
           (abs(f.nll-best.nll)<=1e-11 && f.score<best.score)
            best=f
        end
    end
    best
end

function _target_ordered(data,grid,target,j,other)
    d=data.d
    free=GaussianQuartet._cc_best(d,data.y,data.starts)
    unavailable(status) = (;status,free,fixed=Any[],lr=fill(NaN,length(grid)),
                              states=fill(status,length(grid)))
    isnothing(free) && return unavailable(:free_failed)
    feasible=[_target_check_candidate(target,h,d.noise[j]) for h in grid]
    fixed=Any[nothing for _ in grid]
    for attempt in 1:3
        for i in eachindex(grid)
            feasible[i] || continue
            old=fixed[i]
            fit=_target_best(data,isnothing(old) ? [data.starts...,free.W] :
                              [data.starts...,free.W,old.W],target,grid[i],j,other)
            if !isnothing(fit) && (isnothing(old) || fit.nll<old.nll)
                fixed[i]=fit
            end
        end
        better=[fit for fit in fixed if !isnothing(fit) && fit.nll<free.nll-1e-8]
        if isempty(better)
            states=[!feasible[i] ? :infeasible : isnothing(fixed[i]) ? :fixed_failed :
                    !isfinite(_target_value(d,fixed[i].W,target,j,other)) ? :undefined_constraint : :ok
                    for i in eachindex(grid)]
            lr=[states[i]==:ok ? GaussianQuartet.contrast(fixed[i].nll,free.nll) : NaN for i in eachindex(grid)]
            return (;status=:ok,free,fixed,lr,states)
        end
        attempt==3 && break
        fit=GaussianQuartet._cc_best(d,data.y,[data.starts...,free.W,[x.W for x in better]...])
        if isnothing(fit) || fit.nll>minimum(x.nll for x in better)+1e-8
            starts=[(1-t)*x.W+t*free.W for x in better for t in (1e-6,1e-4,.01,.1)]
            retry=GaussianQuartet._cc_best(d,data.y,starts)
            if !isnothing(retry) && (isnothing(fit) || retry.nll<fit.nll)
                fit=retry
            end
        end
        if isnothing(fit) || fit.nll>minimum(x.nll for x in better)+1e-8
            return unavailable(:ordering_failed)
        end
        free=fit
    end
    unavailable(:ordering_failed)
end

function _target_geometry(grid,retain,domain)
    a,b=domain
    edges=vcat(a,grid[1:end-1].+diff(grid)./2,b)
    kept=findall(==(true),coalesce.(retain,false))
    gaps=diff(kept).>1
    pieces=isempty(kept) ? _calibrated_empty() :
           hcat(edges[kept[vcat(true,gaps)]],edges[kept[vcat(gaps,true)].+1])
    state=any(ismissing,retain) ? :partial_set : isempty(kept) ? :empty_set :
          all(retain) ? :full_range : :resolved_set
    (;status=state,components=pieces)
end

function _calibrated_target(Y,X,K,noise,trait,other,target,grid,ranks,level,nsim,seed,draws)
    grid isa AbstractVector && length(grid)>=2 && all(x -> x isa Real && isfinite(x), grid) && all(>(0),diff(grid)) ||
        throw(ArgumentError("Supply an increasing grid of finite target values"))
    first(grid)==(target==:correlation ? -1 : 0) ||
        throw(ArgumentError("Include the exact lower boundary of the target"))
    target==:variance || last(grid)==1 || throw(ArgumentError("Include the upper boundary"))
    0<level<1 && nsim isa Integer && !(nsim isa Bool) && nsim>0 &&
      seed isa Integer && seed>=0 || throw(ArgumentError("Invalid bootstrap controls"))
    target!=:correlation || (other isa Integer && other!=trait && 1<=other<=size(Y,2)) ||
        throw(ArgumentError("Supply a distinct second trait"))
    if !isnothing(draws)
        length(draws)==length(grid) && all(x -> x isa AbstractMatrix{<:Real} &&
            size(x)==(length(Y),nsim),draws) || throw(DimensionMismatch("Check one response panel per candidate"))
    end
    data=GaussianQuartet.prepare(Y,X,K,vec(noise),trait;ranks)
    obs=_target_ordered(data,grid,target,trait,other)
    d=data.d
    est=obs.status == :ok ? _target_value(d,obs.free.W,target,trait,other) : NaN
    P = isnothing(obs.free) ? fill(NaN,size(Y,2),size(Y,2)) :
        first(GaussianQuartet._cc_blocks(d,obs.free.W))
    if obs.status!=:ok || !isfinite(est)
        return (;status=obs.status==:ok ? :undefined_target : :unresolved_fit, estimate=est,
                fitted_total=P[trait,trait],components=_calibrated_empty(),tests=nothing,
                fit_status=obs.status,grid_resolution=maximum(diff(grid)),experimental=true,
                target, upper_tail_unresolved=false)
    end
    tests=map(eachindex(grid)) do i
        values=fill(NaN,nsim)
        row_status=obs.states[i]
        if row_status==:ok
            for k in 1:nsim
                y = if isnothing(draws)
                    try
                        GaussianQuartet.response_draw(data,obs.fixed[i].W,Xoshiro(UInt64[seed,false,k]))
                    catch err
                        err isa PosDefException || rethrow()
                        continue
                    end
                else
                    reshape(view(draws[i],:,k),size(Y))
                end
                all(isfinite,y) || continue
                r=try
                    GaussianQuartet.prepare_response(y,d,data.U)
                catch err
                    err isa ArgumentError || rethrow()
                    continue
                end
                fits=_target_ordered(r,[grid[i]],target,trait,other)
                fits.status==:ok && (values[k]=only(fits.lr))
            end
        end
        trial=GaussianQuartet.decision(obs.lr[i],values;level)
        (;candidate=grid[i],lr=obs.lr[i],status=trial.status,lower=trial.lower,upper=trial.upper,
          fit_status=row_status,failed=row_status==:ok ? count(!isfinite,values) : 0,
          skipped=row_status==:ok ? 0 : nsim)
    end
    keep=[t.status==:retain ? true : t.status==:reject || t.fit_status==:infeasible ? false : missing for t in tests]
    out=_target_geometry(grid,keep,(first(grid),last(grid)))
    # Candidates above a finite variance grid remain untested.
    tail=target==:variance
    (;status=tail ? :unresolved_upper_tail : out.status,components=out.components,estimate=est,
      fitted_total=P[trait,trait],tests,fit_status=:ok,grid_resolution=maximum(diff(grid)),
      experimental=true,target,upper_tail_unresolved=tail)
end
