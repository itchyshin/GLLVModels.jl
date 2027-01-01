module GaussianQuartet
const QUARTET_SOURCE = @__FILE__
using LinearAlgebra, Statistics, Random
using Distributions: Normal, cquantile

# Internal experiment adapted from the local Gaussian calibration prototype.
# Experimental complete Gaussian two-source model. Work in kernel eigenspace.
# Rows of W are regression terms, phylogenetic loadings, unique variances,
# independent loadings, independent unique variances (in that order).
function _cc_blocks(d, W)
    A = W[d.q+1:d.m-1,:]
    B = W[d.m+1:end-1,:]
    A'A + Diagonal(W[d.m,:]), B'B + Diagonal(W[end,:] + d.noise)
end

function _cc_h(d, W)
    v = sum(abs2, @view W[d.q+1:d.m-1,d.j])
    total = v + W[d.m,d.j]
    total > 0 ? v/total : NaN
end

# Work directly in the variance at zero. At positive h, rotate the focal
# loading vector onto the first axis and optimise its total standard deviation.
function _cc_pack(d, W, h)
    isnothing(h) && return copy(W)
    w = copy(W)
    a = view(w,d.q+1:d.m-1,:)
    v = a[:,d.j]
    r = norm(v)
    total = r^2 + w[d.m,d.j]
    if r > 0
        v[1] += copysign(r,v[1])
        normalize!(v)
        a .-= 2*v*(v'a)
        a[1,d.j] < 0 && (a[1,:] .*= -1)
    end
    a[:,d.j] .= 0
    w[d.m,d.j] = iszero(h) ? total : sqrt(total)
    w
end

function _cc_expand(d,w,h)
    isnothing(h) && return w
    W = copy(w)
    W[d.q+1:d.m-1,d.j] .= 0
    if h > 0
        r = w[d.m,d.j]
        W[d.q+1,d.j] = sqrt(h)*r
        W[d.m,d.j] = (1-h)*r^2
    end
    W
end

# Whiten by the smallest row covariance. In the resulting basis all
# covariances have diagonal entries 1 + (e[i]-emin)*lambda[j].
# Compute the original Gaussian score from the precision matrices and
# solved residuals, without differentiating eigenvectors at repeated roots.
function _spectral_scores!(E,P,Q,e,GP,GQ)
    base = minimum(e)
    V = Q + base*P
    C = cholesky(Symmetric(V);check=false)
    issuccess(C) || return nothing
    U = C.U
    # Revert to individual solves when whitening would amplify roundoff.
    R = inv(U)
    opnorm(R,Inf)*opnorm(U,Inf) <= 1e3 || return nothing
    M = Symmetric(R'*P*R)
    all(isfinite,M) || return nothing
    decomposition = try
        eigen(M)
    catch err
        err isa LinearAlgebra.LAPACKException || rethrow()
        return nothing
    end
    values, vectors = decomposition
    span = maximum(e)-base
    maximum(abs,values)*span <= 1e5 || return nothing
    minimum(values)*span >= -sqrt(eps(Float64)) || return nothing
    T = R*vectors
    F = E*T
    p = length(values)
    wp,wq = zeros(p),zeros(p)
    f = length(e)*logdet(C)
    for j in 1:p, i in eachindex(e)
        delta = (e[i]-base)*values[j]
        v = 1 + delta
        isfinite(v) && v > 0 || return nothing
        a = F[i,j]
        F[i,j] = a/v
        f += log1p(delta) + a*F[i,j]
        wq[j] += 1/v
        wp[j] += e[i]/v
    end
    isfinite(f) && all(A -> all(isfinite,A),(F,wp,wq)) || return nothing
    solved = F*T'
    phy = T*Diagonal(wp)*T' - solved'*(e .* solved)
    independent = T*Diagonal(wq)*T' - solved'solved
    all(A -> all(isfinite,A),(solved,phy,independent)) || return nothing
    copyto!(E,solved)
    copyto!(GP,phy)
    copyto!(GQ,independent)
    return f/2
end

function _cc_fg(d,Y,w,h)
    W = _cc_expand(d,w,h)
    P,Q = _cc_blocks(d,W)
    E = Y - d.X*W[1:d.q,:]
    G = zero(W)
    GP,GQ = zero(P),zero(Q)
    f = length(Y)*log(2π)/2
    value = get(d,:spectral,false) ? _spectral_scores!(E,P,Q,d.e,GP,GQ) : nothing
    if isnothing(value)
        z = similar(E,size(E,2))
        residual = similar(z)
        # Reuse each factorization for exactly equal eigenvalues only.
        i = 1
        while i <= length(d.e)
            lambda = d.e[i]
            V = Q + lambda*P
            C = cholesky!(Symmetric(V);check=false)
            issuccess(C) || return Inf,G
            logdetV = logdet(C)
            precision = inv(C)
            while i <= length(d.e) && d.e[i] == lambda
                copyto!(residual, view(E,i,:))
                ldiv!(C,copyto!(z,residual))
                f += (logdetV+dot(z,residual))/2
                for col in eachindex(z), row in eachindex(z)
                    score = precision[row,col] - z[row]*z[col]
                    GP[row,col] += lambda*score
                    GQ[row,col] += score
                end
                E[i,:] .= z
                i += 1
            end
        end
    else
        f += value
    end
    G[1:d.q,:] = -d.X'E
    G[d.q+1:d.m-1,:] = W[d.q+1:d.m-1,:]*GP
    G[d.m,:] = diag(GP)/2
    G[d.m+1:end-1,:] = W[d.m+1:end-1,:]*GQ
    G[end,:] = diag(GQ)/2
    if !isnothing(h)
        if h > 0
            G[d.m,d.j] = sqrt(h)*G[d.q+1,d.j]+2*(1-h)*w[d.m,d.j]*G[d.m,d.j]
        end
        G[d.q+1:d.m-1,d.j] .= 0
    end
    f,G
end

# Projected BFGS with an Armijo line search. Only a small projected gradient
# qualifies a fit. Never convert a stalled search into a successful draw.
function _cc_fit(d,Y,init,h)
    w = _cc_pack(d,init,h)
    f,G = _cc_fg(d,Y,w,h)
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
            W = _cc_expand(d,w,h)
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
            value,D = _cc_fg(d,Y,b,h)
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

function _cc_best(d,Y,starts,h=nothing)
    best = nothing
    for x in starts
        fit = _cc_fit(d,Y,x,h)
        isnothing(fit) && continue
        if isnothing(best) || fit.nll < best.nll - 1e-11 ||
           (abs(fit.nll-best.nll) <= 1e-11 && fit.score < best.score)
            best = fit
        end
    end
    best
end

function contrast(fixed, free; tolerance=1e-8)
    gap = fixed - free
    isfinite(gap) && gap >= -tolerance || return NaN
    return gap <= tolerance ? 0.0 : 2gap
end

# A local rank check need not identify the focal loading norm globally.
# For disjoint k-sets I,J excluding j, the off-diagonal cross block is
# L[I,:]*L[J,:]'. When invertible, the product below recovers the shared
# fraction from the source correlation matrix alone, in any rotation.
function fraction_check(P,j,k,estimate)
    scales = sqrt.(diag(P))
    others = [i for i in axes(P,1) if i != j && scales[i] > 0]
    none = (; certified=false, count=0, discrepancy=NaN)
    length(others) >= 2k && scales[j] > 0 && isfinite(estimate) || return none
    scales[iszero.(scales)] .= 1
    C = P ./ scales ./ scales'
    # Enumerate all pairs for seven responses. Bound the search on wider
    # designs. Failure to find a witness is inconclusive.
    valid, probes, discrepancy = 0, 0, 0.0
    left = collect(1:k)
    while true
        rows = others[left]
        rest = setdiff(others,rows)
        right = collect(1:k)
        while true
            cols = rest[right]
            if rows[1] < cols[1]
                probes += 1
                cross = C[rows,cols]
                if minimum(svdvals(cross)) > sqrt(eps(Float64))
                    value = dot(C[j,cols],cross \ C[rows,j])
                    discrepancy = max(discrepancy,abs(value-estimate))
                    valid += 1
                end
            end
            probes >= 512 && break
            _advance_subset!(right,length(rest)) || break
        end
        probes >= 512 && break
        _advance_subset!(left,length(others)) || break
    end
    valid > 0 || return none
    return (; certified=discrepancy <= sqrt(eps(Float64)), count=valid, discrepancy)
end

function _advance_subset!(ids,n)
    k = length(ids)
    for i in k:-1:1
        if ids[i] < n-k+i
            ids[i] += 1
            for r in i+1:k
                ids[r] = ids[r-1]+1
            end
            return true
        end
    end
    false
end

function identifiable(d,W; lr_refit=false)
    P,Q = _cc_blocks(d,W)
    # With three linked nonfocal responses, their off-diagonal products
    # identify the rank-one loadings up to sign even under the zero null.
    weak = sqrt(eps(Float64))
    # A zero-total optimum is in the closure of every null. Its likelihood
    # can enter a simulated contrast, but it cannot provide a fraction.
    if !(lr_refit && iszero(P[d.j,d.j]))
        P[d.j,d.j]*mean(d.e) > weak * (P[d.j,d.j]*mean(d.e) + Q[d.j,d.j]) || return false
    end
    if d.m-d.q > 2 || size(W,1)-d.m > 2
        checks = identification(d,W)
        return checks.phy.identified && checks.independent.identified
    end
    linked = abs.(W[d.m-1,:]) .> weak .* sqrt.(diag(P))
    linked[d.j] = false
    independent = abs.(W[d.m+1,:]) .> weak .* sqrt.(diag(Q))
    return count(linked) >= 3 && count(independent) >= 3
end

# The unrestricted optimum is shared across the entire grid. A better
# constrained solution invalidates every contrast against the old optimum.
function compare_grid(d, Y, starts, grid; tolerance=1e-8, lr_refit=false)
    isfinite(tolerance) && tolerance >= 0 || throw(ArgumentError("Invalid tolerance"))
    all(h -> isfinite(h) && 0 <= h <= 1, grid) || throw(ArgumentError("Invalid fraction"))
    free = _cc_best(d, Y, starts)
    isnothing(free) && return (; status=:free_failed)
    history = NamedTuple[]
    fixed = nothing
    previous = nothing
    for attempt in 1:3
        identifiable(d,free.W; lr_refit) || return (; status=:weak_information, free, fixed, history, attempts=attempt)
        # Probe the face with small unique variances separately, since
        # projecting the unrestricted fit can land in a second basin.
        near_face = copy(free.W)
        near_face[d.m,:] .*= 0.5
        fixed = map(eachindex(grid)) do i
            h = grid[i]
            saved = isnothing(previous) ? nothing : previous[i]
            seeds = [starts..., free.W, near_face]
            isnothing(saved) || push!(seeds,saved.W)
            fit = _cc_best(d, Y, seeds, h)
            if !isnothing(saved) && (isnothing(fit) || saved.nll < fit.nll)
                fit = saved
            end
            # The qualified unrestricted solution is also a feasible
            # candidate at its own fraction and on the common zero face.
            w = _cc_pack(d,free.W,h)
            feasible = _cc_expand(d,w,h)
            shared = sum(abs2,free.W[d.q+1:d.m-1,d.j])
            total = shared + free.W[d.m,d.j]
            same = isapprox(shared,h*total; rtol=32eps(Float64)) &&
                   isapprox(free.W[d.m,d.j],(1-h)*total; rtol=32eps(Float64))
            if same && (isnothing(fit) || fit.nll >= free.nll - tolerance)
                value = first(_cc_fg(d,Y,w,h))
                if isfinite(value) && abs(value-free.nll) <= tolerance
                    if isnothing(fit) || value <= fit.nll
                        return (nll=value, W=feasible, score=free.score)
                    end
                end
            end
            return fit
        end
        push!(history, (; baseline=free.nll,
                          gaps=[isnothing(x) ? NaN : x.nll-free.nll for x in fixed]))
        better = [x.W for x in fixed if !isnothing(x) && x.nll < free.nll - tolerance]
        if isempty(better)
            rows = map(grid, fixed) do h, fit
                isnothing(fit) && return (; h, status=:fixed_failed, lr=NaN)
                identifiable(d,fit.W; lr_refit) || return (; h, status=:weak_information, lr=NaN)
                if !isfinite(_cc_h(d,free.W)) && fit.nll > free.nll + tolerance
                    return (; h, status=:closure_failed, lr=NaN)
                end
                (; h, status=:ok, lr=contrast(fit.nll, free.nll; tolerance))
            end
            # Check the final baseline only, after every ordering rescue.
            # Likelihood contrasts can exist without a reportable fraction.
            fraction_status = lr_refit ? :not_requested : :ok
            k = d.m-d.q-1
            if !lr_refit && k > 1
                P,_ = _cc_blocks(d,free.W)
                check = fraction_check(P,d.j,k,_cc_h(d,free.W))
                check.certified || (fraction_status = :uncertified_fraction)
            end
            return (; status=:ok, free, fixed, rows, history, fraction_status)
        end
        attempt == 3 && break
        retry = _cc_best(d, Y, [starts..., free.W, better...])
        isnothing(retry) && return (; status=:free_failed, free, fixed, history, attempts=attempt+1)
        # A constrained solution is feasible without its constraint. Never
        # discard that bound just because the next grid visits a worse basin.
        bound = minimum(x.nll for x in fixed if !isnothing(x))
        if retry.nll > bound + tolerance
            # The best constrained point can fail to converge as a free start.
            # Approach it from distinct feasible points before declaring failure.
            alternatives = [(1-t)*x + t*free.W for x in better for t in (1e-6,1e-4,0.01,0.1)]
            rescue = _cc_best(d, Y, alternatives)
            if !isnothing(rescue) && rescue.nll < retry.nll
                retry = rescue
            end
        end
        retry.nll <= bound + tolerance || return (; status=:ordering_failed, free, fixed,
            history, attempts=attempt+1, retry_nll=retry.nll, bound)
        free = retry
        # Only the contrasts depend on the baseline. Keep feasible fits by index.
        previous = fixed
        fixed = nothing
    end
    return (; status=:ordering_failed, free, fixed, history)
end

function decision(t, draws; alpha=0.05, level=1-alpha, max_failure=0.05)
    0 < level < 1 && 0 <= max_failure < 1 || throw(ArgumentError("Invalid probability"))
    n = length(draws)
    n > 0 || throw(ArgumentError("Missing bootstrap draws"))
    isfinite(t) && t >= 0 || return (; status=:invalid, lower=NaN, upper=NaN)
    failures = count(x -> !isfinite(x) || x < 0, draws)
    # Treat LR differences within 1e-12 as numerical ties on the LR scale.
    tail = count(x -> isfinite(x) && x >= 0 && (x >= t || abs(x - t) <= 1e-12), draws)
    lower = (1 + tail)/(n + 1)
    upper = (1 + tail + failures)/(n + 1)
    # Form complementary ratios from integer counts to avoid subtracting
    # 0.90 from one before comparing a p value of exactly 2/20.
    reject = (n-tail-failures)/(n+1) >= level
    retain = (n-tail)/(n+1) < level
    status = if failures/n > max_failure || !(reject || retain)
        :unresolved
    elseif reject
        :reject
    else
        :retain
    end
    return (; status, lower, upper)
end

# The two covariance blocks have different multipliers in the kernel basis.
# Match the R screen on column-scaled designs and residuals.
function full_column_rank(A)
    scales = sqrt.(sum(abs2,A;dims=1))
    all(x -> isfinite(x) && x > 0, scales) || return false
    values = svdvals(A ./ scales)
    last(values) > 1e-7 * first(values) && rank(A) == size(A,2)
end

function prepare(Y, X, K, noise, j::Integer; ranks=(1,1))
    n, p = size(Y)
    q = size(X, 2)
    size(X,1) == n && size(K) == (n,n) && size(noise) == (p,) ||
        throw(DimensionMismatch("Check unit and response dimensions"))
    !(j isa Bool) && 1 <= j <= p && p >= 4 && n >= p+q && q > 0 ||
        throw(ArgumentError("Check response index and residual degrees of freedom"))
    all(a -> all(isfinite,a), (Y,X,K,noise)) && all(>=(0),noise) &&
        issymmetric(K) && full_column_rank(X) || throw(ArgumentError("Invalid design"))
    e,U = eigen(Symmetric(Matrix{Float64}(K)))
    scale = maximum(e)
    scale > 0 && minimum(e) >= -eps(Float64)*n*scale ||
        throw(ArgumentError("Kernel must be positive semidefinite"))
    minimum(e) < (1-sqrt(eps(Float64)))*scale ||
        throw(ArgumentError("Kernel cannot separate the two sources"))
    e = max.(0.0,e)
    x = U' * X
    length(ranks) == 2 && all(k -> k isa Integer && !(k isa Bool) &&
        1 <= k < p && p*k+p-k*(k-1)÷2 <= p*(p+1)÷2,ranks) ||
        throw(ArgumentError("Check phylogenetic and independent ranks"))
    a,b = Int.(ranks)
    m = q+a+1
    bound = falses(m+b+1,p)
    bound[[m,end],:] .= true
    spectral = length(unique(e)) >= 32
    d = (; q, m, j, X=x, e, noise=Float64.(noise), bound, spectral)
    return prepare_response(Y,d,U)
end

# The kernel eigensystem and transformed design are common to every refit.
# Only the response-dependent moments and starting values need rebuilding.
function prepare_response(Y,d,U)
    (; q,m,j,e,noise,bound) = d
    n,p = size(Y)
    b = size(bound,1) - m - 1
    y = U' * Y
    beta = d.X \ y
    residual = y - d.X*beta
    full_column_rank(residual) || throw(ArgumentError("Rank deficient residuals"))
    # Two moment equations separate P and Q before factor approximation.
    S = residual'*residual/n
    delta = e .- mean(e)
    A = residual'*(delta .* residual)/dot(delta,delta)
    B = S - mean(e)*A - Diagonal(noise)
    starts = Matrix{Float64}[]
    for (P,Q) in ((A,B), (S/(2mean(e)), S/2))
        w = zeros(size(bound))
        w[1:q,:] .= beta
        for (block,rows) in ((P,q+1:m-1),(Q,m+1:m+b))
            vals,V = eigen(Symmetric(block))
            indices = p:-1:p-length(rows)+1
            w[rows,:] .= Diagonal(sqrt.(max.(0,vals[indices]))) * V[:,indices]'
            floor = diag(S) .* (last(rows) == m-1 ? 0.05/mean(e) : 0.05)
            shared = vec(sum(abs2,w[rows,:];dims=1))
            w[last(rows)+1,:] .= max.(floor,diag(block) - shared)
        end
        push!(starts,w)
    end
    # A zero loading can have zero score in a direction of negative curvature.
    # Retry both signs from positive unique variances independently of the grid.
    for axis in q+1:m-1, sign in (-1,1)
        w = copy(starts[2])
        w[q+1:m-1,j] .= 0
        w[axis,j] = sign * sqrt(S[j,j]/(4mean(e)))
        w[m,j] = S[j,j]/(4mean(e))
        push!(starts,w)
    end
    # Include independent sign configurations for the two factor blocks.
    directions = eigen(Symmetric(S)).vectors
    scale_y = sqrt.(diag(S)/2)
    for (i,k) in ((p,p),(p,p-1),(p-1,p))
        w = copy(starts[2])
        w[q+1,:] .= 0.7 .* scale_y .* sign.(directions[:,i]) ./ sqrt(mean(e))
        w[m,:] .= scale_y.^2 ./ (2mean(e))
        w[m+1,:] .= 0.7 .* scale_y .* sign.(directions[:,k])
        w[end,:] .= max.(scale_y.^2 ./ 2 .- noise,0)
        push!(starts,w)
    end
    return (; d, y, starts, U)
end

# Differentiating the shared covariance leaves k(k-1)/2 directions
# corresponding to infinitesimal orthogonal rotations. Additional null
# directions indicate a locally unidentified loading/variance split.
function identification(d,W)
    P,Q = _cc_blocks(d,W)
    return (phy=loading_condition(W[d.q+1:d.m-1,:],diag(P)),
            independent=loading_condition(W[d.m+1:end-1,:],diag(Q)))
end

function loading_condition(A,variances)
    k,p = size(A)
    rows = p*(p-1)÷2
    required = p*k-k*(k-1)÷2
    # Scale each response by its own source standard deviation. When a
    # source vanishes its loading column is zero in every set of units.
    scales = sqrt.(variances)
    scales[iszero.(scales)] .= 1
    A = A ./ scales'
    J = zeros(rows,k*p)
    row = 0
    for i in 1:p, j in 1:i-1
        row += 1
        J[row,(i-1)*k+1:i*k] .= A[:,j]
        J[row,(j-1)*k+1:j*k] .= A[:,i]
    end
    values = svdvals(J)
    cutoff = first(values)*sqrt(eps(Float64))
    effective = count(>(cutoff),values)
    ratio = required <= length(values) && first(values) > 0 ? values[required]/first(values) : 0.0
    return (; identified=effective == required, required, effective, ratio)
end

function covariance_derivatives(A)
    p = size(A,2)
    basis = Matrix{Float64}(I,p,p)
    shared = [v*u' + u*v' for v in eachrow(A) for u in eachcol(basis)]
    return [shared; [u*u' for u in eachcol(basis)]]
end

function wald(d,W)
    p = size(W,2)
    m,j = d.m,d.j
    A,B = W[d.q+1:m-1,:],W[m+1:end-1,:]
    P,Q = _cc_blocks(d,W)
    shared = sum(abs2,A[:,j])
    unavailable(status) = (; status, se=NaN, logit=NaN)
    # Guard the logit calculation without snapping fitted fractions.
    tol = sqrt(eps(Float64))
    if any(W[m,:] .<= tol .* diag(P)) || any(W[end,:] .<= tol .* diag(Q)) ||
       shared <= tol*P[j,j]
        return unavailable(:boundary)
    end
    DA,DB = covariance_derivatives(A),covariance_derivatives(B)
    count_par = length(DA)+length(DB)
    info = zeros(count_par,count_par)
    for e in d.e
        L = cholesky(Symmetric(e*P+Q)).L
        J = hcat([vec(L \ M / L') for M in [e .* DA; DB]]...)
        info .+= J'*J/2
    end
    scales = sqrt.(diag(info))
    all(>(0),scales) || return unavailable(:weak_information)
    scaled = Symmetric(info ./ (scales * scales'))
    values,U = eigen(scaled)
    rotations = sum(k*(k-1)÷2 for k in (size(A,1),size(B,1)))
    keep = values .> maximum(values)*1e-10
    count(!,keep) == rotations || return unavailable(:weak_information)
    g = zeros(count_par)
    g[j:p:length(A)] .= 2 .* A[:,j] ./ shared
    g[length(A)+j] = -1/W[m,j]
    g ./= scales
    projected = U'*g
    norm(projected[.!keep]) <= 1e-8*norm(g) || return unavailable(:weak_information)
    if size(A,1) > 1 && !fraction_check(P,j,size(A,1),_cc_h(d,W)).certified
        return unavailable(:uncertified_fraction)
    end
    variance = sum(abs2.(projected[keep]) ./ values[keep])
    return (; status=:interior, se=sqrt(variance), logit=log(shared/W[m,j]))
end

# A numeric table avoids implicit conversions of nested Julia objects in R.
function bridge(Y,X,K,noise,j,grid)
    data = prepare(Y,X,K,vec(noise),Int(j))
    candidates = grid isa Real ? [grid] : vec(grid)
    result = compare_grid(data.d,data.y,data.starts,candidates)
    result.status == :ok || throw(ArgumentError("Unqualified baseline: $(result.status)"))
    W = result.free.W
    info = wald(data.d,W)
    output = fill(NaN,length(candidates),7)
    for (i,row) in enumerate(result.rows)
        output[i,:] .= (row.h,_cc_h(data.d,W),result.free.nll,
                        row.status == :ok ? result.fixed[i].nll : NaN,
                        row.lr,info.logit,info.se)
    end
    output
end

function response_draw(data, W, rng)
    d = data.d
    P,Q = _cc_blocks(d,W)
    Y = d.X * W[1:d.q,:]
    for i in axes(Y,1)
        factor = cholesky(Symmetric(d.e[i]*P + Q)).L
        Y[i,:] .+= factor * randn(rng,size(Y,2))
    end
    return data.U * Y
end

const DRAW_STATUSES = (:ok, :invalid_draw, :free_failed, :fixed_failed,
                       :weak_information, :ordering_failed, :closure_failed,
                       :not_attempted, :invalid_design, :uncertified_fraction)

# Only panels suppressed before generation are skipped. Rejected inputs
# and unsuccessful refits still consume the failure budget.
function panel_counts(statistics, status)
    size(statistics) == size(status) || throw(DimensionMismatch("Check panel sizes"))
    map(axes(statistics,2)) do i
        usable = count(isfinite,view(statistics,:,i))
        skipped = count(==(:not_attempted),view(status,:,i))
        requested = size(statistics,1)
        (; requested, usable, failed=requested-usable-skipped, skipped)
    end
end

function draw_record(status; statistic=NaN, free=nothing, fixed=nothing,
                     attempts=0, design=nothing, retry_nll=NaN, bound=NaN)
    objective(fit) = isnothing(fit) ? NaN : fit.nll
    function total(fit)
        isnothing(fit) && return NaN
        d = design
        return sum(abs2,fit.W[d.q+1:d.m-1,d.j]) + fit.W[d.m,d.j]
    end
    (; statistic, status, free_nll=objective(free), fixed_nll=objective(fixed),
       free_total=total(free), fixed_total=total(fixed), attempts, retry_nll, bound)
end

function replicate_statistic(Y,design,h)
    all(isfinite,Y) || return draw_record(:invalid_draw)
    data = try
        prepare_response(Y,design.d,design.U)
    catch err
        err isa ArgumentError || rethrow()
        return draw_record(:invalid_design)
    end
    grid = isnothing(h) ? Float64[] : [h]
    result = compare_grid(data.d,data.y,data.starts,grid; lr_refit=!isnothing(h))
    return replicate_record(result,data.d,h)
end

function replicate_record(result,d,h)
    free = get(result,:free,nothing)
    fixed = !isnothing(h) && !isnothing(get(result,:fixed,nothing)) ? only(result.fixed) : nothing
    attempts = get(result,:attempts,max(1,length(get(result,:history,()))))
    status = result.status
    statistic = NaN
    if status == :ok
        if isnothing(h)
            status = result.fraction_status
            status == :ok && (statistic = _cc_h(d,free.W))
        else
            row = only(result.rows)
            status,statistic = row.status,row.lr
        end
    end
    return draw_record(status; statistic,free,fixed,attempts,design=d,
                       retry_nll=get(result,:retry_nll,NaN),bound=get(result,:bound,NaN))
end

# Each optional panel holds vec(Y) columns in original unit order.
# Panel one comes from the unrestricted model. The remaining panels use
# the nuisance estimates under their respective null hypotheses.
function inference(Y,X,K,noise,j,grid; draws=nothing, level=0.95, B=399, seed=1, ranks=(1,1))
    0 < level < 1 || throw(ArgumentError("Check confidence level"))
    grid isa AbstractVector && !isempty(grid) &&
        all(h -> h isa Real && !(h isa Bool) && isfinite(h) && 0 <= h <= 1, grid) ||
        throw(ArgumentError("Supply candidate fractions in [0,1]"))
    data = prepare(Y,X,K,noise,j; ranks)
    if !isnothing(draws)
        length(draws) == length(grid)+1 || throw(DimensionMismatch("Missing draw panels"))
        B = size(first(draws),2)
        all(a -> a isa AbstractMatrix{<:Real} && size(a) == (length(Y),B), draws) || throw(DimensionMismatch("Check draw dimensions"))
    end
    B isa Integer && !(B isa Bool) && 0 < B <= typemax(Int32) &&
        seed isa Integer && !(seed isa Bool) && 0 <= seed <= typemax(Int32) ||
        throw(ArgumentError("Check bootstrap count and seed"))
    observed = compare_grid(data.d,data.y,data.starts,grid)
    observed.status == :ok || throw(ArgumentError("Unqualified baseline: $(observed.status)"))
    W = observed.free.W
    fraction_status = observed.fraction_status
    estimate = fraction_status == :ok ? _cc_h(data.d,W) : NaN
    info = fraction_status == :ok ? wald(data.d,W) :
           (; status=fraction_status, se=NaN, logit=NaN)
    alpha = 1-level
    z = cquantile(Normal(),alpha/2)
    limits = 1 ./ (1 .+ exp.(-(info.logit .+ [-z,z] .* info.se)))
    records = fill(draw_record(:not_attempted),B,length(grid)+1)
    for column in axes(records,2)
        percentile = column == 1
        percentile && fraction_status != :ok && continue
        if !percentile && observed.rows[column-1].status != :ok
            continue
        end
        h = percentile ? nothing : grid[column-1]
        generator = percentile ? W : observed.fixed[column-1].W
        for k in 1:B
            sample = if isnothing(draws)
                # Common innovations along the profile, independent percentile stream.
                rng = Xoshiro(UInt64[seed,percentile,k])
                response_draw(data,generator,rng)
            else
                reshape(view(draws[column],:,k),size(Y))
            end
            records[k,column] = replicate_statistic(sample,data,h)
        end
    end
    statistics = getproperty.(records,:statistic)
    diagnostics = (; (key => getproperty.(records,key) for key in
                     (:status,:free_nll,:fixed_nll,:free_total,:fixed_total,:attempts,:retry_nll,:bound))...)
    panels = panel_counts(statistics,diagnostics.status)
    valid = filter(isfinite,statistics[:,1])
    percentile = length(valid) >= ceil(Int,0.95B) ?
        quantile(valid,[alpha/2,1-alpha/2]) : fill(NaN,2)
    tests = map(eachindex(grid)) do i
        row = observed.rows[i]
        sample = view(statistics,:,i+1)
        bounds = decision(row.lr,sample; level)
        ordinary = isfinite(row.lr) ? row.lr <= z^2 : missing
        (; candidate=row.h, lr=row.lr, ordinary, lower=bounds.lower, upper=bounds.upper,
           status=bounds.status, failed=panels[i+1].failed, skipped=panels[i+1].skipped,
           fit_status=row.status)
    end
    return (; estimate, fraction_status, wald=limits, wald_status=info.status, percentile,
            tests, statistics, diagnostics, panels, observed, ranks, identification=identification(data.d,W))
end

# Column-major numeric transport for JuliaCall. Every candidate row retains
# all its bootstrap contrasts. The first row carries the percentile estimates.
function bridge_inference(Y,X,K,noise,j,grid,panels,level,B,seed,ranks=(1,1))
    candidates = grid isa Real ? [grid] : vec(grid)
    draws = if isempty(panels)
        nothing
    else
        size(panels) == (length(Y),Int(B)*(length(candidates)+1)) ||
            throw(DimensionMismatch("Check common response draws"))
        [view(panels,:,i*B+1:(i+1)*B) for i in 0:length(candidates)]
    end
    fit = inference(Y,X,K,vec(noise),Int(j),candidates;
                    draws,level,B=Int(B),seed=Int(seed),ranks=Tuple(ranks))
    # Columns 8:11 hold observed fit status, NLL, first gap and attempts.
    # The first row instead holds the Wald status and baseline metadata.
    output = fill(NaN,length(candidates)+1,11+9B)
    obs = fit.observed
    wald_codes = (:interior,:boundary,:weak_information,:uncertified_fraction)
    output[1,8:11] .= (findfirst(==(fit.wald_status),wald_codes),obs.free.nll,
                        first(obs.history).baseline,length(obs.history))
    output[1,6] = findfirst(==(fit.fraction_status),DRAW_STATUSES)
    output[1,1:5] .= [fit.estimate;fit.wald;fit.percentile]
    for (i,test) in enumerate(fit.tests)
        retain = test.status == :retain ? 1.0 : test.status == :reject ? 0.0 : NaN
        constrained = obs.fixed[i]
        output[i+1,8:11] .= (findfirst(==(test.fit_status),DRAW_STATUSES),
                              isnothing(constrained) ? NaN : constrained.nll,
                              first(obs.history).gaps[i],length(obs.history))
        output[i+1,1:7] .= (test.candidate,test.lr,coalesce(test.ordinary,NaN),
                             test.lower,test.upper,retain,test.failed)
    end
    diag = fit.diagnostics
    codes = map(s -> findfirst(==(s),DRAW_STATUSES),diag.status)
    for (i,block) in enumerate((fit.statistics,codes,diag.free_nll,diag.fixed_nll,
                                diag.free_total,diag.fixed_total,diag.attempts,
                                diag.retry_nll,diag.bound))
        output[:,12+(i-1)*B:11+i*B] .= transpose(block)
    end
    return output
end

# A grid describes tested points only. A run of retained points is never
# interpreted as a continuous interval or used to estimate coverage width.
function grid_summary(candidates, decisions; resolution)
    length(candidates) == length(decisions) && !isempty(candidates) ||
        throw(ArgumentError("Supply a decision for each candidate"))
    0 < resolution <= 1 || throw(ArgumentError("Check grid resolution"))
    order = sortperm(candidates)
    x = Float64.(candidates[order])
    all(t -> 0 <= t <= 1,x) && all(>(0),diff(x)) ||
        throw(ArgumentError("Use distinct fractions in [0, 1]"))
    states = map(decisions[order]) do decision
        ismissing(decision) && return :unresolved
        decision === true && return :retain
        decision === false && return :reject
        decision in (:invalid,:unresolved) && return :unresolved
        decision in (:retain,:reject) && return decision
        throw(ArgumentError("Unknown decision"))
    end
    groups = Vector{Vector{Float64}}()
    refine = Tuple{Float64,Float64}[]
    gaps = Tuple{Float64,Float64}[]
    first(x) > 0 && push!(gaps,(0.,first(x)))
    for i in eachindex(x)
        wide = i > 1 && x[i]-x[i-1] > resolution + 4eps(Float64)
        if i > 1
            wide && push!(gaps,(x[i-1],x[i]))
            if states[i] != states[i-1] && :unresolved ∉ (states[i],states[i-1])
                push!(refine,(x[i-1],x[i]))
            end
        end
        if states[i] == :retain
            if i == 1 || wide || states[i-1] != :retain
                push!(groups,Float64[])
            end
            push!(last(groups),x[i])
        end
    end
    last(x) < 1 && push!(gaps,(last(x),1.))
    return (; groups, unresolved=x[states .== :unresolved], gaps, transitions=refine)
end

# Internal finite-grid controller. The callback must recompute decisions
# against one common baseline for the entire sorted grid on every pass.
function refine_grid(evaluate, estimate; fine=false)
    estimate isa Real && !(estimate isa Bool) && 0 <= estimate <= 1 &&
        fine isa Bool || throw(ArgumentError("Check fitted fraction and mesh"))
    x = sort!(unique!([collect(0.:1/32:1.); Float64(estimate == 0 ? 0 : estimate)]))
    sweeps = fine ? 2 : 1
    resolution = 1/32
    history = NamedTuple[]
    for pass in 1:(sweeps+5)
        states = evaluate(copy(x))
        states isa AbstractVector && all(v -> v isa Bool || ismissing(v), states) ||
            throw(ArgumentError("Return logical decisions or missing"))
        summary = grid_summary(x,states; resolution)
        push!(history,(grid=x, decisions=collect(states), resolution=resolution))
        if pass <= sweeps
            pairs = collect(zip(x[1:end-1],x[2:end]))
            resolution /= 2
        else
            pairs = filter(t -> t[2]-t[1] > 0.001,summary.transitions)
            if isempty(pairs) || pass == sweeps+5
                status = !isempty(pairs) ? :refinement_limit :
                    isempty(summary.unresolved) ? :grid_only : :unresolved
                return (; status, history, summary, pending=pairs, resolution)
            end
        end
        mid = [a+(b-a)/2 for (a,b) in pairs]
        x = sort!(unique!([x;mid]))
    end
end
end
