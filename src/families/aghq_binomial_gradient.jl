# Total derivative of the finite adaptive rule for complete rank-two
# Bernoulli-logit panels. Return nothing outside the smooth branch of the
# reference likelihood or if the adaptation used a curvature repair.
# The caller uses the existing outer solver when the fast path is ineligible.
function _aghq_logit2_value_gradient(q, theta, caches)
    Y, offset = q.data.responses, q.data.offset
    p, n = size(Y)
    beta = view(theta, 1:p)
    L = unpack_lambda(view(theta, p+1:length(theta)), p, 2)
    dbeta, dL = zeros(p), zeros(p, 2)
    nodes = q.grid.nodes
    nq = size(nodes, 1)
    terms = zeros(nq)
    residual = zeros(p)
    variance = zeros(p)
    eta_at_mode = zeros(p)
    value = 0.0
    link = LogitLink()
    lower, upper = 1e-12, 1 - 1e-12

    for i in 1:n
        adaptation = caches[i]
        adaptation.curvature_repaired && return nothing
        m1, m2 = adaptation.mode
        U = adaptation.inverse_root
        # H = R'R and U = inv(R), R = [a b; 0 c].
        a, c = inv(U[1, 1]), inv(U[2, 2])
        b = -a * c * U[1, 2]
        for j in 1:nq
            z1 = m1 + U[1, 1] * nodes[j, 1] + U[1, 2] * nodes[j, 2]
            z2 = m2 + U[2, 2] * nodes[j, 2]
            term = q.grid.logw[j] - log(2pi) - (z1^2 + z2^2) / 2
            for r in 1:p
                eta = beta[r] + offset[r, i] + L[r, 1] * z1 + L[r, 2] * z2
                mu = linkinv(link, eta)
                lower < mu < upper || return nothing
                term += isone(Y[r, i]) ? log(mu) : log1p(-mu)
            end
            terms[j] = term
        end
        shift = maximum(terms)
        mass = sum(x -> exp(x - shift), terms)
        value += log(a) + log(c) - shift - log(mass)
        da, db, dc = 1.0, 0.0, 1.0
        dm1, dm2 = 0.0, 0.0
        for j in 1:nq
            d1 = U[1, 1] * nodes[j, 1] + U[1, 2] * nodes[j, 2]
            d2 = U[2, 2] * nodes[j, 2]
            z1, z2 = m1 + d1, m2 + d2
            probability = exp(terms[j] - shift) / mass
            dz1, dz2 = probability * z1, probability * z2
            for r in 1:p
                sign = 1 - 2 * Y[r, i]
                eta = beta[r] + offset[r, i] + L[r, 1] * z1 + L[r, 2] * z2
                de = probability * sign * linkinv(link, sign * eta)
                dz1 += de * L[r, 1]
                dz2 += de * L[r, 2]
                dbeta[r] += de
                dL[r, 1] += de * z1
                dL[r, 2] += de * z2
            end
            da -= dz1 * d1
            db -= dz1 * d2
            dc -= (dz2 - b / a * dz1) * d2
            dm1 += dz1
            dm2 += dz2
        end

        # Reverse the mode-centered inverse-Cholesky transform, including
        # its Jacobian. h12 is the derivative for the shared off-diagonal.
        da, db, dc = da / a, db / a, dc / c
        h22 = dc / (2c)
        h12 = (db - 2b * h22) / a
        h11 = (da - b * h12) / (2a)
        for r in 1:p
            l1, l2 = L[r, 1], L[r, 2]
            eta = beta[r] + offset[r, i] + l1 * m1 + l2 * m2
            sign = 1 - 2 * Y[r, i]
            mu = linkinv(link, eta)
            lower < mu < upper || return nothing
            residual[r] = sign * linkinv(link, sign * eta)
            variance[r] = mu * linkinv(link, -eta)
            curvature = h11 * l1^2 + h12 * l1 * l2 + h22 * l2^2
            eta_at_mode[r] = curvature * variance[r] * (1 - 2mu)
            dm1 += eta_at_mode[r] * l1
            dm2 += eta_at_mode[r] * l2
        end

        # Implicit differentiation of the conditional mode equation.
        y1 = dm1 / a
        adj2 = (dm2 - b * y1) / c^2
        adj1 = (y1 - b * adj2) / a
        for r in 1:p
            l1, l2 = L[r, 1], L[r, 2]
            w = variance[r]
            correction = eta_at_mode[r] - w * (adj1 * l1 + adj2 * l2)
            dbeta[r] += correction
            dL[r, 1] += correction * m1 - residual[r] * adj1 + w * (2h11 * l1 + h12 * l2)
            dL[r, 2] += correction * m2 - residual[r] * adj2 + w * (2h22 * l2 + h12 * l1)
        end
    end
    return value, vcat(dbeta, pack_lambda(dL))
end

# Compare the final value to the existing evaluator and certify the total
# gradient. Re-evaluate after the optimizer returns its selected parameters.
function _aghq_logit2_direct(start, problem, controls; free=eachindex(start),
        objective=problem.objective, prior_penalty=nothing)
    theta = copy(start)
    function evaluate(x)
        theta[free] = x
        caches = try
            problem.adapt(theta)
        catch e
            e isa InterruptException && rethrow()
            e isa Union{ArgumentError,DomainError,ErrorException,PosDefException} || rethrow()
            return nothing
        end
        evaluation = _aghq_logit2_value_gradient(problem, theta, caches)
        evaluation === nothing && return nothing
        value, gradient = evaluation
        if prior_penalty !== nothing
            packed = collect(Float64, theta)
            value += prior_penalty(packed)
            gradient = gradient .+ ForwardDiff.gradient(prior_penalty, packed)
        end
        return (value=value, gradient=gradient[free], caches=caches)
    end
    initial = evaluate(start[free])
    initial === nothing && return nothing

    function fg!(F, G, x)
        result = evaluate(x)
        if result === nothing
            G === nothing || fill!(G, NaN)
            return F === nothing ? nothing : Inf
        end
        G === nothing || copyto!(G, result.gradient)
        return F === nothing ? nothing : result.value
    end
    method = Optim.LBFGS(linesearch=Optim.LineSearches.BackTracking(order=3))
    opt = try
        Optim.optimize(Optim.only_fg!(fg!), start[free], method,
            Optim.Options(iterations=controls.n_adapt, g_tol=controls.grad_tol))
    catch e
        e isa Optim.LineSearches.LineSearchException || rethrow()
        return nothing
    end
    x = Optim.minimizer(opt)
    result = evaluate(x)
    result === nothing && return nothing
    g = maximum(abs, result.gradient)
    value = objective(theta, result.caches)
    relative = g / max(1, abs(value))
    if !isfinite(value) || abs(result.value - value) > 1e-8 ||
            value > initial.value + 1e-10 ||
            !(g < controls.grad_tol || relative < controls.grad_tol_rel)
        return nothing
    end
    frozen = _aghq_outer_gradient(t -> objective(t, result.caches), theta)
    return (parameters=copy(theta), objective=value, adaptation=result.caches,
        usable=true, converged=true, stop_reason=:converged, error=nothing,
        passes=Optim.iterations(opt), trace=NamedTuple[], frozen_gradient_max=frozen,
        total_gradient_max=g, relative_gradient=relative, gradient_kind=:readapted,
        parameter_shift=maximum(abs, theta - start), final_mode_shift=0.0,
        curvature_repairs=0)
end

function _aghq_logit2_multistart(starts, problem, controls; objective=problem.objective,
        prior_penalty=nothing)
    # Keep the existing mode and fit fallbacks independently for each start.
    runs = map(starts) do start
        result = _aghq_logit2_direct(start, problem, controls;
            objective=objective, prior_penalty=prior_penalty)
        result === nothing ?
            aghq_outer_optimize(start, problem.adapt, objective;
                _aghq_outer_controls(controls)...) : result
    end
    winner = _aghq_select_run(runs)
    return (runs=runs, winner=winner, selected=winner === nothing ? nothing : runs[winner],
        usable=winner !== nothing)
end
