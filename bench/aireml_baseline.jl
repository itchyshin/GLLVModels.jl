# Slice 1 of #2172: Gaussian ML and REML timings on the same data, one core.
# Usage: julia --project=. bench/aireml_baseline.jl out.csv [max_p]
# ml          fit_gaussian_gllvm (ML), usual package call
# reml_pkg    fit_gaussian_reml with the analytic gradient of PR #2197, algorithm = :lbfgs
# reml_ad     the same criterion and search with a ForwardDiff gradient (seed 1, one repeat)
# lbfgs       the package's L-BFGS settings from a given start
# lbfgs_hz    L-BFGS with a HagerZhang line search from the same start
# aihalf, expected   prototype damped Newton steps from the same start
include(joinpath(@__DIR__, "aireml_prototype.jl"))
using Printf, Statistics
BLAS.set_num_threads(1)
const OUT = ARGS[1]; const MAXP = length(ARGS) > 1 ? parse(Int, ARGS[2]) : 100

function lbfgs_hz(th0, d)
    fg!(F, G, t) = GM._gaussian_reml_fg!(F, G, t, d.y, d.Xmat, d.p, d.K, d.q)
    r = Optim.optimize(Optim.only_fg!(fg!), th0,
        Optim.LBFGS(linesearch = Optim.LineSearches.HagerZhang()),
        Optim.Options(g_tol = 1e-6, iterations = 500))
    return (; theta = Optim.minimizer(r), f = Optim.minimum(r), steps = Optim.iterations(r),
            tries = Optim.f_calls(r), status = Optim.converged(r) ? :ok : :not_converged)
end
function reml_ad(th0, d)
    r1 = length(th0) - 1
    nll(t) = -GM.gaussian_reml_loglik(d.y, d.X, GM.unpack_lambda(t[1:r1], d.p, d.K), exp(t[r1 + 1]))
    r = Optim.optimize(nll, th0, Optim.LBFGS(linesearch = Optim.LineSearches.MoreThuente()),
        Optim.Options(g_tol = 1e-6, iterations = 500); autodiff = :forward)
    return (; theta = Optim.minimizer(r), f = Optim.minimum(r), steps = Optim.iterations(r),
            tries = Optim.f_calls(r), status = Optim.converged(r) ? :ok : :not_converged)
end
function pkg(d)
    m = GM.fit_gaussian_reml(d.y, d.X; K = d.K, algorithm = :lbfgs)
    return (; theta = vcat(GM.pack_lambda(m.Λ), log(m.σ_eps)), f = -m.reml_loglik,
            steps = m.iterations, tries = -1, status = m.converged ? :ok : :not_converged)
end
function ml(d)
    m = GM.fit_gaussian_gllvm(d.y; K = d.K, X = d.X)
    return (; theta = nothing, f = NaN, steps = m.n_iter, tries = -1,
            status = m.converged ? :ok : :not_converged)
end

const METHODS = (:lbfgs, :lbfgs_hz, :aihalf, :expected)
call(m, th0, d) = m === :lbfgs ? lbfgs(th0, d) : m === :lbfgs_hz ? lbfgs_hz(th0, d) :
                  newton(th0, d, m)

function one(io, d, p, K, sg, seed, rng)
    rows = Any[]
    us = usual_start(d); po = poor_start(rng, d)
    jobs = Any[("ml", "own", () -> ml(d), 3), ("reml_pkg", "own", () -> pkg(d), 3)]
    seed == 1 && push!(jobs, ("reml_ad", "usual", () -> reml_ad(us, d), 1))
    for (nm, th) in (("usual", us), ("poor", po)), m in METHODS
        push!(jobs, (String(m), nm, () -> call(m, th, d), 3))
    end
    res = Dict{Int, Any}(); ts = [Float64[] for _ in jobs]
    for rep in 1:3, j in (isodd(rep) ? eachindex(jobs) : reverse(eachindex(jobs)))
        rep > jobs[j][4] && continue
        push!(ts[j], @elapsed(res[j] = try jobs[j][3]() catch e
            (; theta = nothing, f = NaN, steps = -1, tries = -1, status = Symbol(nameof(typeof(e)))) end))
    end
    best = minimum(r.f for r in values(res) if isfinite(r.f))
    for j in eachindex(jobs)
        r = res[j]
        gap = r.theta === nothing ? NaN : predicted_gain(r.theta, d)
        @printf(io, "%d,%d,%.1f,%d,%s,%s,%.6f,%d,%d,%s,%.3e,%.3e\n", p, K, sg, seed,
                jobs[j][1], jobs[j][2], median(ts[j]), r.steps, r.tries, r.status, r.f - best, gap)
    end
    flush(io)
end

open(OUT, "w") do io
    println(io, "p_traits,K,signal,seed,method,start,seconds,steps,evals,status,f_minus_best,pred_gain")
    first_call = @elapsed one(IOBuffer(), RemlData(simulate(MersenneTwister(1), 8, 20, 1, 4, 0.6)..., 1), 8, 1, 0.6, 1, MersenneTwister(2))
    @printf("first call, all methods, compile included: %.1f s\n", first_call)
    for p in (20, 50, 100), K in 1:3, sg in (0.6, 0.2), seed in 1:5
        p > MAXP && continue
        rng = MersenneTwister(10^6 * seed + 1000p + 10K + round(Int, 10sg))
        y, X = simulate(rng, p, 200, K, 4, sg); d = RemlData(y, X, K)
        if seed == 1                      # warm up each size
            one(IOBuffer(), d, p, K, sg, 2, MersenneTwister(3))
        end
        one(io, d, p, K, sg, seed, rng)
        seed == 5 && (@printf("p=%d K=%d sg=%.1f done\n", p, K, sg); flush(stdout))
    end
end
println("BASELINE_DONE")
