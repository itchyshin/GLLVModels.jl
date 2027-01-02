# Slice 5 of #2172: the public REML call, L-BFGS against AI-REML, on the baseline datasets.
# Usage: julia --project=. bench/aireml_package_grid.jl out.csv
# lbfgs, ai_reml   fit_gaussian_reml(...; algorithm), total time of the call
# ai_poor          the same internal driver from the baseline's poor start
include(joinpath(@__DIR__, "aireml_prototype.jl"))
using Printf, Statistics
BLAS.set_num_threads(1)
function row(m, d, po)
    m === :ai_poor && return (a = GM._aireml_fit(d.y, d.X, d.Xmat, d.K, po; g_tol = 1e-6, iterations = 500);
        (; f = a.f, a.steps, a.converged, a.algorithm, a.fallback_used))
    r = GM.fit_gaussian_reml(d.y, d.X; K = d.K, algorithm = m)
    return (; f = -r.reml_loglik, steps = r.iterations, r.converged, r.algorithm, r.fallback_used)
end
open(ARGS[1], "w") do io
    println(io, "p_traits,K,signal,seed,method,seconds,steps,converged,algorithm,fallback_used,f_minus_best")
    for p in (20, 50, 100), K in 1:3, sg in (0.6, 0.2), seed in 1:5
        rng = MersenneTwister(10^6 * seed + 1000p + 10K + round(Int, 10sg))
        y, X = simulate(rng, p, 200, K, 4, sg)
        d = RemlData(y, X, K)
        po = poor_start(rng, d)
        ms = (:lbfgs, :ai_reml, :ai_poor)
        seed == 1 && foreach(m -> row(m, d, po), ms)
        ts = Dict(m => Float64[] for m in ms)
        rs = Dict{Symbol, Any}()
        for rep in 1:3, m in (isodd(rep) ? ms : reverse(ms))
            push!(ts[m], @elapsed(rs[m] = row(m, d, po)))
        end
        best = minimum(rs[m].f for m in ms)
        for m in ms
            r = rs[m]
            @printf(io, "%d,%d,%.1f,%d,%s,%.6f,%d,%s,%s,%s,%.3e\n", p, K, sg, seed, m, median(ts[m]),
                r.steps, r.converged, r.algorithm, r.fallback_used, r.f - best)
        end
    end
end
println("GRID_DONE")
