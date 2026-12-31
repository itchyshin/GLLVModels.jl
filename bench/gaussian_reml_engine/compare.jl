# AI-REML against L-BFGS on 500 small random designs with identifiable variances. About a minute.
#   julia --project=<env> bench/gaussian_reml_engine/compare.jl [first seed]
# Pass rules:
#   1. at least 99% finish without L-BFGS;
#   2. every answer is a local maximum: neither L-BFGS nor slow steepest descent, from nudged
#      copies, finds more than 1e-5 (5e-5 with a residual at zero, the known cost of
#      `_REML_FLOOR`). Both must gain: L-BFGS can jump from a local maximum over a ridge;
#   3. at most 3% end more than 1e-6 below the likelihood L-BFGS reaches from the start on raw data.
include(joinpath(@__DIR__, "..", "..", "test", "gaussian_reml_dense.jl"))
using StableRNGs

function compare(first_seed, n)
    status = Dict{Symbol,Int}()
    fallback, unproved, lower, higher, steps = Int[], Any[], Int[], Int[], Int[]
    t_ai = t_lb = 0.0
    seed, done = first_seed - 1, 0
    while done < n
        seed += 1
        D, θ, _ = _RGD.random_design(seed)
        length(D.y) > size(D.X, 2) || continue
        rng = StableRNG(seed + 10^6)
        rand(rng) < 0.5 && (θ = _RGD.generic(rng, D))
        D = _RGD.redraw(D, θ, rng)
        M = _rg_model(D)
        isempty(_RGP._reml_lost(M)) || continue
        done += 1
        θ0 = _RGP._reml_start(M)
        t_ai += @elapsed a = _RGP._reml_ai(M)
        t_lb += @elapsed b = _RGP._reml_lbfgs(M, θ0; iterations = 1000)
        status[a.status] = get(status, a.status, 0) + 1
        push!(steps, a.iterations)
        a.fallback_used && push!(fallback, seed)
        a.converged || continue
        gain = minimum(1:3) do _
            near = a.theta .+ 1e-3 .* std_y(D) .* randn(rng, length(a.theta))
            a.value - _RGP._reml_lbfgs(M, near; iterations = 1000).value
        end
        tol = any(startswith("residual"), a.edges) ? 5e-5 : 1e-5
        gain > tol && slow_gain(a, rng) > tol && push!(unproved, (seed, gain))
        a.value > b.value + 1e-6 && push!(lower, seed)
        a.value < b.value - 1e-6 && push!(higher, seed)
    end
    sort!(steps)
    println("designs $n, seeds $first_seed to $seed, status ", status)
    println("steps: median $(steps[(n + 1) ÷ 2]), 90% $(steps[ceil(Int, 0.9n)]), most $(steps[end])")
    println("seconds, compilation included: AI-REML $(round(t_ai, digits = 1)), L-BFGS $(round(t_lb, digits = 1))")
    println("rule 1, used L-BFGS: $(length(fallback)) ", fallback, length(fallback) <= 0.01n ? " PASS" : " FAIL")
    println("rule 2, not a local maximum: $(length(unproved)) ", unproved, isempty(unproved) ? " PASS" : " FAIL")
    println("rule 3, likelihood below L-BFGS: $(length(lower)) ", lower, length(lower) <= 0.03n ? " PASS" : " FAIL")
    println("likelihood above L-BFGS: $(length(higher)) ", higher)
end

# What steepest descent with short steps gains from a nudged copy, on the scaled data.
function slow_gain(a, rng)
    Ms, x0 = a.inner.Ms, a.inner.v.pt.θ
    x = x0 .+ 1e-3 .* randn(rng, length(x0))
    G = similar(x)
    f = _RGP._reml_value_grad!(G, x, Ms)
    t = 1e-3
    for _ in 1:4000
        y = x .- min(t, 0.02 / maximum(abs, G)) .* G
        f_new = _RGP._reml_value(y, Ms)
        f_new <= f ? (x = y; t *= 1.2) : (t /= 3)
        f = _RGP._reml_value_grad!(G, x, Ms)
    end
    return a.inner.v.pt.f - f
end
std_y(D) = sqrt(sum(abs2, D.y .- sum(D.y) / length(D.y)) / length(D.y))

compare(isempty(ARGS) ? 15001 : parse(Int, ARGS[1]), 500)
