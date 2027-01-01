# Compares fit_gaussian_reml searches on 288 data sets: julia --project compare.jl <0|1> <d or d,ai>

using GLLVModels, Random, LinearAlgebra, Printf
part = parse(Int, ARGS[1]); algs = split(ARGS[2], ","); id = 0
for p in (5, 20), n in (15, 40, 150), K in (1, 2), sd in (1.0, 0.1, 0.01), s in 1:8
    global id += 1; id % 2 == part || continue
    rng = MersenneTwister(40000 + id); X = randn(rng, p, n, 3)
    y = 1.5 .* randn(rng, p, K) * randn(rng, K, n) .+ sd .* randn(rng, p, n)
    for a in algs
        t = @elapsed f = try a == "d" ? fit_gaussian_reml(y, X; K, algorithm = :lbfgs) : fit_gaussian_reml(y, X; K, algorithm = :ai_reml) catch e; nothing end
        f === nothing ? println("W $id $p $n $K $sd $a ERR NaN 0 0") : @printf("W %d %d %d %d %g %s %s %.8f %d %.4f\n", id, p, n, K, sd, a, f.converged, f.reml_loglik, f.iterations, t)
    end
end
