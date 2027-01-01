# Slice 2 of #2172: are the prototype matrices right, is the shortcut right, how many steps?
include(joinpath(@__DIR__, "aireml_prototype.jl"))
using ForwardDiff, Printf
BLAS.set_num_threads(1)

# Dense AD reference for the negative restricted log-likelihood, written independently.
function dense_nll(theta, d)
    r = GM.rr_theta_len(d.p, d.K)
    L = GM.unpack_lambda(theta[1:r], d.p, d.K)
    Sig = L * L' + exp(2theta[r + 1]) * I
    c = cholesky(Symmetric(Sig)); T = eltype(theta)
    M = zeros(T, d.q, d.q); v = zeros(T, d.q); yy = zero(T)
    for i in 1:d.n
        X = d.X[:, i, :]; SX = c \ X
        M += X' * SX; v += SX' * d.y[:, i]; yy += dot(d.y[:, i], c \ d.y[:, i])
    end
    nq = d.n * d.p - d.q
    base = nq * log(2pi) + d.n * logdet(c)
    d.q == 0 && return (base + yy) / 2
    cM = cholesky(Symmetric(M))
    return (base + logdet(cM) + yy - dot(v, cM \ v)) / 2
end

println("== 1. observed (dense AD) = 2 AI - E + T, at random theta")
for K in 1:3, q in (0, 3)
    rng = MersenneTwister(100K + q)
    y, X = simulate(rng, 7, 15, K, q, 0.6)
    d = RemlData(y, X, K)
    th = 0.4 .* randn(rng, GM.rr_theta_len(7, K) + 1)
    c = curvatures(th, d)
    Hs = ForwardDiff.hessian(t -> dense_nll(t, d), th)
    err = norm(Hs - (2c[:ai] - c[:expected] + c[:T])) / norm(Hs)
    ferr = abs(dense_nll(th, d) - fonly(th, d))
    @printf("K=%d q=%d  identity rel err %.1e  value err %.1e  min eig E %.2e\n",
            K, q, err, ferr, minimum(eigvals(Symmetric(c[:expected]))))
end

println("== 2. shortcut: trait intercepts only")
for (p, n, K, sg) in ((6, 30, 1, 0.6), (10, 40, 2, 0.6), (20, 100, 3, 0.6), (10, 40, 2, 0.2))
    rng = MersenneTwister(p + n + K)
    y, X = simulate(rng, p, n, K, 0, sg; shared_design = true)
    d = RemlData(y, X, K)
    th0 = usual_start(d); r = length(th0) - 1; s = sqrt(n / (n - 1))
    short = vcat(th0[1:r] .* s, th0[r + 1] + log(s))
    g = similar(short); fs = fg(short, g, d)
    fits = [lbfgs(poor_start(rng, d), d; g_tol = 1e-8) for _ in 1:6]
    @printf("p=%d n=%d K=%d sg=%.1f  max|g| at shortcut %.1e  best L-BFGS minus shortcut %.2e\n",
            p, n, K, sg, maximum(abs, g), minimum(x.f for x in fits) - fs)
end

println("== 3. steps by curvature, design differs across traits (q = 4, n = 200)")
println("p K signal start | method steps tries status f-minus-best predicted-gain ms")
kinds = (:ai, :aihalf, :expected)
warm = RemlData(simulate(MersenneTwister(1), 8, 20, 2, 4, 0.6)..., 2)
for k in kinds
    newton(usual_start(warm), warm, k)
end
lbfgs(usual_start(warm), warm)
for p in (20, 50, 100), K in (1, 3), sg in (0.6, 0.2)
    rng = MersenneTwister(1000p + 10K + round(Int, 10sg))
    y, X = simulate(rng, p, 200, K, 4, sg); d = RemlData(y, X, K)
    for (nm, th0) in (("usual", usual_start(d)), ("poor", poor_start(rng, d)))
        rs = Any[]
        for k in kinds
            t = @elapsed z = newton(th0, d, k); push!(rs, (String(k), z, t))
        end
        t = @elapsed z = lbfgs(th0, d); push!(rs, ("lbfgs", z, t))
        best = minimum(x[2].f for x in rs)
        for (k, z, t) in rs
            @printf("%3d %d %.1f %-5s | %-8s %4d %4d %-13s %9.2e %9.2e %8.1f\n",
                    p, K, sg, nm, k, z.steps, z.tries, z.status, z.f - best,
                    predicted_gain(z.theta, d), 1000t)
        end
    end
end
