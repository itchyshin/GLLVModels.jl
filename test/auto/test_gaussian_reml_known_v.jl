# `reml = true` for a known sampling covariance V (`_fit_gaussian_known_v` and
# `_fit_gaussian_known_v_latent`), against gllvmTMB's REML fits, DRModels.jl, closed forms and
# dense formulas that share no code with src/.
# Standalone, in an environment with the test dependencies:
#   julia --project=<env> test/auto/test_gaussian_reml_known_v.jl
using Test, GLLVModels, LinearAlgebra
using ForwardDiff, JSON3, StableRNGs, Statistics
using Logging: with_logger, NullLogger

isdefined(@__MODULE__, :REMLGeneralDense) ||
    include(joinpath(@__DIR__, "..", "gaussian_reml_dense.jl"))

const _KV = GLLVModels
const _KVD = REMLGeneralDense
const _KV_RIDGE = 1e-8            # REML adds this share of each sampling variance to V
const _KV_ALGORITHMS = (:ai_reml, :lbfgs)

_kv_quiet(f) = with_logger(f, NullLogger())
_kv_fit(y, X, V; kw...) =
    _kv_quiet(() -> _KV._fit_gaussian_known_v(y, X, V, meta_V(V); reml = true, kw...))
_kv_latent(y, X, tr, un, V; kw...) =
    _kv_quiet(() -> _KV._fit_gaussian_known_v_latent(y, X, tr, un, V, meta_V(V); reml = true, kw...))

# Minus the dense restricted log-likelihood with residual variance s2 (ridge included).
function _kv_dense(s2, y, X, V)
    W = V + _KV_RIDGE * Diagonal(diag(V)) + s2 * I
    F = cholesky(Symmetric(W))
    G = cholesky(Symmetric(X' * (F \ X)))
    β = G \ (X' * (F \ y))
    r = y - X * β
    N, q = size(X)
    return ((N - q) * log(2π) + logdet(F) + logdet(G) + dot(r, F \ r)) / 2
end
function _kv_gls(s2, y, X, V)
    W = Symmetric(V + _KV_RIDGE * Diagonal(diag(V)) + s2 * I)
    C = inv(Symmetric(X' * (W \ X)))
    return C * (X' * (W \ y)), C
end

# The same for a diagonal V, in plain sums, so that a fine grid of s2 is cheap.
function _kv_diag(s2, y, X, v)
    w = 1 ./ ((1 + _KV_RIDGE) .* v .+ s2)
    G = cholesky(Symmetric(X' * (w .* X)))
    β = G \ (X' * (w .* y))
    r = y - X * β
    N, q = size(X)
    return ((N - q) * log(2π) - sum(log, w) + logdet(G) + sum(w .* r .^ 2)) / 2
end
const _KV_GRID = vcat(0.0, exp.(range(log(1e-10), log(1e8); length = 4000)))

# Blocks of correlated sampling errors, one block per study.
function _kv_block_V(un, v; rho = 0.5)
    V = [un[i] == un[j] ? rho * sqrt(v[i] * v[j]) : 0.0 for i in eachindex(un), j in eachindex(un)]
    V[diagind(V)] .= v
    return V
end

# One row per study and trait, traits fastest.
function _kv_sim(rng; T, U, d = 0, unique = false, rho = 0.0, sigma = 0.0, vlo = 0.05, vhi = 0.25)
    tr, un = repeat(1:T, U), repeat(1:U; inner = T)
    v = vlo .+ (vhi - vlo) .* rand(rng, T * U)
    V = _kv_block_V(un, v; rho)
    X = [Float64(tr[i] == t) for i in eachindex(tr), t in 1:T]
    u = zeros(T * U)
    if d > 0
        u += vec(0.7 .* randn(rng, T, d) * randn(rng, d, U))
        unique && (u += vec(sqrt.(0.1 .+ 0.3 .* rand(rng, T)) .* randn(rng, T, U)))
    end
    y = X * randn(rng, T) + u + cholesky(Symmetric(V)).L * randn(rng, T * U) +
        sigma .* randn(rng, T * U)
    return (; y, X, V, tr, un)
end

# Dense design of the latent model: the fixed σ² goes with V into the known part.
function _kv_latent_design(y, X, tr, un, V, d, unique, s2_fixed)
    T = maximum(tr)
    W = [Float64(tr[i] == t) for t in 1:T, i in eachindex(y)]
    terms = [_KVD.term("loadings", un, W; K = d)]
    unique && push!(terms, _KVD.term("psi", un, W; shape = :diag))
    fixed = s2_fixed !== nothing
    known = V + _KV_RIDGE * Diagonal(diag(V)) + (fixed ? s2_fixed : 0.0) * I
    return _KVD.design(y, X, terms; known = Matrix(known), resid = fill(fixed ? 0 : 1, length(y)))
end

# gllvmTMB and DRModels report standard errors of β that add the uncertainty of the variance
# parameters θ: C + J cov(θ) J', with C the GLS covariance and J the derivative of β̂(θ). The
# fitters here report C alone (generalised least squares at the estimated variances).
function _kv_joint_se(V_of, y, X, θ, H)
    function β(u)
        F = cholesky(Symmetric(V_of(u)))
        return (X' * (F \ X)) \ (X' * (F \ y))
    end
    F = cholesky(Symmetric(V_of(θ)))
    C = inv(Symmetric(X' * (F \ X)))
    J = ForwardDiff.jacobian(β, θ)
    return sqrt.(diag(C + J * (Symmetric(H) \ J')))
end

# Value, gradient and standard errors of ΛΛ' + Ψ at a fit, from the dense code. A variance at
# zero is held there, as the fitter says it does.
function _kv_dense_latent(f, y, X, tr, un, V, d, unique)
    T = maximum(tr)
    D = _kv_latent_design(y, X, tr, un, V, d, unique, f.sigma_estimated ? nothing : f.sigma2)
    θ = _KVD.pack(f.Lambda[:, 1:d])
    unique && append!(θ, sqrt.(f.psi))
    f.sigma_estimated && push!(θ, log(f.sigma2) / 2)
    free = [i for i in eachindex(θ) if !(unique && i > length(θ) - f.sigma_estimated - T &&
        i <= length(θ) - f.sigma_estimated && θ[i] == 0)]
    full(u) = (z = convert(Vector{eltype(u)}, θ); z[free] = u; z)
    value = _KVD.value(θ, D)
    g = ForwardDiff.gradient(u -> _KVD.value(full(u), D), θ[free])
    H = ForwardDiff.hessian(u -> _KVD.value(full(u), D), θ[free])
    J = ForwardDiff.jacobian(u -> vec(sum(_KVD.term_S(full(u), D))), θ[free])
    se = reshape(sqrt.(diag(J * (Symmetric(H) \ J'))), T, T)
    se_β = _kv_joint_se(u -> _KVD.covariance(full(u), D), y, X, θ[free], H)
    return (; value, g, H, se, se_β)
end

# Minimum of a smooth function by damped Newton steps with a ForwardDiff Hessian.
function _kv_newton(f, x; iterations = 200)
    fx = f(x)
    for _ in 1:iterations
        g = ForwardDiff.gradient(f, x)
        maximum(abs, g) < 1e-9 && break
        E = eigen(Symmetric(ForwardDiff.hessian(f, x)))
        step = E.vectors * ((E.vectors' * g) ./ max.(abs.(E.values), 1e-6))
        a = 1.0
        while a > 1e-10
            z = x - a * step
            fz = try f(z) catch e; e isa PosDefException ? Inf : rethrow() end
            fz <= fx && (x = z; fx = fz; break)
            a /= 2
        end
        a <= 1e-10 && break
    end
    return x, fx
end

_kv_data(r) = (y = Float64.(r.value), tr = Int.(r.trait), un = Int.(r.study),
    V = reshape(Float64.(r.V), length(r.value), length(r.value)),
    X = hcat([Float64(t == s) for t in Int.(r.trait), s in 1:maximum(r.trait)],
        r.covariate ? Float64.(r.x) : zeros(length(r.x), 0)))

@testset "REML with a known sampling covariance" begin
    @testset "agrees with gllvmTMB's REML fits" begin
        J = JSON3.read(read(joinpath(@__DIR__, "..", "fixtures", "gllvmTMB_reml_known_v.json"), String))
        @test length(J.fits) == 7
        for (name, r) in J.fits, algorithm in _KV_ALGORITHMS
            (; y, X, V, tr, un) = _kv_data(r)
            T, d = maximum(tr), r.d
            @testset "$name, $algorithm" begin
                if d == 0
                    f = _kv_fit(y, X, V; algorithm)
                    @test f.sigma2 ≈ r.sigma_eps^2 rtol = 1e-5
                    @test f.se_sigma2 ≈ r.se_sigma2 rtol = 1e-4
                    @test f.se_log_sigma ≈ f.se_sigma2 / (2 * f.sigma2)
                else
                    f = _kv_latent(y, X, tr, un, V; d, unique = r.unique, algorithm)
                    S = reshape(Float64.(r.LLt), T, T)
                    r.unique && (S += Diagonal(Float64.(r.psi)))
                    @test f.sigma_estimated == r.sigma_estimated
                    # gllvmTMB fixes σ at the same value where it does not estimate it.
                    @test f.sigma2 ≈ r.sigma_eps^2 rtol = 1e-4
                    @test f.LLt + Diagonal(f.psi) ≈ S atol = 1e-4
                    @test f.LLt ≈ reshape(Float64.(r.LLt), T, T) atol = 1e-3
                    @test f.se_LLt_psi ≈ reshape(Float64.(r.se_total), T, T) rtol = 1e-3
                end
                @test f.status === :interior && f.converged && f.reml
                @test f.algorithm === algorithm && !f.fallback_used
                @test f.loglik ≈ r.logLik atol = 1e-6
                @test f.beta ≈ Float64.(r.beta) atol = 1e-5
                # Smaller than gllvmTMB's, which adds the uncertainty of the variances; the
                # next testset rebuilds gllvmTMB's number from dense formulas.
                @test all(f.se_beta .<= Float64.(r.se_beta) .* (1 + 1e-4))
            end
        end

        @testset "dense value, gradient and standard errors at these fits: $name" for (name, r) in J.fits
            (; y, X, V, tr, un) = _kv_data(r)
            if r.d == 0
                f = _kv_fit(y, X, V)
                obj(s2) = _kv_dense(s2, y, X, V)
                @test f.loglik ≈ -obj(f.sigma2) atol = 1e-9
                @test abs(ForwardDiff.derivative(obj, f.sigma2)) < 1e-5
                h = ForwardDiff.derivative(s -> ForwardDiff.derivative(obj, s), f.sigma2)
                @test f.se_sigma2 ≈ sqrt(1 / h) rtol = 1e-6
                β, C = _kv_gls(f.sigma2, y, X, V)
                @test f.beta ≈ β rtol = 1e-9
                @test f.se_beta ≈ sqrt.(diag(C)) rtol = 1e-9
                joint = _kv_joint_se(u -> V + _KV_RIDGE * Diagonal(diag(V)) + u[1] * I, y, X, [f.sigma2], fill(h, 1, 1))
                @test joint ≈ Float64.(r.se_beta) rtol = 1e-4
            else
                f = _kv_latent(y, X, tr, un, V; d = r.d, unique = r.unique)
                o = _kv_dense_latent(f, y, X, tr, un, V, r.d, r.unique)
                @test f.loglik ≈ -o.value atol = 1e-8
                @test maximum(abs, o.g) < 1e-3
                @test f.se_LLt_psi ≈ o.se rtol = 1e-4
                @test o.se_β ≈ Float64.(r.se_beta) rtol = 1e-4
            end
        end
    end

    @testset "equal sampling variances: the closed form" begin
        atzero = 0
        failed = Any[]                  # L-BFGS only, the known fault of the next testset
        for seed in 1:25, q in (1, 2), v in (0.2, 1.5), algorithm in _KV_ALGORITHMS
            rng = StableRNG(seed)
            N = 30
            X = q == 1 ? ones(N, 1) : [ones(N) randn(rng, N)]
            y = X * fill(0.5, q) + sqrt(v + 0.6) .* randn(rng, N)
            β = X \ y
            rss = sum(abs2, y - X * β)
            total = max(rss / (N - q), v * (1 + _KV_RIDGE))
            s2 = total - v * (1 + _KV_RIDGE)
            se = total * sqrt(2 / (N - q))
            f = _kv_fit(y, X, Matrix(v * I, N, N); algorithm)
            if algorithm === :lbfgs && f.status === :failed
                push!(failed, (seed, q, v, abs(f.sigma2 - s2) / se, f.converged))
                continue
            end
            atzero += f.status === :boundary
            # The fitter accepts an answer whose restricted likelihood is within 1e-9 of the
            # maximum, which is 4.5e-5 standard errors. AI-REML stops much nearer.
            @test abs(f.sigma2 - s2) <= (algorithm === :ai_reml ? 1e-6 : 5e-5) * se
            tol = algorithm === :ai_reml ? 1e-6 : 2e-4
            @test f.status === (s2 > 0 ? :interior : :boundary)
            @test f.beta ≈ β rtol = 1e-10
            @test f.se_beta ≈ sqrt.(total .* diag(inv(X' * X))) rtol = tol
            @test f.loglik ≈ -((N - q) * log(2π * total) + logdet(X' * X) + rss / total) / 2 atol = 1e-8
            s2 > 0 && @test f.se_sigma2 ≈ se rtol = tol
        end
        @test atzero >= 10
        # On a flat likelihood L-BFGS used to stop a little short and call the fit :failed.
        @test isempty(failed)
    end

    @testset "very different sampling variances: against a fine grid" begin
        # A few precise studies agree, and imprecise ones sit far out on both sides.
        function design(seed)
            rng = StableRNG(seed)
            m, l = rand(rng, 2:8), rand(rng, 2:8)
            v = vcat(10.0 .^ (-4 .+ rand(rng, m)), 10.0 .^ (rand(rng, (0.0, 1.0, 2.0)) .+ rand(rng, l)))
            X = isodd(seed) ? ones(m + l, 1) : [ones(m + l) randn(rng, m + l)]
            y = sqrt.(v) .* randn(rng, m + l)
            a = rand(rng, (2.0, 3.0, 4.0, 6.0))
            y[(m + 1):end] .+= a .* sqrt.(v[(m + 1):end]) .* rand(rng, (-1, 1), l)
            y[1:m] .*= rand(rng, (0.5, 1.0, 2.0, 4.0))
            return y, X, v
        end
        worse = Any[]
        failed = Any[]                   # L-BFGS only, see the report below
        several = 0                      # data sets with two or more local maxima on the grid
        atzero = 0
        for seed in [1:400; 633; 713]
            y, X, v = design(seed)
            vals = [_kv_diag(s2, y, X, v) for s2 in _KV_GRID]
            n = length(vals)
            several += count(i -> (i == 1 || vals[i] < vals[i - 1] - 1e-9) &&
                (i == n || vals[i] < vals[i + 1] - 1e-9), 1:n) >= 2
            best = minimum(vals)
            for algorithm in _KV_ALGORITHMS
                f = _kv_fit(y, X, Matrix(Diagonal(v)); algorithm)
                abs(f.loglik + _kv_diag(f.sigma2, y, X, v)) <= 1e-7 ||
                    push!(worse, (seed, algorithm, :value))
                if algorithm === :lbfgs && f.status === :failed
                    push!(failed, (seed, -f.loglik - best, f.converged))
                    continue
                end
                atzero += f.status === :boundary
                f.status in (:interior, :boundary) || push!(worse, (seed, algorithm, f.status))
                -f.loglik <= best + 1e-6 || push!(worse, (seed, algorithm, -f.loglik - best))
            end
        end
        @test several >= 200
        @test atzero >= 20
        @test worse == Any[]
        @test isempty(failed)
    end

    @testset "no heterogeneity: the fixed-effect meta-analysis" begin
        for seed in 1:10, algorithm in _KV_ALGORITHMS
            rng = StableRNG(seed)
            U, T = 12, 2
            un = repeat(1:U; inner = T)
            V = _kv_block_V(un, 0.5 .+ rand(rng, T * U))
            X = [ones(T * U) randn(rng, T * U)]
            y = X * [0.4, -0.2] + 0.1 .* (cholesky(Symmetric(V)).L * randn(rng, T * U))
            f = @test_logs (:warn, r"variance at zero: sigma2") match_mode = :any begin
                _KV._fit_gaussian_known_v(y, X, V, meta_V(V); reml = true, algorithm)
            end
            β, C = _kv_gls(0.0, y, X, V)
            @test f.status === :boundary && !f.converged
            @test f.sigma2 === 0.0
            @test isnan(f.se_sigma2) && isnan(f.se_log_sigma)
            @test f.beta ≈ β rtol = 1e-10
            @test f.se_beta ≈ sqrt.(diag(C)) rtol = 1e-10
            @test f.loglik ≈ -_kv_dense(0.0, y, X, V) atol = 1e-9
        end
    end

    @testset "one very precise study inside a block" begin
        for seed in 1:20, precise in (1e-6, 1e-12), algorithm in _KV_ALGORITHMS
            rng = StableRNG(seed)
            U, T = 10, 3
            un = repeat(1:U; inner = T)
            v = 0.1 .+ rand(rng, T * U)
            v[5] = precise
            V = _kv_block_V(un, v; rho = 0.6)
            X = ones(T * U, 1)
            y = 0.3 .+ 0.8 .* randn(rng, T * U) + cholesky(Symmetric(V)).L * randn(rng, T * U)
            f = _kv_fit(y, X, V; algorithm)
            @test f.status in (:interior, :boundary)
            @test f.loglik ≈ -_kv_dense(f.sigma2, y, X, V) atol = 1e-7
            @test -f.loglik <= minimum(_kv_dense(s2, y, X, V) for s2 in _KV_GRID[1:20:end]) + 1e-6
            β, C = _kv_gls(f.sigma2, y, X, V)
            @test f.beta ≈ β rtol = 1e-7
            @test f.se_beta ≈ sqrt.(diag(C)) rtol = 1e-7
        end
    end

    @testset "sampling variances of 1e4 to 1e6" begin
        atzero = 0
        for seed in 1:40, algorithm in _KV_ALGORITHMS
            rng = StableRNG(seed)
            N = 25
            v = 10.0 .^ (4 .+ 2 .* rand(rng, N))
            X = [ones(N) randn(rng, N)]
            τ = rand(rng, (0.0, 100.0, 1000.0))
            y = X * [500.0, 100.0] + τ .* randn(rng, N) + sqrt.(v) .* randn(rng, N)
            f = _kv_fit(y, X, Matrix(Diagonal(v)); algorithm)
            atzero += f.status === :boundary
            @test f.status in (:interior, :boundary)
            f.status === :boundary && @test f.sigma2 === 0.0
            grid = 1e4 .* _KV_GRID[1:4:end]
            @test -f.loglik <= minimum(_kv_diag(s2, y, X, v) for s2 in grid) + 1e-6
            @test f.loglik ≈ -_kv_diag(f.sigma2, y, X, v) atol = 1e-7
        end
        @test atzero >= 10
    end

    @testset "units" begin
        for seed in 1:10, c in (1e-6, 1e3), algorithm in _KV_ALGORITHMS
            (; y, X, V, tr, un) = _kv_sim(StableRNG(seed); T = 3, U = 20, rho = 0.4, sigma = 0.5,
                vlo = 0.5, vhi = 1.5)
            a = _kv_fit(y, X, V; algorithm)
            b = _kv_fit(c .* y, X, c^2 .* V; algorithm)
            @test b.status === a.status
            @test b.beta ≈ c .* a.beta rtol = 1e-6
            @test b.se_beta ≈ c .* a.se_beta rtol = 1e-6
            @test b.sigma2 ≈ c^2 * a.sigma2 rtol = 1e-5 atol = 1e-10 * c^2
            @test b.loglik ≈ a.loglik - (length(y) - size(X, 2)) * log(c) atol = 1e-5
        end
        for unique in (true, false), c in (1e-6, 1e3), algorithm in _KV_ALGORITHMS
            (; y, X, V, tr, un) = _kv_sim(StableRNG(3); T = 3, U = 40, d = 1, unique, rho = 0.4,
                sigma = unique ? 0.0 : 0.5, vlo = 0.1, vhi = 0.3)
            a = _kv_latent(y, X, tr, un, V; d = 1, unique, algorithm)
            b = _kv_latent(c .* y, X, tr, un, c^2 .* V; d = 1, unique, algorithm)
            @test b.beta ≈ c .* a.beta rtol = 1e-5
            @test b.LLt + Diagonal(b.psi) ≈ c^2 .* (a.LLt + Diagonal(a.psi)) rtol = 1e-4
            @test b.sigma2 ≈ c^2 * a.sigma2 rtol = 1e-4
            @test b.se_LLt_psi ≈ c^2 .* a.se_LLt_psi rtol = 1e-4
            @test b.loglik ≈ a.loglik - (length(y) - size(X, 2)) * log(c) atol = 1e-4
        end
    end

    @testset "latent model: variances at zero and several maxima" begin
        sim(seed, U, unique) = _kv_sim(StableRNG(seed); T = 4, U, d = 1, unique, rho = 0.3, vlo = 0.1, vhi = 1.5)
        for algorithm in _KV_ALGORITHMS
            (; y, X, V, tr, un) = sim(1, 12, true)
            f = _kv_latent(y, X, tr, un, V; d = 1, unique = true, algorithm)
            @test f.status === :boundary && !f.converged && f.boundary == ["psi[1]"] && f.psi[1] == 0
            (; y, X, V, tr, un) = sim(2, 8, false)
            f = _kv_latent(y, X, tr, un, V; d = 2, unique = false, algorithm)
            @test f.status === :boundary && "sigma2" in f.boundary && f.sigma2 === 0.0
            # From one start the search stops 0.63 and 1.68 below these values, the best of 40 starts.
            for (seed, U, best) in ((15, 8, -47.0952405), (211, 12, -70.7663184))
                (; y, X, V, tr, un) = sim(seed, U, true)
                @test _kv_latent(y, X, tr, un, V; d = 1, unique = true, algorithm).loglik ≈ best atol = 1e-5
            end
        end
    end

    @testset "two traits: the defaults are refused" begin
        (; y, X, V, tr, un) = _kv_sim(StableRNG(8); T = 2, U = 30, d = 2, unique = false, rho = 0.5)
        err = try
            _kv_latent(y, X, tr, un, V)
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("d = 2 with unique = false", err.msg)
        # Maximum likelihood still takes the defaults.
        @test _kv_quiet(() -> _KV._fit_gaussian_known_v_latent(y, X, tr, un, V, meta_V(V))).loglik < 0
    end

    @testset "d = T, unique = false: an unrestricted covariance between $T traits" for T in (2, 3)
        nfit = 0
        for seed in 1:6
            (; y, X, V, tr, un) = _kv_sim(StableRNG(seed); T, U = 30, d = T, unique = false, rho = 0.5)
            s2 = (1e-3 * std(y))^2
            known = V + _KV_RIDGE * Diagonal(diag(V)) + s2 * I
            same = un .== un'
            function unpack(u)                  # Σ = L L', L lower triangular, row by row
                L = zeros(eltype(u), T, T)
                k = 0
                for i in 1:T, j in 1:i
                    L[i, j] = u[k += 1]
                end
                return L * L'
            end
            vech = [(i, j) for i in 1:T for j in 1:i]
            sym(s) = [s[findfirst(==((max(i, j), min(i, j))), vech)] for i in 1:T, j in 1:T]
            function value(S)
                W = Symmetric(known + same .* S[tr, tr])
                F = cholesky(W)
                G = cholesky(Symmetric(X' * (F \ X)))
                r = y - X * (G \ (X' * (F \ y)))
                return ((length(y) - T) * log(2π) + logdet(F) + logdet(G) + dot(r, F \ r)) / 2
            end
            start = [i == j ? 0.7 : 0.0 for i in 1:T for j in 1:i]
            u, best = _kv_newton(x -> value(unpack(x)), start)
            S = unpack(u)
            eigmin(Symmetric(S)) > 1e-3 || continue
            nfit += 1
            H = ForwardDiff.hessian(s -> value(sym(s)), [S[i, j] for (i, j) in vech])
            se = sym(sqrt.(diag(inv(Symmetric(H)))))
            for algorithm in _KV_ALGORITHMS
                f = _kv_latent(y, X, tr, un, V; d = T, unique = false, algorithm)
                @test !f.sigma_estimated && f.sigma2 ≈ s2
                @test f.status === :interior
                @test f.psi == zeros(T)
                @test f.loglik ≈ -best atol = 1e-6
                @test f.LLt ≈ S rtol = 1e-5
                @test f.se_LLt_psi ≈ se rtol = 1e-4
            end
        end
        @test nfit >= 3
    end

    @testset "one trait against DRModels.jl" begin
        J = JSON3.read(read(joinpath(@__DIR__, "..", "fixtures", "DRModels_reml_one_trait.json"), String))
        @testset "known relatedness, $name, $algorithm" for (name, r) in J.relmat,
                algorithm in _KV_ALGORITHMS
            y, x, id = Float64.(r.y), Float64.(r.x), Int.(r.id)
            n = maximum(id)
            A = reshape(Float64.(r.A), n, n)
            @test maximum(diag(A)) > 1                    # inbred animals: A is not a correlation
            src = SourceCovariance(A; groups = id, mode = :indep, name = :animal)
            f = _kv_quiet(() -> fit_gaussian_sources(reshape(y, 1, :); sources = [src],
                X = [ones(length(y)) x], reml = true, algorithm))
            for d in (r.auto, r.lbfgs)
                @test f.reml_loglik ≈ d.loglik atol = 1e-6
                @test f.β ≈ Float64.(d.beta) atol = 1e-5
                @test f.sigma_eps ≈ d.sigma rtol = 1e-5
                @test sqrt(f.Σ[1][1, 1]) ≈ d.sd_u rtol = 1e-5
            end
            # β's standard errors: DRModels adds the uncertainty of the variances.
            X = [ones(length(y)) x]
            K = A[id, id]
            V_of(u) = u[1] .* K + u[2] * I
            function value(u)
                F = cholesky(Symmetric(V_of(u)))
                G = cholesky(Symmetric(X' * (F \ X)))
                e = y - X * (G \ (X' * (F \ y)))
                return (logdet(F) + logdet(G) + dot(e, F \ e)) / 2
            end
            θ = [f.Σ[1][1, 1], f.sigma_eps^2]
            F = cholesky(Symmetric(V_of(θ)))
            @test sqrt.(diag(f.vcov_β)) ≈ sqrt.(diag(inv(Symmetric(X' * (F \ X))))) rtol = 1e-8
            joint = _kv_joint_se(V_of, y, X, θ, ForwardDiff.hessian(value, θ))
            @test joint ≈ Float64.(r.auto.se_beta) rtol = 1e-5
        end
        @testset "known sampling variances, $name, $algorithm" for (name, r) in J.meta,
                algorithm in _KV_ALGORITHMS
            y, x, v = Float64.(r.y), Float64.(r.x), Float64.(r.v)
            X = r.covariate ? [ones(length(y)) x] : ones(length(y), 1)
            f = _kv_fit(y, X, Matrix(Diagonal(v)); algorithm)
            # DRModels adds no ridge to v; its effect here is of the order 1e-8.
            @test f.loglik ≈ r.loglik atol = 1e-4
            @test f.beta ≈ Float64.(r.beta) atol = 1e-5
            @test sqrt(f.sigma2) ≈ r.sigma rtol = 1e-4
            V_of(u) = Diagonal((1 + _KV_RIDGE) .* v .+ u[1])
            h = ForwardDiff.hessian(u -> _kv_diag(u[1], y, X, v), [f.sigma2])
            @test f.se_beta ≈ sqrt.(diag(_kv_gls(f.sigma2, y, X, Matrix(Diagonal(v)))[2])) rtol = 1e-9
            @test _kv_joint_se(u -> Matrix(V_of(u)), y, X, [f.sigma2], h) ≈ Float64.(r.se_beta) rtol = 1e-4
        end
    end

    @testset "maximum likelihood is unchanged" begin
        # Computed with the code before REML was added (commit 23436bc271), on the fixture data.
        before = (diag = (-49.129146116511066, -0.16820356799810204, 0.14601909961529982),
            block = (-55.783600085504915, -0.4754870267773564, 0.24034803978811783),
            covariate = (-48.16950397632993, -0.5012157869331251, 0.15980348383521834),
            latent1 = (-155.87907029829918, -0.6603903552830412, 1.4855491785521977),
            latent1_only = (-127.60258345791517, -0.7724664622480264, 0.7877389877113583))
        J = JSON3.read(read(joinpath(@__DIR__, "..", "fixtures", "gllvmTMB_reml_known_v.json"), String))
        for (name, (loglik, β1, S)) in pairs(before)
            r = J.fits[name]
            (; y, X, V, tr, un) = _kv_data(r)
            if r.d == 0
                f = _KV._fit_gaussian_known_v(y, X, V, meta_V(V))
                @test keys(f) == (:beta, :se_beta, :sigma2, :se_log_sigma, :se_sigma2, :loglik,
                    :converged, :marker_type)
                @test f.sigma2 ≈ S rtol = 1e-7
            else
                f = _KV._fit_gaussian_known_v_latent(y, X, tr, un, V, meta_V(V); d = r.d, unique = r.unique)
                @test keys(f) == (:beta, :se_beta, :Lambda, :LLt, :psi, :sigma2, :sigma_estimated,
                    :loglik, :converged, :marker_type)
                @test sum(f.LLt) + sum(f.psi) ≈ S rtol = 1e-6
            end
            @test f.converged
            @test f.loglik ≈ loglik atol = 1e-8
            @test f.beta[1] ≈ β1 rtol = 1e-7
        end
    end

    @testset "arguments" begin
        (; y, X, V, tr, un) = _kv_sim(StableRNG(1); T = 2, U = 10)
        @test_throws ArgumentError _KV._fit_gaussian_known_v(y, X, V, meta_V(V); algorithm = :lbfgs)
        @test_throws ArgumentError _KV._fit_gaussian_known_v(y, X, V, meta_V(V); reml = true,
            algorithm = :newton)
        @test_throws ArgumentError _KV._fit_gaussian_known_v_latent(y, X, tr, un, V, meta_V(V);
            algorithm = :ai_reml)
        @test_throws ArgumentError _KV._fit_gaussian_known_v_latent(y, X, tr, un, V, meta_V(V);
            reml = true, algorithm = :newton)
    end
end
