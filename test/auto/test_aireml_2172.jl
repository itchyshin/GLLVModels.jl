# AI-REML search for the Gaussian REML fit (issue #2172).
# Standalone: julia --project=. test/auto/test_aireml_2172.jl [G1 .. G6]
using Test, GLLVModels, LinearAlgebra, Random, Logging
using ForwardDiff
const _AI = GLLVModels

module AIREML2172
using GLLVModels, LinearAlgebra, Random, ForwardDiff
const GM = GLLVModels

function simulate(rng, p, n, K, q; sd = 0.6)
    X = randn(rng, p, n, q)
    q > 0 && (X[:, :, 1] .= 1.0)
    y = sd .* randn(rng, p, K) * randn(rng, K, n) .+ randn(rng, p, n)
    for j in 1:q
        y .+= 0.3 * randn(rng) .* X[:, :, j]
    end
    return y, X
end
problem(y, X, K) = GM._AIREMLProblem(y, GM._pack_reml_design(X, Float64), K, size(X, 3))

# Dense references on the stacked np-vector, straight from the textbook definitions.
function dense(θ, y, X, K)
    p, n, q = size(X)
    r = length(θ) - 1
    Σ(t) = (L = GM.unpack_lambda(t[1:r], p, K); L * L' + exp(2t[r + 1]) * I)
    J = ForwardDiff.jacobian(t -> vec(Matrix(Σ(t))), θ)
    Vi = inv(Symmetric(kron(Matrix(1.0I, n, n), Matrix(Σ(θ)))))
    Xs = reshape(X, p * n, q)
    P = q > 0 ? Vi - Vi * Xs * inv(Symmetric(Xs' * Vi * Xs)) * Xs' * Vi : Matrix(Vi)
    dV = [kron(Matrix(1.0I, n, n), reshape(J[:, i], p, p)) for i in 1:(r + 1)]
    Py = P * vec(y)
    ai(Q) = [0.5 * dot(dV[i] * Py, Q * (dV[j] * Py)) for i in 1:(r + 1), j in 1:(r + 1)]
    ex(Q) = [0.5 * dot((Q * dV[i])', Q * dV[j]) for i in 1:(r + 1), j in 1:(r + 1)]
    return (; AI = ai(P), E = ex(P), AI_no_projection = ai(Matrix(Vi)),
            E_no_projection = ex(Matrix(Vi)), AI_wrong_sign = ai(2 .* Vi .- P))
end
function dense_nll(θ, y, X, K)
    p, n, q = size(X)
    L = GM.unpack_lambda(θ[1:(end - 1)], p, K)
    c = cholesky(Symmetric(L * L' + exp(2θ[end]) * I))
    M = zeros(eltype(θ), q, q)
    v = zeros(eltype(θ), q)
    f = (n * p - q) * log(2π) + n * logdet(c)
    for i in 1:n
        SX = c \ X[:, i, :]
        M += X[:, i, :]' * SX
        v += SX' * y[:, i]
        f += dot(y[:, i], c \ y[:, i])
    end
    q == 0 && return f / 2
    cM = cholesky(Symmetric(M))
    return (f + logdet(cM) - dot(v, cM \ v)) / 2
end
relerr(A, B) = norm(A - B) / norm(B)

# A deliberately moved start, unit residual scale; returns what the internal driver returns.
function from_start(y, X, K, θ0; kw...)
    return GM._aireml_fit(y, X, GM._pack_reml_design(X, Float64), K, θ0;
        g_tol = 1e-8, iterations = 1000, kw...)
end
moved(rng, m, by) = vcat(GM.pack_lambda(m.Λ), log(m.σ_eps)) .+
                    by .* randn(rng, GM.rr_theta_len(size(m.Λ)...) + 1)
end # module

const _T = AIREML2172

function _g1()
    @testset "G1 AI and expected information match dense formulas" begin
        for K in 1:3, q in (0, 3)
            rng = MersenneTwister(10K + q)
            y, X = _T.simulate(rng, 6, 10, K, q)
            θ = 0.4 .* randn(rng, _AI.rr_theta_len(6, K) + 1)
            d = _T.problem(y, X, K)
            st = _AI._aireml_state(θ, d)
            inf = _AI._aireml_information(st, d)
            ref = _T.dense(θ, y, X, K)
            @test _T.relerr(inf.AI, ref.AI) <= 1e-8
            @test _T.relerr(_AI._aireml_expected(st, inf.H, d), ref.E) <= 1e-8
            g = ForwardDiff.gradient(t -> _T.dense_nll(t, y, X, K), θ)
            @test _T.relerr(inf.g, g) <= 1e-8
            if q > 0        # the comparison must be able to fail
                @test _T.relerr(ref.AI_no_projection, ref.AI) > 1e-4
                @test _T.relerr(ref.E_no_projection, ref.E) > 1e-4
                @test _T.relerr(ref.AI_wrong_sign, ref.AI) > 1e-4
            end
        end
    end
end

function _g2()
    @testset "G2 observed information = 2 AI - E + T" begin
        for K in 1:3, q in (0, 3)
            rng = MersenneTwister(100 + 10K + q)
            y, X = _T.simulate(rng, 6, 10, K, q)
            θ = 0.4 .* randn(rng, _AI.rr_theta_len(6, K) + 1)
            d = _T.problem(y, X, K)
            st = _AI._aireml_state(θ, d)
            inf = _AI._aireml_information(st, d)
            E = _AI._aireml_expected(st, inf.H, d)
            H = ForwardDiff.hessian(t -> _T.dense_nll(t, y, X, K), θ)
            @test st.f ≈ _T.dense_nll(θ, y, X, K) rtol = 1e-12
            @test _T.relerr(2inf.AI - E + 2inf.halfT, H) <= 1e-6
            @test _T.relerr(2inf.AI - E - 2inf.halfT, H) > 1e-4      # sign fault
            @test _T.relerr(2inf.AI - E + 4inf.halfT, H) > 1e-4      # T counted twice
            q > 0 && @test _T.relerr(2 * _T.dense(θ, y, X, K).AI_no_projection - E + 2inf.halfT, H) > 1e-4
        end
    end
end

function _g3()
    @testset "G3 same answer as L-BFGS, without its help" begin
        for (p, K, sd) in ((8, 1, 0.6), (12, 2, 0.6), (20, 3, 0.6), (20, 2, 0.3)), seed in 1:3
            rng = MersenneTwister(1000seed + 10p + K)
            y, X = _T.simulate(rng, p, 100, K, 4; sd = sd)
            ref = fit_gaussian_reml(y, X; K = K, algorithm = :lbfgs, g_tol = 1e-8, iterations = 2000)
            m = fit_gaussian_reml(y, X; K = K, algorithm = :ai_reml)
            @test m.algorithm === :ai_reml && !m.fallback_used && m.converged
            @test m.iterations >= 1
            @test m.reml_loglik >= ref.reml_loglik - 1e-6
            d = _T.problem(y, X, K)
            st = _AI._aireml_state(vcat(_AI.pack_lambda(m.Λ), log(m.σ_eps)), d)
            inf = _AI._aireml_information(st, d)
            @test dot(inf.g, _AI._aireml_expected(st, inf.H, d) \ inf.g) / 2 <= 2e-9
            @test m.Λ * m.Λ' ≈ ref.Λ * ref.Λ' rtol = 1e-3
            @test m.σ_eps ≈ ref.σ_eps rtol = 1e-4
            @test m.β ≈ ref.β rtol = 1e-3
            @test m.reml_loglik ≈ gaussian_reml_loglik(y, X, m.Λ, m.σ_eps) rtol = 1e-10
            a = _T.from_start(y, X, K, _T.moved(rng, ref, 0.2))
            @test !a.fallback_used && a.converged && a.steps >= 2
            @test -a.f >= ref.reml_loglik - 1e-6
        end
    end
end

function _g4()
    @testset "G4 closed form for a common site design" begin
        for (p, n, K, r) in ((6, 30, 1, 1), (8, 40, 2, 1), (6, 40, 2, 3))
            rng = MersenneTwister(p + n + K + r)
            Z = hcat(ones(n), randn(rng, n, r - 1))
            X = zeros(p, n, p * r)
            for t in 1:p, j in 1:r
                X[t, :, (t - 1) * r + j] .= Z[:, j]
            end
            y = 0.6 .* randn(rng, p, K) * randn(rng, K, n) .+ randn(rng, p, n) .+ 2.0
            m = fit_gaussian_reml(y, X; K = K, algorithm = :ai_reml)
            @test m.algorithm === :closed_form && m.iterations == 0 && m.converged
            best = maximum(-_T.from_start(y, X, K, _T.moved(rng, m, 0.3); closed_form = false).f
                           for _ in 1:5)
            @test m.reml_loglik ≈ best atol = 1e-6
            a = _T.from_start(y, X, K, _T.moved(rng, m, 0.2); closed_form = false)
            @test a.algorithm === :ai_reml && !a.fallback_used
            # per-trait bases that span the same space still qualify
            X2 = copy(X)
            X2[2, :, r + 1] .*= -3.0
            @test _AI._common_site_design_rank(X2) == r
        end
        # Nearly a common design: the span check accepts it, the gradient check must not.
        rng = MersenneTwister(8)
        p, n = 6, 40
        X = zeros(p, n, 2p)
        z = randn(rng, n)
        for t in 1:p
            X[t, :, 2t - 1] .= 1.0
            X[t, :, 2t] .= z
        end
        e = randn(rng, n)
        X[3, :, 6] .= (0.5e-10 * sqrt(n) / norm(e)) .* e      # half the span tolerance
        y = 0.6 .* randn(rng, p, 1) * randn(rng, 1, n) .+ randn(rng, p, n) .+ [t == 3 for t in 1:p] .* z'
        @test _AI._common_site_design_rank(X) == 2
        m = fit_gaussian_reml(y, X; K = 1, algorithm = :ai_reml)
        @test m.algorithm !== :closed_form
        rng = MersenneTwister(9)
        p, n = 5, 20
        X = zeros(p, n, p)
        for t in 1:p
            X[t, :, t] .= 1.0
        end
        shared = cat(X, randn(rng, p, n, 1); dims = 3)       # one slope shared by the traits
        differs = copy(X)
        differs[3, :, 3] .= randn(rng, n)                    # one trait has another covariate
        for Xno in (shared, differs, X[:, :, 1:4])
            @test _AI._common_site_design_rank(Xno) == 0
            m = fit_gaussian_reml(randn(rng, p, n), Xno; K = 1, algorithm = :ai_reml)
            @test m.algorithm !== :closed_form
        end
    end
end

function _g5()
    @testset "G5 hard cases never give a false converged" begin
        rng = MersenneTwister(5)
        y, X = _T.simulate(rng, 8, 120, 2, 3)
        ref = fit_gaussian_reml(y, X; K = 2, algorithm = :ai_reml)
        θ̂ = vcat(_AI.pack_lambda(ref.Λ), log(ref.σ_eps))
        @testset "zero loading column that is not the maximum" begin
            for col in 1:2
                L = copy(ref.Λ)
                L[:, col] .= 0.0
                a = _T.from_start(y, X, 2, vcat(_AI.pack_lambda(L), log(ref.σ_eps)))
                @test a.converged && !a.fallback_used
                @test -a.f ≈ ref.reml_loglik atol = 1e-6
            end
            a = _T.from_start(y, X, 2, vcat(zeros(length(θ̂) - 1), 0.0))
            @test -a.f ≈ ref.reml_loglik atol = 1e-6
        end
        @testset "zero loading column at an exact tie is the maximum" begin
            # tr(G_Σ) = 0 at a stationary point, so a zero column is optimal only when the
            # residual covariance is exactly proportional to I.
            p, n = 4, 40
            Xc = zeros(p, n, p)
            for t in 1:p
                Xc[t, :, t] .= 1.0
            end
            yc = sqrt(n - 1) .* Matrix(Matrix(qr(hcat(ones(n), randn(rng, n, p))).Q)[:, 2:(p + 1)]')
            a = _T.from_start(yc, Xc, 1, zeros(p + 1); closed_form = false)
            @test a.converged && !a.fallback_used && iszero(a.θ[1:p])
            up = maximum(gaussian_reml_loglik(yc, Xc, 0.3 .* randn(rng, p, 1), 1.0) for _ in 1:50)
            @test up < -a.f
        end
        @testset "saddle with full-rank loadings" begin
            # PPCA stationary points built on eigenvectors other than the top K.
            p, n = 6, 60
            Xc = zeros(p, n, p)
            for t in 1:p
                Xc[t, :, t] .= 1.0
            end
            for keep in ([2, 3], [1, 3], [2, 4]), seed in 1:3
                r2 = MersenneTwister(70 + seed)
                yc = randn(r2, p, 3) * randn(r2, 3, n) .+ 0.5 .* randn(r2, p, n)
                top = fit_gaussian_reml(yc, Xc; K = 2, algorithm = :ai_reml)
                R = yc .- sum(yc; dims = 2) ./ n
                e = eigen(Symmetric(R * R' ./ (n - 1)); sortby = -)
                rest = setdiff(1:p, keep)
                s2 = sum(e.values[rest]) / length(rest)
                keep2 = [k for k in keep if e.values[k] > s2]
                length(keep2) == 2 || continue
                L = e.vectors[:, keep2] .* sqrt.(e.values[keep2] .- s2)'
                θ = vcat(_AI.pack_lambda(_AI._lower_triangular_loadings(L)), log(s2) / 2)
                d = _T.problem(yc, Xc, 2)
                @test norm(_AI._aireml_information(_AI._aireml_state(θ, d), d).g) <= 1e-6
                a = _T.from_start(yc, Xc, 2, θ; closed_form = false)
                @test a.converged
                @test -a.f ≈ top.reml_loglik atol = 1e-6
            end
        end
        @testset "no maximum: honest failure, no exception" begin
            for seed in 1:10, (p, n, q, K) in ((6, 2, 3, 5), (6, 4, 5, 5), (4, 3, 5, 3))
                r2 = MersenneTwister(seed)
                m = fit_gaussian_reml(randn(r2, p, n), randn(r2, p, n, q); K = K, algorithm = :ai_reml)
                @test !m.converged || m.σ_eps > 1e-4
            end
            # The likelihood levels off as σ → 0: a flat end, not a maximum.
            for (seed, n, q) in ((1, 2, 2), (11, 3, 3), (14, 3, 3), (15, 3, 4))
                r2 = MersenneTwister(seed)
                m = fit_gaussian_reml(randn(r2, 2, n), randn(r2, 2, n, q); K = 1, algorithm = :ai_reml)
                @test !m.converged
            end
        end
        @testset "first diagonal loading zero" begin
            y1 = copy(y)
            L = copy(ref.Λ)
            L[1, 1] = 0.0
            a = _T.from_start(y1, X, 2, vcat(_AI.pack_lambda(L), log(ref.σ_eps)))
            @test a.converged
            @test -a.f ≈ ref.reml_loglik atol = 1e-6
        end
        @testset "K larger than the truth, tiny residual SD, units" begin
            m = fit_gaussian_reml(y, X; K = 5, algorithm = :ai_reml)
            l = fit_gaussian_reml(y, X; K = 5, algorithm = :lbfgs, g_tol = 1e-8, iterations = 5000)
            @test !m.converged || m.reml_loglik >= l.reml_loglik - 1e-6
            # At 1e-4 rounding can stop the search short of its own tolerance. It then says so,
            # which depends on the draw and so on the Julia version; the answer is right either way.
            for sd in (1e-2, 1e-4)
                ys = 2.0 .* randn(rng, 8, 2) * randn(rng, 2, 120) .+ sd .* randn(rng, 8, 120)
                m = fit_gaussian_reml(ys, X; K = 2, algorithm = :ai_reml)
                @test isapprox(m.σ_eps, sd; rtol = 0.1)
                sd == 1e-2 && @test m.converged
            end
            for c in (1e-3, 1e3)
                m = fit_gaussian_reml(c .* y, X; K = 2, algorithm = :ai_reml)
                @test m.converged && !m.fallback_used
                @test m.Λ * m.Λ' ≈ c^2 .* (ref.Λ * ref.Λ') rtol = 1e-6
                @test m.reml_loglik ≈ ref.reml_loglik - (8 * 120 - 3) * log(c) rtol = 1e-9
            end
        end
    end
end

function _g6()
    @testset "G6 hand-over and option names" begin
        rng = MersenneTwister(6)
        y, X = _T.simulate(rng, 8, 80, 2, 3)
        ref = fit_gaussian_reml(y, X; K = 2, algorithm = :ai_reml)
        a = _T.from_start(y, X, 2, _T.moved(rng, ref, 0.2); max_steps = 0)
        @test a.fallback_used && a.algorithm === :lbfgs && a.converged
        @test -a.f ≈ ref.reml_loglik atol = 1e-6
        # The fallback must not certify a search that was cut short.
        b = _AI._aireml_fit(y, X, _AI._pack_reml_design(X, Float64), 2, _T.moved(rng, ref, 0.3);
            g_tol = 1e-8, iterations = 1, max_steps = 0)
        @test b.fallback_used && !b.converged
        @test_throws ArgumentError fit_gaussian_reml(y, X; K = 2, algorithm = :newton)
        l = fit_gaussian_reml(y, X; K = 2, algorithm = :lbfgs)
        @test l.algorithm === :lbfgs && !l.fallback_used
    end
end

const _GATES = Dict("G1" => _g1, "G2" => _g2, "G3" => _g3, "G4" => _g4, "G5" => _g5, "G6" => _g6)
if length(ARGS) == 1 && haskey(_GATES, ARGS[1])
    _GATES[ARGS[1]]()                    # a failing top-level testset throws before the next line
    println(ARGS[1], " PASS")
else
    @testset "AI-REML (#2172)" begin
        foreach(k -> _GATES[k](), sort!(collect(keys(_GATES))))
    end
end
