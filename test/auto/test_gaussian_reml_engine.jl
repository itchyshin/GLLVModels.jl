# AI-REML search for the general Gaussian REML model (internal), against dense formulas that
# share no code with src/ and against the L-BFGS reference fit.
# Standalone, in an environment with the test dependencies:
#   julia --project=<env> test/auto/test_gaussian_reml_engine.jl
using Test, GLLVModels, LinearAlgebra
using ForwardDiff, StableRNGs

# Dense side, shared with test_gaussian_reml_general.jl.
isdefined(@__MODULE__, :REMLGeneralDense) ||
    include(joinpath(@__DIR__, "..", "gaussian_reml_dense.jl"))

_re_rel(a, b) = norm(a - b) / max(1.0, norm(b))
# `random_design` with y drawn from the model, half the time with no variance at zero.
function _re_design(seed)
    D, θ, _ = _RGD.random_design(seed)
    rng = StableRNG(seed + 10^6)
    rand(rng) < 0.5 && (θ = _RGD.generic(rng, D))
    return _RGD.redraw(D, θ, rng)
end
_re_S(θ, D) = _RGD.term_S(θ, D)

@testset "general Gaussian AI-REML" begin
    @testset "score, AI, T and Hessian match dense on 120 random designs" begin
        bad = Any[]
        for seed in 1:120
            D, θ, _ = _RGD.random_design(seed)
            M = _rg_model(D)
            pt = _RGP._reml_point(θ, M)
            so = _RGD.second_order(θ, D)
            e = (_re_rel(pt.g, so.score),
                _re_rel(_RGP._reml_average_information(pt.st, M), so.AI),
                _re_rel(_RGP._reml_T(pt.g, pt.dS, M), so.T))
            maximum(e) <= 1e-9 || push!(bad, (seed, e))
            h = _re_rel(_RGP._reml_observed(pt, M), so.hessian)
            h <= 1e-5 || push!(bad, (seed, :hessian, h))
        end
        @test bad == Any[]
        # The dense formulas themselves: the Hessian is the slope of the dense gradient.
        for seed in (3, 11, 40)
            D, θ, _ = _RGD.random_design(seed)
            H = _RGD.second_order(θ, D).hessian
            for p in eachindex(θ)
                e = [1e-5 * (i == p) for i in eachindex(θ)]
                slope = (_RGD.second_order(θ + e, D).score - _RGD.second_order(θ - e, D).score) / 2e-5
                @test slope ≈ H[:, p] rtol = 1e-6 atol = 1e-6
            end
        end
    end

    @testset "sparse factor: AI and T match dense" begin
        for (label, D, θ) in _RGD.sparse_cases()
            @testset "$label" begin
                M = _rg_model(D)
                @test !M.dense
                pt = _RGP._reml_point(θ, M)
                so = _RGD.second_order(θ, D)
                @test _re_rel(_RGP._reml_average_information(pt.st, M), so.AI) <= 1e-9
                @test _re_rel(_RGP._reml_T(pt.g, pt.dS, M), so.T) <= 1e-9
            end
        end
    end

    @testset "120 random designs: finishes alone, at a dense optimum" begin
        n = fallback = higher = 0
        steps = Int[]
        bad = Any[]
        for seed in 2001:2220
            D = _re_design(seed)
            M = _rg_model(D)
            isempty(_RGP._reml_lost(M)) || continue
            n += 1
            n > 120 && break
            θ0 = _RGP._reml_start(M)
            a = _RGP._reml_ai(M, θ0)
            fallback += a.fallback_used
            push!(steps, a.iterations)
            # An SD is zero or it is not: nothing ends almost at zero.
            any(L -> any(x -> 0 < x < 1e-4, svdvals(Matrix(L))), a.inner.v.pt.st.Ls) &&
                push!(bad, (seed, :nearly_zero))
            (a.converged || a.status === :no_maximum) || (push!(bad, (seed, a.status)); continue)
            a.converged || continue
            # A residual held at 1e-4 of the size of y makes the dense inverse less exact.
            tol = any(startswith("residual"), a.edges) ? 1e-5 : 1e-7
            abs(a.value - _RGD.value(a.theta, D)) <= tol * (1 + abs(a.value)) ||
                push!(bad, (seed, :value))
            so = _RGD.second_order(a.theta, D)
            scale = 1 + maximum(abs, so.hessian)
            maximum(abs, so.score) <= 1e-3 * scale || push!(bad, (seed, :score))
            # At zero the slope says nothing: no direction of any S may lower the value.
            for (t, S, G) in zip(D.terms, _re_S(a.theta, D), _RGD.gradient_S(a.theta, D))
                size_ = 1 + maximum(abs, G)
                t.name in a.edges || continue
                low = t.shape === :lower ? (rank(S; rtol = 1e-9) < t.K ? eigmin(Symmetric(G)) : 0.0) :
                      t.shape === :common ? tr(G) :
                      minimum(G[j, j] for j in axes(S, 1) if S[j, j] == 0; init = 0.0)
                low >= -1e-4 * size_ || push!(bad, (seed, :edge, t.name, low))
            end
            higher += a.value > _RGP._reml_lbfgs(M, θ0; iterations = 300).value + 1e-5
        end
        @test n > 100
        @test bad == Any[]
        @test fallback == 0
        # The step uses AI + T; without T, or with half of it, this median is 28 or more.
        @test sort(steps)[length(steps) ÷ 2] <= 23
        # Both searches find a local optimum; neither is always the lower one.
        @test higher <= 6
    end

    @testset "a narrow ridge does not need L-BFGS" begin
        for seed in (269, 781, 1237)
            a = _RGP._reml_ai(_rg_model(_re_design(seed)))
            @test a.converged && !a.fallback_used && a.iterations <= 80
        end
    end

    @testset "a residual at zero does not slow the other parameters" begin
        for seed in (7193, 7281, 7414, 7570)
            D, θ, _ = _RGD.random_design(seed)
            rng = StableRNG(seed + 1)
            rand(rng) < 0.5 && (θ = _RGD.generic(rng, D))
            r = _RGD.resid_range(D)
            θ[r] .= log(10) .* (-3.5 .* rand(rng, length(r)))
            a = _RGP._reml_ai(_rg_model(_RGD.redraw(D, θ, rng)))
            @test a.converged && !a.fallback_used
        end
    end

    @testset "larger designs: the L-BFGS optimum, in few steps" begin
        for (label, D) in _RGD.fit_cases()
            @testset "$label" begin
                M = _rg_model(D)
                a = _RGP._reml_ai(M)
                b = _RGP._reml_lbfgs(M, _RGD.start(D))
                @test a.converged && !a.fallback_used && a.algorithm === :ai_reml
                @test a.iterations <= 30
                @test a.value <= b.value + 1e-6
                @test maximum(abs, _RGD.second_order(a.theta, D).score) <= 1e-3
            end
        end
    end

    @testset "equals fit_gaussian_reml" begin
        rng = StableRNG(5)
        p, n, K = 4, 40, 2
        trait, site = _RGD.layout(p, n)
        Y = randn(rng, p, K) * randn(rng, K, n) .+ 0.7 .* randn(rng, p, n) .+ (1:p)
        X = zeros(p, n, p)
        foreach(t -> X[t, :, t] .= 1, 1:p)
        f = fit_gaussian_reml(Y, X; K = K)
        D = _RGD.design(vec(Y), _RGD.indicators(trait, p),
            [_RGD.term("site", site, _RGD.traitW(trait, p); K = K)])
        a = _RGP._reml_ai(_rg_model(D))
        @test -a.value ≈ f.reml_loglik atol = 1e-7
        @test only(_re_S(a.theta, D)) ≈ f.Λ * f.Λ' rtol = 1e-4
        @test exp(a.theta[end]) ≈ f.σ_eps rtol = 1e-4
    end

    # One random intercept: 20 groups of 5. Balanced, so REML is ANOVA in closed form.
    group = repeat(1:20, inner = 5)
    noise = randn(StableRNG(8), 100)
    within = noise .- [sum(noise[group .== g]) / 5 for g in group]
    between = randn(StableRNG(9), 20)[group]
    between .-= sum(between) / 100
    anova(y) = begin
        m = [sum(y[group .== g]) / 5 for g in 1:20]
        msb = 5 * sum(abs2, m .- sum(m) / 20) / 19
        mse = sum(abs2, y .- m[group]) / 80
        (; between = (msb - mse) / 5, within = mse, msb, mse)
    end
    intercept(y; kw...) = _RGD.design(y, ones(100, 1),
        [_RGD.term("group", group, ones(1, 100); kw...)])

    @testset "closed form: estimates and standard errors" begin
        y = 3.0 .+ 0.8 .* between .+ within
        v = anova(y)
        @test v.between > 0
        for shape in (:lower, :diag, :common)
            M = _rg_model(intercept(y; shape = shape))
            a = _RGP._reml_ai(M)
            @test a.status === :interior && isempty(a.edges)
            @test a.theta[1]^2 ≈ v.between rtol = 1e-6
            @test exp(2a.theta[2]) ≈ v.within rtol = 1e-6
            se = _RGP._reml_se(a, M)
            # MSB and MSE are independent with variances 2MSB²/19 and 2MSE²/80.
            @test se.S[1][1, 1] ≈ sqrt(2v.msb^2 / 19 + 2v.mse^2 / 80) / 5 rtol = 1e-4
            @test se.σ[1] ≈ sqrt(v.mse / 160) rtol = 1e-4
            @test se.β[1] ≈ sqrt(v.msb / 100) rtol = 1e-6
        end
    end

    @testset "a variance estimated at zero is an edge, not ordinary convergence" begin
        y = 3.0 .+ within                                    # equal group means: MSB = 0
        for shape in (:lower, :diag, :common)
            M = _rg_model(intercept(y; shape = shape))
            a = _RGP._reml_ai(M)
            @test a.converged && a.status === :edge && a.edges == ["group"]
            @test a.theta[1] == 0
            @test exp(2a.theta[2]) ≈ sum(abs2, within) / 99 rtol = 1e-6
            se = _RGP._reml_se(a, M)
            @test isnan(se.S[1][1, 1])
            @test se.σ[1] ≈ exp(a.theta[2]) / sqrt(2 * 99) rtol = 1e-4
        end
    end

    @testset "leaves a start of zero when the data say so" begin
        y = 3.0 .+ 0.8 .* between .+ within
        for shape in (:lower, :diag, :common)
            a = _RGP._reml_ai(_rg_model(intercept(y; shape = shape)), [0.0, 0.0])
            @test a.status === :interior && !a.fallback_used
            @test a.theta[1]^2 ≈ anova(y).between rtol = 1e-6
        end
        # A second axis at zero that the data need.
        D = first(x[2] for x in _RGD.fit_cases() if x[1] == "random slopes")
        M = _rg_model(D)
        full = _RGP._reml_ai(M)
        a = _RGP._reml_ai(M, [1.0, 0.0, 0.3, 0.0])
        @test !a.fallback_used
        @test a.value ≈ full.value atol = 1e-7
    end

    @testset "a residual variance of zero, and no maximum at all" begin
        # One row per level with a known C: the likelihood is finite with no residual.
        rng = StableRNG(22)
        C = _RGD.tree_cov(rng, 40) + 0.05I
        y = cholesky(Symmetric(C)).L * randn(rng, 40)
        D = _RGD.design(y, ones(40, 1),
            [_RGD.term("tree", 1:40, ones(1, 40); C = C, shape = :common)])
        a = _RGP._reml_ai(_rg_model(D))
        at_zero = D.y' * (Ci = inv(C); Ci - Ci * ones(40, 40) * Ci / sum(Ci)) * D.y / 39
        @test a.converged && a.status === :edge && a.edges == ["residual"]
        @test a.theta[1]^2 ≈ at_zero rtol = 1e-4
        @test isnan(only(_RGP._reml_se(a, _rg_model(D)).σ))
        # y constant within groups: the likelihood is unbounded as the residual SD goes to 0.
        b = _RGP._reml_ai(_rg_model(intercept(3.0 .+ between)))
        @test b.status === :no_maximum && !b.converged
        @test_throws ArgumentError _RGP._reml_se(b, _rg_model(intercept(3.0 .+ between)))
    end

    @testset "standard errors match the dense Hessian" begin
        for (label, D) in _RGD.fit_cases()
            @testset "$label" begin
                M = _rg_model(D)
                a = _RGP._reml_ai(M)
                a.status === :interior || continue
                se = _RGP._reml_se(a, M)
                Σ = inv(_RGD.second_order(a.theta, D).hessian)
                r = _RGD.resid_range(D)
                @test se.σ ≈ sqrt.(diag(Σ)[r]) .* exp.(a.theta[r]) rtol = 1e-3
                for (k, t) in enumerate(D.terms)
                    p = _RGD.term_range(D, t.name)
                    J = ForwardDiff.jacobian(x -> vec(_re_S(vcat(a.theta[1:(first(p) - 1)], x,
                        a.theta[(last(p) + 1):end]), D)[k]), a.theta[p])
                    want = sqrt.(diag(J * Σ[p, p] * J'))
                    est = want .> 0                          # the others are zero by structure
                    @test vec(se.S[k])[est] ≈ want[est] rtol = 1e-3
                    @test all(isnan, vec(se.S[k])[.!est])
                end
                V = _RGD.covariance(a.theta, D)
                @test se.cov_β ≈ inv(D.X' * (V \ D.X)) rtol = 1e-6
            end
        end
    end

    @testset "units of y, W and C do not change the fit" begin
        D = first(x[2] for x in _RGD.fit_cases() if x[1] == "random slopes")
        a = _RGP._reml_ai(_rg_model(D))
        S = only(_re_S(a.theta, D))
        for (cy, cw) in ((1e6, 1.0), (1e-10, 1.0), (1.0, 1e5), (1e3, 1e-4))
            t = D.terms[1]
            U = Diagonal([1.0, cw])
            E = merge(D, (; y = cy .* D.y, X = D.X * U,
                terms = [merge(t, (; W = U * t.W))]))
            b = _RGP._reml_ai(_rg_model(E))
            @test b.converged && !b.fallback_used
            @test U * only(_re_S(b.theta, E)) * U ./ cy^2 ≈ S rtol = 1e-4
        end
    end

    # Two traits, 40 sites, 3 replicates; trait 2 in units k times as large.
    trait2, site2 = _RGD.layout(2, 40; reps = 3)
    function two_units(k, shape)
        D = _RGD.design(zeros(240), _RGD.indicators(trait2, 2),
            [_RGD.term("site", site2, _RGD.traitW(trait2, 2); shape = shape)]; resid = trait2)
        θ = shape === :diag ? [0.8, 0.8] : [0.8, 0.8, 0.3]
        D = _RGD.redraw(D, [θ; fill(log(0.6), 2)], StableRNG(11))
        return merge(D, (; y = D.y .* ifelse.(trait2 .== 2, k, 1.0)))
    end
    @testset "traits in very different units: no variance is lost" begin
        for shape in (:diag, :lower)
            D = two_units(1.0, shape)
            a = _RGP._reml_ai(_rg_model(D))
            S = only(_re_S(a.theta, D))
            se = _RGP._reml_se(a, _rg_model(D))
            for k in (1e-3, 5e-4, 1e-4, 1e4)
                E = two_units(k, shape)
                U = Diagonal([1.0, k])
                for θ0 in (nothing, [fill(0.1, shape === :diag ? 2 : 3); -1.0; -1.0])
                    b = _RGP._reml_ai(_rg_model(E), θ0)
                    @test b.status === :interior && !b.fallback_used
                    @test b.value - 119 * log(k) ≈ a.value atol = 1e-6
                    @test only(_re_S(b.theta, E)) ≈ U * S * U rtol = 1e-4
                    @test (U \ only(_RGP._reml_se(b, _rg_model(E)).S) / U)[2, 2] ≈
                        only(se.S)[2, 2] rtol = 1e-3
                end
            end
        end
    end

    @testset "traits in very different units: the same optimum" begin
        # In raw units, or from a start built in them, seed 58 ends at a lower maximum.
        for seed in (57, 58, 59)
            rng = StableRNG(seed)
            p = rand(rng, 2:4)
            t, s = _RGD.layout(p, rand(rng, 15:40); reps = 2)
            D = _RGD.design(zeros(length(t)), _RGD.indicators(t, p),
                [_RGD.term("site", s, _RGD.traitW(t, p); K = rand(rng, 1:min(p, 2)))]; resid = t)
            D = _RGD.redraw(D, _RGD.generic(rng, D), rng)
            a = _RGP._reml_ai(_rg_model(D))
            c = 10 .^ (3 .* (0:(p - 1)) ./ (p - 1))
            b = _RGP._reml_ai(_rg_model(merge(D, (; y = D.y .* c[t]))))
            @test b.converged && !b.fallback_used
            @test b.value - sum(log, c[t]) + sum(log, c) ≈ a.value atol = 1e-6
        end
    end

    @testset "a small variance next to a large one is not lost" begin
        # 15 groups of 8 subgroups of 3; everything below the group is 1e-3 of it.
        A = repeat(1:15, inner = 24)
        B = repeat(1:120, inner = 3)
        for seed in 1:4
            rng = StableRNG(seed)
            y = randn(rng, 15)[A] .+ 1e-3 .* (0.8 .* randn(rng, 120)[B] .+ 0.6 .* randn(rng, 360))
            D = _RGD.design(y, ones(360, 1),
                [_RGD.term("A", A, ones(1, 360)), _RGD.term("B", B, ones(1, 360))])
            a = _RGP._reml_ai(_rg_model(D))
            @test a.status === :interior && !a.fallback_used
            @test a.value <= _RGD.value([1.0, 8e-4, log(6e-4)], D) + 1e-6
        end
    end

    @testset "tiny nested variance: standard errors, and no false `:no_maximum`" begin
        A = repeat(1:15, inner = 24)
        B = repeat(1:120, inner = 3)
        for k in (1e-3, 1e-4, 4e-5, 3e-5), seed in 1:3
            rng = StableRNG(seed)
            y = randn(rng, 15)[A] .+ k .* (0.8 .* randn(rng, 120)[B] .+ 0.6 .* randn(rng, 360))
            mean_by(x, g, n) = [sum(x[g .== i]) / n for i in 1:maximum(g)]
            low = y .- mean_by(y, A, 24)[A]                  # exact in y's small part
            b = mean_by(low, B, 3)
            msb = 3 * sum(abs2, b) / 105
            mse = sum(abs2, low .- b[B]) / 240
            M = _rg_model(_RGD.design(y, ones(360, 1),
                [_RGD.term("A", A, ones(1, 360)), _RGD.term("B", B, ones(1, 360))]))
            a = _RGP._reml_ai(M)
            @test a.status === :interior
            a.converged || continue
            @test a.theta[2]^2 ≈ (msb - mse) / 3 rtol = 1e-3
            @test only(_RGP._reml_se(a, M).S[2]) ≈
                sqrt(2msb^2 / 105 + 2mse^2 / 240) / 3 rtol = 2e-2
        end
    end

    # The search alone: `_reml_ai` starts twice, which can hide a search that stops too early.
    alone(D, θ0) = first(_RGP._reml_search(θ0, _rg_model(D), zeros(maximum(D.resid; init = 0))))
    @testset "one search leaves every false optimum by itself" begin
        for shape in (:lower, :diag, :common)
            D = intercept(3.0 .+ 0.8 .* between .+ within; shape = shape)
            v = alone(D, [0.0, 0.0])
            @test v.status === :interior
            @test v.pt.θ[1]^2 ≈ anova(D.y).between rtol = 1e-6
        end
        # One of three loadings at zero is a saddle, not an edge.
        t3, s3 = _RGD.layout(3, 60; reps = 2)
        D = _RGD.design(zeros(360), _RGD.indicators(t3, 3),
            [_RGD.term("site", s3, _RGD.traitW(t3, 3); K = 1)])
        D = _RGD.redraw(D, [0.9, 0.7, -0.6, log(0.6)], StableRNG(5))
        for θ0 in ([0.0, 0.7, -0.6, log(0.6)], [0.9, 0.0, -0.6, log(0.6)])
            v = alone(D, θ0)
            @test v.status === :interior
            @test v.pt.f ≈ _RGP._reml_ai(_rg_model(D)).value atol = 1e-6
        end
        # A residual at its floor next to known variances that are too small.
        rng = StableRNG(6)
        study = repeat(1:20, inner = 3)
        D = _RGD.design(0.7 .* randn(rng, 20)[study] .+ 0.6 .* randn(rng, 60), ones(60, 1),
            [_RGD.term("study", study, ones(1, 60))]; known = fill(0.05, 60))
        v = alone(D, [0.5, _RGP._REML_FLOOR])
        @test v.status === :interior && v.pt.θ[2] > log(0.1)
    end

    @testset "a dependent row of L does not hide a saddle" begin
        # Row 2 is proportional to row 1 and y is moved until every score is zero there. The
        # slope by L[2, 3], which the packed form does not have, is not zero.
        t4, s4 = _RGD.layout(4, 40; reps = 2)
        D = _RGD.design(zeros(320), _RGD.indicators(t4, 4),
            [_RGD.term("site", s4, _RGD.traitW(t4, 4); K = 3)])
        θ = [0.8, 0, 0, 0.7, 0.3, -0.4, 0.7, 0.3, 0.6, log(0.6)]
        Vi = inv(_RGD.covariance(θ, D))
        P = Vi - Vi * D.X * ((D.X' * Vi * D.X) \ (D.X' * Vi))
        dV = [ForwardDiff.derivative(h -> _RGD.covariance(θ .+ h .* (1:10 .== i), D), 0.0)
              for i in 1:10]
        y = _RGD.redraw(D, θ, StableRNG(6)).y
        for _ in 1:30
            F = [y' * P * A * P * y - tr(P * A) for A in dV]
            maximum(abs, F) < 1e-10 && break
            y -= pinv(reduce(vcat, [2 * (P * A * P * y)' for A in dV]); rtol = 1e-10) * F
        end
        D = merge(D, (; y))
        M = _rg_model(D)
        pt = _RGP._reml_point(θ, M)
        @test maximum(abs, pt.g) < 1e-6
        @test _RGP._reml_verdict(pt, M, [0.0]).status === :moved
    end

    @testset "a small residual SD is estimated, not called zero" begin
        # Below about 2e-5 of the largest effect the likelihood cannot be computed (`_reml_state`).
        for k in (9e-4, 5e-4, 1e-4, 3e-5)
            y = 3.0 .+ between .+ k .* within
            v = anova(y)
            M = _rg_model(intercept(y; shape = :common))
            a = _RGP._reml_ai(M)
            @test a.status === :interior && !a.fallback_used
            @test exp(2a.theta[2]) ≈ v.within rtol = 1e-4
            @test only(_RGP._reml_se(a, M).σ) ≈ sqrt(v.mse / 160) rtol = 1e-2
        end
    end

    @testset "a residual that starts at zero is opened when the data need it" begin
        rng = StableRNG(4)
        study = repeat(1:20, inner = 3)
        known = 0.05 .+ 0.1 .* rand(rng, 60)
        y = 0.7 .* randn(rng, 20)[study] .+ sqrt.(0.25 .+ known) .* randn(rng, 60)
        M = _rg_model(_RGD.design(y, ones(60, 1),
            [_RGD.term("study", study, ones(1, 60))]; known = known))
        best = _RGP._reml_ai(M)
        @test best.status === :interior
        for l in (1e-4, 3e-5, 1e-5)
            @test _RGP._reml_ai(M, [0.5, log(l)]).value ≈ best.value atol = 1e-7
        end
    end

    @testset "a trait with no variance at all, and reduced rank" begin
        # Trait 1 is centred within sites, so row 1 of L is zero and L can still be rotated.
        t3, s3 = _RGD.layout(3, 40; reps = 3)
        for K in 1:3
            rng = StableRNG(K)
            y = (randn(rng, 3, K) * randn(rng, K, 40))[CartesianIndex.(t3, s3)] .+
                0.5 .* randn(rng, 360)
            for s in 1:40
                i = findall((t3 .== 1) .& (s3 .== s))
                y[i] .-= sum(y[i]) / 3
            end
            D = _RGD.design(y, _RGD.indicators(t3, 3),
                [_RGD.term("site", s3, _RGD.traitW(t3, 3); K = K)])
            a = _RGP._reml_ai(_rg_model(D))
            @test a.status === :edge && a.edges == ["site"] && !a.fallback_used
            @test only(_re_S(a.theta, D))[1, 1] == 0
            se = only(_RGP._reml_se(a, _rg_model(D)).S)
            @test all(isnan, se[1, :]) && all(isnan, se[:, 1]) && all(isfinite, se[2:3, 2:3])
        end
    end

    @testset "a zero loading in the first row is a saddle, not an edge" begin
        # Two traits' loadings vanish on the way; L-BFGS from a nudged copy must find nothing.
        for seed in (9044, 9136, 9631)
            D = _re_design(seed)
            M = _rg_model(D)
            a = _RGP._reml_ai(M)
            near = a.theta .+ 1e-3 .* randn(StableRNG(seed), length(a.theta))
            @test a.converged && _RGP._reml_lbfgs(M, near).value >= a.value - 5e-5
        end
    end

    @testset "nothing to estimate" begin
        D = _RGD.design(randn(StableRNG(2), 10), ones(10, 1), []; resid = zeros(Int, 10),
            known = fill(0.5, 10))
        a = _RGP._reml_ai(_rg_model(D))
        @test a.status === :interior && isempty(a.theta) && isempty(a.edges)
    end

    @testset "L-BFGS takes over when the steps run out, and the fit says so" begin
        D = last(first(_RGD.fit_cases()))
        M = _rg_model(D)
        a = _RGP._reml_ai(M; max_steps = 1)
        @test a.fallback_used && a.algorithm === :lbfgs && a.converged
        @test a.value ≈ _RGP._reml_ai(M).value atol = 1e-6
    end
end
