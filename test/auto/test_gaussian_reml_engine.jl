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
            # A residual held at 1e-4 of the size of y makes the dense inverse inaccurate.
            any(startswith("residual"), a.edges) && continue
            abs(a.value - _RGD.value(a.theta, D)) <= 1e-7 * (1 + abs(a.value)) ||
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
        # The step uses AI + T; without T, or with half of it, this median is 14 or more.
        @test sort(steps)[length(steps) ÷ 2] <= 11
        # Both searches find a local optimum; neither is always the lower one.
        @test higher <= 6
    end

    @testset "a narrow ridge does not need L-BFGS" begin
        for seed in (269, 781, 1237)
            a = _RGP._reml_ai(_rg_model(_re_design(seed)))
            @test a.converged && !a.fallback_used && a.iterations <= 80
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
        for (cy, cw) in ((1e6, 1.0), (1e-6, 1.0), (1.0, 1e5), (1e3, 1e-4))
            t = D.terms[1]
            U = Diagonal([1.0, cw])
            E = merge(D, (; y = cy .* D.y, X = D.X * U,
                terms = [merge(t, (; W = U * t.W))]))
            b = _RGP._reml_ai(_rg_model(E))
            @test b.converged && !b.fallback_used
            @test U * only(_re_S(b.theta, E)) * U ./ cy^2 ≈ S rtol = 1e-4
        end
    end

    @testset "L-BFGS takes over when the steps run out, and the fit says so" begin
        D = last(first(_RGD.fit_cases()))
        M = _rg_model(D)
        a = _RGP._reml_ai(M; max_steps = 1)
        @test a.fallback_used && a.algorithm === :lbfgs && a.converged
        @test a.value ≈ _RGP._reml_ai(M).value atol = 1e-6
    end
end
