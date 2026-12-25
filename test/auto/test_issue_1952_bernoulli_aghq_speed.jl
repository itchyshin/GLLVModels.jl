using Test, GLLVModels, Random, LinearAlgebra, Distributions, ForwardDiff

const G1952 = GLLVModels

# Prefixed helpers for issue 1952. Keep names unique to this file.
function issue1952_bernoulli_panel(; n=40, p=6, seed=1952, sparse=false, unequal=false)
    rng = MersenneTwister(seed)
    beta = collect(range(-0.9, 0.4; length=p))
    L = [1.1 0.0; 0.4 0.9; -0.7 0.5; 0.8 -0.6; -0.3 -1.0; 0.6 0.2]
    if unequal
        L = L .* [2.2 0.4]
    end
    z = randn(rng, 2, n)
    eta = beta .+ L * z
    Y = Float64.(rand(rng, p, n) .< G1952.linkinv.(Ref(LogitLink()), eta))
    if sparse
        Y .= Float64.(rand(rng, p, n) .< 0.12)
    end
    theta = vcat(beta, G1952.pack_lambda(L))
    return Y, theta, beta, L
end

function issue1952_joint(q, theta, z, s)
    p, n = size(q.data.responses)
    K = size(q.grid.nodes, 2)
    beta = view(theta, 1:p)
    loading = G1952.unpack_lambda(view(theta, p+1:length(theta)), p, K)
    value = -sum(abs2, z) / 2 - K * log(2π) / 2
    for t in 1:p
        q.data.mask[t, s] || continue
        eta = beta[t] + q.data.offset[t, s] + dot(view(loading, t, :), z)
        value += G1952._aghq_binomial_logpdf(q.data.responses[t, s], q.data.trials[t, s], eta, LogitLink())
    end
    return value
end

function issue1952_cold_site(q, theta, s; link=LogitLink())
    p = size(q.data.responses, 1)
    K = size(q.grid.nodes, 2)
    beta = view(theta, 1:p)
    loading = G1952.unpack_lambda(view(theta, p+1:length(theta)), p, K)
    z = G1952._laplace_mode(Binomial(), view(q.data.responses, :, s), view(q.data.trials, :, s),
        loading, beta, link; mask=view(q.data.mask, :, s), offset=view(q.data.offset, :, s))
    logjoint = v -> begin
        value = -sum(abs2, v) / 2 - K * log(2π) / 2
        for t in 1:p
            q.data.mask[t, s] || continue
            eta = beta[t] + q.data.offset[t, s] + dot(view(loading, t, :), v)
            value += G1952._aghq_binomial_logpdf(q.data.responses[t, s], q.data.trials[t, s], eta, link)
        end
        value
    end
    g = maximum(abs, ForwardDiff.gradient(logjoint, z))
    H = -ForwardDiff.hessian(logjoint, z)
    return z, g, H, logjoint
end

function issue1952_cache_delta(a, b)
    mode = maximum(maximum(abs, a[s].mode - b[s].mode) for s in eachindex(a))
    jac = maximum(abs(a[s].logjac - b[s].logjac) for s in eachindex(a))
    root = maximum(maximum(abs, a[s].inverse_root - b[s].inverse_root) for s in eachindex(a))
    return mode, jac, root
end

@testset "issue 1952 Bernoulli AGHQ adaptation speed path" begin
    Y, theta, beta, L = issue1952_bernoulli_panel()
    q = G1952.aghq_binomial_problem(Y, 2; k=5)
    caches = q.adapt(theta)
    nll = q.objective(theta, caches)

    @testset "pinned complete-panel likelihood and caches" begin
        @test nll ≈ 156.7132226471155150 atol=1e-12
        @test caches[1].mode ≈ [-0.6547525441120198, -0.5415562510101194] atol=1e-12
        @test caches[1].logjac ≈ -0.4290627005669374 atol=1e-12
        @test caches[1].inverse_root ≈ [0.796007911887113 0.028017388831246853; 0.0 0.8179806917001988] atol=1e-12
        @test all(d -> d.gradient_max <= 1e-7, q.mode_diagnostics(theta))
    end

    @testset "analytic logit derivatives match ForwardDiff" begin
        g = zeros(2)
        H = zeros(2, 2)
        loading = G1952.unpack_lambda(view(theta, 7:length(theta)), 6, 2)
        for s in (1, 7, 19)
            z = caches[s].mode
            value = G1952._aghq_binomial_logit_joint_derivs!(g, H, z, q.data.responses, q.data.trials,
                q.data.mask, q.data.offset, view(theta, 1:6), loading, s)
            logjoint = v -> issue1952_joint(q, theta, v, s)
            @test value ≈ logjoint(z) atol=1e-14
            @test maximum(abs, g - ForwardDiff.gradient(logjoint, z)) < 1e-12
            @test maximum(abs, H - ForwardDiff.hessian(logjoint, z)) < 1e-12
        end
        # Offset large enough that every observed logit probability sits on the
        # 1e-12 clamp. The joint then reduces to the standard-normal prior.
        offset_sat = fill(80.0, size(Y))
        qs = G1952.aghq_binomial_problem(Y, 2; k=5, offset=offset_sat)
        zclamp = [0.2, -0.1]
        value = G1952._aghq_binomial_logit_joint_derivs!(g, H, zclamp, qs.data.responses, qs.data.trials,
            qs.data.mask, qs.data.offset, view(theta, 1:6), loading, 1)
        logjoint = v -> issue1952_joint(qs, theta, v, 1)
        @test value ≈ logjoint(zclamp) atol=1e-14
        @test g ≈ -zclamp atol=1e-14
        @test H ≈ [-1.0 0.0; 0.0 -1.0] atol=1e-14
        @test maximum(abs, g - ForwardDiff.gradient(logjoint, zclamp)) < 1e-12
        @test maximum(abs, H - ForwardDiff.hessian(logjoint, zclamp)) < 1e-12
    end

    @testset "warm re-adaptation matches a fresh cold problem" begin
        theta2 = theta .+ 1e-3 .* cos.(eachindex(theta))
        warm = q.adapt(theta2)
        qfresh = G1952.aghq_binomial_problem(Y, 2; k=5)
        cold = qfresh.adapt(theta2)
        dmode, djac, droot = issue1952_cache_delta(warm, cold)
        @test dmode < 1e-10
        @test djac < 1e-10
        @test droot < 1e-10
        @test q.objective(theta2, warm) ≈ qfresh.objective(theta2, cold) atol=1e-12
        @test qfresh.objective(theta2, cold) ≈ 156.7134350533189888 atol=1e-12

        # A distant restart still matches an independent cold solve.
        theta3 = theta .* 0.7
        warm3 = q.adapt(theta3)
        cold3 = G1952.aghq_binomial_problem(Y, 2; k=5).adapt(theta3)
        dmode3, djac3, droot3 = issue1952_cache_delta(warm3, cold3)
        @test dmode3 < 1e-10
        @test djac3 < 1e-10
        @test droot3 < 1e-10
    end

    @testset "cold reconstruction agrees with adapted modes" begin
        for s in 1:size(Y, 2)
            z, g, H, logjoint = issue1952_cold_site(q, theta, s)
            @test caches[s].mode ≈ z atol=1e-10
            @test g <= 1e-7 || G1952._aghq_mode_step_negligible(logjoint, z)
            @test maximum(abs, H - (-ForwardDiff.hessian(v -> issue1952_joint(q, theta, v, s), caches[s].mode))) < 1e-10
        end
    end

    @testset "masked responses, offsets and grouped trials" begin
        n = size(Y, 2)
        mask = trues(size(Y))
        mask[2, 3] = false
        mask[5, 8] = false
        offset = 0.15 .* randn(MersenneTwister(7), size(Y))
        N = fill(3.0, size(Y))
        Ybin = min.(N, Y .* 2 .+ 1)
        qg = G1952.aghq_binomial_problem(Ybin, 2; k=4, N=N, mask=mask, offset=offset)
        qg.adapt(theta)
        theta2 = theta .+ 5e-4 .* sin.(eachindex(theta))
        warm = qg.adapt(theta2)
        cold = G1952.aghq_binomial_problem(Ybin, 2; k=4, N=N, mask=mask, offset=offset).adapt(theta2)
        dmode, djac, droot = issue1952_cache_delta(warm, cold)
        @test dmode < 1e-10
        @test djac < 1e-10
        @test droot < 1e-10
        @test qg.objective(theta2, warm) ≈
            G1952.aghq_binomial_problem(Ybin, 2; k=4, N=N, mask=mask, offset=offset).objective(theta2, cold) atol=1e-12
        z, g, H, _ = issue1952_cold_site(qg, theta2, 1)
        @test warm[1].mode ≈ z atol=1e-10
        @test g <= 1e-7
        @test all(isfinite, H)
        @test n > 8
    end

    @testset "sparse presences and unequal loading scales" begin
        for kw in ((sparse=true,), (unequal=true,))
            Ys, thetas, _, _ = issue1952_bernoulli_panel(; kw...)
            qs = G1952.aghq_binomial_problem(Ys, 2; k=5)
            qs.adapt(thetas)
            theta2 = thetas .+ 1e-3 .* cos.(eachindex(thetas))
            warm = qs.adapt(theta2)
            cold = G1952.aghq_binomial_problem(Ys, 2; k=5).adapt(theta2)
            dmode, djac, droot = issue1952_cache_delta(warm, cold)
            @test dmode < 1e-10
            @test djac < 1e-10
            @test droot < 1e-10
            @test qs.objective(theta2, warm) ≈
                G1952.aghq_binomial_problem(Ys, 2; k=5).objective(theta2, cold) atol=1e-12
        end
    end

    @testset "probit keeps the ForwardDiff adaptation path" begin
        qp = G1952.aghq_binomial_problem(Y, 2; k=5, link=ProbitLink())
        caches_p = qp.adapt(theta)
        z, g, H, _ = issue1952_cold_site(qp, theta, 1; link=ProbitLink())
        @test caches_p[1].mode ≈ z atol=1e-10
        @test g <= 1e-7
        @test all(isfinite, H)
        # A second call must remain a cold solve and reproduce the same cache.
        caches_p2 = qp.adapt(theta)
        dmode, djac, droot = issue1952_cache_delta(caches_p, caches_p2)
        @test dmode == 0
        @test djac == 0
        @test droot == 0
    end

    @testset "rank-two Bernoulli fit pins" begin
        fit = fit_binomial_gllvm(Y; K=2, aghq=5, β_init=beta, Λ_init=L,
            aghq_control=(multistart=false,))
        @test fit.integration.actual === :aghq
        @test fit.converged
        @test fit.integration.result.selected.gradient_kind === :readapted
        @test fit.loglik ≈ -152.2338500123240692 atol=1e-8
        @test fit.theta_packed ≈ [-1.4804647878094834, -0.7672366607927228, -0.9034145217492205,
            -0.27259071318850475, -0.5245017807529688, 0.10095300132809257, 2.2361964941875243,
            1.680804519292228, 0.27657764131839646, -1.0772907086469945, 1.1741679517423644,
            -0.768272886397856, 0.1884741938998739, 0.17727905690549503, -0.5766119335711027,
            -2.049512780387809, -0.003453145545348714] atol=1e-7
        qfit = G1952.aghq_binomial_problem(Y, 2; k=5)
        @test abs(qfit.objective(fit.theta_packed, qfit.adapt(fit.theta_packed)) + fit.loglik) < 1e-8
    end
end
