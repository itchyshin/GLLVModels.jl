using GLLVModels, Test, Random, Distributions, ForwardDiff

# Draw zero-truncated NB2(μ, r): reject zeros.
function _rtruncnb2(μ, r)
    d = NegativeBinomial(r, r / (r + μ))
    while true
        y = rand(d)
        y ≥ 1 && return y
    end
end

@testset "truncated_nbinom2 family" begin

    @testset "Λ=0 exact reduction vs independent truncated NB2" begin
        Random.seed!(50)
        p, K, n = 4, 2, 50
        β = log.([2.0, 3.5, 1.5, 4.0])
        r = 5.0
        Y = [_rtruncnb2(exp(β[t]), r) for t in 1:p, s in 1:n]
        ll = GLLVModels.truncated_nbinom2_marginal_loglik_laplace(Y, zeros(p, K), β, r)
        ll_indep = sum(begin
            μ = exp(β[t])
            p0 = (r / (r + μ))^r
            logpdf(NegativeBinomial(r, r / (r + μ)), Y[t, s]) - log1p(-p0)
        end for t in 1:p, s in 1:n)
        @test ll ≈ ll_indep atol = 1e-8
    end

    @testset "score/weight include a=r/(r+μ); match density derivative" begin
        μ, y, r = 2.5, 3, 4.0
        me = μ  # LogLink
        f = TruncatedNegBin2(r)
        a = r / (r + μ)
        p0 = (r / (r + μ))^r
        μtr = μ / (1 - p0)
        V = μ + μ^2 / r
        var_tr = (V + μ^2) / (1 - p0) - μtr^2
        s = GLLVModels._glm_score(f, μ, 1, me, y)
        W = GLLVModels._glm_weight(f, μ, 1, me)
        @test s ≈ a * (y - μtr) atol = 1e-12
        @test W ≈ a^2 * var_tr atol = 1e-12
        # Sol BLOCK evidence: bare (y−μ_tr) ≈ 0.08144 ≠ dℓ/dη ≈ 0.05012; a·(y−μ_tr) matches.
        @test abs(s - (y - μtr)) > 1e-3   # must NOT equal the a-omitted form
        ℓ = η -> begin
            μv = exp(η)
            GLLVModels._glm_logpdf(TruncatedNegBin2(r), μv, 1, y)
        end
        η = log(μ)
        h = 1e-6
        dℓ = (ℓ(η + h) - ℓ(η - h)) / (2h)
        @test s ≈ dℓ rtol = 1e-5 atol = 1e-8
    end

    @testset "rejects y=0" begin
        Y = [1 2; 0 3]
        @test_throws ArgumentError fit_truncated_nbinom2_gllvm(Y; K = 1, iterations = 5)
    end

    @testset "smoke fit converges" begin
        Random.seed!(51)
        p, n, K = 4, 40, 1
        β = randn(p) .* 0.3 .+ 1.0
        Λ = reshape(0.5 .* randn(p), p, K)
        r = 6.0
        Y = Matrix{Int}(undef, p, n)
        for s in 1:n
            z = randn(K)
            for t in 1:p
                Y[t, s] = _rtruncnb2(exp(β[t] + (Λ * z)[t]), r)
            end
        end
        fit = fit_truncated_nbinom2_gllvm(Y; K = K, iterations = 80)
        @test fit.converged
        @test isfinite(fit.loglik)
        @test fit.r > 0
        @test size(fit.Λ) == (p, K)
        fit2 = fit_gllvm(Y; family = TruncatedNegBin2(), K = K, iterations = 80)
        @test fit2 isa TruncatedNegBin2Fit
        @test isfinite(fit2.loglik)
    end

    @testset "packed NLL FD vs ForwardDiff ≤ 1e-6" begin
        Random.seed!(52)
        p, n, K = 3, 30, 1
        β = randn(p) .* 0.2 .+ 0.8
        r = 5.0
        Y = [_rtruncnb2(exp(β[t]), r) for t in 1:p, s in 1:n]
        rr = GLLVModels.rr_theta_len(p, K)
        θ = vcat(β, GLLVModels.pack_lambda(0.3 .* randn(p, K)), log(r))
        N1 = ones(Int, size(Y))
        nll = θv -> begin
            βv = θv[1:p]
            Λv = GLLVModels.unpack_lambda(θv[(p + 1):(p + rr)], p, K)
            rv = exp(θv[p + rr + 1])
            -GLLVModels.marginal_loglik_laplace(TruncatedNegBin2(rv), Y, N1, Λv, βv, LogLink())
        end
        g_ad = ForwardDiff.gradient(nll, θ)
        h = 1e-6
        g_fd = similar(θ)
        @inbounds for i in eachindex(θ)
            θp = copy(θ); θp[i] += h
            θm = copy(θ); θm[i] -= h
            g_fd[i] = (nll(θp) - nll(θm)) / (2h)
        end
        @test maximum(abs, g_ad .- g_fd) ≤ 1e-6
    end

    @testset "Arc1b: equal r_t reduces to shared-r ll" begin
        Random.seed!(53)
        p, n, K = 3, 30, 1
        β = randn(p) .* 0.2 .+ 0.8
        Λ = 0.3 .* randn(p, K)
        r = 5.0
        rvec = fill(r, p)
        Y = [_rtruncnb2(exp(β[t]), r) for t in 1:p, s in 1:n]
        ll_shared = GLLVModels.truncated_nbinom2_marginal_loglik_laplace(Y, Λ, β, r)
        ll_pt = GLLVModels.truncated_nbinom2_pertrait_marginal_loglik_laplace(Y, Λ, β, rvec)
        @test ll_pt ≈ ll_shared atol = 1e-8
    end

    @testset "Arc1b: packed NLL FD vs ForwardDiff on log-r tail ≤ 1e-6" begin
        Random.seed!(54)
        p, n, K = 3, 30, 1
        β = randn(p) .* 0.2 .+ 0.8
        rvec = [4.0, 6.0, 5.0]
        Y = [_rtruncnb2(exp(β[t]), rvec[t]) for t in 1:p, s in 1:n]
        rr = GLLVModels.rr_theta_len(p, K)
        θ = vcat(β, GLLVModels.pack_lambda(0.3 .* randn(p, K)), log.(rvec))
        @test length(θ) == p + rr + p
        nll = θv -> begin
            βv = θv[1:p]
            Λv = GLLVModels.unpack_lambda(θv[(p + 1):(p + rr)], p, K)
            rv = exp.(θv[(p + rr + 1):(p + rr + p)])
            -GLLVModels.truncated_nbinom2_pertrait_marginal_loglik_laplace(Y, Λv, βv, rv)
        end
        g_ad = ForwardDiff.gradient(nll, θ)
        h = 1e-6
        g_fd = similar(θ)
        @inbounds for i in eachindex(θ)
            θp = copy(θ); θp[i] += h
            θm = copy(θ); θm[i] -= h
            g_fd[i] = (nll(θp) - nll(θm)) / (2h)
        end
        tail = (p + rr + 1):(p + rr + p)
        @test maximum(abs, g_ad[tail] .- g_fd[tail]) ≤ 1e-6
    end

    @testset "Arc1b: y=0 still throws" begin
        Y = [1 2; 0 3]
        @test_throws ArgumentError fit_truncated_nbinom2_gllvm_pertrait(Y; K = 1, iterations = 5)
        @test_throws ArgumentError fit_truncated_nbinom2_gllvm(Y; K = 1, iterations = 5)
    end

    # Regression: the per-trait fitter skipped the response-support check and sanitised only
    # `missing`, so a non-integer / NaN / Inf cell gave a bare InexactError, and a NaN under
    # `mask = false` crashed a fit that the shared-r fitter accepts.
    @testset "Arc1b: out-of-support and masked cells" begin
        Random.seed!(4117)
        p, n = 3, 40
        Yi = rand(1:6, p, n)
        for bad in (2.5, NaN, Inf, -1.0)
            Yb = Float64.(Yi); Yb[1, 1] = bad
            @test_throws ArgumentError fit_truncated_nbinom2_gllvm_pertrait(Yb; K = 1, iterations = 5)
            @test_throws ArgumentError fit_truncated_nbinom2_gllvm(Yb; K = 1, iterations = 5)
        end
        # A masked cell is never read: NaN, 0, 2.5 or a valid count there give the same fit.
        M = trues(p, n); M[1, 1] = false; M[3, 7] = false
        ref = fit_truncated_nbinom2_gllvm_pertrait(Yi; K = 1, mask = M)
        @test isfinite(ref.loglik)
        for junk in (NaN, 0.0, 2.5, Inf)
            Yj = Float64.(Yi); Yj[1, 1] = junk; Yj[3, 7] = junk
            f = fit_truncated_nbinom2_gllvm_pertrait(Yj; K = 1, mask = M)
            @test f.loglik == ref.loglik
            @test f.β == ref.β
            @test f.r == ref.r
        end
        # `missing` in Y and an explicit mask agree
        Ym = convert(Matrix{Union{Missing, Int}}, Yi); Ym[1, 1] = missing; Ym[3, 7] = missing
        fm = fit_truncated_nbinom2_gllvm_pertrait(Ym; K = 1)
        @test fm.loglik == ref.loglik
    end

end
