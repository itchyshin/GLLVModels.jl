using GLLVModels, Test, Random, LinearAlgebra, Statistics, Distributions, ForwardDiff

# Own-file harness: conductor has not yet include/export-wired lognormal.jl.
# Load the family module file into GLLVModels so focused tests run without editing
# shared choke points (see ADMIT.md).
isf = isdefined(GLLVModels, :fit_lognormal_gllvm)
if !isf
    Base.include(GLLVModels, joinpath(@__DIR__, "..", "src", "families", "lognormal.jl"))
end

# Central FD (same stencil discipline as test_studentt.jl — avoid Float32 `2f0`).
function _ln_central_fd_gradient(f, theta; h = 1e-6)
    g = similar(theta)
    @inbounds for i in eachindex(theta)
        step = h * max(1.0, abs(theta[i]))
        tp = copy(theta); tp[i] += step
        tm = copy(theta); tm[i] -= step
        g[i] = (f(tp) - f(tm)) / (2 * step)
    end
    return g
end

_ln_max_rel_err(a, b) = maximum(abs.(a .- b) ./ max.(1.0, abs.(b)))

function _rlognormal(η, σ)
    return exp(η + σ * randn())
end

@testset "lognormal family (one-part, twin fid 3)" begin

    @testset "Λ=0 exact reduction vs independent LogNormal + Jacobian" begin
        Random.seed!(501)
        p, K, n = 4, 2, 40
        β = [0.4, 0.9, -0.2, 0.6]
        σ = 0.7
        Y = [_rlognormal(β[t], σ) for t in 1:p, s in 1:n]
        ll = GLLVModels.lognormal_marginal_loglik(Y, zeros(p, K), β, σ)
        ll_indep = sum(logpdf(LogNormal(β[t], σ), Y[t, s]) for t in 1:p, s in 1:n)
        @test ll ≈ ll_indep atol = 1e-8
    end

    @testset "marginal = Gaussian(log y) − Σ log y (exact)" begin
        Random.seed!(502)
        p, K, n = 5, 2, 50
        β = [0.5, 1.0, -0.3, 0.8, 0.2]
        Λ = 0.3 .* randn(p, K)
        σ = 0.6
        Y = Matrix{Float64}(undef, p, n)
        for s in 1:n
            z = randn(K)
            for t in 1:p
                Y[t, s] = _rlognormal(β[t] + (Λ * z)[t], σ)
            end
        end
        Z = log.(Y)
        ref = GLLVModels.gaussian_marginal_loglik(Z .- β, Λ, σ) - sum(Z)
        ll = GLLVModels.lognormal_marginal_loglik(Y, Λ, β, σ)
        @test ll ≈ ref atol = 1e-9
    end

    @testset "response mean uses σ²/2 bias correction" begin
        η, σ = 0.5, 0.8
        @test GLLVModels.lognormal_response_mean(η, σ) ≈ exp(η + σ^2 / 2) atol = 0
        @test GLLVModels.lognormal_response_mean(η, σ) ≉ exp(η) atol = 1e-12
    end

    @testset "rejects y ≤ 0" begin
        Y = [1.0 2.0; 0.0 3.0]
        @test_throws ArgumentError GLLVModels.fit_lognormal_gllvm(Y; K = 1, iterations = 5)
        Y2 = [1.0 2.0; -0.1 3.0]
        @test_throws ArgumentError GLLVModels.fit_lognormal_gllvm(Y2; K = 1, iterations = 5)
    end

    @testset "rejects non-LogLink" begin
        Y = exp.(randn(3, 20))
        @test_throws ArgumentError GLLVModels.fit_lognormal_gllvm(Y; K = 1,
                                                       link = GLLVModels.IdentityLink(),
                                                       iterations = 5)
    end

    @testset "packed NLL FD vs ForwardDiff ≤ 1e-6" begin
        Random.seed!(503)
        p, n, K = 4, 12, 1
        rr = GLLVModels.rr_theta_len(p, K)
        β0 = [0.4, 0.9, -0.2, 0.6]
        Λ0 = GLLVModels.pack_lambda(0.2 .* randn(p, K))
        σ_true = 0.7
        Y = [_rlognormal(β0[t], σ_true) for t in 1:p, s in 1:n]
        θ0 = vcat(β0, Λ0, log(σ_true))
        f = θ -> -GLLVModels.lognormal_marginal_loglik(
            Y, GLLVModels.unpack_lambda(θ[(p + 1):(p + rr)], p, K), θ[1:p],
            exp(θ[p + rr + 1]))
        gad = ForwardDiff.gradient(f, θ0)
        gfd = _ln_central_fd_gradient(f, θ0)
        relerr = _ln_max_rel_err(gad, gfd)
        @info "lognormal marginal FD-grad max rel err" relerr
        @test relerr ≤ 1e-6
    end

    @testset "smoke fit recovers (β, ΛΛ', σ)" begin
        Random.seed!(504)
        p, K, n = 6, 2, 400
        β_true = [0.5, 1.2, -0.4, 0.9, 0.1, 0.7]
        Λ_true = 0.5 .* randn(p, K)
        σ_true = 0.5
        Y = Matrix{Float64}(undef, p, n)
        for s in 1:n
            z = randn(K)
            for t in 1:p
                Y[t, s] = _rlognormal(β_true[t] + (Λ_true * z)[t], σ_true)
            end
        end
        fit = GLLVModels.fit_lognormal_gllvm(Y; K = K)
        @info "lognormal fit" converged=fit.converged σ̂=fit.σ loglik=fit.loglik
        @test fit isa GLLVModels.LognormalFit
        @test size(fit.Λ) == (p, K)
        @test length(fit.theta_packed) == p + GLLVModels.rr_theta_len(p, K) + 1
        @test isfinite(fit.loglik)
        @test maximum(abs.(fit.β .- β_true)) < 0.25
        @test cor(vec(fit.Λ * fit.Λ'), vec(Λ_true * Λ_true')) > 0.65
        @test fit.σ ≈ σ_true rtol = 0.25
        # Reported loglik includes Jacobian (not bare Gaussian-on-log).
        Z = log.(Y)
        @test fit.loglik ≈ GLLVModels.gaussian_marginal_loglik(Z .- fit.β, fit.Λ, fit.σ) - sum(Z) atol = 1e-6
    end
end

@testset "keywords that add model terms are refused (the fit could not carry them)" begin
    rng = MersenneTwister(3)
    p, n = 5, 80
    x = randn(rng, n)
    Λ = 0.6 .* randn(rng, p, 1)
    β = randn(rng, p)
    b = [1.0, -1.0, 0.5, 0.0, 2.0]
    Y = exp.(β .+ b * x' .+ Λ * randn(rng, 1, n) .+ 0.3 .* randn(rng, p, n))
    fit = GLLVModels.fit_lognormal_gllvm(Y; K = 1)
    # the contract the refused keywords broke: the reported value is the y-scale
    # likelihood of the parameters the fit returns
    @test fit.loglik ≈ GLLVModels.lognormal_marginal_loglik(Y, fit.Λ, fit.β, fit.σ) atol = 1e-8
    Σ = Matrix{Float64}(I, p, p)
    for kw in ((; X_lv = reshape(x, n, 1)), (; X = reshape(repeat(x', p), p, n, 1)),
               (; K_W = 1), (; has_diag = true), (; K_phy = 1, Σ_phy = Σ),
               (; has_phy_unique = true, Σ_phy = Σ),
               (; alpha_lv_init = zeros(1, 1)))
        err = try GLLVModels.fit_lognormal_gllvm(Y; K = 1, kw...); nothing catch e; e end
        @test err isa ArgumentError
        err isa ArgumentError && @test occursin(string(first(keys(kw))), err.msg)
    end
    # inactive values of the same keywords, and optimiser controls, still pass through
    same = GLLVModels.fit_lognormal_gllvm(Y; K = 1, X = nothing, X_lv = nothing, K_W = 0,
                                          has_diag = false, K_phy = 0, has_phy_unique = false,
                                          Σ_phy = nothing, iterations = 500)
    @test same.loglik == fit.loglik
    @test same.Λ == fit.Λ
    # `Σ_phy` alone adds no term: the same fit as without it
    phy = GLLVModels.fit_lognormal_gllvm(Y; K = 1, Σ_phy = Σ)
    @test phy.loglik == fit.loglik
    @test phy.Λ == fit.Λ

    # The message says to centre X (and X_lv) as well as log(Y). With a covariate of mean 5
    # that call agrees with a fit that estimates the trait intercepts; without centring X
    # the slope is far off.
    msg(kw) = try GLLVModels.fit_lognormal_gllvm(Y; K = 1, kw...); "" catch e; e.msg end
    X5 = reshape(repeat((5 .+ x)', p), p, n, 1)
    @test occursin("X .- mean(X; dims = 2)", msg((; X = X5)))
    @test occursin("X_lv .- mean(X_lv; dims = 1)", msg((; X_lv = reshape(x, n, 1))))
    Y5 = exp.(β .+ 0.7 .* X5[:, :, 1] .+ Λ * randn(rng, 1, n) .+ 0.3 .* randn(rng, p, n))
    Z = log.(Y5); Zc = Z .- sum(Z; dims = 2) ./ n
    advised = GLLVModels.fit_gaussian_gllvm(Zc; K = 1, X = X5 .- sum(X5; dims = 2) ./ n)
    joint = GLLVModels.fit_gaussian_gllvm(Z; K = 1, X = cat(GLLVModels._trait_intercept_design(p, n), X5; dims = 3))
    @test advised.pars.β[1] ≈ joint.pars.β[end] atol = 1e-4
    @test advised.logLik ≈ joint.logLik atol = 1e-6
    @test abs(advised.pars.β[1] - 0.7) < 0.1
end
