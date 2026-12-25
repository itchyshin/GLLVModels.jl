# refs #1534: CensoredPoissonFit post-fit methods (predict, fitted, residuals, simulate).
using Test, GLLVModels, Random, Distributions, Statistics

_issue1534_repro_Y() = (Random.seed!(1); rand(Poisson(2), 3, 10) .+ 1)

function _issue1534_fit_repro()
    Y = _issue1534_repro_Y()
    fit = fit_gllvm(Y; family = CensoredPoisson(), K = 1, iterations = 400)
    return Y, fit
end

function _issue1534_censored_data(; seed = 1534, p = 3, n = 40, K = 1)
    rng = MersenneTwister(seed)
    β = fill(1.0, p)
    Λ = reshape(0.4 .* randn(rng, p), p, K)
    Y0 = Matrix{Int}(undef, p, n)
    cens = falses(p, n)
    for s in 1:n
        z = randn(rng, K)
        for t in 1:p
            y = rand(rng, Poisson(exp(β[t] + (Λ * z)[t])))
            if y ≥ 4
                Y0[t, s] = 4
                cens[t, s] = true
            else
                Y0[t, s] = y
            end
        end
    end
    return Y0, cens
end

@testset "CensoredPoissonFit post-fit methods exist after a converged fit (#1534)" begin
    Y, fit = _issue1534_fit_repro()
    @test fit isa CensoredPoissonFit
    @test fit.converged

    P = predict(fit, Y)
    F = fitted(fit, Y)
    R = residuals(fit, Y; rng = MersenneTwister(1534))
    S = simulate(fit, 5; rng = MersenneTwister(1534))

    @test size(P) == size(Y) && all(isfinite, P) && all(>(0), P)
    @test F ≈ P
    @test size(R) == size(Y) && all(isfinite, R)
    @test size(S) == (3, 5) && eltype(S) <: Integer && all(≥(0), S)
    @test predict(fit, Y; type = :link) ≈ log.(P) atol = 1e-10
end

@testset "CensoredPoissonFit uncensored post-fit matches PoissonFit (#1534)" begin
    Random.seed!(62)
    p, n, K = 3, 35, 1
    β = randn(p) .* 0.25 .+ 0.9
    Λ = reshape(0.4 .* randn(p), p, K)
    Y = Matrix{Int}(undef, p, n)
    for s in 1:n
        z = randn(K)
        for t in 1:p
            Y[t, s] = rand(Poisson(exp(β[t] + (Λ * z)[t])))
        end
    end
    fit_c = fit_censored_poisson_gllvm(Y; K = K, censored = falses(p, n), iterations = 80)
    fit_p = fit_poisson_gllvm(Y; K = K, iterations = 80, gradient = :finite)
    @test fit_c.converged && fit_p.converged
    @test predict(fit_c, Y) ≈ predict(fit_p, Y) rtol = 1e-4 atol = 1e-4
    rng_c = MersenneTwister(7)
    rng_p = MersenneTwister(7)
    @test residuals(fit_c, Y; rng = rng_c) ≈ residuals(fit_p, Y; rng = rng_p) atol = 1e-8
end

@testset "CensoredPoissonFit censored residuals and simulate use the stored design (#1534)" begin
    Y, cens = _issue1534_censored_data()
    @test any(cens)
    fit = fit_censored_poisson_gllvm(Y; K = 1, censored = cens, iterations = 120)
    @test fit.converged
    @test any(>(0), fit.Nc)

    μ = predict(fit, Y)
    @test size(μ) == size(Y) && all(isfinite, μ)
    @test fitted(fit, Y) ≈ μ
    Z = getLV(fit, Y; rotate = false)
    @test μ ≈ exp.(fit.β .+ fit.Λ * Z') atol = 1e-8

    rng = MersenneTwister(21)
    R = residuals(fit, Y; rng = rng)
    @test all(isfinite, R)

    # Independent Dunn–Smyth check on one censored and one uncensored cell.
    t_c, s_c = findfirst(cens).I
    t_u, s_u = findfirst(.!cens).I
    rng2 = MersenneTwister(21)
    R2 = similar(R)
    p, n = size(Y)
    @inbounds for s in 1:n, t in 1:p
        v = rand(rng2)
        d = Poisson(μ[t, s])
        if cens[t, s]
            C = Y[t, s]
            lo = C ≤ 1 ? 0.0 : cdf(d, C - 1)
            clo = C ≤ 1 ? 1.0 : ccdf(d, C - 1)
            R2[t, s] = GLLVModels._ds_z(lo, 1.0, clo, 0.0, v;
                                        lmass = logcdf(Gamma(float(C), 1.0), μ[t, s]))
        else
            y = Y[t, s]
            R2[t, s] = GLLVModels._ds_z(cdf(d, y - 1), cdf(d, y), ccdf(d, y - 1), ccdf(d, y), v;
                                        lmass = logpdf(d, y))
        end
    end
    @test R[t_c, s_c] ≈ R2[t_c, s_c] atol = 1e-12
    @test R[t_u, s_u] ≈ R2[t_u, s_u] atol = 1e-12
    @test R ≈ R2 atol = 1e-12

    S = simulate(fit, size(Y, 2); rng = MersenneTwister(9))
    @test size(S) == size(Y)
    @test all(≥(0), S)
    @test all(S[cens] .≤ 4)

    S2 = simulate(fit, size(Y, 2); rng = MersenneTwister(9))
    @test S2 == S
end

@testset "CensoredPoissonFit post-fit rejects bad type and design (#1534)" begin
    Y, fit = _issue1534_fit_repro()
    @test_throws ArgumentError predict(fit, Y; type = :mean)
    @test_throws ArgumentError residuals(fit, Y; type = :response)
    @test_throws ArgumentError predict(fit, Y; N = zeros(Int, size(Y)), censored = falses(size(Y)))
    @test_throws DimensionMismatch getLV(fit, Y[1:2, :])
    @test_throws ArgumentError simulate(fit, 0)
end
