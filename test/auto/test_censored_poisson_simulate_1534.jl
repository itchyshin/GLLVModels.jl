# refs #1534: simulate(::CensoredPoissonFit) keeps the fit's censoring limits,
# including when n differs from the training site count.
using Test, GLLVModels, Random, Distributions

function _cp1534_fit(; β, Λ, Yc, Nc, offset = nothing)
    p = length(β)
    K = size(Λ, 2)
    θ = vcat(β, zeros(p * K))
    return CensoredPoissonFit(collect(Float64, β), Matrix{Float64}(Λ), LogLink(),
                              0.0, true, 1, θ, Matrix{Int}(Yc), Matrix{Int}(Nc), offset)
end

function _cp1534_scalar_fit(; p = 3, n = 8, C = 4, seed = 1534)
    rng = MersenneTwister(seed)
    β = fill(2.2, p)                     # large enough that many draws exceed C
    Λ = reshape(0.3 .* randn(rng, p), p, 1)
    Y0 = Matrix{Int}(undef, p, n)
    Nc = zeros(Int, p, n)
    for s in 1:n, t in 1:p
        y = rand(rng, Poisson(exp(β[t])))
        if y ≥ C
            Y0[t, s] = C
            Nc[t, s] = C
        else
            Y0[t, s] = y
        end
    end
    any(>(0), Nc) || (Nc[1, 1] = C; Y0[1, 1] = C)
    return _cp1534_fit(; β = β, Λ = Λ, Yc = Y0, Nc = Nc), C
end

function _cp1534_trait_fit(; p = 3, n = 8, seed = 1535)
    rng = MersenneTwister(seed)
    β = fill(2.0, p)
    Λ = reshape(0.25 .* randn(rng, p), p, 1)
    Ct = [3, 5, 0]                       # trait 3 never reached a limit
    Y0 = Matrix{Int}(undef, p, n)
    Nc = zeros(Int, p, n)
    for s in 1:n, t in 1:p
        y = rand(rng, Poisson(exp(β[t])))
        if Ct[t] ≥ 1 && y ≥ Ct[t]
            Y0[t, s] = Ct[t]
            Nc[t, s] = Ct[t]
        else
            Y0[t, s] = y
        end
    end
    Nc[1, 1] = Ct[1]; Y0[1, 1] = Ct[1]
    Nc[2, 1] = Ct[2]; Y0[2, 1] = Ct[2]
    return _cp1534_fit(; β = β, Λ = Λ, Yc = Y0, Nc = Nc), Ct
end

function _cp1534_persite_fit(; p = 2, n = 6)
    β = fill(1.8, p)
    Λ = zeros(p, 1)
    Y0 = fill(2, p, n)
    Nc = zeros(Int, p, n)
    Nc[1, 1] = 3; Y0[1, 1] = 3
    Nc[1, 2] = 5; Y0[1, 2] = 5            # mixed limits on trait 1
    Nc[2, 3] = 4; Y0[2, 3] = 4
    return _cp1534_fit(; β = β, Λ = Λ, Yc = Y0, Nc = Nc)
end

@testset "CensoredPoissonFit simulate at the training n is censored (refs #1534)" begin
    fit, C = _cp1534_scalar_fit()
    n = size(fit.Nc, 2)
    S = simulate(fit, n; rng = MersenneTwister(9))
    @test size(S) == (size(fit.Λ, 1), n)
    @test eltype(S) <: Integer
    @test all(≥(0), S)
    @test all(≤(C), S)
    @test any(==(C), S)
end

@testset "CensoredPoissonFit simulate at a different n stays censored (refs #1534)" begin
    fit, C = _cp1534_scalar_fit()
    ntrain = size(fit.Nc, 2)
    for n in (ntrain - 3, ntrain + 5, 5)
        S = simulate(fit, n; rng = MersenneTwister(11))
        @test size(S) == (size(fit.Λ, 1), n)
        @test all(≤(C), S)
        @test any(==(C), S)
    end

    fit_t, Ct = _cp1534_trait_fit()
    S_t = simulate(fit_t, 11; rng = MersenneTwister(12))
    @test size(S_t) == (3, 11)
    @test all(S_t[1, :] .≤ Ct[1])
    @test all(S_t[2, :] .≤ Ct[2])
    @test any(==(Ct[1]), S_t[1, :])
    @test any(==(Ct[2]), S_t[2, :])
end

@testset "CensoredPoissonFit simulate is reproducible with an rng (refs #1534)" begin
    fit, _ = _cp1534_scalar_fit()
    S1 = simulate(fit, 7; rng = MersenneTwister(21))
    S2 = simulate(fit, 7; rng = MersenneTwister(21))
    S3 = simulate(fit, 7; rng = MersenneTwister(22))
    @test S1 == S2
    @test S1 != S3
end

@testset "CensoredPoissonFit simulate refuses unmapped per-site limits (refs #1534)" begin
    fit = _cp1534_persite_fit()
    ntrain = size(fit.Nc, 2)
    S = simulate(fit, ntrain; rng = MersenneTwister(4))
    @test size(S) == size(fit.Nc)
    @test S[1, 1] ≤ 3
    @test S[1, 2] ≤ 5
    @test S[2, 3] ≤ 4

    err = try
        simulate(fit, ntrain + 2; rng = MersenneTwister(4))
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("per-site censoring limits", err.msg)
    @test occursin("Pass N", err.msg)

    N = zeros(Int, size(fit.Nc, 1), ntrain + 2)
    N[1, :] .= 3
    S_N = simulate(fit, ntrain + 2; N = N, rng = MersenneTwister(4))
    @test size(S_N) == (size(fit.Nc, 1), ntrain + 2)
    @test all(S_N[1, :] .≤ 3)
end

@testset "CensoredPoissonFit simulate rejects bad n and design (refs #1534)" begin
    fit, C = _cp1534_scalar_fit()
    n = size(fit.Nc, 2)
    @test_throws ArgumentError simulate(fit, 0)
    @test_throws ArgumentError simulate(fit, n; N = zeros(Int, size(fit.Nc)),
                                        censored = falses(size(fit.Nc)))
    @test_throws DimensionMismatch simulate(fit, n; N = zeros(Int, 1, 1))
    cens = falses(size(fit.Λ, 1), 5)
    cens[1, 1] = true
    S = simulate(fit, 5; censored = cens, rng = MersenneTwister(8))
    @test S[1, 1] ≤ C
end

@testset "CensoredPoissonFit simulate after a converged fit (refs #1534)" begin
    rng = MersenneTwister(1)
    p, n, C = 3, 12, 4
    Y0 = Matrix{Int}(undef, p, n)
    cens = falses(p, n)
    for s in 1:n, t in 1:p
        y = rand(rng, Poisson(3.0))
        if y ≥ C
            Y0[t, s] = C
            cens[t, s] = true
        else
            Y0[t, s] = y
        end
    end
    any(cens) || (Y0[1, 1] = C; cens[1, 1] = true)
    fit = fit_gllvm(Y0; family = CensoredPoisson(), K = 1, censored = cens, iterations = 80)
    @test fit isa CensoredPoissonFit
    S_train = simulate(fit, n; rng = MersenneTwister(1534))
    S_other = simulate(fit, 5; rng = MersenneTwister(1534))
    @test size(S_train) == (p, n) && all(≤(C), S_train)
    @test size(S_other) == (p, 5) && all(≤(C), S_other)
end

@testset "one censored cell is not a threshold when exact counts exceed it (refs #1534)" begin
    p, n = 2, 6
    β = fill(log(20.0), p)
    Y0 = fill(20, p, n)
    Y0[1, 2] = 36
    Nc = zeros(Int, p, n)
    Y0[1, 1] = 3; Nc[1, 1] = 3
    fit = _cp1534_fit(; β = β, Λ = zeros(p, 1), Yc = Y0, Nc = Nc)

    S = simulate(fit, n; rng = MersenneTwister(31))
    @test S[1, 1] ≤ 3                              # the censored cell keeps its limit
    @test all(>(3), S[1, 2:end])                   # exact cells are not capped
    @test all(>(3), S[2, :])
    @test_throws ArgumentError simulate(fit, n + 2; rng = MersenneTwister(31))
    N = zeros(Int, p, n + 2)
    @test all(>(3), simulate(fit, n + 2; N = N, rng = MersenneTwister(31)))
end

@testset "a threshold is not carried to a trait whose exact counts exceed it (refs #1534)" begin
    p, n = 2, 6
    β = fill(log(20.0), p)
    Y0 = vcat(fill(2, 1, n), fill(20, 1, n))
    Nc = zeros(Int, p, n)
    Y0[1, 1] = 3; Nc[1, 1] = 3
    fit = _cp1534_fit(; β = β, Λ = zeros(p, 1), Yc = Y0, Nc = Nc)

    S = simulate(fit, n + 2; rng = MersenneTwister(32))
    @test all(≤(3), S[1, :])
    @test all(>(3), S[2, :])
end
