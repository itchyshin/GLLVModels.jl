# Per-variable Gaussian fit: a second optimum above the one the PPCA start reaches (refs #736).
#
# On some data the search from the one start ends at a lower optimum, with a unique variance at
# zero. The fit is then also started from seeded random points, and the higher log-likelihood is
# kept. The bounds below are the single-start values plus most of the measured gain.

using GLLVModels, Test, Random, LinearAlgebra, Statistics, StableRNGs

function _pervar736_data(seed)
    r = StableRNG(seed)
    p, n, K = 6, 60, 2
    L = 0.8 .* randn(r, p, K)
    ψ = 0.2 .+ 0.8 .* rand(r, p)
    return L * randn(r, K, n) .+ sqrt.(ψ) .* randn(r, p, n)
end

@testset "pervar fit reaches the higher optimum (#736)" begin
    # (data seed, log-likelihood of the single-start fit)
    for (seed, single) in ((82, -459.014), (162, -472.037))
        Y = _pervar736_data(seed)
        fit = fit_gaussian_pervar_gllvm(Y; K = 2)
        @test fit.loglik > single + 0.9
        Yc = Y .- mean(Y, dims = 2)
        @test gaussian_pervar_marginal_loglik(Yc, fit.Λ, fit.φ²) ≈ fit.loglik atol = 1e-6
    end
end

# A sixth variable that is the first one in other units, rounded. At a unique variance of eps()
# the fit's own log-likelihood formulas break down and can return a huge positive number, so a
# restart must not be accepted on that number. The check is a 512-bit recomputation.
function _pervar736_big_loglik(Yc, Λ, ψ²)
    setprecision(BigFloat, 512) do
        L = BigFloat.(Λ)
        Y = BigFloat.(Yc)
        F = cholesky(Symmetric(L * L' + Diagonal(BigFloat.(ψ²))))
        p, n = size(Y)
        return Float64(-(n * p * log(2 * BigFloat(pi)) + n * logdet(F) + sum(Y .* (F \ Y))) / 2)
    end
end

@testset "pervar restarts never accept a garbage log-likelihood (#736)" begin
    r = Xoshiro(1)
    L = 0.8 .* randn(r, 5, 2)
    ψ = 0.2 .+ 0.8 .* rand(r, 5)
    B = L * randn(r, 2, 60) .+ sqrt.(ψ) .* randn(r, 5, 60)
    Y = vcat(B, round.(2.54 .* B[1:1, :]; digits = 3))
    fit = fit_gaussian_pervar_gllvm(Y; K = 2)
    Yc = Y .- mean(Y, dims = 2)
    true_ll = _pervar736_big_loglik(Yc, fit.Λ, fit.ψ²)
    @test fit.loglik ≈ true_ll atol = 1e-2
    @test true_ll > 9.4          # the single-start fit reaches 9.45
end

# A fifth variable that is twice the second one. The line search of the polish after a random
# start can throw on such data; that must not lose the fit (main returns -194.0976).
@testset "pervar restarts survive a failed line search (#736)" begin
    r = Xoshiro(504021)
    L = 0.8 .* randn(r, 4, 1)
    ψ = 0.2 .+ 0.8 .* rand(r, 4)
    B = L * randn(r, 1, 30) .+ sqrt.(ψ) .* randn(r, 4, 30)
    Y = vcat(B, 2 .* B[2:2, :])
    fit = fit_gaussian_pervar_gllvm(Y; K = 1)
    Yc = Y .- mean(Y, dims = 2)
    true_ll = _pervar736_big_loglik(Yc, fit.Λ, fit.ψ²)
    @test fit.loglik ≈ true_ll atol = 1e-2
    @test true_ll > -194.11
end
