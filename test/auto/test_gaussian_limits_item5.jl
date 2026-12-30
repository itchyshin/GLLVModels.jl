using GLLVModels, Test, Random, LinearAlgebra, StableRNGs
using Distributions: Normal

# At a limit a Gaussian fit keeps its numbers, says `converged = false`, and warns by name.

_lim5_quiet(f) = Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())

# A one-factor data set in which every trait keeps residual variance, and one in which
# trait 4 is the factor itself (its unique variance is zero).
function _lim5_data(; p = 6, n = 120, seed = 736)
    rng = StableRNG(seed)
    z = randn(rng, n)
    Y = [0.8, 0.6, 0.7, 0.9, 0.5, 0.6] .* z' .+ 0.6 .* randn(rng, p, n)
    H = copy(Y)
    H[4, :] .= 0.9 .* z
    return Y, H
end

@testset "per-trait variances: a unique variance that ended at zero (#736)" begin
    Y, H = _lim5_data()
    ok = @test_logs min_level = Base.CoreLogging.Warn fit_gaussian_pervar_gllvm(Y; K = 1)
    @test ok.converged

    for method in (:em, :lbfgs)
        fit = @test_logs (:warn, r"unique variance ended at zero for trait 4\.") match_mode = :any fit_gaussian_pervar_gllvm(
            H; K = 1, method = method)
        @test !fit.converged
        @test isfinite(fit.loglik)
        @test fit.ψ²[4] < 1e-6 * (sum(abs2, fit.Λ[4, :]) + fit.φ²[4])
        # the numbers belong to each other
        Hc = H .- sum(H; dims = 2) ./ size(H, 2)
        @test gaussian_pervar_marginal_loglik(Hc, fit.Λ, fit.φ²) ≈ fit.loglik atol = 1e-5 * abs(fit.loglik)
    end

    # a trait with the same value everywhere: no upper limit to the log-likelihood
    C = copy(Y)
    C[3, :] .= 3.0
    fit = @test_logs (:warn, r"unique variance ended at zero for trait 3\.") match_mode = :any fit_gllvm(
        C; family = Normal(), K = 1, pervar = true)
    @test !fit.converged
    @test isfinite(fit.loglik)

    # masked cells take the other route to the same rule
    mask = trues(size(H))
    mask[1, 1:4] .= false
    fit = _lim5_quiet(() -> fit_gaussian_pervar_gllvm(H; K = 1, mask = mask))
    @test GLLVModels._pervar_zero_variance_traits(fit) == [4]
    @test !fit.converged

    # units do not matter
    fit = _lim5_quiet(() -> fit_gaussian_pervar_gllvm(1e3 .* Y; K = 1))
    @test isempty(GLLVModels._pervar_zero_variance_traits(fit))
end

@testset "shared variance: which fits are screened for a Heywood case (#1284)" begin
    Y, _ = _lim5_data()
    # As many latent variables as traits: the split of the variance is arbitrary.
    M = GLLVModels.GllvmModel(3, 3)
    pars = (Λ = Matrix(1.0I, 3, 3), Λ_W = nothing, σ_eps = 1e-6)
    @test isempty(GLLVModels._heywood_traits_from(pars, M))
    @test GLLVModels._heywood_traits_from((Λ = ones(3, 1), Λ_W = nothing, σ_eps = 1e-6),
                                          GLLVModels.GllvmModel(3, 1)) == [1, 2, 3]

    # A lognormal fit is a Gaussian fit to log(Y): same rule, its own name in the warning.
    S = Y ./ 5
    S[4, :] .*= 200
    ly = exp.(S)
    f = @test_logs (:warn, r"fit_lognormal_gllvm: Heywood boundary: trait 4") fit_lognormal_gllvm(ly; K = 1)
    @test !f.converged
    @test isfinite(f.loglik)
    g = @test_logs min_level = Base.CoreLogging.Warn fit_lognormal_gllvm(exp.(Y); K = 1)
    @test g.converged
end
