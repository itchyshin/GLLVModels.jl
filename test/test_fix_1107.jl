using GLLVModels, Distributions, Test, Random, Logging, StableRNGs

# #1107: Gaussian fitters must derive an observation mask from `missing` in Y
# (as Poisson does) and say so once, instead of throwing MethodError.
# On current main the derived-mask fits below throw MethodError.

function _info_text(f)
    io = IOBuffer()
    logger = SimpleLogger(io, Logging.Info)
    result = with_logger(f, logger)
    return result, String(take!(io))
end

_derived_count(text) = count("derived the observation mask", text)

@testset "issue 1107: derive the Gaussian mask from missing" begin
    Random.seed!(1)
    p, n, K = 4, 8, 1
    Y = 0.7 .* randn(p, K) * randn(K, n) .+ 0.4 .* randn(p, n)
    Ym = Matrix{Union{Float64,Missing}}(Y)
    Ym[1, 2] = missing
    Ym[3, 4] = missing
    mask = observed_mask(Ym)
    kw = (g_tol = 1e-4, iterations = 30)

    @testset "per-species likelihood of observed subvectors" begin
        Λ = randn(p, K)
        φ² = fill(0.3, p)
        full = gaussian_pervar_marginal_loglik(Y, Λ, φ²)
        masked_all = gaussian_pervar_marginal_loglik(Y, Λ, φ²; mask = trues(p, n))
        @test masked_all ≈ full atol = 1e-8
        m1 = trues(p, n)
        m1[1, 1] = false
        dropped = gaussian_pervar_marginal_loglik(Y, Λ, φ²; mask = m1)
        @test isfinite(dropped)
        @test abs(dropped - full) > 1e-6
        Yg = copy(Y)
        Yg[1, 1] = 1e6
        @test gaussian_pervar_marginal_loglik(Yg, Λ, φ²; mask = m1) ≈ dropped atol = 1e-8
    end

    @testset "explicit mask cannot mark a missing cell observed" begin
        bad = copy(mask)
        bad[1, 2] = true
        @test_throws ArgumentError fit_gaussian_gllvm(Ym; K = K, mask = bad, kw...)
        @test_throws ArgumentError fit_gaussian_pervar_gllvm(Ym; K = K, mask = bad,
                                                            method = :lbfgs, kw...)
    end

    @testset "complete data does not derive a mask" begin
        _, text = _info_text() do
            fit_gaussian_gllvm(Y; K = K, kw...)
        end
        @test _derived_count(text) == 0
        _, textp = _info_text() do
            fit_gaussian_pervar_gllvm(Y; K = K, method = :lbfgs, iterations = 5, g_tol = 1e-3)
        end
        @test _derived_count(textp) == 0
    end

    @testset "fit_gaussian_gllvm derives the mask once" begin
        fit_ref, ref_text = _info_text() do
            fit_gaussian_gllvm(Y; K = K, mask = mask, kw...)
        end
        @test _derived_count(ref_text) == 0
        (fit_d, fit_again), text = _info_text() do
            first = fit_gaussian_gllvm(Ym; K = K, kw...)
            second = fit_gaussian_gllvm(Ym; K = K, g_tol = 1e-3, iterations = 2)
            return first, second
        end
        @test isfinite(fit_d.logLik)
        @test fit_d.logLik ≈ fit_ref.logLik atol = 1e-8
        @test occursin("fit_gaussian_gllvm: derived the observation mask", text)
        @test _derived_count(text) == 1
        @test isfinite(fit_again.logLik)
    end

    @testset "fit_gllvm(Normal) derives the mask" begin
        fit_ref = fit_gllvm(Y; family = Normal(), K = K, mask = mask, kw...)
        fit_d, text = _info_text() do
            fit_gllvm(Ym; family = Normal(), K = K, kw...)
        end
        @test isfinite(fit_d.logLik)
        @test fit_d.logLik ≈ fit_ref.logLik atol = 1e-8
        @test occursin("fit_gaussian_gllvm: derived the observation mask", text)
        @test _derived_count(text) == 1
    end

    @testset "fit_gaussian_pervar_gllvm derives the mask once" begin
        Yg = copy(Y)
        Yg[1, 2] = 1e6
        Yg[3, 4] = -1e6
        pkw = (method = :lbfgs, g_tol = 1e-5, iterations = 40)
        # The no-mask call on `Ym` is the #1107 failure (MethodError on main).
        (fit_d, fit_again), text = _info_text() do
            first = fit_gaussian_pervar_gllvm(Ym; K = K, pkw...)
            second = fit_gaussian_pervar_gllvm(Ym; K = K, method = :lbfgs,
                                               g_tol = 1e-3, iterations = 2)
            return first, second
        end
        fit_ref = fit_gaussian_pervar_gllvm(Yg; K = K, mask = mask, pkw...)
        @test isfinite(fit_d.loglik)
        @test fit_d.loglik ≈ fit_ref.loglik atol = 1e-6
        @test fit_d.β ≈ fit_ref.β atol = 1e-5
        @test fit_d.φ² ≈ fit_ref.φ² atol = 1e-5
        @test occursin("fit_gaussian_pervar_gllvm: derived the observation mask", text)
        @test _derived_count(text) == 1
        @test isfinite(fit_again.loglik)
        Xint = GLLVModels._trait_intercept_design(p, n)
        Yf = Float64.(coalesce.(Ym, 0.0))
        ll = gaussian_pervar_marginal_loglik(Yf, fit_d.Λ, fit_d.φ²;
                                             X = Xint, β = fit_d.β, mask = mask)
        @test ll ≈ fit_d.loglik atol = 1e-6
        # The missing cells are not data: fitting the garbage values unmasked moves the likelihood.
        fit_garbage = fit_gaussian_pervar_gllvm(Yg; K = K, pkw...)
        @test abs(fit_garbage.loglik - fit_d.loglik) > 1e-2
    end
end

# A trait with only two or three observed cells. The masked route minimises with
# Optim's default Hager-Zhang line search, which asserts that every trial value is
# finite, while the objective is `Inf` wherever a unique variance has underflowed
# to zero or the covariance does not factor. A step into that region ended the fit in a
# raw `AssertionError: isfinite(phi_d) && isfinite(gphi)` from inside LineSearches. The
# search is now run again with a finite barrier there.
#
# Where that search ends depends on rounding, so on the CPU: the same data give a fit with
# one BLAS kernel and a covariance that cannot be factorised with another. Either is
# accepted here (a fit, or the named error), never a raw AssertionError or PosDefException.
# The two end states are tested at fixed points further down.
@testset "masked pervar fit survives a sparse trait (no line-search AssertionError)" begin
    # Trait 1 is observed at q sites only.
    @testset "q = $q, K = $K, seed = $seed" for (q, K, seed) in
                                                ((2, 1, 1), (2, 1, 3), (3, 2, 1), (3, 2, 3),
                                                 (2, 1, 48), (3, 2, 31), (3, 2, 40))
        Y = randn(StableRNG(seed), 6, 30)
        mask = trues(6, 30)
        mask[1, (q + 1):end] .= false
        fit = try
            fit_gaussian_pervar_gllvm(Y; K = K, mask = mask)
        catch err
            err
        end
        if fit isa GaussianPerVarFit
            @test isfinite(fit.loglik)
            @test all(isfinite, fit.β) && all(isfinite, fit.Λ)
            @test all(v -> isfinite(v) && v >= 0, fit.φ²)
            # The reported value is the observed-cell likelihood at the returned estimates.
            @test fit.loglik ≈ gaussian_pervar_marginal_loglik(Y .- fit.β, fit.Λ, fit.φ²;
                                                                 mask = mask) rtol = 1e-8
        else
            @test fit isa ArgumentError && occursin("Trait 1 is observed at only", fit.msg)
        end
    end
    # A well-observed mask never reaches the barrier: same optimum as before the fix.
    Y = randn(StableRNG(1), 6, 30)
    mask = trues(6, 30)
    mask[1, 7:end] .= false
    fit = fit_gaussian_pervar_gllvm(Y; K = 1, mask = mask)
    @test fit.converged
    @test fit.loglik ≈ -215.8523 atol = 0.01
    @test fit.φ²[1] ≈ 0.4006 atol = 0.01
end

# A search that had to be rescued has been where a unique variance underflows, so its result
# is not called converged when one of them ended at zero, even if the optimiser reports success.
@testset "masked pervar fit: a rescued fit with a vanished unique variance is not converged" begin
    # This layout is rescued and ends at the boundary on every BLAS kernel tried.
    Y = randn(StableRNG(28), 6, 30)
    mask = trues(6, 30)
    mask[1, 3:end] .= false
    fit = @test_logs (:warn, r"ran to zero") match_mode = :any fit_gaussian_pervar_gllvm(
        Y; K = 1, mask = mask)
    @test minimum(fit.ψ²) < 1e-40
    @test !fit.converged
    @test isfinite(fit.loglik)
end

# The two end states of a rescued search, at points fixed by hand.
@testset "masked pervar fit: end states of the search" begin
    p, n = 6, 30
    Y = randn(StableRNG(1), p, n)
    mask = trues(p, n)
    mask[1, 3:end] .= false
    design = GLLVModels._trait_intercept_design(p, n)
    sites = [findall(@view mask[:, s]) for s in 1:n]
    endpoint(ψ²) = GLLVModels._pervar_masked_endpoint(
        ones(p, 1), ψ², 0.0, Y, design, mask, sites, true, true)

    # Unit loadings and no unique variance left: every covariance is a matrix of ones,
    # which no Cholesky factorises. A named error, not a raw PosDefException.
    @test_throws r"Trait 1 is observed at only 2" endpoint(fill(1e-300, p))

    # One vanished unique variance at a point that does factorise: not converged.
    _, conv = @test_logs (:warn, r"ran to zero") endpoint([1e-90; ones(p - 1)])
    @test !conv
    _, conv = @test_logs endpoint(ones(p))
    @test conv
end
