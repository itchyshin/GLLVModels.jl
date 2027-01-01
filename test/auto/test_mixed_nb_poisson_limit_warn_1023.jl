using Test, GLLVModels, Distributions, Random

# Issue #1023 (comment): `fit_mixed_gllvm` could put an NB2 trait's size at 1e13
# (the Poisson limit) and report `converged = true` without a word. It now warns,
# as the grouped NB2 routes do; the estimates and `converged` are unchanged.
@testset "mixed-family NB2 size at the Poisson limit warns (#1023)" begin
    function data(seed, counts)
        rng = MersenneTwister(seed); p, n = 4, 100
        z = randn(rng, n); lam = [0.8, 0.5, -0.6, 0.7]
        Y = zeros(p, n)
        for i in 1:n
            Y[1, i] = lam[1] * z[i] + 0.5 * randn(rng)
            for t in 2:4
                Y[t, i] = rand(rng, counts(exp(0.5 + lam[t] * z[i])))
            end
        end
        return Y
    end
    fams = [Normal(), Poisson(), NegativeBinomial(), NegativeBinomial()]

    # Traits 3 and 4 are plain Poisson counts fitted as NB2. Where their sizes stop
    # differs between Julia versions, so the warning is checked against the fit.
    Y = data(1, Poisson)
    logs, fit = Test.collect_test_logs(min_level = Base.CoreLogging.Warn) do
        fit_mixed_gllvm(Y; families = fams, K = 1)
    end
    at_limit = [t for t in 3:4 if fit.dispersion[t] > 1e6]
    @test !isempty(at_limit)
    @test any(r -> occursin("r above 1e6 for trait(s) $(at_limit);", r.message), logs)
    @test fit.converged            # warning only

    # Overdispersed counts (size 1): no warning.
    Y2 = data(2, mu -> NegativeBinomial(1.0, 1.0 / (1.0 + mu)))
    fit2 = @test_logs min_level = Base.CoreLogging.Warn begin
        fit_mixed_gllvm(Y2; families = fams, K = 1)
    end
    @test all(<(1e6), fit2.dispersion[3:4])
end
