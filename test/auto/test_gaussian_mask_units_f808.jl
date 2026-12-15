using GLLVModels, Test, Random, LinearAlgebra, Logging

# The masked/offset refit of `fit_gaussian_gllvm` and the Gaussian AGHQ outer loop stop on
# absolute gradient tolerances. The gradient in β and Λ is proportional to 1/scale(Y), so the
# stop depended on the units of Y: in large units the test passed at the mean-imputed warm
# start (a worse fit reported as converged), in small units it could not be met at the optimum.
# Changing the units of Y by a factor s must scale β, σ and Λ by s, shift logLik by
# -n_obs * log(s), and leave `converged` alone. On main the 2^27 fits stop 5 to 10 log-likelihood
# units short with `converged = true`, and the 2^-20 fits report `converged = false`.
@testset "masked Gaussian fit does not depend on the units of Y" begin
    rng = Xoshiro(808); p, n, K = 5, 80, 2
    L = [0.9 0.0; 0.5 0.7; -0.6 0.4; 0.3 -0.5; 0.2 0.6]
    Y = [1.0, 0.5, 1.5, 0.2, -0.3] .+ L * randn(rng, K, n) .+ 0.5 .* randn(rng, p, n)
    mask = rand(rng, p, n) .> 0.3
    nobs = count(mask)
    X = zeros(p, n, p); for t in 1:p; X[t, :, t] .= 1; end
    quiet(f) = with_logger(f, NullLogger())
    fit(s; kw...) = quiet(() -> fit_gaussian_gllvm(s .* Y; K = K, mask = mask, kw...))

    for kw in ((;), (X = X,), (aghq = 3,), (X = X, aghq = 3))
        ref = fit(1.0; kw...)
        @test ref.converged
        for s in (2.0^-20, 1.0e-3, 3.0, 2.0^10, 1.0e6, 2.0^27)
            f = fit(s; kw...)
            # same likelihood surface, same optimum, same verdict
            @test isapprox(f.logLik + nobs * log(s), ref.logLik; atol = 1e-8)
            @test isapprox(f.pars.σ_eps / s, ref.pars.σ_eps; rtol = 1e-6)
            @test isapprox(f.pars.Λ * f.pars.Λ' ./ s^2, ref.pars.Λ * ref.pars.Λ'; rtol = 1e-5)
            @test f.converged
            kw === (;) || haskey(kw, :aghq) || @test isapprox(f.pars.β ./ s, ref.pars.β; rtol = 1e-5)
        end
    end

    # an offset in the same units as Y
    off = 0.3 .* randn(rng, p, n)
    refo = quiet(() -> fit_gaussian_gllvm(Y .+ off; K = K, X = X, mask = mask, offset = off))
    big = quiet(() -> fit_gaussian_gllvm(2.0^27 .* (Y .+ off); K = K, X = X, mask = mask, offset = 2.0^27 .* off))
    @test isapprox(big.logLik + nobs * log(2.0^27), refo.logLik; atol = 1e-8)
    @test refo.converged && big.converged

    # the working unit is a power of two and 1 at ordinary scales, where nothing changes
    @test GLLVModels._gaussian_working_unit(0.5, 0.6 .* ones(4, 2)) == 1.0
    @test GLLVModels._gaussian_working_unit(0.5e6, 0.6e6 .* ones(4, 2)) == 2.0^20
    @test GLLVModels._gaussian_working_unit(NaN, ones(4, 2)) == 1.0
    @test GLLVModels._gaussian_working_unit(0.0, zeros(4, 2)) == 1.0
    t = [1.0, 2.0, -0.3, 0.4, 0.5]
    @test GLLVModels._gaussian_rescale(t, 2, 1.0) === t
    @test GLLVModels._gaussian_rescale(t, 2, 4.0) == [4.0, 8.0, -0.3 + log(4.0), 1.6, 2.0]
end
