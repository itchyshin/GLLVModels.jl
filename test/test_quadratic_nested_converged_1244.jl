# #1244 A: veto converged when quadratic Laplace loglik ends below the nested linear fit.
using GLLVModels, Test, Random, Distributions

@testset "#1244 quadratic converged veto below nested linear" begin
    @testset "veto helper (synthetic likelihoods)" begin
        @test GLLVModels._quadratic_veto_converged_below_nested(-100.0, -50.0, true) == false
        @test GLLVModels._quadratic_veto_converged_below_nested(-50.0, -100.0, true) == true
        @test GLLVModels._quadratic_veto_converged_below_nested(-50.0, -100.0, false) == false
        @test GLLVModels._quadratic_veto_converged_below_nested(-50.0, NaN, true) == true
        # Rounding is not a shortfall; more than the slack is.
        @test GLLVModels._quadratic_veto_converged_below_nested(-50.0 - 1e-13, -50.0, true) == true
        @test GLLVModels._quadratic_veto_converged_below_nested(-50.0 - 2e-6, -50.0, true) == false
        @test GLLVModels._quadratic_veto_converged_below_nested(-50.0 - 9e-5, -50.0, true, 1e-4) == true
        @test GLLVModels._quadratic_veto_converged_below_nested(-50.0 - 2e-4, -50.0, true, 1e-4) == false
        @test GLLVModels._quadratic_nested_slack(1e-5) ≈ 1e-4
        @test GLLVModels._quadratic_nested_slack(0.0) == 1e-6
    end

    # Data that support no latent factor, or K = 0: the quadratic and linear maxima are equal, and
    # which log-likelihood is larger is rounding. A bare `<` refused about half of these fits.
    @testset "a tie with the linear fit stays converged: $name, K = $K" for (name, family, law, linear, K) in (
            ("Poisson", Poisson(), Binomial(10, 0.5), fit_poisson_gllvm, 1),
            ("Poisson", Poisson(), Binomial(10, 0.5), fit_poisson_gllvm, 0),
            ("NB2", NegativeBinomial(), Binomial(10, 0.5), fit_nb_gllvm, 0),
            ("Gamma", Gamma(), Gamma(3, 1.0), fit_gamma_gllvm, 0))
        p = K == 1 ? 1 : 3
        for seed in 1:10
            Y = rand(MersenneTwister(seed), law, p, 60)
            quad = fit_quadratic_gllvm(Y; family = family, K = K)
            @test quad.converged
            @test quad.loglik ≈ linear(Y; K = K).loglik atol = 1e-4
        end
    end

    @testset "synthetic Poisson quadratic data: at or above nested linear" begin
        Random.seed!(1244)
        p, K, n = 6, 1, 50
        β = log.(fill(4.0, p))
        Λ = reshape(0.4 .* randn(p), p, K)
        D = reshape(-0.12 .* (0.5 .+ rand(p)), p, K)
        Z = randn(n, K)
        Y = Matrix{Int}(undef, p, n)
        for s in 1:n, t in 1:p
            η = β[t] + Λ[t, 1] * Z[s, 1] + D[t, 1] * Z[s, 1]^2
            Y[t, s] = rand(Poisson(exp(η)))
        end
        lin = fit_poisson_gllvm(Y; K = K, iterations = 200)
        quad = fit_quadratic_gllvm(Y; family = Poisson(), K = K, iterations = 200)
        @test isfinite(quad.loglik)
        @test quad.loglik >= lin.loglik - 1e-6 || !quad.converged
    end

    # `Xoshiro` with a full state and the quantile method give the same data on every Julia version.
    lg(x) = 1 / (1 + exp(-x))
    function cell(family, n, p, K, seed, curvature)
        rng = Xoshiro(seed, 2, 3, 4)
        foreach(_ -> rand(rng), 1:20)
        normal(d...) = quantile.(Normal(), rand(rng, d...))
        β = rand(rng, p) .* 0.8 .+ 0.3
        Λ = 0.5 .* normal(p, K)
        z = normal(n, K)
        η = β .+ Λ * z' .+ curvature .* sum(abs2, z; dims = 2)'
        law(x) = family isa Poisson ? Poisson(exp(x)) :
                 family isa NegativeBinomial ? NegativeBinomial(3, 3 / (3 + exp(x))) :
                 family isa Gamma ? Gamma(3, exp(x) / 3) :
                 family isa Beta ? Beta(8lg(x - 0.7), 8(1 - lg(x - 0.7))) :
                 Binomial(8, lg(x - 0.7))
        Y = Float64.(quantile.(law.(η), rand(rng, p, n)))
        return family isa Beta ? clamp.(Y, 1e-4, 1 - 1e-4) : Y
    end
    nested_loglik(Y, family, K, N) = GLLVModels._quadratic_nested_linear_loglik(Y, family, K,
        GLLVModels._cov_default_link(family), N; g_tol = 1e-5, iterations = 500,
        newton_maxiter = 100, newton_tol = 1e-9)

    # The reference fit must run for every family. It once passed a Poisson-only keyword to
    # all of them, threw, and the check was then skipped without a message.
    cells = (
        ("Poisson", Poisson(), (Y, N, K) -> fit_poisson_gllvm(Y; K = K)),
        ("NB2", NegativeBinomial(), (Y, N, K) -> fit_nb_gllvm(Int.(Y); K = K)),
        ("Gamma", Gamma(), (Y, N, K) -> fit_gamma_gllvm(Y; K = K)),
        ("Beta", Beta(), (Y, N, K) -> fit_beta_gllvm(Y; K = K)),
        ("Binomial", Binomial(), (Y, N, K) -> fit_binomial_gllvm(Int.(Y); K = K, N = N)),
    )
    @testset "$name: the check runs, against the nested model" for (name, family, linear) in cells
        K = 1
        Y = cell(family, 40, 4, K, 1, 0.0)
        N = family isa Binomial ? fill(8, size(Y)) : nothing
        lin = linear(Y, N, K)
        @test lin.converged
        @test nested_loglik(Y, family, K, N) ≈ lin.loglik atol = 1e-6
        quad = @test_logs min_level = Base.CoreLogging.Warn fit_quadratic_gllvm(Y;
            family = family, K = K, N = N)
        @test quad.loglik >= lin.loglik - 1e-4 || !quad.converged
    end

    # Trial counts reach the linear fit as whole numbers of any type, and only for a binomial
    # response. Both calls once threw inside the check, which was then skipped.
    @testset "trial counts and the linear reference fit" begin
        Y = cell(Binomial(), 40, 4, 1, 1, 0.0)
        whole = nested_loglik(Y, Binomial(), 1, fill(8, 4, 40))
        @test nested_loglik(Y, Binomial(), 1, fill(8.0, 4, 40)) == whole
        @test nested_loglik(Y, Binomial(), 1, Matrix{Any}(fill(8, 4, 40))) == whole
        Yc = cell(Poisson(), 40, 4, 1, 1, 0.0)
        @test nested_loglik(Yc, Poisson(), 1, fill(8, 4, 40)) == nested_loglik(Yc, Poisson(), 1, nothing)
        @test_logs min_level = Base.CoreLogging.Warn fit_quadratic_gllvm(Y; family = Binomial(),
            K = 1, N = fill(8.0, 4, 40))
        @test_logs min_level = Base.CoreLogging.Warn fit_quadratic_gllvm(Yc; family = Poisson(),
            K = 1, N = fill(8, 4, 40))
    end

    # The linear Poisson fitter refuses the inverse link, which the quadratic one accepts.
    @testset "a check that cannot be done is reported" begin
        Yc = cell(Poisson(), 40, 4, 1, 2, 0.0)
        fit = @test_logs (:warn, r"that check was skipped") match_mode = :any fit_quadratic_gllvm(Yc;
            family = Poisson(), K = 1, link = GLLVModels.InverseLink())
        @test fit.converged
    end

    # The test for a real optimum (#505) comes first. Here the search stops on "no change" 3.4
    # log-likelihood units short of a better point, so the fit is already not converged and there
    # is nothing left to check.
    @testset "a fit that is not at an optimum is not compared" begin
        Yc = cell(Poisson(), 40, 4, 1, 5, 0.0)
        fit = @test_logs min_level = Base.CoreLogging.Warn fit_quadratic_gllvm(Yc;
            family = Poisson(), K = 1, link = GLLVModels.InverseLink())
        @test !fit.converged
    end

    # Three data sets on which the quadratic search stops 0.7 to 6.9 below its linear fit (seen on
    # Julia 1.10 and 1.13). If the last test here fails, the search has improved: pick other data.
    binomial_counts = (
        "46345432463552524267867235155051733323726146255434135555674243757166254457416445",
        "55543865443466235332353363555755225733331453414436435554315665323454553335852355",
        "54433242312135036652032225532644643362251143312533336576424374202420422332434523",
        "45427225325221381361122346314430541183642301254520356764762286720575016725457411",
        "66233158434112153861113517611861253185632425230651437866872787554650127722628630",
        "35442431535536342406444232343347635234063375313434631330142224343334641356344373")
    @testset "a fit that ends below its linear fit is not converged" begin
        Yb = [parse(Int, row[s]) for row in binomial_counts, s in 1:80]
        below = Bool[]
        for (family, Y, N) in (
                (Poisson(), cell(Poisson(), 40, 4, 2, 37, -0.15), nothing),
                (Gamma(), cell(Gamma(), 40, 5, 2, 4, 0.0), nothing),
                (Binomial(), Yb, fill(8, 6, 80)),
                (Binomial(), Yb, fill(8.0, 6, 80)))
            quad = fit_quadratic_gllvm(Y; family = family, K = 2, N = N)
            push!(below, quad.loglik < nested_loglik(Y, family, 2, N) - 1e-4)
            @test !(below[end] && quad.converged)
        end
        @test any(below)
    end

    # Two-valued data where two responses are the same 0/1 column, so the linear fit warns
    # about runaway loadings. Its advice is about estimates that the caller never sees.
    @testset "warnings of the linear reference fit are not shown" begin
        rng = MersenneTwister(3)
        n, p = 40, 4
        z = randn(rng, n)
        Y = [t >= p - 1 ? Int(z[s] > 0) : Int(rand(rng) < lg(0.2 + 0.8 * z[s])) for t in 1:p, s in 1:n]
        @test_logs (:warn,) match_mode = :any fit_binomial_gllvm(Y; K = 1)
        @test_logs min_level = Base.CoreLogging.Warn fit_quadratic_gllvm(Y; family = Binomial(), K = 1)
    end
end
