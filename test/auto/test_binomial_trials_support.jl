# Binomial trial counts N: a fractional or infinite count at an observed cell is an
# ArgumentError in the fitters that take a real-valued `N`.
#
# The response check (`0 <= y <= N`) caught NaN and negative counts, but `N = 5.5` and
# `N = Inf` passed it. The objective was then -Inf everywhere and the fitter returned
# `loglik = -Inf, converged = false` with no message.
using Test, Random, GLLVModels, Distributions

@testset "Binomial trial counts are checked at observed cells" begin
    rng = MersenneTwister(11)
    p, n = 3, 24
    eta = 0.2 .+ [0.7, -0.5, 0.4] * randn(rng, n)'
    Y = [rand(rng, Binomial(5, 1 / (1 + exp(-e)))) for e in eta]
    Ni = fill(5, p, n)
    X3 = randn(rng, p, n, 1)
    Xs = randn(rng, n, 2)
    TR = reshape([-1.0, 0.0, 1.0], p, 1)
    badN(v) = (N = Float64.(Ni); N[2, 3] = v; N)

    fitters = [
        ("fit_gllvm_cov", N -> fit_gllvm_cov(Y; X = X3, family = Binomial(), K = 1, N = N)),
        ("fit_gllvm_speciescov", N -> fit_gllvm_speciescov(Y; X = X3, family = Binomial(), K = 1, N = N)),
        ("fit_fourthcorner_gllvm", N -> fit_fourthcorner_gllvm(Y; family = Binomial(), Xenv = Xs, TR = TR, K = 1, N = N)),
        ("fit_rrr_gllvm", N -> fit_rrr_gllvm(Y; family = Binomial(), X = Xs, K = 1, N = N)),
        ("fit_constrained_gllvm", N -> fit_constrained_gllvm(Y; family = Binomial(), X = Xs, K = 1, N = N)),
        ("fit_quadratic_gllvm", N -> fit_quadratic_gllvm(Y; family = Binomial(), K = 1, N = N)),
        ("fit_roweffect_gllvm", N -> fit_roweffect_gllvm(Y; family = Binomial(), K = 1, N = N)),
        ("fit_row_random_gllvm", N -> fit_row_random_gllvm(Y; family = Binomial(), K = 1, N = N)),
        ("fit_mixed_gllvm", N -> fit_mixed_gllvm(Y; families = fill(Binomial(), p), K = 1, N = N)),
    ]
    @testset "$name" for (name, f) in fitters
        for v in (5.5, Inf)
            err = try f(badN(v)); nothing catch e; e end
            @test err isa ArgumentError
            msg = err === nothing ? "" : sprint(showerror, err)
            @test occursin(name, msg)
            @test occursin("N[2, 3] = $v", msg)
            @test occursin("trial count", msg)
        end
        # NaN and negative counts were already refused; they still are.
        @test_throws ArgumentError f(badN(NaN))
        @test_throws ArgumentError f(badN(-1.0))
    end

    @testset "valid counts are unchanged" begin
        f_int = fit_gllvm_cov(Y; X = X3, family = Binomial(), K = 1, N = Ni)
        @test isfinite(f_int.loglik)
        # A bad count hidden by the mask is not read.
        msk = trues(p, n); msk[2, 3] = false
        f_mask = fit_gllvm_cov(Y; X = X3, family = Binomial(), K = 1, N = Ni, mask = msk)
        Nint_bad = copy(Ni); Nint_bad[2, 3] = 0
        f_hidden = fit_gllvm_cov(Y; X = X3, family = Binomial(), K = 1, N = Nint_bad, mask = msk)
        @test f_hidden.loglik ≈ f_mask.loglik rtol = 1e-10
        # The helper itself: whole-number reals pass, a mis-shaped N is not its business.
        @test GLLVModels._check_binomial_trials(Float64.(Ni), Y, nothing; caller = "t") === nothing
        @test GLLVModels._check_binomial_trials(badN(Inf), Y, msk; caller = "t") === nothing
        @test GLLVModels._check_binomial_trials(fill(5.5, 2, 2), Y, nothing; caller = "t") === nothing
        @test GLLVModels._check_binomial_trials(nothing, Y, nothing; caller = "t") === nothing
        @test_throws ArgumentError GLLVModels._check_binomial_trials(badN(5.5), Y, nothing; caller = "t")
    end
end
