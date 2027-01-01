# Beta-binomial fitters: a fractional or infinite trial count N at an observed cell is an
# ArgumentError naming N and the cell (same rule as the other Binomial fitters, refs #1861).
# On main N = 5.5 returned a finite fit and N = Inf returned loglik = -Inf with no message.
using Test, GLLVModels, Random

@testset "beta-binomial fitters: trial counts must be whole numbers" begin
    rng = MersenneTwister(1215)
    p, n = 4, 40
    N = fill(5, p, n)
    Y = [sum(rand(rng) < 0.4 for _ in 1:N[t, i]) for t in 1:p, i in 1:n]
    X = randn(rng, p, n, 1)
    fitters = (
        ("fit_beta_binomial_gllvm", (Nx; kw...) -> fit_beta_binomial_gllvm(Y; K = 1, N = Nx, kw...)),
        ("fit_beta_binomial_gllvm_grouped", (Nx; kw...) -> fit_beta_binomial_gllvm_grouped(Y; K = 1, N = Nx, kw...)),
        ("fit_beta_binomial_gllvm_grouped_cov", (Nx; kw...) -> fit_beta_binomial_gllvm_grouped_cov(Y; X = X, K = 1, N = Nx, kw...)),
    )
    badN(v) = (M = Float64.(N); M[2, 3] = v; M)
    msk = trues(p, n); msk[2, 3] = false
    @testset "$name" for (name, f) in fitters
        for v in (5.5, Inf)
            err = try f(badN(v)); nothing catch e; e end
            @test err isa ArgumentError
            msg = err === nothing ? "" : sprint(showerror, err)
            @test occursin(name, msg)
            @test occursin("N[2, 3] = $v", msg)
        end
        ref = f(N)
        @test isfinite(ref.loglik)
        @test f(Float64.(N)).loglik == ref.loglik            # whole-valued Float N accepted
        refm = f(N; mask = msk)
        for v in (5.5, Inf)                                   # bad count at an unobserved cell
            @test f(badN(v); mask = msk).loglik == refm.loglik
        end
    end
end
