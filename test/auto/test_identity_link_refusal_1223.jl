# Identity link: the routes that are still wrong for large means stop with an error
# (Exponential responses in every fitter; random row effects). Other routes still fit.
using Test, Random
using GLLVModels
using Distributions: Poisson, Exponential

@testset "identity link: unrepaired routes stop with an error" begin
    G = GLLVModels
    idl = G.IdentityLink()
    rng = MersenneTwister(1223)
    p, n = 3, 40
    Y = float.(rand(rng, Poisson(40.0), p, n))
    E = rand(rng, Exponential(40.0), p, n)
    X = randn(rng, n, 1)
    X3 = zeros(p, n, 1)
    for t in 1:p
        X3[t, :, 1] .= X[:, 1]
    end
    TR = randn(rng, p, 1)
    msg(f) = try
        f()
        ""
    catch err
        err isa ArgumentError || rethrow()
        err.msg
    end
    ex = (; family = Exponential(), K = 1, link = idl)
    for (name, f) in (
            ("fit_exponential_gllvm", () -> fit_exponential_gllvm(E; K = 1, link = idl)),
            ("fit_gllvm_cov", () -> fit_gllvm_cov(E; ex..., X = X3)),
            ("fit_roweffect_gllvm", () -> fit_roweffect_gllvm(E; ex...)),
            ("fit_rrr_gllvm", () -> fit_rrr_gllvm(E; ex..., X = X)),
            ("fit_constrained_gllvm", () -> fit_constrained_gllvm(E; ex..., X = X)),
            ("fit_gllvm_speciescov", () -> fit_gllvm_speciescov(E; ex..., X = X3)),
            ("fit_fourthcorner_gllvm", () -> fit_fourthcorner_gllvm(E; ex..., Xenv = X, TR = TR)),
            ("fit_row_random_gllvm", () -> fit_row_random_gllvm(Y; family = Poisson(), K = 1, link = idl)),
            ("fit_quadratic_gllvm", () -> fit_quadratic_gllvm(E; ex...)),
        )
        m = msg(f)
        @test occursin(name, m) && occursin("IdentityLink", m)
    end
    # The fixed row-effect route refuses every identity link (refs #2044); the log link is untouched.
    m = msg(() -> fit_roweffect_gllvm(Y; family = Poisson(), K = 1, link = idl))
    @test occursin("fit_roweffect_gllvm", m) && occursin("IdentityLink", m)
    @test isfinite(fit_exponential_gllvm(E; K = 1, iterations = 5).loglik)
    @test isfinite(fit_quadratic_gllvm(Y; family = Poisson(), K = 1, iterations = 5).loglik)
    @test fit_quadratic_gllvm(Y; family = Poisson(), K = 1, link = idl, iterations = 5).link isa G.IdentityLink
end
