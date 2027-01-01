using GLLVModels, Test, Random, Distributions

# An identity link on the covariate, grouped-dispersion and row-effect routes returned
# loglik = -Inf, converged = false with no message. They now refuse it at entry, and the
# message names the fitter, the family, the refused link and LogLink.
@testset "identity link refused on covariate, grouped and row-effect routes" begin
    rng = MersenneTwister(1215)
    p, n = 4, 30
    X = randn(rng, p, n, 1)
    M = fill(30.0, p, n) .+ 3 .* X[:, :, 1]
    Yp = rand.(rng, Poisson.(M))
    Yg = [rand(rng, Gamma(20.0, m / 20.0)) for m in M]
    I1 = IdentityLink()
    grp = [1, 1, 2, 2]

    calls = (
        ("fit_gllvm_cov",                "Poisson", () -> fit_gllvm_cov(Yp; family = Poisson(), X = X, K = 1, link = I1)),
        ("fit_gamma_gllvm_grouped",      "Gamma", () -> fit_gamma_gllvm_grouped(Yg; K = 1, group = grp, link = I1)),
        ("fit_gamma_gllvm_grouped_cov",  "Gamma", () -> fit_gamma_gllvm_grouped_cov(Yg; X = X, K = 1, group = grp, link = I1)),
        ("fit_nb_gllvm_grouped",         "NB2", () -> fit_nb_gllvm_grouped(Yp; K = 1, group = grp, link = I1)),
        ("fit_nb_gllvm_grouped_cov",     "NB2", () -> fit_nb_gllvm_grouped_cov(Yp; X = X, K = 1, group = grp, link = I1)),
        ("fit_roweffect_gllvm",          "Poisson", () -> fit_roweffect_gllvm(Yp; K = 1, family = Poisson(), link = I1)),
    )
    for (name, family_label, f) in calls
        e = try f() catch err; err end
        @test e isa ArgumentError
        @test occursin(name, e.msg)
        @test occursin(family_label, e.msg)
        @test occursin("IdentityLink", e.msg)
        @test occursin("LogLink", e.msg)
    end

    # the default link is unaffected
    @test fit_gllvm_cov(Yp; family = Poisson(), X = X, K = 1) isa GLLVModels.GllvmCovFit
end
